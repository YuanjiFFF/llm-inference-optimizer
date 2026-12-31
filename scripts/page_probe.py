#!/usr/bin/env python3
"""Local PDF/image page triage. No network. Requires PyMuPDF (PDF), Pillow (raster), and Tesseract for OCR."""
import argparse
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import stat
import tempfile
from time import perf_counter

MAX_PIXELS = 16_000_000
MAX_PAGES = 32

class Refuse(ValueError):
    pass

def check(ok, message):
    if not ok:
        raise Refuse(message)

def direct(text, flags):
    return (not flags and sum(c.isalnum() for c in text) >= 12
            and not any(c == "\ufffd" or 0xE000 <= ord(c) <= 0xF8FF
                        or (not c.isprintable() and not c.isspace()) for c in text))

def inspect_pdf(p):
    flags = []
    if p.rotation:
        flags.append("rotation")
    if p.first_annot or p.first_widget:
        flags.append("annotations_or_fields")
    events = {b[0] for b in p.get_bboxlog()}
    if "fill-image" in events:
        flags.append("image")
    if events - {"fill-text", "fill-image"}:
        flags.append("paths_or_invisible_layers")
    if any(t["type"] != 0 or t.get("opacity", 1) != 1 or t.get("color") in ((1.0,), (1.,1.,1.))
           or t.get("size", 0)<4 or tuple(t.get("dir",())) != (1.,0.) for t in p.get_texttrace()):
        flags.append("check_visibility")
    txt=p.get_text("text", sort=True)
    check(len(txt) < 300000, "单页文本过长")
    if not direct(txt, []):
        flags.append("sparse_or_invalid_text")
    return txt,flags

def ocr(png,lang):
    check(bool(re.fullmatch(r"[a-zA-Z0-9_]{2,20}(?:\+[a-zA-Z0-9_]{2,20}){0,3}",lang)), "语言参数不合法")
    try:
        proc=subprocess.run(["tesseract","stdin","stdout","-l",lang,"--psm","6"],input=png,
                 stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30,
                 env=dict(os.environ,OMP_THREAD_LIMIT="1"))
    except OSError:
        raise Refuse("需要可调用的 Tesseract") from None
    check(not proc.returncode and b"Failed loading language" not in proc.stderr and
          b"Error opening data file" not in proc.stderr, "OCR 失败，请检查 Tesseract 和全部指定语言包")
    return proc.stdout.decode("utf-8").strip()

def local(value):
    check(not str(value).replace(chr(92),"/").startswith("//") and "://" not in str(value),"只允许本地文件")
    return Path(value)

def process(path, mode="inspect", dpi=144, lang="eng", include_text=False, save_pages=None):
    if save_pages is None:
        return _process(path,mode,dpi,lang,include_text)
    dest=local(save_pages)
    dest.mkdir(mode=0o700,exist_ok=False)
    written=[]
    try:
        with tempfile.TemporaryDirectory(dir=dest) as folder:
            result=_process(path,mode,dpi,lang,include_text,Path(folder))
            for item in Path(folder).glob("*.png"):
                final=dest/item.name
                with final.open("xb") as out:
                    written.append(final)
                    out.write(item.read_bytes())
        return result
    except BaseException:
        for item in written:
            item.unlink(missing_ok=True)
        try:
            dest.rmdir()
        except OSError:
            pass
        raise

def _process(path, mode="inspect", dpi=144, lang="eng", include_text=False, save_pages=None):
    t=perf_counter()
    path=local(path)
    check(mode in {"inspect","adaptive","ocr"} and 72<=dpi<=300,"模式或 DPI 无效")
    cap=32*1024**2
    check(not path.is_symlink() and path.is_file(),"只接受普通本地文件")
    flags=os.O_RDONLY|getattr(os,"O_NOFOLLOW",0)|getattr(os,"O_NONBLOCK",0)|getattr(os,"O_BINARY",0)
    with os.fdopen(os.open(path,flags),"rb") as f:
        info=os.fstat(f.fileno())
        check(stat.S_ISREG(info.st_mode) and 0<info.st_size<=cap,"只接受普通文件，限 32 MiB")
        data=f.read(cap+1)
        check(len(data)==info.st_size,"读取时文件发生变化")
    pdf=data.startswith(b"%PDF-")
    out={"format":"pdf" if pdf else "image","bytes":len(data),"mode":mode,
         "dpi":dpi if pdf else None,"ocr_lang":lang if mode!="inspect" else None,
         "pages":[],"quality_verified":False,"visual_review_required":True}
    def emit(i,txt,flags,size,render,triage):
        can_direct=pdf and direct(txt,flags)
        route=("text" if can_direct and mode!="ocr" else "review" if mode=="inspect" else "ocr")
        item=dict(page=i,route=route,risks=flags,pixels=list(size),native_chars=len(txt),
                  inspect_ms=triage,render_ms=0.,ocr_ms=0.)
        if route=="ocr" or save_pages is not None:
            check(math.prod(size)<=MAX_PIXELS and min(size)>0,"渲染超过单页 1600 万像素上限或尺寸无效")
            b=perf_counter()
            png=render()
            item["render_ms"]=(perf_counter()-b)*1000
            item["png_bytes"]=len(png)
            if save_pages is not None:
                with (save_pages/f"page-{i:03d}.png").open("xb") as f:
                    f.write(png)
            if route=="ocr":
                b=perf_counter()
                txt=ocr(png,lang)
                item["ocr_ms"]=(perf_counter()-b)*1000
                if not txt:
                    flags.append("empty_ocr")
        if route=="review":
            txt=""
        item["text_chars"]=len(txt)
        if include_text:
            item["text"]=txt
        out["pages"].append(item)
    if pdf:
        import pymupdf as fitz
        with fitz.open(stream=data,filetype="pdf") as doc:
            check(not doc.needs_pass and not doc.is_encrypted and 0<len(doc)<=MAX_PAGES,
                  "加密、空文档或超过 32 页，请先获授权并拆分")
            check((doc.permissions & fitz.PDF_PERM_COPY)!=0,"未允许提取内容")
            out["attachments_ignored"]=doc.embfile_count()
            total=0
            for p in doc:
                start=perf_counter()
                size=tuple(math.ceil(v*dpi/72) for v in (p.rect.width,p.rect.height))
                check(0<min(size) and math.prod(size)<=MAX_PIXELS,"页面过大，请先检查版式或降低 DPI")
                total+=math.prod(size)
                check(total<=128_000_000,"整份文件超过像素上限，请按页拆分")
                txt,flags=inspect_pdf(p)
                emit(p.number+1,txt,flags,size,
                     lambda:p.get_pixmap(dpi=dpi,colorspace=fitz.csRGB,alpha=False).tobytes("png"),
                     (perf_counter()-start)*1000)
    else:
        from PIL import Image,ImageOps
        start=perf_counter()
        with Image.open(BytesIO(data),formats=["PNG","JPEG","WEBP","TIFF"]) as im:
            check(math.prod(im.size)<=MAX_PIXELS and getattr(im,"n_frames",1)==1,
                  "图片过大或多帧，请保留帧序分别验证")
            orientation=im.getexif().get(274,1)
            def render():
                src=ImageOps.exif_transpose(im).convert("RGBA")
                bg=Image.new("RGB",src.size,"white")
                bg.paste(src,mask=src.getchannel("A"))
                buf=BytesIO()
                bg.save(buf,format="PNG")
                return buf.getvalue()
            flags=["image"] + (["exif_transform"] if orientation!=1 else [])
            out["format"]=im.format.lower()
            emit(1,"",flags,im.size[::-1] if orientation in (5,6,7,8) else im.size,render,
                 (perf_counter()-start)*1000)
    out["elapsed_ms"]=(perf_counter()-t)*1000
    out["ocr_pages"]=sum(p["route"]=="ocr" for p in out["pages"])
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    ap.add_argument("file",type=str,nargs="?")
    ap.add_argument("--mode",choices=["inspect","adaptive","ocr"],default="inspect")
    ap.add_argument("--lang",default="eng",help="Tesseract language packs, e.g. chi_sim+eng")
    ap.add_argument("--dpi",type=int,default=144)
    ap.add_argument("--include-text",action="store_true",help="emit sensitive extracted text")
    ap.add_argument("--save-pages",type=str,help="write all normalized page images to a new private directory")
    ap.add_argument("--self-test",action="store_true")
    a=ap.parse_args()
    if a.self_test:
        s="Ticket code 871256 and date 2026"
        assert direct(s,[]) and not direct(s,["image"]) and not direct(s+"\ufffd",[]) and not direct("page 1",[])
        print('{"self_test":"pass","scope":"offline routing only"}')
        return 0
    if not a.file:
        ap.error("需要文件")
    try:
        print(json.dumps(process(a.file,a.mode,a.dpi,a.lang,a.include_text,a.save_pages),ensure_ascii=False))
    except ImportError:
        ap.error("请检查 PDF 依赖 PyMuPDF 和图片依赖 Pillow")
    except Refuse as exc:
        ap.error(str(exc))
    except Exception as exc:
        ap.error("解析失败，请检查格式、限制与输出目录。失败时丢弃不完整结果。"+type(exc).__name__)
    return 0
if __name__=="__main__":
    sys.exit(main())
