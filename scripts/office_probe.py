#!/usr/bin/env python3
"""只读检查单个本地 DOCX/XLSX/PPTX。结构近似，不能代替渲染、OCR、重算或脱敏。"""
import argparse
import io
import json
import os
import posixpath
import re
import stat
import struct
import time
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections import Counter
from pathlib import Path

M = 1 << 20
MAIN = {"docx": "word/document.xml", "xlsx": "xl/workbook.xml", "pptx": "ppt/presentation.xml"}
CELL = re.compile(r"([A-Z]{1,3})([1-9][0-9]{0,6})")
TRUE = {"true", "1", "on"}
FALSE = {"false", "0", "off"}


class Refuse(ValueError):
    """Only fixed messages may be shown to the caller."""


def require(ok, msg="文件结构不完整或格式不受支持"):
    if not ok:
        raise Refuse(msg)


def local(name):
    return name.rsplit("}", 1)[-1]


def attr(node, key, default=""):
    return next((v for k, v in node.attrib.items() if local(k) == key), default)


def number(value, limit=16384):
    require(re.fullmatch(r"[0-9]{1,8}", value) and 0 < int(value) <= limit)
    return int(value)


class Tree(ET.TreeBuilder):
    """Bound element construction, reject DTD before parsing any declarations."""
    def __init__(self, probe):
        super().__init__()
        self.probe, self.depth = probe, 0

    def doctype(self, *args):
        raise Refuse("拒绝 DTD 或实体声明")

    def start(self, name, attrs):
        self.depth += 1
        self.probe.nodes += 1
        require(self.depth <= 64 and self.probe.nodes <= 250000 and
                len(attrs) <= 96 and len(name) <= 512, "XML 结构超过检查上限")
        # Keep namespace-qualified attributes, e.g. slide id and r:id.
        return super().start(local(name), attrs)

    def end(self, name):
        self.depth -= 1
        return super().end(local(name))


def checked_zip(stream, size):
    # Ordinary single-volume ZIP only. Bound the directory before ZipFile allocates entries.
    require(22 <= size <= 32*M, "压缩包大小不支持")
    stream.seek(-22, 2)
    sig, disk, start, n, total, length, offset, comment = struct.unpack("<4s4H2IH", stream.read(22))
    require(sig == b"PK\x05\x06" and disk == start == comment == 0 and n == total
            and 0 < n <= 2048 and length <= 2*M and offset + length == size-22,
            "仅支持无注释、非分卷、目录受限的普通 ZIP")
    stream.seek(offset)
    directory = stream.read(length)
    require(directory.count(b"PK\x01\x02") == n and b"PK\x06\x07" not in directory[-20:], "ZIP 目录异常")
    z = zipfile.ZipFile(stream)
    names, budget = set(), 96*M
    for entry in z.infolist():
        name = entry.filename
        budget -= entry.file_size
        require(name == entry.orig_filename and len(name) <= 512 and
                not any(ch in name for ch in "\\:\x00") and
                not set(name.rstrip("/").split("/")) & {"", ".", ".."} and
                name.casefold() not in names and not stat.S_ISLNK(entry.external_attr >> 16),
                "拒绝路径异常、重复成员或符号链接")
        names.add(name.casefold())
        require(budget >= 0 and entry.file_size <= 32*M and not entry.flag_bits & 1 and
                entry.compress_type in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED) and
                entry.file_size <= max(65536, 250*entry.compress_size),
                "压缩方式、加密标志或展开大小不受支持")
        # Verify local headers and overlap without decompressing media or embedded files.
        with z.open(entry):
            pass
    return z


class Probe:
    def __init__(self, archive, kind, include_text):
        self.z, self.kind = archive, kind
        self.count, self.warn = Counter(), set()
        self.items = [] if include_text else None
        self.nodes = self.xml_bytes = 0
        self.refs = {}

    def xml(self, part):
        info = self.z.getinfo(part)
        self.xml_bytes += info.file_size
        require(info.file_size <= 8*M and self.xml_bytes <= 32*M, "XML 大小超过检查上限")
        data = self.z.read(info)
        require(not re.search(br"\x00|<!DOCTYPE|<!ENTITY", data, re.I), "拒绝非 UTF-8 XML 或声明实体")
        return ET.fromstring(data, parser=ET.XMLParser(encoding="utf-8", target=Tree(self)))

    def emit(self, at, text="", **fields):
        if not text and not fields:
            return
        self.count["records"] += 1
        self.count["characters"] += len(text)
        if self.items is not None:
            require(self.count["records"] <= 50000 and self.count["characters"] <= 2*M,
                    "文本导出超过上限，请分段处理")
            self.items.append(dict(at=at, text=text, **fields))

    def inventory(self):
        types = self.xml("[Content_Types].xml")
        require(types.tag == "Types")
        if any("macroenabled" in child.get("ContentType","").lower() for child in types):
            self.warn.add("宏或活动内容未执行，需隔离复核")
        main = MAIN[self.kind]
        main_rels = posixpath.join(posixpath.dirname(main), "_rels", posixpath.basename(main)+".rels")
        for part in self.z.namelist():
            path = part.lower()
            if "/media/" in path and not path.endswith("/"):
                self.count["media_parts"] += 1
                self.warn.add("有媒体，需核验图片内容和位置")
            if re.search(r"/charts/chart[^/]*\.xml$", path):
                self.count["chart_parts"] += 1
                self.warn.add("图表需核对坐标轴、单位及数据系列")
            if "vbaproject" in path or "/macrosheets/" in path or "/activex/" in path:
                self.warn.add("宏或活动内容未执行，需隔离复核")
            if any(x in path for x in ("/embeddings/", "/externallinks/", "/connections.")):
                self.warn.add("嵌入对象或数据连接未读取")
            if any(x in path for x in ("/comments", "/threadedcomments", "/notesslides/")):
                self.warn.add("有批注或演讲者备注部件，未并入正文")
            if re.match(r"word/(header|footer|footnotes|endnotes)", path):
                self.warn.add("页眉页脚、脚注或尾注未并入正文")
            if not path.endswith(".rels"):
                continue
            for rel in self.xml(part):
                target = rel.get("Target", "")
                if rel.get("TargetMode", "").lower() == "external" or ":" in target or target.startswith("//"):
                    self.count["external_links"] += 1
                    self.warn.add("外链未访问")
                elif part == main_rels:
                    key = rel.get("Id")
                    require(key and key not in self.refs)
                    self.refs[key] = posixpath.normpath(posixpath.join(posixpath.dirname(main), target)).lstrip("/")

    def parts(self, root, slides=False):
        # Workbook/presentation order can differ from numeric filenames.
        seen = set()
        slots = root.findall("sldIdLst/sldId" if slides else "sheets/sheet")
        require(slots)
        for i, slot in enumerate(slots, 1):
            key = next((v for k,v in slot.attrib.items() if k.endswith("}id")), "")
            part = self.refs.get(key, "")
            require(part and part not in seen)
            seen.add(part)
            if slides:
                require(re.fullmatch(r"ppt/slides/slide[0-9]+\.xml", part))
                slide = self.xml(part)
                require(slide.tag == "sld")
                if slide.get("show", "1") not in FALSE:
                    self.count["slides"] += 1
                    yield f"slide[{i}]", slide
                    continue
            elif slot.get("state", "visible") == "visible":
                if part.startswith("xl/chartsheets/"):
                    self.warn.add("图表工作表需视觉核验")
                    continue
                require(re.fullmatch(r"xl/worksheets/sheet[0-9]+\.xml", part))
                sheet = self.xml(part)
                require(sheet.tag == "worksheet")
                self.count["sheets"] += 1
                yield f"sheet[{i}]", sheet
                continue
            self.warn.add("隐藏幻灯片或工作表未并入正文")

    def text(self, node):
        if node.tag in ("del", "moveFrom", "instrText", "delText", "rPh", "txbxContent"):
            return ""
        if node.tag == "r" and any(attr(p,"val","1") not in FALSE
                                  for p in node.findall("rPr/*") if p.tag in ("vanish","webHidden")):
            self.warn.add("显式隐藏的文字未并入正文")
            return ""
        if node.tag == "t":
            return node.text or ""
        if node.tag in ("br", "cr", "tab"):
            return "\t" if node.tag == "tab" else "\n"
        if node.tag == "AlternateContent":
            self.warn.add("备选内容需渲染核验")
            return ""
        return "".join(self.text(child) for child in node)

    def blocks(self, container, prefix):
        for i, child in enumerate(container, 1):
            where = f"{prefix}/{child.tag}[{i}]"
            if child.tag == "p":
                self.count["paragraphs"] += 1
                self.emit(where, self.text(child))
            elif child.tag == "tbl":
                self.count["tables"] += 1
                for row, tr in enumerate(child.findall("tr"),1):
                    col = 1
                    for tc in tr.findall("tc"):
                        props = tc.find("tcPr")
                        spans = {} if props is None else {p.tag: attr(p,"val","continue") for p in props}
                        width = number(tc.get("gridSpan",spans.get("gridSpan","1")))
                        height = number(tc.get("rowSpan","1"))
                        merged = "vMerge" in spans or "hMerge" in spans or any(
                            tc.get(k) in TRUE for k in ("hMerge","vMerge"))
                        loc = f"{where}/R{row}C{col}"
                        if merged or width*height > 1:
                            self.warn.add("合并单元格需核验行列归属")
                            self.count["merge_markers"] += 1
                            self.emit(loc, columns=width, rows=height, merge_marker=merged)
                        self.count["cells"] += 1
                        self.blocks(tc,loc)
                        col += 1 if self.kind == "pptx" else width
            elif child.tag in ("sdt", "sdtContent", "ins", "customXml", "moveTo", "txBody", "grpSp",
                               "sp", "graphicFrame", "graphic", "graphicData"):
                if any(n.get("hidden") in TRUE for n in child.findall("./*/cNvPr")):
                    self.warn.add("隐藏形状未并入正文")
                    continue
                self.blocks(child,where)
            elif child.tag in ("altChunk","AlternateContent","cxnSp"):
                self.warn.add("特殊嵌入或形状未解析")

    def scan(self, root):
        for e in root.iter():
            if e.tag in ("oMath","oMathPara","fld","instrText","fldSimple","fldChar"):
                self.warn.add("数学公式或动态域需要核对渲染结果")
            if e.tag in ("ins","del","moveTo","moveFrom","txbxContent"):
                self.warn.add("修订记录、文本框需另核")
            if e.tag in ("pic","pict","blip","drawing","oleObject","chart"):
                self.warn.add("图形、图片及绘图层未转写")

    def excel(self, root):
        strings = []
        if "xl/sharedStrings.xml" in self.z.namelist():
            strings = [self.text(si) for si in self.xml("xl/sharedStrings.xml").findall("si")]
        for prefix, sheet in self.parts(root):
            self.scan(sheet)
            if sheet.find("autoFilter") is not None or sheet.find("tableParts") is not None:
                self.warn.add("筛选范围、结构化表及显示顺序需核验")
            hidden = bytearray(16385)
            for col in sheet.findall("cols/col"):
                if col.get("hidden") in TRUE:
                    lo, hi = number(col.get("min","")), number(col.get("max",""))
                    require(lo <= hi)
                    hidden[lo:hi+1] = b"\1"*(hi+1-lo)
                    self.warn.add("隐藏列未并入正文")
            for merge in sheet.findall("mergeCells/mergeCell"):
                area = merge.get("ref","")
                require(len(area) <= 24 and re.fullmatch(CELL.pattern+":"+CELL.pattern, area))
                self.count["merges"] += 1
                self.warn.add("合并单元格需核验行列归属")
                self.emit(prefix+"!"+area, merged=True)
            fmt = sheet.find("sheetFormatPr")
            default_hidden = fmt is not None and fmt.get("zeroHeight") in TRUE
            if default_hidden:
                self.warn.add("工作表默认隐藏行，仅读取显式取消隐藏的行")
            for row in sheet.findall("sheetData/row"):
                if row.get("hidden") in TRUE or (default_hidden and row.get("hidden") not in FALSE):
                    self.warn.add("隐藏行未并入正文")
                    continue
                for c in row.findall("c"):
                    ref = c.get("r","")
                    match = CELL.fullmatch(ref)
                    require(match and int(match[2]) <= 1048576)
                    idx = 0
                    for letter in match[1]:
                        idx = idx*26 + ord(letter)-64
                    require(idx <= 16384)
                    if hidden[idx]:
                        continue
                    value = c.findtext("v","")
                    ty = c.get("t","n")
                    formula = c.find("f") is not None
                    if formula:
                        self.count["formulas"] += 1
                        self.warn.add("公式未重算，缓存可能缺失或过期")
                        if not value:
                            self.count["uncached_formulas"] += 1
                    if ty == "s":
                        require(value.isdigit() and len(value) < 9 and int(value) < len(strings))
                        value = strings[int(value)]
                    elif ty == "inlineStr":
                        value = self.text(c)
                    if ty in ("n","d","e") and value:
                        self.warn.add("数值、日期和错误为原值，需核验显示格式")
                    if formula or value:
                        self.count["cells"] += 1
                        self.emit(prefix+"!"+ref,value,formula_cache=formula)

    def run(self):
        self.inventory()
        root = self.xml(MAIN[self.kind])
        if self.kind == "docx":
            require(root.tag=="document" and root.find("body") is not None)
            self.scan(root)
            self.blocks(root.find("body"),"body")
        elif self.kind == "pptx":
            require(root.tag=="presentation")
            for prefix, slide in self.parts(root, True):
                self.scan(slide)
                shapes = slide.find("cSld/spTree")
                require(shapes is not None)
                self.blocks(shapes,prefix)
            self.warn.add("幻灯片按 XML 顺序提取，需核对视觉阅读顺序")
        else:
            require(root.tag=="workbook")
            self.excel(root)
        if not self.count["characters"]:
            self.warn.add("未提取到正文，需核验路由或尝试渲染")
        if self.items is not None or self.kind == "docx":
            self.warn.add("仅检查直接隐藏属性和工作表默认隐藏行，未判断样式继承或遮挡，原文可能含不可见文字")
        out = dict(format=self.kind,counts=dict(self.count),warnings=sorted(self.warn),
                   needs_review=bool(self.warn),scope="structure_only",visibility_verified=False)
        if self.items is not None:
            out["items"] = self.items
        return out


def inspect(path, include_text=False):
    start = time.perf_counter()
    # Reject UNC/device paths and URIs before normalization or filesystem access.
    raw = os.fspath(path).replace("\\","/")
    require(not raw.startswith("//") and "://" not in raw, "拒绝 UNC、设备路径和 URI")
    path = Path(path)
    kind = path.suffix.lower().lstrip(".")
    require(kind in MAIN and stat.S_ISREG(path.lstat().st_mode), "仅支持本地 DOCX/XLSX/PPTX 常规文件")
    flags = os.O_RDONLY | getattr(os,"O_NOFOLLOW",0) | getattr(os,"O_NONBLOCK",0) | getattr(os,"O_BINARY",0)
    with os.fdopen(os.open(path,flags),"rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode))
        with checked_zip(stream,info.st_size) as z:
            out = Probe(z,kind,include_text).run()
    out["elapsed_ms"] = round((time.perf_counter()-start)*1000,3)
    return out


def self_test():
    def trial(kind, main, extras=None, include=True):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf,"w") as out:
            out.writestr("[Content_Types].xml","<Types/>")
            out.writestr(MAIN[kind],main)
            for k,v in (extras or {}).items():
                out.writestr(k,v)
        with checked_zip(buf,buf.tell()) as z:
            return Probe(z,kind,include).run()

    word = "<document><body><p><r><t>abc</t></r><r><rPr><vanish/></rPr><t>private</t></r></p></body></document>"
    rels = '<Relationships><Relationship Id="r1" Target="{}"/></Relationships>'
    require(trial("docx",word)["items"] == [dict(at="body/p[1]",text="abc")])
    require("abc" not in json.dumps(trial("docx",word,include=False)))
    xls = trial("xlsx",'<workbook xmlns:r="x"><sheets><sheet r:id="r1"/></sheets></workbook>',
                {"xl/_rels/workbook.xml.rels":rels.format("worksheets/sheet1.xml"),
                 "xl/worksheets/sheet1.xml":'<worksheet><sheetFormatPr zeroHeight="1"/><sheetData>'
                   '<row><c r="A1"><v>123</v></c></row><row hidden="0"><c r="A2"><f>1+2</f></c></row>'
                   '</sheetData></worksheet>'})
    require(xls["counts"]["uncached_formulas"]==1 and len(xls["items"])==1
            and xls["items"][0]["at"]=="sheet[1]!A2" and not xls["visibility_verified"]
            and xls["needs_review"])
    ppt = trial("pptx",'<presentation xmlns:r="x"><sldIdLst><sldId r:id="r1"/></sldIdLst></presentation>',
                {"ppt/_rels/presentation.xml.rels":rels.format("slides/slide2.xml"),
                 "ppt/slides/slide2.xml":"<sld><cSld><spTree><sp><txBody><p><r><t>abc</t></r></p></txBody></sp></spTree></cSld></sld>"})
    require(ppt["items"][0]["text"]=="abc")
    for xml, parts in [("<!DOCTYPE document>"+word, {}), (word,{"../bad":""}),
                       (word,{"WORD/document.xml":""}), ("<a>"*80+"</a>"*80,{})]:
        try:
            trial("docx",xml,parts)
        except Refuse:
            continue
        raise AssertionError("未拒绝危险输入")
    print("PASS · Office 三种结构、摘要、显式隐藏、公式缺失及四个拒绝用例")


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("file",nargs="?")
    parser.add_argument("--include-text",action="store_true",help="输出带位置的原文，可能含敏感数据。仅在已授权的本地环境使用")
    parser.add_argument("--self-test",action="store_true")
    args = parser.parse_args()
    if args.self_test:
        if args.file or args.include_text:
            parser.error("请单独运行自检")
        self_test()
        return
    if not args.file:
        parser.error("请显式指定单个文件")
    try:
        print(json.dumps(inspect(args.file,args.include_text),ensure_ascii=False,indent=2))
    except Refuse as e:
        parser.error(str(e))
    except (OSError,ValueError,RuntimeError,LookupError,OverflowError,struct.error,
            zipfile.BadZipFile,ET.ParseError,EOFError,zlib.error):
        parser.error("无法安全读取指定的 Office 文件，请核对包结构和格式")


if __name__=="__main__":
    main()
