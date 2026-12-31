"""Offline index of public accelerator experiments. Matching identifies reading material only."""
import argparse
from datetime import date
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

FILE=Path(__file__).resolve().parents[1]/"assets"/"devices.json"
MODES=("text","vision","vl","ocr","operator")
LEVELS=("raw","report","secondary","support")
FAMILIES={"ascend":"华为昇腾","huawei":"华为昇腾","昇腾":"华为昇腾","mlu":"寒武纪","cambricon":"寒武纪",
          "iluvatar":"天数智芯","dcu":"海光","hygon":"海光","enflame":"燧原","ppu":"平头哥",
          "xpu":"昆仑芯","kunlunxin":"昆仑芯","metax":"沐曦","musa":"摩尔线程","mtt":"摩尔线程",
          "supa":"壁仞","biren":"壁仞","moorethreads":"摩尔线程"}
RELATED={"910b":"华为昇腾","ascend910b":"华为昇腾","br166":"壁仞","br106":"壁仞","c500":"沐曦",
         "br166c":"壁仞","166c":"壁仞","biren166c":"壁仞","birenbr166c":"壁仞",
         "壁仞166c":"壁仞","壁仞br166c":"壁仞"}

def norm(s):
    return re.sub(r"[\s._-]","",s.casefold())

def device_names(record):
    """Accept a known device name with an optional matching vendor prefix."""
    vendor=record["vendor"]
    prefixes={norm(vendor),*(alias for alias,name in FAMILIES.items() if name==vendor)}
    for name in [record["device"],*record["aliases"]]:
        full=norm(name)
        yield full
        for prefix in prefixes:
            yield prefix+full

def records():
    data=json.loads(FILE.read_text(encoding="utf8"))
    names=set()
    for item in data:
        if (set(item)!=set("id vendor device aliases modality evidence workload result limits trial urls checked".split())
            or item["id"] in names or not re.fullmatch(r"[a-z0-9-]+",item["id"])
            or item["modality"] not in MODES or item["evidence"] not in LEVELS
            or any(not isinstance(item[k],str) or not item[k].strip() for k in
                   ("vendor","device","workload","result","limits","trial"))
            or not isinstance(item["aliases"],list) or not all(isinstance(x,str) and norm(x) for x in item["aliases"])
            or not item["urls"] or not isinstance(item["urls"],list)):
            raise ValueError("invalid device evidence")
        date.fromisoformat(item["checked"])
        for url in item["urls"]:
            u=urlsplit(url)
            if u.scheme!="https" or u.username or not u.hostname or u.query:
                raise ValueError("invalid public source")
        names.add(item["id"])
    return data

def lookup(hardware=None,modality=None,evidence=None,identifier=None):
    q=norm(hardware or "")
    data=records()
    scope="all"
    if q:
        exact=[r for r in data if q in device_names(r)]
        if exact:
            scope="device"
            data=exact
        else:
            vendor=FAMILIES.get(q,RELATED.get(q,hardware))
            data=[r for r in data if norm(r["vendor"])==norm(vendor)]
            scope="vendor_only" if data else "unmatched"
    data=[r for r in data if (not modality or r["modality"]==modality)
          and (not evidence or r["evidence"]==evidence) and (not identifier or r["id"]==identifier)]
    return dict(scope=scope,external_only=True,verified_on_target=False,entries=data,
                note="仅作实验设计线索。vendor_only 仅同厂商。support 没有性能记录。不得据此排名或覆盖用户精度与推测解码约束。")

def brief(hardware):
    if not hardware:
        return None
    r=lookup(hardware)
    vendors={d["vendor"] for d in r["entries"]}
    r["vendor_hint"]=next(iter(vendors)) if len(vendors)==1 else None
    r["entries"]=[{k:d[k] for k in ("id","device","modality","evidence")} for d in r["entries"]]
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--hardware",help="model or family, e.g. 910B3, S4000, MLU or 海光")
    p.add_argument("--modality",choices=MODES)
    p.add_argument("--evidence",choices=LEVELS)
    p.add_argument("--id")
    p.add_argument("--summary",action="store_true")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        assert len(records())>=10 and lookup("ascend_910b3")["scope"]=="device"
        assert lookup("910b")["scope"]=="vendor_only" and not lookup("BR166","vl")["entries"]
        assert lookup("P800","ocr")["entries"][0]["evidence"]=="support" and not lookup("undefined")["entries"]
        assert lookup("mlu370_x8","vl")["entries"] and not lookup("S4000","vl")["entries"]
        for name in ("摩尔线程 S4000","Moore Threads S4000","MTT-S4000"):
            assert lookup(name)==lookup("S4000")
        for name in ("BR166C","壁仞 166C","Biren BR-166C"):
            hit=lookup(name)
            assert hit["scope"]=="vendor_only" and not hit["verified_on_target"]
            assert all(r["vendor"]=="壁仞" for r in hit["entries"])
        assert lookup("Biren S4000")["scope"]=="unmatched"
        print(json.dumps(dict(self_test="pass",evidence_records=len(records()))))
        return
    result=lookup(a.hardware,a.modality,a.evidence,a.id)
    if a.summary:
        result["entries"]=[{k:d[k] for k in ("id","vendor","device","modality","evidence")} for d in result["entries"]]
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=="__main__":
    main()
