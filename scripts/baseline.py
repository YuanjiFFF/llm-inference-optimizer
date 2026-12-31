#!/usr/bin/env python3
"""Rank measured equivalent baseline configurations on tuning data. Never runs a build."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
from tempfile import TemporaryDirectory

def need(ok, msg):
    if not ok:
        raise ValueError(msg)

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def read_hint(path):
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size>256*1024:
            return ""
        return path.read_text(errors="replace")
    except OSError:
        return ""

def same_binding(parent,child):
    """Collapse an immediate binding only if both explicitly name the same CMake project."""
    if child.parent!=parent or child.name not in ("python","bindings","py"):
        return False
    main=read_hint(parent/"CMakeLists.txt")
    wrapper=read_hint(child/"setup.py")
    name=re.search(r'(?im)^\s*project\s*\(\s*([a-z0-9_.+-]+)(?=\s|\))',main)
    pkg=re.search(r'''(?m)^\s*name\s*=\s*["']([a-zA-Z0-9_.+-]+)["']''',wrapper)
    return bool(name and pkg and name[1].casefold()==pkg[1].casefold() and
                re.search(r'\b(?:Extension|Pybind11Extension)\s*\(',wrapper) and
                re.search(r'\bext_modules\s*=',wrapper))

def clues(folder):
    hints={}
    for f in ["Makefile","CMakeLists.txt","setup.py","pyproject.toml","Cargo.toml","GNUmakefile"]:
        s=read_hint(folder/f)
        if not s:
            continue
        codes=set()
        for line in s.splitlines():
            # Save only a small vocabulary of hints. Never expose full build commands.
            line=line.partition("#")[0]
            codes.update(re.findall(r'(?<!\w)(?:-O(?:[0123gsz]|fast)|-f(?:no-)?fast-math|-march=native|-ffp-contract=(?:off|on|fast)|-fopenmp|WITH_MKL|WITH_OPENBLAS|WITH_DNNL|USE_CUDA|WITH_CUDA|CMAKE_BUILD_TYPE|USE_CANN|USE_NPU|USE_ROCM|target-cpu=native)(?![\w-])',line))
        if codes:hints[f]=sorted(codes)
    return dict(evidence="static_options_only",options=hints,
                next_step="核对实际二进制、编译与浮点策略、线程和运行时。测原配置与项目推荐配置，先在调优集选同口径对照。")

def key(x):
    return isinstance(x,str) and bool(re.fullmatch(r'[A-Za-z0-9_.+-]{1,80}',x)) and x.lower() not in {'none','unknown','todo'}

def sha(x):
    return isinstance(x,str) and bool(re.fullmatch(r'[0-9a-f]{64}',x))

def audit(obj,plan=None):
    controls=obj["controls"]
    for field in ("device","model","precision","policy","load"):
        need(key(controls[field]),"缺失比较条件 "+field)
    for field in ("input_sha256","reference_ids_sha256"):
        need(sha(controls[field]),"缺少冻结输入或参考 ID 摘要")
    need(type(controls["tokens"]) is int and controls["tokens"]>0,"输出预算无效")
    pool=obj["profiles"]
    need(isinstance(pool,list) and 1<=len(pool)<=80,"配置条数无效")
    accepted,excluded,seen={}, {},set()
    for row in pool:
        b=row["build"]
        need(key(b) and b not in seen,"构建 ID 无效或重复")
        seen.add(b)
        need(sha(row["binary_sha256"]) and key(row["compiler"]) and key(row["policy"]),"缺少构建信息")
        need(type(row["threads"]) is int and row["threads"]>0,"线程配置无效")
        if "intra" in row or "inter" in row:
            need(all(type(row.get(k)) is int and row[k]>0 for k in ("intra","inter")) and
                 row["intra"]*row["inter"]==row["threads"],"线程分配与总数不符")
        seq=row["rounds"]
        need(isinstance(seq,list) and len(seq)<=500,"轮次无效")
        reasons=[]
        if row["policy"]!=controls["policy"]:reasons.append("different_numeric_policy")
        if len(seq)<3:reasons.append("insufficient_rounds")
        if row.get("verified") is not True:reasons.append("unverified")
        times=[]
        for point in seq:
            n=point.get("tokens")
            seconds=point.get("wall_s")
            if not (type(n) is int and n==controls["tokens"] and type(seconds) in (int,float)
                    and math.isfinite(seconds) and seconds>0 and math.isfinite(n/seconds)):
                reasons.append("invalid_work")
                continue
            if point.get("input_sha256")!=controls["input_sha256"]:reasons.append("different_inputs")
            if point.get("ids_sha256")!=controls["reference_ids_sha256"]:reasons.append("changed_ids")
            if point.get("ok") is not True:reasons.append("failed")
            times.append(n/seconds)
        if reasons:excluded[b]=sorted(set(reasons))
        else:accepted[b]=statistics.median(times)
    need(obj["original"] in seen,"缺失原始构建")
    winner=max(accepted,key=accepted.get,default=None)
    selected=obj.get("selected")
    need(selected is None or selected in seen,"选中的构建未测试")
    warnings=[]
    if len(accepted)<2:warnings.append("没有两个同条件可用基线，不能判断已选中较强对照")
    if obj["original"] not in accepted:warnings.append("原配置未通过，无法给出相对起点的增幅")
    if selected!=winner or not selected:warnings.append("未选择实测最快的合格基线，应补测或解释取舍")
    if winner and len({len(x["rounds"]) for x in pool if x["build"] in accepted})>1:
        warnings.append("合格配置实测轮数不一致，复核试验预算")
    if plan is not None:
        need(winner and selected==winner,"待测计划未采用调优集较快的有效构建")
        rec=next(x for x in pool if x["build"]==winner)
        for side in ("base","after") if plan.get("bracket") else ("base",):
            arm=plan["arms"][side]
            need(all(arm.get(k)==rec[k] for k in ("intra","inter","batch","runtime_sha256") if k in rec)
                 and arm["build"]==winner and arm["compiler"]==rec["compiler"] and
                 arm["binary_sha256"]==rec["binary_sha256"] and arm["threads"]==rec["threads"] and
                 arm["policy"]==rec["policy"] and arm["controls"]["precision"]==controls["precision"]
                 and arm["controls"]["hardware"]==controls["device"] and arm["controls"]["model_revision"]==controls["model"],
                 "计划与基线构建、线程、硬件、模型或精度不符")
    return dict(stage="tuning_only",median_tok_s=accepted,excluded=excluded,selected=selected,
                fastest_eligible=winner,warnings=warnings,plan_checked=plan is not None,
                source_sha256=digest(obj),scope="按申报的调优记录核对。仍需核实实际构建、质量与独立 A-B-A 结果。")

def template():
    return dict(original="default",selected=None,controls=dict(device="TODO",model="TODO",precision="TODO",
        policy="TODO",load="TODO",tokens=0,input_sha256="",reference_ids_sha256=""),
        profiles=[dict(build=b,binary_sha256="",compiler="TODO",policy="TODO",threads=1,verified=False,
          rounds=[dict(tokens=0,wall_s=0,input_sha256="",ids_sha256="",ok=False) for _ in range(3)])
          for b in ("default","alternative")])

def self_test():
    with TemporaryDirectory() as td:
        p=Path(td)
        (p/"Makefile").write_text("cc -O3 -march=native -DSECRET=true\n# -Ofast\n")
        if clues(p)["options"]!={"Makefile":["-O3","-march=native"]}:raise ValueError("flags")
        (p/"CMakeLists.txt").write_text("project(foo)")
        (p/"python").mkdir()
        (p/"python"/"setup.py").write_text('m=Extension("a")\nname="foo",\next_modules=[m]')
        assert same_binding(p,p/"python")
        (p/"python"/"setup.py").write_text('m=Extension("a")\nname="bar",\next_modules=[m]')
        assert not same_binding(p,p/"python")
    d=template()
    d["controls"].update(device="cpu",model="m",precision="fp32",policy="strict",load="c4",tokens=8,
                         input_sha256="a"*64,reference_ids_sha256="b"*64)
    for i,r in enumerate(d["profiles"]):
        r.update(binary_sha256="c"*64,compiler="gcc",policy="strict",verified=True)
        for u in r["rounds"]:u.update(tokens=8,wall_s=2-i,input_sha256="a"*64,ids_sha256="b"*64,ok=True)
    d["selected"]="default"
    assert audit(d)["fastest_eligible"]=="alternative" and audit(d)["warnings"]
    d["selected"]="alternative"
    a=dict(d["profiles"][1],controls=dict(precision="fp32",hardware="cpu",model_revision="m"))
    plan=dict(arms=dict(base=a))
    assert not audit(d,plan)["warnings"]
    a["threads"]=5
    try:audit(d,plan)
    except ValueError:pass
    else:raise ValueError("mismatched launch")
    for field,bad in [("ids_sha256","c"*64),("input_sha256","d"*64),("tokens",7),("ok",False),("wall_s",0)]:
        row=d['profiles'][1]['rounds'][1]
        good=row[field];row[field]=bad
        assert audit(d)["fastest_eligible"]=="default"
        row[field]=good
    d["profiles"][1]["policy"]="relaxed"
    assert "different_numeric_policy" in audit(d)["excluded"]["alternative"]
    print("PASS · 基线选择、等工作量、运行计划绑定与原生绑定目录识别")

def load(path):
    def unique(items):
        d=dict(items);need(len(items)==len(d),"重复字段")
        return d
    need(path.is_file() and path.stat().st_size<=4*1024*1024,"文件不可用或过大")
    return json.loads(path.read_text(encoding="utf-8-sig"),object_pairs_hook=unique)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test",action="store_true")
    g.add_argument("--template",action="store_true")
    g.add_argument("--source",type=Path)
    g.add_argument("--check",type=Path)
    p.add_argument("--plan",type=Path)
    x=p.parse_args()
    try:
        if x.plan and not x.check:p.error("--plan requires --check")
        if x.self_test:self_test()
        else:
            r=template() if x.template else clues(x.source) if x.source else audit(load(x.check),load(x.plan) if x.plan else None)
            print(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False))
    except (OSError,KeyError,TypeError,ValueError,OverflowError,AttributeError) as exc:p.error(str(exc))
