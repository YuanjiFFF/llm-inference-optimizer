#!/usr/bin/env python3
"""Versioned, data-only model and backend experiments. No plugin code or network."""
import argparse
from datetime import date
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import inspect_model

BUILTIN = Path(__file__).resolve().parents[1] / "assets" / "extensions"
LOCAL = Path(".llm-inference-optimizer") / "extensions"
STAGES = ("port", "correctness", "prefill", "decode", "communication", "serving")
SELECTORS = {"model", "model_type", "architecture", "engine", "hardware", "features",
             "precision", "engine_version", "model_revision", "tp", "concurrency"}
TEXT = {"title", "source", "trial", "verify", "rollback", "retry_if"}
BASE = TEXT | {"schema", "id", "revision", "stage", "match", "requires", "evidence"}
OPTIONAL = {"draft", "citations", "checked", "derived_from", "case"}
KINDS = {"hypothesis", "observed", "regression", "inconclusive", "published"}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def identifier(name):
    return isinstance(name, str) and re.fullmatch("[a-z][a-z0-9-]{1,78}[a-z0-9]", name)


def norm(key, value):
    v = value.lower()
    if key == "precision":
        return {"bfloat16":"bf16", "float16":"fp16", "float32":"fp32", "float8":"fp8"}.get(v, v)
    if key == "engine":
        return {"vllm_ascend":"vllm-ascend", "tensorrt_llm":"tensorrt-llm"}.get(v, v)
    return v


def tag(v):
    return bool(inspect_model.safe(v) and v.lower() not in {"todo","null","none","auto","unknown"})


def case_deltas(case):
    """Recompute only within each published pair. No global score or cross-row ranking."""
    keys={"kind","location","setup","load","change","limits","pairs"}
    need(isinstance(case,dict) and set(case)==keys, "案例字段不全或多余")
    for key in keys-{"pairs"}:
        v=case[key]
        need(isinstance(v,str) and v.strip() and len(v)<=600 and v.isprintable(),"案例信息须为非空单行文字")
    need(case["kind"] in ("upstream","community","third-party"),"来源类型未知")
    rows=case["pairs"]
    need(isinstance(rows,list) and 1<=len(rows)<=16,"案例需包含 1 至 16 组同口径对照")
    seen=set()
    result=[]
    for row in rows:
        need(isinstance(row,dict) and set(row)=={"metric","unit","before","after"},"数据行字段无效")
        metric,unit=row["metric"],row["unit"]
        need(isinstance(metric,str) and metric.strip() and len(metric)<=140 and metric.isprintable()
             and "|" not in metric and metric not in seen,"指标必须唯一，并写明分档或统计方式")
        seen.add(metric)
        need(unit in ("ms","s","req/s","tok/s","%"),"不支持的统计单位")
        a,b=row["before"],row["after"]
        need(all(type(x) in (int,float) and 0<=x<=1e15 and math.isfinite(x) for x in (a,b)),
             "案例指标应为有限非负数")
        if unit=="%":
            need(max(a,b)<=100,"百分比越界")
            delta,suffix=b-a,"个百分点"
        else:
            need(a>0,"基线为零无法计算相对变化")
            delta,suffix=(b/a-1)*100,"%"
        need(math.isfinite(delta),"变化量超出范围")
        result.append(dict(metric=metric,change=round(delta,4),unit=suffix))
    return result


def report_cases(entries):
    print("仅复算公开报告的汇总值。未经本机复测，也未验证本工具的实际收益。")
    for key,entry in entries.items():
        if entry.get("draft") or "case" not in entry:
            continue
        case=entry["case"]
        print(f'\n### {entry["title"]} (`{key}`)\n')
        print(case["setup"],case["load"],case["change"])
        print("\n| 指标及条件 | 单位 | 原配置 | 新配置 | 变化 |\n|---|---|---:|---:|---:|")
        for row,delta in zip(case["pairs"],case_deltas(case)):
            print(f'| {row["metric"]} | {row["unit"]} | {row["before"]} | {row["after"]} | '
                  f'{delta["change"]:+.2f}{delta["unit"]} |')
        print("\n"+case["limits"])
        print(case["location"],*entry["citations"])


def validate(item):
    need(isinstance(item, dict) and BASE <= item.keys() <= BASE | OPTIONAL, "缺字段或存在未支持的字段")
    need(type(item["schema"]) is int and item["schema"] == 1, "不支持的 schema")
    need(identifier(item["id"]), "id 必须是 3 至 80 位小写英文、数字和短横线")
    need(type(item["revision"]) is int and item["revision"] > 0, "revision 须为正整数")
    need(type(item.get("draft",False)) is bool, "draft 须为布尔值")
    need(item["stage"] in STAGES, "不支持的 stage")
    need(isinstance(item["evidence"],str) and item["evidence"] in KINDS, "不支持的 evidence")
    if "derived_from" in item:
        need(identifier(item["derived_from"]) and item["derived_from"] != item["id"], "来源 ID 无效")
    for key in TEXT:
        v = item[key]
        need(isinstance(v,str) and len(v) <= (100 if key=="title" else 600)
             and all(ch.isprintable() for ch in v), f"{key} 必须是简短单行文字")
        need(item.get("draft") or v.strip().lower() not in {"","todo","待填","unknown","?"},f"缺少 {key}")
    req = item["requires"]
    need(isinstance(req,list) and all(x in ("quantization","speculative") for x in req)
         and len(set(req))==len(req), "不支持的 requires")
    cond = item["match"]
    need(isinstance(cond,dict) and cond.keys() <= SELECTORS, "不支持的匹配条件")
    need(item.get("draft") or cond.keys() & {"model","model_type","architecture","engine","hardware","features"},
         "缺少适用的模型、框架、设备或能力条件")
    for key,v in cond.items():
        if key == "features":
            need(isinstance(v,list) and 0<len(v)<=64 and all(tag(s) for s in v)
                 and len({s.lower() for s in v})==len(v), "features 需要互异的能力标签")
        elif key == "concurrency":
            need(isinstance(v,list) and 0<len(v)<=128 and all(type(x) is int and x>0 for x in v)
                 and len(set(v))==len(v),"concurrency 需要正整数列表")
        elif key == "tp":
            need(type(v) is int and v>0,"tp 须为正整数")
        else:
            need(tag(v), f"标识无效 {key}")
    if item["evidence"] == "published" or "citations" in item or "checked" in item:
        urls=item.get("citations")
        need(isinstance(urls,list) and 1<=len(urls)<=5, "公开资料需要 1 至 5 个原始链接")
        for url in urls:
            need(isinstance(url,str) and len(url)<512 and all(c.isprintable() and not c.isspace() for c in url),
                 "无效链接")
            addr=urlsplit(url)
            need(addr.scheme=="https" and addr.hostname and addr.username is None
                 and not addr.query, "只记录不含凭据和查询参数的 HTTPS 资料链接")
        checked=item.get("checked")
        need(isinstance(checked,str) and date.fromisoformat(checked).isoformat()==checked, "资料须提供核对日期")
    if "case" in item:
        need(item["evidence"]=="published","外部实验只可标记为 published")
        case_deltas(item["case"])
    return item


def local_path(project, create=False):
    current=project
    for name in LOCAL.parts:
        current=current/name
        need(not current.is_symlink(), "不跟随项目扩展目录符号链接")
        if create:
            current.mkdir(mode=0o700,exist_ok=True)
    return current


def inventory(project):
    """Project experiments never replace built-ins. An invalid file affects only itself."""
    rows,issues={},[]
    folders=[("builtin",BUILTIN)]
    try:
        folders.append(("project",local_path(project)))
    except (ValueError,OSError):
        issues.append("无法安全定位项目扩展目录，已忽略")
    for origin,folder in folders:
        try:
            if not folder.exists() and origin=="project":
                continue
            need(not folder.is_symlink() and folder.is_dir(),"缺少扩展目录")
            files=[]
            for i,path in enumerate(folder.iterdir()):
                need(i < 512, "目录项超过 512，跳过该目录")
                if path.suffix==".json":
                    files.append(path)
        except (OSError,ValueError):
            issues.append(f"{origin} 扩展目录不可用或超出限制")
            continue
        for file in sorted(files):
            label=file.stem if identifier(file.stem) else "<invalid-id>"
            try:
                need(identifier(file.stem),"文件名须为 id.json")
                row=validate(inspect_model.obj(file, 24*1024))
                need(row["id"]==file.stem, "文件名与 id 不一致")
                need(file.stem not in rows, "ID 冲突，保留内置条目")
                rows[file.stem]=dict(row,origin=origin)
            except (OSError,ValueError,TypeError,RecursionError) as e:
                detail=str(e) if type(e) is ValueError and len(str(e))<100 else "格式错误或文件不可读"
                issues.append(f"{origin}/{label} · {detail}")
    return rows,issues


def classify(item, facts, cfg):
    missing, matched, levels = [], False, None
    for key,expected in item["match"].items():
        value=facts.get(key)
        if not value:
            missing.append(key)
        elif key=="features":
            want={s.lower() for s in expected}
            have={s.lower() for s in value}
            missing.extend("features."+s for s in sorted(want-have))
            matched |= bool(want & have)
        elif key=="concurrency":
            levels=sorted(set(value)&set(expected))
            if not levels:
                return None
        elif (value!=expected if key=="tp" else norm(key,value)!=norm(key,expected)):
            return None
        elif key in {"model","engine","hardware","model_type","architecture"}:
            matched=True
    if not matched:
        return None
    blocked=[]
    for method in item["requires"]:
        if cfg.get("no_"+method) is True:
            blocked.append(method)
        else:
            # A matching experiment never grants permission to change generation semantics.
            missing.append("approval."+method)
    brief={k:item[k] for k in ("id","title","stage","revision","origin","evidence","match")}
    if "case" in item:
        brief["public_case"]=dict(kind=item["case"]["kind"],limits=item["case"]["limits"])
    if levels is not None:
        brief["applicable_concurrency"]=levels
    if blocked:
        return "blocked",dict(brief,prohibited=blocked)
    if missing:
        return "pending",dict(brief,missing=sorted(missing))
    if item["evidence"]=="regression":
        return "guards",brief
    if item["evidence"]=="inconclusive":
        return "revisit",brief
    return "candidates",brief


def recommend(project, facts, cfg):
    entries, issues=inventory(project)
    out={k:[] for k in ("candidates","guards","pending","blocked","revisit")}
    for item in entries.values():
        if item.get("draft"):
            continue
        result=classify(item,facts,cfg)
        if result:
            group,record=result
            out[group].append(record)
    for bucket in out.values():
        bucket.sort(key=lambda r:(STAGES.index(r["stage"]),-len(r["match"]),r["id"]))
    return dict(out,issues=issues,auto_apply=False)


def create(project, name, stage, match, parent=None):
    entries,_=inventory(project)
    need(identifier(name) and name not in entries,"请使用新的合法 ID")
    template=dict(schema=1,id=name,revision=1,draft=True,title="",stage=stage,match=match,
                  requires=[],evidence="hypothesis",source="",trial="",verify="",rollback="",retry_if="")
    if parent:
        need(parent in entries and not entries[parent].get("draft"), "来源条目缺失或未完成")
        base=entries[parent]
        # Copy the experimental method, never the claimed effect or source environment.
        template.update({k:base[k] for k in ("trial","verify","rollback","retry_if","requires")})
        template.update(derived_from=parent,stage=base["stage"])
    validate(template)
    dest=local_path(project,True)/(name+".json")
    with dest.open("x",encoding="utf-8") as f:
        json.dump(template,f,ensure_ascii=False,indent=2)
        f.write("\n")
    return dest


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project",type=Path,default=Path.cwd(),help="target project, not the Skill directory")
    actions=ap.add_mutually_exclusive_group(required=True)
    for option in ("list","check","self-test","cases"):
        actions.add_argument("--"+option,action="store_true")
    actions.add_argument("--show",metavar="ID")
    actions.add_argument("--new",metavar="ID",help="only writes a new inactive draft in the target project")
    ap.add_argument("--from-id",help="copy an experimental method into a new draft")
    ap.add_argument("--stage",choices=STAGES,default="port")
    ap.add_argument("--match",default="{}",help="JSON selectors for a new draft")
    args=ap.parse_args()
    try:
        if args.self_test:
            self_test()
            return 0
        project=args.project.resolve()
        need(project.is_dir() and project not in {Path(project.anchor),Path.home().resolve()},"请指定具体项目")
        if args.new:
            need(project!=BUILTIN.parents[1],"请在目标项目创建扩展")
            dest=create(project,args.new,args.stage,json.loads(args.match),args.from_id)
            print(f"已创建未启用的草稿 {dest.relative_to(project).as_posix()}")
            return 0
        need(not args.from_id and args.match=="{}", "仅新建时可指定来源或条件")
        entries,issues=inventory(project)
        if args.show:
            need(args.show in entries, "未找到有效条目")
            item=entries[args.show]
            if "case" in item:
                item=dict(item,computed_changes=case_deltas(item["case"]),local_reproduction=False)
            print(json.dumps(item,ensure_ascii=False,indent=2))
            return 0
        if args.cases:
            report_cases(entries)
            for issue in issues:
                print(issue,file=sys.stderr)
            return int(bool(issues))
        if args.list:
            for name,item in entries.items():
                state="draft" if item.get("draft") else item["evidence"]
                print(name,item["origin"],state,item["title"],sep=" · ")
        for issue in issues:
            print(issue,file=sys.stderr)
        drafts=sum(1 for v in entries.values() if v.get("draft"))
        print(f"共 {len(entries)} 条，草稿 {drafts} 条，异常 {len(issues)} 项")
        return int(bool(issues))
    except (ValueError,TypeError,RecursionError) as exc:
        ap.error(str(exc) if type(exc) is ValueError else "无法解析扩展条件")
    except OSError:
        ap.error("无法访问目录或文件已存在，不会覆盖已有数据")


def self_test():
    with TemporaryDirectory() as d:
        root=Path(d)
        records,errors=inventory(root)
        need(records and not errors,"内置扩展验证失败 "+str(errors))
        example=dict(kind="community",location="table",setup="test",load="test",change="A to B",limits="test",
                     pairs=[dict(metric="rate",unit="req/s",before=2,after=3),
                            dict(metric="score",unit="%",before=80,after=75)])
        need([r["change"] for r in case_deltas(example)]==[50,-5],"百分数和百分点混用")
        for bad in (dict(before=0),dict(after=float("inf")),dict(unit="bad"),dict(before=True),
                    dict(unit="%",after=110),dict(cmd="x")):
            try:
                case_deltas(dict(example,pairs=[dict(example["pairs"][0],**bad)]))
            except ValueError:
                continue
            raise ValueError("异常案例未隔离")
        published=[r for r in records.values() if "case" in r]
        need(published,"缺少公开实验")
        for row in published:
            need(row["evidence"]=="published" and row.get("citations"),"公开案例缺少来源")
            match=row["match"]
            hit=classify(row,match,{})
            need(hit and hit[0]==("pending" if row["requires"] else "candidates"),"原条件匹配失败")
            need("public_case" in hit[1] and "pairs" not in hit[1]["public_case"],"匹配不应携带速度承诺")
            if "engine" in match:
                need(classify(row,dict(match,engine="test_other"),{}) is None,"跨后端误用")
            for method in row["requires"]:
                need(classify(row,match,{"no_"+method:True})[0]=="blocked","未拦截受限实验")
        parent=published[0]
        copy_path=create(root,"sample-public-child","port",{"model":"model-b"},parent["id"])
        copy=inspect_model.obj(copy_path,24576)
        need(copy["evidence"]=="hypothesis" and copy["draft"] and not {"case","citations","checked"} & copy.keys()
             and copy["requires"]==parent["requires"],"迁移时复制了外部成绩或丢失条件")
        need(norm("precision","float8")=="fp8" and norm("engine","vllm_ascend")=="vllm-ascend"
             and norm("engine","llama.cpp")=="llama.cpp","别名处理错误")
        facts={"model":"toy-new","engine":"test-engine","hardware":"test-card","concurrency":[1,32,48]}
        cond={"model":"toy-new","engine":"test-engine","concurrency":[32,48]}
        p=create(root,"sample-test","prefill",cond)
        def report(**cfg):
            return recommend(root,facts,cfg)
        def present(group="candidates",**cfg):
            return [x for x in report(**cfg)[group] if x["id"]=="sample-test"]
        need(not present(),"草稿被错误启用")
        row=inspect_model.obj(p,24576)
        row.update({k:"合成检查" for k in TEXT},draft=False)
        def change(**changes):
            p.write_text(json.dumps(dict(row,**changes)),encoding="utf-8")
        change()
        need(present()[0]["applicable_concurrency"]==[32,48],"并发隔离失败")
        change(match=dict(cond,engine="different"))
        need(not present(),"框架误匹配")
        change(match=dict(cond,hardware="test-card",engine_version="5.1"))
        need(present("pending")[0]["missing"]==["engine_version"],"未知版本误判")
        change(evidence="regression")
        need(present("guards") and not present(),"旧回退被当作候选")
        change(evidence="inconclusive")
        need(present("revisit") and not present(),"不确定结果被当作成功")
        change(requires=["quantization"])
        need(present("blocked",no_quantization=True) and present("pending"),"禁止量化失效")
        change(match={"features":["gdn","conv1d"]})
        facts["features"]=["GDN"]
        need(present("pending") and not present(),"能力不足时误匹配")
        facts["features"].append("conv1d")
        need(present(),"跨模型复用失败")
        q=create(root,"sample-new","port",{"model":"other"},"sample-test")
        draft=inspect_model.obj(q,24576)
        need(draft.get("draft") and draft["evidence"]=="hypothesis" and draft["match"]=={"model":"other"},
             "迁移继承了历史结论")
        for bad in (dict(schema=2),dict(match={}),dict(evidence="published"),dict(command="blocked"),
                    dict(match={"model":"*"}),dict(match={"foo":"bar"}),dict(verify="")):
            change(**bad)
            need(report()["issues"] and not present(),"错误条目未被隔离")
        change()
        first=next(iter(records))
        (p.parent/(first+".json")).write_bytes((BUILTIN/(first+".json")).read_bytes())
        need(inventory(root)[0][first]["origin"]=="builtin" and report()["issues"],"覆盖了内置记录")
        print("PASS · 扩展校验、条件匹配、迁移、限制与冲突隔离")


if __name__=="__main__":
    sys.exit(main())
