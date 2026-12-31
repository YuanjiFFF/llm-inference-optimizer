#!/usr/bin/env python3
"""Local, evidence-linked handoff between agents. Never launches or promotes a build."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import inspect_model as local
import split_eval as splits

NEXT = {
    "map": "确认模型、参考、目标设备和源码路径，冻结测试范围及约束。",
    "real": "核实真实权重及运行构建，比较固定输入的首步与多步结果。占位冒烟可选。",
    "state": "对比整段/分块、独立/混批、换序、取消、复用及回退路径。",
    "baseline": "保留初始版本，冻结评测输入与配置，记录未开采集器的基线。",
    "profile": "关联设备时间线和调用位置，选一个有证据的可逆实验。也可以冻结当前版本验收。",
    "trial": "登记新候选、预期减少的开销与回退路径，在隔离副本试验。",
    "verified": "对新构建用真权重复跑参考、状态和质量检查。失败时 reject。",
    "measure": "固定工作量测前后对照，另测自然输出。记录每轮波动、输出差异和代价。",
    "decision": "仅在质量、约束和重复对照通过后登记 keep。待定或退化走 reject 并记重试条件。",
    "restore": "确认撤回本次试验，复核保留版本、配置及健康状态，勿覆盖用户其他更改。",
    "done": "已登记本次结果。复核质量、适用范围与证据后再报告。更换目标环境另开记录。",
}
EVENTS = {"map","smoke","real","state","baseline","profile","trial","verified","measure",
          "keep","reject","restore","holdout","regressed","blocked"}
MAX = 256

def need(ok,msg):
    if not ok:
        raise ValueError(msg)

def tag(value):
    return bool(local.safe(value) and value.lower() not in {"unknown","todo","none","null"})

def under(root,rel):
    p=Path(rel)
    need(p.parts and not p.anchor and not p.drive and ".." not in p.parts,"须为项目内相对路径")
    path=root
    for part in p.parts:
        path=path/part
        need(not path.is_symlink() and path.resolve().is_relative_to(root),"证据或目录指向链接或项目外")
    return path

def artifact(root,rel,limit):
    need(isinstance(rel,str) and 0<len(rel)<=320 and rel.isprintable(),"证据路径无效")
    need(all(tag(k) for k in Path(rel).parts),"请用不含凭据、空格或特殊字符的匿名相对路径")
    raw=local.read(under(root,rel),limit)
    need(raw.strip(),"不能使用空证据")
    return raw

def proof(root,rel):
    return hashlib.sha256(artifact(root,rel,4*1024*1024)).hexdigest()

def binding(root,row,used,budget):
    """Validate and bind frozen inputs, without trusting a relabeled failure report."""
    rel=row.get("manifest")
    need(isinstance(rel,str) and rel,"holdout 和 regressed 须传项目内 --manifest 路径")
    raw=artifact(root,rel,4*1024*1024)
    folder=Path(rel).parent
    def inputs(name):
        data=artifact(root,str(folder/name),min(64*1024*1024,budget[0]))
        budget[0]-=len(data)
        return splits.parse_rows(data.decode("utf-8-sig").split("\n"))
    meta=json.loads(raw.decode("utf-8-sig"),object_pairs_hook=splits.unique)
    splits.canonical(meta)
    tune,held=inputs("tune.jsonl"),inputs("holdout.jsonl")
    report=splits.audit(tune,held,meta)
    need(report["structural_check_passed"],"调优与验收输入交叉，或已偏离冻结清单")
    fresh=splits.reuse_keys(held)
    need(not fresh & used,"验收输入或组标签与本会话先前的验收或调优数据交叉，须更换未用题")
    evidence=artifact(root,row["file"],4*1024*1024)
    need(hashlib.sha256(evidence).hexdigest()==row["sha256"],"验收证据已变化")
    data=json.loads(evidence.decode("utf-8-sig"),object_pairs_hook=splits.unique)
    splits.canonical(data)
    need(isinstance(data,dict) and data.get("holdout_sha256")==report["holdout"]["sha256"],
         "证据缺少匹配的 holdout_sha256，请用冻结清单复核实测报告")
    builds=data.get("builds",{})
    need(isinstance(builds,dict) and data.get("build",builds.get("candidate"))==row["build"]
         and builds.get("candidate",row["build"])==row["build"],"验收报告构建与登记版本不符")
    used.update(fresh)
    used.update(splits.reuse_keys(tune))
    return dict(manifest_sha256=hashlib.sha256(raw).hexdigest(),
                holdout_sha256=report["holdout"]["sha256"],holdout_count=len(held))


def step(state,row):
    op,b=row["event"],row["build"]
    need(op in EVENTS and tag(b),"事件或构建标识无效")
    note=row["note"]
    need(isinstance(note,str) and note.strip() and len(note)<=360 and note.isprintable()
         and not re.search(r"(?i)bearer\s|api[_-]?key|password|://|sk-[a-z0-9]{10}",note),
         "请提供简短脱敏的单行理由")
    need(type(row["real_weights"]) is bool and row["real_weights"]==(op in {"real","verified"}),
         "real 与 verified 需明确 --real-weights，其他阶段不传")
    here=state["next"]
    allowed={here} if here not in {"decision","done"} else set()
    if here=="real":
        allowed.add("smoke")
    if here in {"verified","measure","decision"}:
        allowed.add("reject")
    if here=="decision":
        allowed.add("keep")
    if here in {"profile","trial"}:
        allowed.add("holdout")
        if state.get("fallbacks"):
            allowed.add("regressed")
    if here!="done":
        allowed.add("blocked")
    need(op in allowed,"当前只可登记 "+", ".join(sorted(allowed)))
    if op=="blocked":
        state["blocked_at"]=here
        return
    state.pop("blocked_at",None)
    initial,best,candidate=(state.get(k) for k in ("initial","best","candidate"))
    if op=="trial":
        need(b!=best and b!=initial,"候选标识须区分初版与当前最佳版本")
        state["candidate"]=b
    elif op in {"verified","measure","reject","keep"}:
        need(b==candidate,"应使用当前候选的唯一构建标识")
    elif op=="real":
        state["initial"]=state["best"]=b
    elif best:
        need(b==best,"基线、恢复或验收构建与已记录版本不同")
    if op=="regressed":
        state["candidate"]=best
        state["best"]=state["fallbacks"].pop()
        state["new_holdout_required"]=True
    if op=="keep":
        state.setdefault("fallbacks",[]).append(best)
        state["best"]=candidate
        state.pop("candidate")
    if op=="holdout":
        state["new_holdout_required"]=False
    if op=="restore":
        state.pop("candidate")
    state["next"]={"map":"real","smoke":"real","real":"state","state":"baseline",
        "baseline":"profile","profile":"trial","trial":"verified","verified":"measure",
        "measure":"decision","keep":"profile","reject":"restore","regressed":"restore","restore":"profile","holdout":"done"}[op]

def progress(root,run,entry=None):
    need(tag(run) and root not in (Path(root.anchor),Path.home().resolve()),"请指定项目和非敏感的会话 ID")
    folder=under(root,Path(".llm-inference-optimizer")/"runs"/run)
    state={"next":"map","run":run,"evidence":"agent_recorded_only","automatic_deployment":False}
    log=[]
    if folder.exists():
        need(folder.is_dir(),"无效的记录目录")
        for f in folder.iterdir():
            need(len(log)<MAX and not f.is_symlink() and re.fullmatch(r"\d{4}\.json",f.name),"异常事件目录")
            log.append(f)
    history=[]
    budget=0
    digests={}
    used,held_proofs=set(),set()
    dataset_budget=[128*1024*1024]
    def verify(row,writing):
        op=row["event"]
        if op not in {"regressed","holdout"}:
            need("manifest" not in row,"只有 holdout 和 regressed 可传 --manifest")
            return
        if not writing and "manifest" not in row and "binding" not in row:
            state["legacy_unbound"]=True
            state["holdout_binding"]="legacy_unverified"
            return
        need(not state.get("legacy_unbound"),"旧记录缺少原验收集身份。人工核对并另开记录，保留旧记录")
        need(row["sha256"] not in held_proofs,"不得重复使用历史验收报告")
        stamp=binding(root,row,used,dataset_budget)
        if writing:
            row["binding"]=stamp
        else:
            need(stamp==row.get("binding"),"历史冻结清单或输入摘要已变化")
        held_proofs.add(row["sha256"])
        state["holdout_binding"]="inputs_and_build_checked"
    for n,path in enumerate(sorted(log),1):
        need(path.name==f"{n:04}.json","事件缺失，先恢复记录")
        row=local.obj(path,8192)
        need(row["seq"]==n and row["run"]==run,"事件序号或场景不一致")
        rel=row["file"]
        if rel not in digests:
            need(isinstance(rel,str) and len(rel)<=320 and all(tag(k) for k in Path(rel).parts),"历史证据路径无效")
            budget+=under(root,rel).stat().st_size
            need(budget<=64*1024*1024,"证据超过预算，请保存小型不可变摘要")
            digests[rel]=proof(root,rel)
        need(digests[rel]==row["sha256"],"历史证据已变化，先核实原文件或为新条件创建新记录")
        step(state,row)
        verify(row,False)
        history.append(row)
    if entry is not None:
        seq=len(log)+1
        need(seq<=MAX,"会话过长，请新开记录")
        rel=entry["file"]
        h=proof(root,rel)
        if rel not in digests:
            need(budget+under(root,rel).stat().st_size<=64*1024*1024,"请使用小型证据摘要")
        row=dict(entry,seq=seq,run=run,time=datetime.now(timezone.utc).isoformat(),sha256=h)
        step(state,row)
        verify(row,True)
        blob=(json.dumps(row,ensure_ascii=False)+"\n").encode()
        need(len(blob)<=8192,"记录过长")
        for d in (folder.parent.parent,folder.parent,folder):
            d.mkdir(mode=0o700,exist_ok=True)
        dest=folder/f"{seq:04}.json"
        with os.fdopen(os.open(dest,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"wb") as fp:
            fp.write(blob)
            fp.flush()
            os.fsync(fp.fileno())
        history.append(row)
    action=NEXT[state["next"]]
    if state.get("legacy_unbound"):
        action+=" 旧记录未绑定冻结题，无法核实独立性。复核旧题后另开记录。"
    elif state.get("new_holdout_required"):
        action+=" 重新验收必须更换输入及证据。"
    return dict(state,next_action=action,entries=len(history),latest=history[-1] if history else None,
                previous_rejections=[dict(build=r["build"],note=r["note"]) for r in history if r["event"] in {"reject","regressed"}][-8:],
                limits="核对事件、构建标识及附件摘要。新验收检查本会话中已登记清单的输入与分组。记录由执行者提供，不证明实际运行、答案质量或未见数据。")

def self_test():
    with TemporaryDirectory() as tmp:
        root=Path(tmp).resolve()
        file=root/"report.json"
        file.write_text('{"synthetic":true}')
        def put(event,b="base",**extra):
            item=dict(event=event,build=b,file=file.name,note="合成对照",
                      real_weights=event in {"real","verified"})
            return progress(root,"toy",dict(item,**extra))
        def deny(*args,**kw):
            try:
                put(*args,**kw)
            except (ValueError,OSError):
                return
            raise ValueError("漏拦截")
        need(progress(root,"toy")["next"]=="map" and not (root/".llm-inference-optimizer").exists(),"只读失败")
        deny("map",file="../report.json")
        put("map")
        put("smoke")
        deny("real",real_weights=False)
        deny("baseline")
        for act in ("real","state","baseline","profile"):
            put(act)
        deny("trial")
        put("trial","bad")
        deny("keep","bad")
        put("reject","bad")
        deny("profile")
        deny("restore","bad")
        put("restore")
        put("profile")
        for act in ("trial","verified","measure","keep"):
            put(act,"good")
        def sample(label,build,offset):
            rows=[dict(id=f"{label}-{i}",prompt_token_ids=[i+offset]) for i in range(8)]
            folder=root/label
            folder.mkdir()
            held=rows[4:] if label=="renamed" else rows[4:][::-1]
            for role,part in (("tune",rows[:4]),("holdout",held)):
                (folder/(role+".jsonl")).write_text("".join(splits.canonical(x)+"\n" for x in part))
            tune,held=[splits.load(folder/(k+".jsonl")) for k in ("tune","holdout")]
            meta=dict(schema="split-eval-v1",tune=splits.summary(tune),holdout=splits.summary(held))
            (folder/"manifest.json").write_text(splits.canonical(meta))
            (folder/"proof.json").write_text(splits.canonical(dict(builds=dict(candidate=build),holdout_sha256=meta["holdout"]["sha256"])))
            return dict(manifest=label+"/manifest.json",file=label+"/proof.json")
        failed=sample("failed","good",0)
        deny("regressed","good")
        deny("regressed","good",manifest=failed["manifest"])
        base=put("regressed","good",**failed)
        need(base["best"]=="base" and base["new_holdout_required"],"验收失败未回到前版")
        put("restore")
        deny("holdout",file=failed["file"])
        deny("holdout",**failed)
        put("profile")
        for act in ("trial","verified","measure","keep"):
            put(act,"better")
        deny("holdout","base")
        deny("holdout","better")
        deny("holdout","better",**failed)
        deny("holdout","better",**sample("renamed","better",0))
        deny("holdout","better",**sample("partial","better",2))
        deny("holdout","better",**sample("wrongbuild","good",80))
        new=sample("new","better",100)
        deny("holdout","better",file=failed["file"],manifest=new["manifest"])
        state=put("holdout","better",**new)
        need(state["holdout_binding"]=="inputs_and_build_checked","缺少冻结验收证据")
        original=(root/"new/holdout.jsonl").read_text()
        (root/"new/holdout.jsonl").write_text(original.replace("104","999"))
        try:
            progress(root,"toy")
        except ValueError:
            pass
        else:
            raise ValueError("未检出历史验收输入漂移")
        (root/"new/holdout.jsonl").write_text(original)
        need(state["next"]=="done" and state["initial"]=="base" and state["best"]=="better","交接失败")
        file.write_text("changed")
        deny("blocked")
        try:
            progress(root,"toy")
        except ValueError:
            print("PASS · 会话续接、真权重声明、回退后旧证据、换名、输入交叉、版本与冻结清单漂移")
            return
        raise ValueError("忽略变化")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=Path.cwd())
    p.add_argument("--run")
    p.add_argument("--record",choices=sorted(EVENTS))
    p.add_argument("--build")
    p.add_argument("--proof",help="small immutable evidence file relative to project")
    p.add_argument("--manifest",help="frozen split manifest relative to project, required for holdout and regressed")
    p.add_argument("--note")
    p.add_argument("--real-weights",action="store_true")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    try:
        if a.self_test:
            return self_test()
        entry=None
        if a.record:
            entry=dict(event=a.record,build=a.build,file=a.proof,note=a.note,real_weights=a.real_weights)
            if a.manifest is not None:
                entry["manifest"]=a.manifest
        else:
            need(not any((a.proof,a.build,a.note,a.real_weights,a.manifest)),"查询状态时无需传入实验结果")
        result=progress(a.project.resolve(strict=True),a.run,entry)
        print(json.dumps(result,ensure_ascii=False,indent=2))
    except (OSError,KeyError,TypeError,AttributeError,RecursionError,RuntimeError,ValueError) as e:
        p.error(str(e) if type(e) is ValueError else "项目、证据文件或会话记录不可用")

if __name__=="__main__":
    main()
