#!/usr/bin/env python3
"""Split local probe JSONL by connected groups. Audit leakage and frozen inputs offline."""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "JSON 字段重名")
    return obj


def canonical(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def load(path):
    with path.open(encoding="utf-8-sig") as f:
        return parse_rows(f)


def parse_rows(lines):
    rows, seen = [], set()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line, object_pairs_hook=unique)
            require(isinstance(r, dict), "需要对象")
            name, ids = r.get("id"), r.get("prompt_token_ids")
            require(isinstance(name, str) and name.strip() and name.strip() not in seen,
                    "题号重复或缺失")
            require(isinstance(ids, list) and ids and all(type(i) is int and i >= 0 for i in ids),
                    "输入 token 无效")
            if "group" in r:
                require(isinstance(r["group"], str) and r["group"].strip(), "分组无效")
            canonical(r)
        except (ValueError, RecursionError) as e:
            raise ValueError(f"第 {number} 行格式或字段无效，检查题号、输入和分组") from e
        seen.add(name.strip())
        rows.append(r)
    require(rows, "清单为空")
    return rows


def keys(r):
    yield "id", r["id"].strip()
    yield "prompt", digest(r["prompt_token_ids"])
    if "group" in r:
        yield "group", r["group"].strip()


def reuse_keys(rows):
    """Order- and label-independent identities. Never write raw inputs in progress logs."""
    return {(kind, digest(value)) for row in rows for kind, value in keys(row) if kind != "id"}


def components(rows):
    parents, first = list(range(len(rows))), {}

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, row in enumerate(rows):
        for k in keys(row):
            parents[root(i)] = root(first.setdefault(k, i))
    grouped = {}
    for i in range(len(rows)):
        grouped.setdefault(root(i), []).append(i)
    return list(grouped.values())


def partition(rows, seed, fraction):
    require(type(seed) is int and type(fraction) in (int, float) and 0 < fraction < 1,
            "种子应为整数，留出比例应在 0 和 1 之间")
    units = components(rows)
    require(len(units) >= 2, "全部请求连成同一组，无法独立留出。请补充独立来源。")
    units.sort(key=lambda group: digest([seed, sorted(rows[i]["id"] for i in group)]))
    # Keep units intact. Use the smaller side to reduce skew from oversized groups.
    target = min(fraction, 1-fraction) * len(rows)
    chosen = set()
    for unit in units:
        if abs(len(chosen)+len(unit)-target) < abs(len(chosen)-target):
            chosen.update(unit)
    if not chosen:
        chosen.update(min(units, key=len))
    sides = ([], [])
    for i, r in enumerate(rows):
        sides[int((i in chosen) == (fraction <= .5))].append(r)
    require(all(sides), "不能生成两个非空清单")
    return sides


def summary(rows):
    lengths = sorted(len(r["prompt_token_ids"]) for r in rows)
    return dict(count=len(rows), components=len(components(rows)),
                missing_group=sum("group" not in r for r in rows),
                unique_prompts=len({digest(r["prompt_token_ids"]) for r in rows}),
                input_p50=lengths[math.ceil(.50*len(rows))-1],
                input_p95=lengths[math.ceil(.95*len(rows))-1],
                sha256=digest(rows))


def audit(tune, holdout, manifest=None):
    def index(rows):
        return {k for r in rows for k in keys(r)}
    overlap = index(tune) & index(holdout)
    counts = {k:sum(key==k for key,_ in overlap) for k in ("id","prompt","group")}
    stats = dict(tune=summary(tune), holdout=summary(holdout))
    drift = None
    if manifest is not None:
        require(isinstance(manifest,dict) and manifest.get("schema") == "split-eval-v1"
                and all(isinstance(manifest.get(k),dict) and "sha256" in manifest[k] for k in stats),
                "冻结摘要格式无效")
        drift = [k for k,v in stats.items() if manifest[k] != v]
    return dict(**stats, overlap=counts, drift=drift,
                structural_check_passed=not overlap and not drift,
                scope="仅核对题号、相同输入和已有组标签。未检查同义题或历史使用。")


def freeze(rows, dest, seed, fraction):
    tune, holdout = partition(rows, seed, fraction)
    return freeze_parts(tune, holdout, dest, source_sha256=digest(rows),
                        seed=seed, requested_fraction=fraction)


def freeze_parts(tune, holdout, dest, **origin):
    """Freeze an existing pair without reshuffling the user's assigned splits."""
    report = audit(tune, holdout)
    require(report["structural_check_passed"], "调优与验收输入出现交叉，未写入")
    manifest = dict(schema="split-eval-v1", **origin,
                    actual_fraction=len(holdout)/(len(tune)+len(holdout)),
                    tune=report["tune"], holdout=report["holdout"])
    dest.mkdir(mode=0o700, exist_ok=False)
    for role, split in (("tune",tune),("holdout",holdout)):
        with (dest/(role+".jsonl")).open("x",encoding="utf-8") as out:
            for row in split:
                out.write(canonical(row)+"\n")
    with (dest/"manifest.json").open("x",encoding="utf-8") as out:
        json.dump(manifest,out,indent=2)
        out.write("\n")
    return manifest


def frozen_inputs(data, manifest):
    rows = load(data)
    meta = json.loads(manifest.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    canonical(meta)
    require(meta.get("schema")=="split-eval-v1" and meta.get("holdout")==summary(rows),
            "验收集与原始冻结清单不一致")
    return rows


def check_inputs(run, rows):
    require(len(run["requests"])==len(rows), "实测题数不符")
    for x,source in zip(run["requests"],rows):
        ids = source["prompt_token_ids"]
        require(x["id"]==source["id"] and x["input_sha"]==digest(ids)
                and x["input_tokens"]==len(ids), "实测题序或输入与验收集不一致")
        if run["mode"]=="replay":
            require(type(source.get("target")) is int and x["target"]==source["target"],
                    "回放输出预算与冻结清单不符")
        if run.get("client",{}).get("load")=="scheduled-arrival-v1" and run["client"]["rps"] is None:
            planned=source.get("scheduled_ms")
            require(type(planned) in (int,float) and math.isfinite(planned) and planned>=0
                    and x["scheduled_ms"]==planned,
                    "实际到达计划与验收集不一致")
    if run.get("client",{}).get("scoring")=="exact-strip-v1":
        labels=[row["expected_text"].strip() for row in rows]
        require(all(labels) and hashlib.sha256(json.dumps(labels).encode()).hexdigest()==run["client"]["labels_sha"],
                "实测参考答案与验收集不一致")


def example():
    return [dict(id=str(i), prompt_token_ids=[token], group=group, target=4,
                 expected_text="synthetic-secret")
            for i,(token,group) in enumerate([(1,"a"),(2,"a"),(2,"b"),(3,"b"),
                                              (4,"c"),(5,"d"),(6,"e"),(7,"f")])]


def self_test():
    rows=example()
    with TemporaryDirectory() as d:
        root=Path(d)
        first=freeze(rows,root/"a",42,.25)
        require(first==freeze(rows,root/"b",42,.25), "不可复现")
        a,b=[load(root/"a"/(role+".jsonl")) for role in ("tune","holdout")]
        require(a+b and len(a)+len(b)==len(rows) and audit(a,b,first)["structural_check_passed"],
                "分组或冻结检查失败")
        require(set(str(i) for i in range(4)) <= {r["id"] for r in a}, "连通组被拆分")
        preserved=freeze_parts(a,b,root/"existing",origin="existing_pair")
        require(frozen_inputs(root/"existing"/"holdout.jsonl",root/"existing"/"manifest.json")==b
                and preserved["tune"]==first["tune"], "冻结已有验收集改变了输入")
        require("synthetic-secret" not in canonical(first), "摘要暴露标签")
        require(audit(a,list(reversed(b)),first)["drift"]==["holdout"], "顺序漂移")
        require(audit(a,[dict(b[0],expected_text="changed"),*b[1:]],first)["drift"]==["holdout"], "标签漂移")
        for name,field in (("id","id"),("prompt","prompt_token_ids"),("group","group")):
            altered=[dict(b[0],**{field:a[0][field]}),*b[1:]]
            require(audit(a,altered)["overlap"][name] == 1, "未检出交叉")
        held=frozen_inputs(root/"a"/"holdout.jsonl", root/"a"/"manifest.json")
        renamed=[dict(x, id=f"new-{i}", target=99, group=f"new-{i}") for i,x in enumerate(reversed(held))]
        require(reuse_keys(renamed) & reuse_keys(held) and not reuse_keys(a) & reuse_keys(held),
                "更名或重排绕过输入交叉检查")
        indexed=[dict(x,scheduled_ms=100*i) for i,x in enumerate(held)]
        sampled=[dict(id=r["id"],input_sha=digest(r["prompt_token_ids"]), input_tokens=len(r["prompt_token_ids"]),
                      scheduled_ms=r["scheduled_ms"]) for r in indexed]
        run=dict(mode="natural",client=dict(load="scheduled-arrival-v1",rps=None),requests=sampled)
        check_inputs(run,indexed)
        sampled[0]["scheduled_ms"]=1
        try:
            check_inputs(run,indexed)
        except ValueError:
            pass
        else:
            raise ValueError("未发现自定义到达计划变化")
        raw=root/"invalid.jsonl"
        raw.write_text(canonical(rows[0])+"\n"+canonical(rows[0])+"\n")
        for action in (lambda: partition(rows[:4],42,.5),lambda: load(raw),
                       lambda: freeze(rows,root/"a",42,.5),lambda: partition(rows,42,1),
                       lambda: freeze_parts(a,a,root/"overlap")):
            try:
                action()
            except (ValueError,FileExistsError):
                continue
            raise ValueError("未拒绝无效输入或覆盖")
        require(load(root/"a"/"tune.jsonl")==a, "已有输出被覆盖")
    print("PASS · 连通分组、复现、三类交叉、顺序与答案漂移、错误输入和防覆盖")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split",type=Path,metavar="DATA")
    mode.add_argument("--freeze",type=Path,nargs=2,metavar=("TUNE","HOLDOUT"),
                      help="freeze existing tune and holdout inputs without repartitioning")
    mode.add_argument("--check",type=Path,nargs=2,metavar=("TUNE","HOLDOUT"))
    mode.add_argument("--demo",action="store_true")
    mode.add_argument("--self-test",action="store_true")
    ap.add_argument("--out",type=Path,help="new private directory under an existing parent")
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--fraction",type=float,default=.25,help="target held-out fraction")
    ap.add_argument("--manifest",type=Path,help="frozen manifest for --check")
    args=ap.parse_args()
    if bool(args.out) != bool(args.split or args.freeze) or (args.manifest and not args.check):
        ap.error("--split 或 --freeze 和 --out 配合使用，--manifest 仅配合 --check")
    os.umask(0o077)
    try:
        if args.self_test:
            self_test()
            return 0
        if args.demo:
            with TemporaryDirectory() as d:
                report=freeze(example(),Path(d)/"demo",args.seed,args.fraction)
                report["synthetic"]=True
        elif args.freeze:
            report=freeze_parts(load(args.freeze[0]),load(args.freeze[1]),args.out,origin="existing_pair")
        elif args.check:
            manifest=None
            if args.manifest:
                try:
                    manifest=json.loads(args.manifest.read_text(encoding="utf-8-sig"),object_pairs_hook=unique)
                except (ValueError,RecursionError) as exc:
                    raise ValueError("冻结摘要格式无效") from exc
            report=audit(load(args.check[0]),load(args.check[1]),manifest)
        else:
            report=freeze(load(args.split),args.out,args.seed,args.fraction)
        print(json.dumps(report,ensure_ascii=False,indent=2))
        return int(not report.get("structural_check_passed",True))
    except FileExistsError:
        ap.error("输出已存在。请使用新的目录，本次未覆盖已有数据。")
    except (OSError,UnicodeError):
        ap.error("文件无法读写。检查路径、权限和 UTF-8 编码，只有完整写入摘要才视为拆分成功。")
    except ValueError as exc:
        ap.error(str(exc))


if __name__=="__main__":
    sys.exit(main())
