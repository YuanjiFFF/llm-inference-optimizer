#!/usr/bin/env python3
"""Audit recorded token-level MoE assignments, optionally against a second run."""
import argparse
import json
import math
from pathlib import Path

from check_trace import MAX_CHECKPOINTS, MAX_PLAN_BYTES, request_key, require, unique
from inspect_model import read

FIELDS = {"id", "step", "input_sha", "layer", "experts"}
MAX_CELLS = 1_000_000


def numeric(x):
    return ((type(x) is int and abs(x) <= 2**53)
            or (type(x) is float and math.isfinite(x)))


def parse(lines, label, experts, top_k, layers, normalized, tol):
    rows, prefixes = {}, {}
    counts = [[0]*experts for _ in range(layers)]
    weighted = None
    for line_no, line in enumerate(lines, 1):
        try:
            require(line_no <= MAX_CHECKPOINTS and line_no*top_k <= MAX_CELLS,
                    "记录过多，请按完整请求分批")
            x = json.loads(line, object_pairs_hook=unique)
            require(type(x) is dict and set(x) in (FIELDS, FIELDS | {"weights"}), "字段不全或多余")
            q = request_key(x)
            require(prefixes.setdefault(q, x["input_sha"]) == x["input_sha"], "同一步的输入摘要不一致")
            layer = x["layer"]
            require(type(layer) is int and 0 <= layer < layers, "路由层编号越界")
            key = (*q, layer)
            require(key not in rows, "重复记录")
            ids = x["experts"]
            require(type(ids) is list and len(ids) == top_k and
                    all(type(i) is int and 0 <= i < experts for i in ids) and
                    len(set(ids)) == top_k, "专家数量、编号或唯一性错误")
            if weighted is None:
                weighted = "weights" in x
            require(weighted == ("weights" in x), "同一文件的权重字段覆盖不一致")
            require(not normalized or weighted, "检查归一化需要权重")
            weights = x.get("weights")
            if weighted:
                require(type(weights) is list and len(weights) == top_k and all(map(numeric, weights)),
                        "权重数量或数值无效")
                if normalized:
                    require(min(weights) >= 0 and abs(math.fsum(weights)-1) <= tol,
                            "权重为负或总和偏离 1")
            rows[key] = ids, weights
            for i in ids:
                counts[layer][i] += 1
        except (ValueError, OverflowError, RecursionError) as exc:
            error = str(exc) if type(exc) is ValueError else "数值或 JSON 无效"
            raise ValueError(f"{label}第 {line_no} 行 {error}") from exc
    require(rows, label + "为空")
    # Layer bounds and uniqueness were checked, so this proves full coverage.
    if len(rows) != len(prefixes)*layers:
        missing = next((*q, i) for q in prefixes for i in range(layers) if (*q, i) not in rows)
        raise ValueError(f"{label}缺少路由记录，id={missing[0]} step={missing[1]} layer={missing[2]}")
    load = [dict(layer=i, counts=c, unused=[j for j, n in enumerate(c) if not n],
                 max_over_mean=max(c)*experts/sum(c)) for i, c in enumerate(counts)]
    return rows, prefixes, dict(weighted=weighted, per_layer=load)


def differences(a, b, weighted, atol, rtol):
    changed = reordered = failed = bad = tested = 0
    max_error, first = 0.0, None
    for line, (key, (ids, weights)) in enumerate(a.items(), 1):
        other, actual = b[key]
        same = set(ids) == set(other)
        changed += int(not same)
        reordered += int(same and ids != other)
        errors = []
        if weighted:
            right = dict(zip(other, actual))
            for expert, target in zip(ids, weights):
                if expert not in right:
                    continue
                tested += 1
                delta, limit = abs(target-right[expert]), atol+rtol*abs(target)
                require(math.isfinite(delta) and math.isfinite(limit), "误差或容差计算溢出")
                max_error = max(max_error, delta)
                if delta > limit:
                    errors.append(dict(expert=expert, abs_error=delta, allowed=limit))
        bad += len(errors)
        if ids != other or errors:
            failed += 1
            if first is None:
                first = dict(reference_line=line, id=key[0], step=key[1], layer=key[2],
                             reference=ids, candidate=other, set_changed=not same,
                             order_only=same and ids != other, weight_errors=errors)
    return dict(set_changes=changed, order_only=reordered, failed_checkpoints=failed,
                weight_comparisons=tested, weight_failures=bad if weighted else None,
                max_abs_weight_error=max_error if tested else None, first=first)


def compare(ref, cand=None, *, experts, top_k, layers, atol=0.0, rtol=0.0, normalized=False,
            requests=None):
    require(all(type(n) is int and n > 0 for n in (experts, top_k, layers)) and top_k <= experts,
            "需要正整数，top-k 不得超过专家数")
    require(layers*experts <= MAX_CELLS and layers <= MAX_CHECKPOINTS, "层数或专家数过大")
    require(all(numeric(t) and t >= 0 for t in (atol, rtol)) and math.isfinite(atol+rtol),
            "容差需要非负有限值")
    args = experts, top_k, layers, normalized, atol+rtol
    a, prefixes, ref_load = parse(ref, "参考", *args)
    if requests is not None:
        require(type(requests) is list and requests, "请求计划需为非空数组")
        plan = {}
        for row in requests:
            require(type(row) is dict and set(row) == {"id", "step", "input_sha"}, "请求计划字段无效")
            key = request_key(row)
            require(key not in plan, "请求计划重复")
            plan[key] = row["input_sha"]
        require(prefixes == plan, "记录与请求计划的请求步骤或输入摘要不符")
    comp = cand_load = None
    if cand is not None:
        b, other, cand_load = parse(cand, "候选", *args)
        require(prefixes == other, "两份记录的请求步骤或输入摘要不一致")
        require(ref_load["weighted"] == cand_load["weighted"], "两份记录应同时提供或省略权重")
        comp = differences(a, b, ref_load["weighted"], atol, rtol)
    return dict(request_steps=len(prefixes), checkpoints=len(a), experts=experts, top_k=top_k,
                layers=layers, atol=atol, rtol=rtol, normalized=normalized,
                planned=requests is not None, reference=ref_load, candidate=cand_load, comparison=comp,
                scope="仅覆盖给出的路由记录。命中次数不能直接推断耗时、卡间负载或整模型等价。")


def self_test():
    q = dict(id="q", step=0, input_sha="a"*64)
    opts = dict(experts=4, top_k=2, layers=2)

    def row(**kw):
        return json.dumps(dict(dict(q, layer=0, experts=[1, 2], weights=[0.75, 0.25]), **kw))

    second = row(layer=1)
    r = [row(), second]
    result = compare(r, r[::-1], requests=[q], normalized=True, **opts)
    require(result["comparison"]["failed_checkpoints"] == 0 and
            result["reference"]["per_layer"][0] ==
            dict(layer=0, counts=[0,1,1,0], unused=[0,3], max_over_mean=2.0), "覆盖或计数错误")
    no_weights = [json.dumps(dict(q, layer=i, experts=[1, 2])) for i in range(2)]
    require(compare(no_weights, no_weights, **opts)["comparison"]["weight_failures"] is None,
            "无权重时不能断言权重已通过")
    require(compare(r, **opts)["comparison"] is None, "单文件只能检查结构和命中次数")
    swap = row(experts=[2, 1], weights=[0.25, 0.75])
    changed = row(layer=1, experts=[0, 1], weights=[0.75, 0.25])
    d = compare(r, [changed, swap], **opts)["comparison"]
    require(d["order_only"] == d["set_changes"] == d["weight_failures"] == 1
            and d["weight_comparisons"] == 3 and d["first"]["layer"] == 0
            and not d["first"]["weight_errors"] and d["failed_checkpoints"] == 2,
            "专家集合、排列或权重没有正确对齐")
    nearby = [row(weights=[.75001, .25]), second]
    require(compare(r, nearby, rtol=.001, **opts)["comparison"]["failed_checkpoints"] == 0 and
            compare(r, nearby, **opts)["comparison"]["weight_failures"] == 1, "权重容差错误")
    other = [row(input_sha="b"*64), row(input_sha="b"*64, layer=1)]
    invalid = [
        (r[:1], r[:1], {}), ([], None, {}), (r+r, None, {}), (r, other, {}),
        (r, no_weights, {}), (r, None, dict(normalized=True, experts=1)),
        (r, None, dict(requests=[q,q])), (r, None, dict(requests=[q,dict(q, step=1)])),
        (r, None, dict(atol=float("inf"))), (r, None, dict(rtol=-1)),
        ([row(weights=[1,1]), second], None, dict(normalized=True)),
        (no_weights, None, dict(normalized=True)), ([r[0], no_weights[1]], None, {}),
        ([row(weights=[-1,2]), second], None, dict(normalized=True)),
    ]
    invalid += [([bad, second], None, {}) for bad in (
        row(experts=[0,0]), row(experts=[0,4]), row(experts=[-1,1]), row(experts=[True,2]),
        row(experts=[0]), row(weights=[1]), row(weights=[False,1]), row(weights=[float("nan"),0]),
        row(weights=None), row(layer=True), row(layer=2), row(input_sha="b"*64), row(foo=1),
        row(id="raw text"), row(step=-1), row()[:-1]+',"id":"q"}', '[]', '{',
    )]
    for a,b,kw in invalid:
        try:
            compare(a, b, **(opts | kw))
        except ValueError:
            continue
        raise RuntimeError("误接受无效输入")
    print(f"PASS · MoE 路由覆盖、专家对齐、权重与负载，含 {len(invalid)} 个反例")


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("reference", type=Path, nargs="?")
    p.add_argument("candidate", type=Path, nargs="?")
    for flag in ("--experts", "--top-k", "--layers"):
        p.add_argument(flag, type=int)
    p.add_argument("--requests", type=Path, help="预先确定的请求步骤 JSON 数组")
    p.add_argument("--normalized", action="store_true", help="额外检查非负且权重总和接近 1")
    p.add_argument("--atol", type=float)
    p.add_argument("--rtol", type=float)
    p.add_argument("--self-test", action="store_true")
    args = vars(p.parse_args())
    if args.pop("self_test"):
        if any(v is not None and v is not False for v in args.values()):
            p.error("请单独自测")
        self_test()
        return 0
    ref, cand = args.pop("reference"), args.pop("candidate")
    if not ref or any(args[k] is None for k in ("experts", "top_k", "layers")):
        p.error("需要参考记录和 --experts、--top-k、--layers")
    try:
        if args["requests"] is not None:
            data = read(args["requests"], MAX_PLAN_BYTES)
            args["requests"] = json.loads(data.decode("utf-8-sig"), object_pairs_hook=unique)
            require(type(args["requests"]) is list, "请求计划需为 JSON 数组")
        with ref.open(encoding="utf-8-sig") as a:
            if cand is None:
                result = compare(a, **{k:v for k,v in args.items() if v is not None})
            else:
                require(not ref.samefile(cand), "参考与候选不能是同一文件")
                with cand.open(encoding="utf-8-sig") as b:
                    result = compare(a, b, **{k:v for k,v in args.items() if v is not None})
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        return int(bool(result["comparison"] and result["comparison"]["failed_checkpoints"]))
    except (OSError, UnicodeError, RecursionError):
        p.error("文件无法读取，请检查路径、权限与 JSON 编码")
    except ValueError as exc:
        p.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
