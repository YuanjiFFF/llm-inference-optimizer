#!/usr/bin/env python3
"""Compare small aligned inference probes, not whole checkpoints. See references/numerics.md."""
import argparse
import json
import math
import re
import sys
from pathlib import Path


MAX_PLAN_BYTES = 4 * 1024 * 1024
MAX_CHECKPOINTS = 100_000
MAX_MIN_SAMPLES = 1_000_000


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "重复 JSON 字段")
    return obj


def identifier(value):
    require(isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}", value),
            "请用匿名短标识符")


def ordinal(value):
    require(type(value) is int and 0 <= value < 2**63, "步骤或层号无效")


def request_key(row):
    identifier(row["id"])
    ordinal(row["step"])
    sha = row["input_sha"]
    require(isinstance(sha, str) and re.fullmatch("[0-9a-f]{64}", sha), "输入摘要无效")
    return row["id"], row["step"]


def read_coverage(path):
    with path.open("rb") as f:
        data = f.read(MAX_PLAN_BYTES + 1)
    require(len(data) <= MAX_PLAN_BYTES, "覆盖计划超过 4 MiB")
    try:
        plan = json.loads(data.decode("utf-8-sig"), object_pairs_hook=unique)
    except (ValueError, RecursionError):
        raise ValueError("覆盖计划 JSON 无效或字段重复") from None
    # JSON null must not silently select the API default (no coverage check).
    require(type(plan) is dict, "覆盖计划必须为 JSON 对象")
    return plan


def validate_coverage(plan):
    require(type(plan) is dict and set(plan) == {"requests", "nodes", "min_samples"},
            "覆盖计划字段不全或多余")
    rows, nodes, minimum = plan["requests"], plan["nodes"], plan["min_samples"]
    require(type(rows) is list and 0 < len(rows) <= MAX_CHECKPOINTS, "覆盖计划请求列表无效")
    require(type(nodes) is dict and 0 < len(nodes) <= MAX_CHECKPOINTS, "覆盖计划节点表无效")
    require(type(minimum) is int and 1 <= minimum <= MAX_MIN_SAMPLES, "覆盖计划最低采样数无效")
    requests = {}
    for row in rows:
        require(type(row) is dict and set(row) == {"id", "step", "input_sha"},
                "覆盖计划请求字段不全或多余")
        key = request_key(row)
        require(key not in requests, "覆盖计划请求与步骤重复")
        requests[key] = row["input_sha"]
    pairs = []
    for node, layers in nodes.items():
        identifier(node)
        require(type(layers) is list and layers, "覆盖计划层列表无效")
        require((len(pairs) + len(layers)) * len(requests) <= MAX_CHECKPOINTS,
                "覆盖计划超过 100000 个检查点")
        for layer in layers:
            ordinal(layer)
            pairs.append((layer, node))
        require(len(set(layers)) == len(layers), "覆盖计划节点的层号重复")
    return requests, pairs, minimum


def check_coverage(plan, a, b):
    requests, pairs, minimum = plan
    for i, (request, digest) in enumerate(requests.items(), 1):
        for j, pair in enumerate(pairs, 1):
            key = (*request, *pair)
            where = f"覆盖计划第 {i} 个请求步骤、第 {j} 个节点层组合"
            require(key in a and key in b, where + "缺失")
            require(a[key][0] == digest == b[key][0], where + "输入摘要不符")
            require(min(len(a[key][2]), len(b[key][2])) >= minimum, where + "采样数不足")
    required = len(requests) * len(pairs)
    return dict(request_steps=len(requests), node_layers=len(pairs), min_samples=minimum,
                required_checkpoints=required, extra_checkpoints=len(a) - required)


def parse(lines, label):
    result, prefixes = {}, {}
    for i, line in enumerate(lines, 1):
        try:
            x = json.loads(line, object_pairs_hook=unique)
            require(type(x) is dict and set(x) == {
                "id", "step", "layer", "node", "input_sha", "shape", "indices", "values"
            }, "检查点字段不全或多余")
            q = request_key(x)
            identifier(x["node"])
            ordinal(x["layer"])
            key = (*q, x["layer"], x["node"])
            require(key not in result, "重复检查点")
            sha = x["input_sha"]
            require(prefixes.setdefault(q, sha) == sha, "同一请求、同一步的输入摘要不一致")
            shape, indices, values = x["shape"], x["indices"], x["values"]
            require(isinstance(shape, list) and 0 < len(shape) <= 32 and
                    all(type(v) is int and 0 < v < 2**63 for v in shape), "形状无效")
            size = math.prod(shape)
            require(isinstance(indices, list) and isinstance(values, list) and
                    0 < len(indices) == len(values), "采样为空或长度不符")
            require(all(type(v) is int and 0 <= v < size for v in indices) and
                    len(set(indices)) == len(indices), "采样下标重复或越界")
            require(all((type(v) is float and math.isfinite(v)) or
                        (type(v) is int and abs(v) <= 2**53) for v in values), "采样不是有限数或整数过大")
            result[key] = sha, shape, dict(zip(indices, values))
        except (json.JSONDecodeError, RecursionError) as exc:
            raise ValueError(f"{label}第 {i} 行 JSON 无效") from exc
        except ValueError as exc:
            raise ValueError(f"{label}第 {i} 行 {exc}") from exc
    require(result, label + "为空")
    return result


def compare(ref, cand, atol=0.0, rtol=0.0, coverage=None):
    require(all(math.isfinite(t) and t >= 0 for t in (atol, rtol)), "容差需要非负有限值")
    plan = validate_coverage(coverage) if coverage is not None else None
    a, b = parse(ref, "参考"), parse(cand, "候选")
    require(a.keys() == b.keys(),
            f"检查点集合不同，缺失 {len(a.keys()-b.keys())}，多出 {len(b.keys()-a.keys())}")
    summary = check_coverage(plan, a, b) if plan is not None else None
    first, count, failed = None, 0, 0
    max_abs, max_rel = 0.0, 0.0
    zero_diff = 0
    for line, (key, (sha, shape, left)) in enumerate(a.items(), 1):
        other_sha, other_shape, right = b[key]
        require(sha == other_sha, f"参考第 {line} 行对应的受控输入不同")
        require(shape == other_shape and left.keys() == right.keys(),
                f"参考第 {line} 行对应的逻辑形状或采样坐标不同")
        for ix, x in left.items():
            y = right[ix]
            delta = abs(y - x)
            limit = atol + rtol * abs(x)
            require(math.isfinite(delta) and math.isfinite(limit), "误差或容差计算溢出")
            max_abs = max(max_abs, delta)
            if x:
                ratio = delta / abs(x)
                require(math.isfinite(ratio), "相对误差计算溢出")
                max_rel = max(max_rel, ratio)
            elif delta:
                zero_diff += 1
            count += 1
            if delta > limit:
                failed += 1
                if first is None:
                    first = dict(reference_line=line, id=key[0], step=key[1], layer=key[2],
                                 node=key[3], flat_index=ix, abs_error=delta, allowed=limit)
    result = dict(checkpoints=len(a), samples=count, failed=failed, first=first, atol=atol, rtol=rtol,
                  max_abs=max_abs, max_rel_nonzero_ref=max_rel, zero_ref_differences=zero_diff,
                  scope="仅覆盖已导出的逻辑采样点。首处异常按参考文件顺序定位，不能证明根因或全模型一致。")
    if summary is not None:
        result["coverage"] = summary
    return result


def example():
    def row(node, values):
        return json.dumps(dict(id="req1", step=0, layer=2, node=node, input_sha="a"*64,
                               shape=[2, 4], indices=[0, 7], values=values))
    q, k, v = row("q", [1, 2]), row("k", [3, 4]), row("v", [3, 6])
    return [q, k, v], [row("v", [3, 4]), q, row("k", [3, 6])]


def self_test():
    from tempfile import TemporaryDirectory

    ref, swapped = example()

    def changed(**kw):
        return [json.dumps(dict(json.loads(ref[0]), **kw)), *ref[1:]]

    def rejects(alt, base=ref, **kw):
        try:
            compare(base, alt, **kw)
        except ValueError:
            return
        raise RuntimeError("未拒绝无效输入")

    r = compare(ref, swapped)
    require(r["failed"] == 2 and r["first"]["node"] == "k" and
            r["first"]["flat_index"] == 7, "未定位首次异常")
    second = [json.dumps(dict(json.loads(s), id="req2")) for s in ref]
    reordered = changed(indices=[7, 0], values=[2, 1])
    require(not compare(ref+second, second+reordered)["failed"], "顺序变化误报")
    require(not compare(ref, changed(values=[1.125, 2.25]), rtol=.125)["failed"], "相对容差错误")
    require(compare(ref, changed(values=[1.125, 2.25]), atol=.125)["failed"] == 1, "绝对容差错误")
    require(compare(changed(values=[0, 2]), ref)["zero_ref_differences"] == 1, "零值未检查")
    bad = [ref[:-1], ref+ref[:1], [], ['{"a":1,"a":2}'], ['invalid'], changed(layer=True),
           changed(values=[True, 2]), changed(values=[math.inf, 2]), changed(values=[math.nan, 2]),
           changed(indices=[0, 0]), changed(indices=[0, 8]), changed(indices=[0, 6]), changed(shape=[4, 2]),
           changed(values=[]), changed(input_sha="0"*64), changed(input_sha="x"),
           [s.replace("a"*64, "b"*64) for s in ref]]
    for alt in bad:
        rejects(alt)
    rejects(ref, atol=-1)
    rejects(ref, rtol=math.inf)

    req = dict(id="req1", step=0, input_sha="a"*64)
    plan = dict(requests=[req], nodes={"k": [2], "v": [2]}, min_samples=2)
    require("coverage" not in r, "默认报告意外启用覆盖计划")
    extra = compare(ref, swapped, coverage=dict(plan, nodes={"q": [2]}))
    require(extra["failed"] == 2 and extra["coverage"]["extra_checkpoints"] == 2,
            "未比较计划外的检查点")
    later = [json.dumps(dict(json.loads(s), step=1, input_sha="b"*64)) for s in ref]
    whole = ref + later + second
    full = dict(plan, requests=[req, dict(req, step=1, input_sha="b"*64), dict(req, id="req2")])
    result = compare(whole, list(reversed(whole)), coverage=full)
    require(not result["failed"] and result["coverage"] == dict(
        request_steps=3, node_layers=2, required_checkpoints=6, extra_checkpoints=3,
        min_samples=2), "覆盖计划计数错误")
    for incomplete in (ref + later, ref + second, ref + later[:-1] + second):
        rejects(incomplete, base=incomplete, coverage=full)
    for mismatch in (dict(plan, requests=[dict(req, input_sha="b"*64)]),
                     dict(plan, nodes={"k": [2, 3]}), dict(plan, min_samples=3)):
        rejects(ref, coverage=mismatch)
    invalid = [
        {}, [], dict(plan, extra=1), dict(plan, requests=[]), dict(plan, requests=[req, req]),
        dict(plan, requests=[req, dict(req, input_sha="b"*64)]),
        dict(plan, requests=[dict(req, input_sha="A"*64)]),
        dict(plan, requests=[dict(req, step=False)]), dict(plan, requests=[dict(req, extra=1)]),
        dict(plan, nodes={}), dict(plan, nodes={"k": []}), dict(plan, nodes={"k": [2, 2]}),
        dict(plan, nodes={"k": [True]}), dict(plan, nodes={"k": ["2"]}), dict(plan, nodes={"": [2]}),
        dict(plan, min_samples=0), dict(plan, min_samples=True),
        dict(plan, min_samples=MAX_MIN_SAMPLES + 1),
        dict(plan, requests=[dict(req, step=i) for i in range(500)],
             nodes={"k": list(range(MAX_CHECKPOINTS // 500 + 1))}),
    ]
    for bad_plan in invalid:
        try:
            validate_coverage(bad_plan)
        except ValueError:
            continue
        raise RuntimeError("未拒绝非法覆盖计划")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "plan.json"
        for data in (b"", b"null", b'{"nodes":{"k":[2],"k":[2]}}', b"{}" + b" " * MAX_PLAN_BYTES):
            path.write_bytes(data)
            try:
                read_coverage(path)
            except ValueError:
                continue
            raise RuntimeError("未拒绝非法计划文件")
    print(f"PASS · {len(bad)+7} 项合成检查点测试，{len(invalid)+13} 项覆盖计划测试")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--demo", action="store_true")
    modes.add_argument("--self-test", action="store_true")
    parser.add_argument("reference", nargs="?", type=Path)
    parser.add_argument("candidate", nargs="?", type=Path)
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument("--coverage", action="append", type=Path, metavar="PLAN.json",
                        help="核验预先指定的检查点和采样下限")
    args = parser.parse_args()
    try:
        if args.demo or args.self_test:
            require(not (args.reference or args.candidate or args.atol or args.rtol or args.coverage),
                    "演示与自测请单独使用")
            if args.self_test:
                self_test()
                return 0
            result = compare(*example())
            result["demo"] = "合成 K/V 错序，预期出现差异"
        else:
            require(args.reference and args.candidate, "需要参考和候选两个 JSONL 文件")
            require(not args.reference.samefile(args.candidate), "参考和候选不能是同一文件")
            require(not args.coverage or len(args.coverage) == 1, "只能指定一份覆盖计划")
            coverage = read_coverage(args.coverage[0]) if args.coverage else None
            with args.reference.open(encoding="utf-8-sig") as a, args.candidate.open(encoding="utf-8-sig") as b:
                result = compare(a, b, args.atol, args.rtol, coverage)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return int(not args.demo and result["failed"] > 0)
    except (OSError, UnicodeError):
        parser.error("文件无法读取，请检查路径、权限和 UTF-8 编码")
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
