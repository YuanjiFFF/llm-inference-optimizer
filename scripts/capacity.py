#!/usr/bin/env python3
"""Per-rank planning estimates for one replica, using only supplied measurements."""
import argparse
import json
from pathlib import Path
from inspect_model import obj

FIELDS = ("rank", "budget_bytes", "weights_bytes", "workspace_bytes", "reserve_bytes",
          "kv_block_tokens", "kv_block_bytes", "kv_pool_blocks", "state_slots", "state_bytes_per_request")
STEP = ("read_bytes", "flops", "bandwidth_bytes_s", "compute_flops_s")
TEMPLATE = dict(context_tokens=None, max_running=None,
                ranks=[dict(dict.fromkeys(FIELDS), step=dict.fromkeys(STEP))])


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def integer(v, minimum=0):
    return type(v) is int and minimum <= v < 2**63


def plan_rank(row, context, cap):
    check(type(row) is dict and set(FIELDS) <= row.keys() <= set(FIELDS) | {"step"}, "每卡字段不完整或多余")
    for field in FIELDS:
        if field in ("kv_pool_blocks", "state_slots") and row[field] is None:
            continue
        check(integer(row[field], int(field == "budget_bytes")), field + " 应为有界整数，预算须大于零")
    width, size, pool = row["kv_block_tokens"], row["kv_block_bytes"], row["kv_pool_blocks"]
    check(bool(width) == bool(size) and (width or pool is None), "无 KV 时块长和每块字节须均为 0，块池须为 null")
    blocks = (context + width - 1) // width if width else 0
    kv = blocks * size
    usable = row["budget_bytes"] - row["weights_bytes"] - row["workspace_bytes"] - row["reserve_bytes"]
    remaining = usable - (pool * size if pool is not None else 0)
    state = row["state_bytes_per_request"]
    dynamic = state + (kv if pool is None else 0)
    limits = {"running_cap": cap}
    if remaining < 0:
        limits["fixed_allocation_over_budget"] = 0
    if dynamic:
        limits["dynamic_memory"] = max(0, remaining) // dynamic
    if pool is not None:
        limits["kv_pool"] = pool // blocks
    if row["state_slots"] is not None:
        limits["state_slots"] = row["state_slots"]
    bound = min(limits.values())
    step = row.get("step")
    timing = None
    if step is not None:
        check(type(step) is dict and set(step) == set(STEP), "step 须给齐四个字段，未测则整项填 null")
        check(integer(step["read_bytes"]) and integer(step["flops"]), "步读取量和浮点运算数须为非负整数")
        for name in STEP[2:]:
            check(type(step[name]) in (int, float) and 0 < step[name] <= 1e24, name + " 须为正有限实测速率")
        read = 1000 * step["read_bytes"] / step["bandwidth_bytes_s"]
        compute = 1000 * step["flops"] / step["compute_flops_s"]
        check(max(read, compute) < float("inf"), "速率过小，无法估算")
        timing = dict(read_ms=read, compute_ms=compute, ideal_overlap_ms=max(read, compute))
    return dict(rank=row["rank"], after_fixed_costs_bytes=usable, after_kv_pool_bytes=remaining,
                kv_blocks_per_request=blocks, rounded_kv_tokens=blocks*width, kv_bytes_per_request=kv,
                dynamic_bytes_per_request=dynamic, kv_only_if_flexible=max(0, usable)//kv if kv else None,
                state_only_after_pool=max(0, remaining)//state if state else None, limits=limits,
                estimated_running=bound, binding=[k for k, v in limits.items() if v == bound], step=timing)


def estimate(data):
    check(type(data) is dict and set(data) == set(TEMPLATE), "顶层字段须为 context_tokens、max_running、ranks")
    context, cap, ranks = data["context_tokens"], data["max_running"], data["ranks"]
    check(integer(context, 1) and integer(cap, 1), "总上下文占用和运行上限须为正整数")
    check(isinstance(ranks, list) and 1 <= len(ranks) <= 1024, "同一副本须有 1 至 1024 个 rank")
    rows = [plan_rank(r, context, cap) for r in ranks]
    check(len({r["rank"] for r in rows}) == len(rows), "rank 重复")
    bound = min(r["estimated_running"] for r in rows)
    steps = [r["step"]["ideal_overlap_ms"] for r in rows if r["step"] is not None]
    return dict(estimate_only=True, estimated_running=bound,
                limiting_ranks=[r["rank"] for r in rows if r["estimated_running"] == bound],
                ideal_overlap_step_ms=max(steps) if len(steps) == len(rows) else None, ranks=rows,
                assumptions=["同一副本每卡对应一个 rank。各请求按含输出的相同上下文占用估算，不共享前缀。空值须表示不适用或无固定池，不能用来替代未知容量。",
                             "每块字节含本卡相关层和对齐开销。固定 KV 池单独扣减。已分配的状态池计入 workspace，逐请求仅填额外动态状态。各单项容量仅用于诊断。",
                             "同一步的读取与运算以同精度实测速率估算并假设可完全重叠。未计写入、通信、同步及碎片等额外代价。仅供规划，需用真实负载验证。"])


def example():
    mib = 2**20
    step = dict(zip(STEP, (300_000_000, 10_000_000_000, 100_000_000_000, 5_000_000_000_000)))
    rank = dict(rank=0, budget_bytes=8192*mib, weights_bytes=4096*mib, workspace_bytes=1024*mib,
                reserve_bytes=1024*mib, kv_block_tokens=16, kv_block_bytes=mib, kv_pool_blocks=None,
                state_slots=20, state_bytes_per_request=32*mib, step=step)
    return dict(context_tokens=1025, max_running=32, ranks=[rank, dict(rank, rank=1, kv_pool_blocks=1040)])


def self_test():
    data = example()
    report = estimate(data)
    a, b = report["ranks"]
    assert a["kv_blocks_per_request"] == 65 and a["rounded_kv_tokens"] == 1040
    assert a["limits"]["dynamic_memory"] == 21 and a["binding"] == ["state_slots"]
    assert b["binding"] == ["kv_pool"] and report["estimated_running"] == 16
    assert report["limiting_ranks"] == [1] and report["ideal_overlap_step_ms"] == 3
    row = data["ranks"][0]
    bare = dict(row, kv_block_tokens=0, kv_block_bytes=0, state_slots=None, step=None)
    assert plan_rank(bare, 1025, 32)["estimated_running"] == 32
    assert plan_rank(dict(bare, state_slots=0), 1, 32)["estimated_running"] == 0
    assert plan_rank(dict(bare, state_bytes_per_request=0, budget_bytes=1), 8, 32)["estimated_running"] == 0
    assert plan_rank(dict(row, kv_pool_blocks=2049), 1025, 32)["estimated_running"] == 0
    assert estimate(dict(data, ranks=[bare, data["ranks"][1]]))["ideal_overlap_step_ms"] is None
    for ranks in ([row, row], [dict(row, state_slots=True)], [dict(row, kv_block_tokens=0)],
                  [dict(row, step=dict(row["step"], compute_flops_s=0))], [TEMPLATE["ranks"][0]]):
        try:
            estimate(dict(data, ranks=ranks))
        except ValueError:
            continue
        raise AssertionError("invalid data accepted")
    print("PASS · 块取整、显存扣减、状态槽、跨卡瓶颈、纯状态模型与计算访存重合估算")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("data", nargs="?", type=Path, help="同一副本各卡实测 JSON，最多 1 MiB")
    mode.add_argument("--template", action="store_true", help="空表。缺少速率时将整个 step 设为 null")
    mode.add_argument("--demo", action="store_true", help="合成样例与结果")
    mode.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        return self_test()
    if args.template:
        out = TEMPLATE
    elif args.demo:
        out = dict(synthetic=True, inputs=example(), report=estimate(example()))
    else:
        try:
            data = obj(args.data, 1024*1024)
        except (ValueError, OSError, RecursionError, OverflowError):
            p.error("请指定小于等于 1 MiB 的普通 JSON 对象文件。")
        try:
            out = estimate(data)
        except ValueError as e:
            p.error(str(e))
    print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
