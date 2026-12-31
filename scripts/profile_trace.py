#!/usr/bin/env python3
"""Rank exclusive activity in a local Chrome/PyTorch JSON or device timeline CSV (optional gzip)."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal, DecimalException
import gzip
import io
import json
from pathlib import Path
import re
import sys
import zlib

import engine_map
import timeline as tl

SCHEMA = "profile-trace-v1"
UNITS = {"ns": Decimal(".001"), "us": Decimal(1), "ms": Decimal(1000), "s": Decimal(1000000)}
ACTIONS = {
    "compute": "按真实矩阵形状对照一个算子布局或融合开关，复查有效缓存和输出。",
    "communication": "核对各 rank 到达顺序，先做一次独立计算与通信重叠的对照。",
    "attention": "固定长度和缓存状态，对照一个兼容的注意力后端。",
    "prefill": "固定输入与输出预算，对照一次分桶或分块策略并复核有效状态。",
    "decode": "固定生成长度，按实际批量检查计算图覆盖和每步耗时。",
    "memory": "先核对搬运方向和字节量，验证能否安全复用缓冲区。",
    "host": "仅看到主机侧活动，补采设备时间线，区分提交、同步和排队。",
    "unknown": "先核对设备分组、未识别事件和重叠，再选更短的稳态窗口。",
}

# Only fixed tokens leave the profiler, even when reading an external source map.
CPU_FOCUS = {op: "compute" for op in ("matmul", "gemv", "gemm", "dot", "rmsnorm", "softmax", "rope")}
CPU_FOCUS.update(attention="attention", copy="memory", collective="unknown")
ATEN = {"mm": "gemm", "bmm": "gemm", "addmm": "gemm", "mv": "gemv", "addmv": "gemv"}
PHASES = {"prefill", "decode"}


def require(condition):
    if not condition:
        raise ValueError("invalid profile")


def unique(items):
    obj = dict(items)
    require(len(items) == len(obj))
    return obj


def invalid(_):
    raise ValueError("non-finite")


def key(value):
    return re.sub(r"[\s_-]", "", value.lower())


def csv_events(text):
    """A time axis with explicit units is mandatory. Summary-only CSV is unsafe."""
    reader = csv.reader(io.StringIO(text), strict=True)
    header = next(reader, [])
    names = [key(x) for x in header]
    require(names and len(names) == len(set(names)))
    columns, scales = {}, {}
    for i, field in enumerate(names):
        match = re.fullmatch(r"(taskstarttime|starttime|start|ts|taskduration|duration|dur)\((ns|[uµμ]s|ms|s)\)",
                             field)
        if not match:
            continue
        target = "dur" if "dur" in match[1] else "ts"
        require(target not in columns)
        columns[target] = i
        scales[target] = UNITS[match[2].replace("µ", "u").replace("μ", "u")]
    require(set(columns) == {"ts", "dur"})
    for target, choices in (("name", ("opname", "kernelname", "name", "optype")),
                            ("cat", ("tasktype", "category", "cat", "type")),
                            ("pid", ("processid", "pid")), ("tid", ("threadid", "tid")),
                            ("device", ("deviceid", "device")),
                            ("rank", ("rankid", "rank"))):
        present = [x for x in choices if x in names]
        if target in ("pid", "tid", "device", "rank"):
            require(len(present) <= 1)
        if present:
            columns[target] = names.index(present[0])
    require("name" in columns and ("cat" in columns or "device" in columns))
    for line in reader:
        if not line:
            continue
        require(len(line) == len(header))
        row = {k: line[i].strip() for k, i in columns.items()}
        for field, scale in scales.items():
            raw = row[field]
            require(len(raw) <= 48 and tl.NUMBER.fullmatch(raw))
            row[field] = Decimal(raw) * scale
        for k in ("pid", "device", "rank"):
            require(k not in row or row[k])
        if not row.get("cat"):
            require("device" in row)
            row["cat"] = "kernel"
        yield dict(ph="X", **row)


def read_profile(path):
    data = tl.read(path, tl.MAX_BYTES)
    compressed = data.startswith(b"\x1f\x8b")
    if compressed:
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as src:
            data = src.read(tl.MAX_BYTES + 1)
        require(len(data) <= tl.MAX_BYTES)
    text = data.decode("utf-8-sig").lstrip()
    require(bool(text))
    synthetic = False
    if text[0] in "[{":
        kind = "chrome-json"
        rows = json.loads(text, parse_float=Decimal, parse_constant=invalid, object_pairs_hook=unique)
        if isinstance(rows, dict):
            synthetic = rows.get("synthetic", False)
            require(type(synthetic) is bool)
            rows = rows.get("traceEvents")
        require(isinstance(rows, list))
    else:
        kind, rows = "timeline-csv", []
        for event in csv_events(text):
            require(len(rows) < tl.MAX_EVENTS)
            rows.append(event)
    return rows, synthetic, kind + (".gz" if compressed else "")


def bucket(event, args, hardware):
    cat = tl.key_text(event.get("cat"))
    if cat in tl.HOST or cat in {"cpu_op", "host_api", "musa_runtime", "hip_api", "driver"}:
        return "host"
    raw = tl.category(event, args, hardware)
    if raw in (None, "host", "communication", "attention"):
        return raw
    if raw == "transfer":
        return "memory"
    name = tl.key_text(event.get("name"))
    if re.search(r"\bprefill\b|(?:^|_)prefill(?:_|$)", name):
        return "prefill"
    if re.search(r"\bdecode\b|(?:^|_)decode(?:_|$)", name):
        return "decode"
    return "unknown" if raw == "unknown_device" else "compute"


def group_summary(group, rows):
    # Reuse the timeline sweep after mapping families to experiment categories.
    stats = tl.summarize(rows, None, lambda _: 0, 20)
    active = stats["device_union_us"]
    entries = stats["families"]
    hotspots = [dict(category=e["family"], active_us=e["union_us"], exclusive_us=e["exclusive_us"],
                     share_pct=round(e["exclusive_us"] * 100 / active, 4), events=e["events"])
                for e in entries]
    second = hotspots[1]["exclusive_us"] if len(hotspots) > 1 else 0
    lead = hotspots[0]["exclusive_us"]
    uncertain = lead <= max(second, stats["multi_family_us"], stats["gap_us"])
    return dict(group=group, active_us=active, span_us=stats["span_us"],
                overlap_us=stats["multi_family_us"], gap_us=stats["gap_us"],
                bottleneck="unknown" if uncertain else hotspots[0]["category"], hotspots=hotspots)


def source_indices(path):
    """Join by canonical operation only. Never emit a project path or source text."""
    obj = json.loads(tl.read(path, 4 << 20).decode("utf-8-sig"), object_pairs_hook=unique,
                     parse_constant=invalid)
    require(isinstance(obj, dict))
    if "implementation" in obj:
        require("kernels" not in obj and isinstance(obj["implementation"], dict))
        obj = obj["implementation"]
    kernels = obj.get("kernels")
    require(isinstance(kernels, list) and len(kernels) <= 12)
    indices = defaultdict(list)
    for i, kernel in enumerate(kernels):
        require(isinstance(kernel, dict) and isinstance(kernel.get("operation"), str))
        if kernel["operation"] in CPU_FOCUS:
            indices[kernel["operation"]].append(i)
    return indices


def cpu_label(name):
    if not isinstance(name, str) or len(name) > 128:
        return "other"
    name = name.strip().lower()
    if name in PHASES:
        return name
    if name.startswith("aten::"):
        name = name[6:]
        if name in ATEN:
            return ATEN[name]
    op = engine_map.operation_key(name)
    return op if op in CPU_FOCUS else "other"


def leaf_intervals(rows):
    """Remove proper child intervals from their parents on one known CPU thread.

    Crossing spans or conflicting labels for exactly the same span make stack
    attribution ambiguous. Keep raw intervals for a conservative union instead.
    """
    stack, out = [], []
    for start, stop, label in sorted(rows, key=lambda row: (row[0], -row[1])):
        while stack and stack[-1][1] <= start:
            _, end, kind, cursor = stack.pop()
            if cursor < end:
                out.append((cursor, end, kind))
        if stack:
            begin, end, kind, cursor = stack[-1]
            if stop > end or (begin == start and end == stop and kind != label):
                return rows
            if cursor < start:
                out.append((cursor, start, kind))
            stack[-1] = (begin, end, kind, stop)
        stack.append((start, stop, label, start))
    out.extend((cursor, end, kind) for _, end, kind, cursor in stack if cursor < end)
    return out


def cpu_partition(rows, counts, field, host_us):
    """One partition of host wall time, after taking the union across threads."""
    if not rows:
        return [], 0, host_us
    stats = tl.summarize(rows, None, lambda _: 0, 20)
    overlap = stats["multi_family_us"]
    entries = [dict({field: e["family"]}, active_us=e["union_us"], exclusive_us=e["exclusive_us"],
                    events=counts[e["family"]], share_pct=round(100 * e["exclusive_us"] / host_us, 4))
               for e in stats["families"] if e["family"] != "other"]
    unassigned = round(host_us - overlap - sum(r["exclusive_us"] for r in entries), 3)
    return entries, overlap, unassigned


def cpu_summary(hosts, host_us, clean, indices):
    threads, phases, counts = defaultdict(list), [], Counter()
    for start, stop, pid, tid, cat, name in hosts:
        if cat in {"cpu", "cpu_op"}:
            label = cpu_label(name)
        else:
            label = "other"
            if cat not in {"host", "python", "python_function"}:
                clean = False  # Runtime calls may imply missing accelerator traces.
        counts[label] += 1
        if label in PHASES:
            phases.append((start, stop, label))
        else:
            threads[pid, tid].append((start, stop, label))
    operations = []
    for (pid, tid), rows in threads.items():
        # Without both labels overlapping scopes might belong to different threads.
        operations.extend(leaf_intervals(rows) if None not in (pid, tid) else rows)
    ranked, overlap, unassigned = cpu_partition(operations, counts, "operation", host_us)
    for item in ranked:
        item["source_indices"] = indices.get(item["operation"], [])
    phases, shared, rest = cpu_partition(phases, counts, "phase", host_us)
    span = tl.us(max(h[1] for h in hosts) - min(h[0] for h in hosts))
    gap = round(span - host_us, 3)
    focus = "unknown"
    if clean and ranked and len({h[2] for h in hosts}) == 1:
        lead = ranked[0]
        if lead["exclusive_us"] > max(host_us / 2, gap):
            focus = CPU_FOCUS[lead["operation"]]
    return dict(focus=focus, operations=ranked, overlap_us=overlap, unassigned_us=unassigned,
                phases=phases, phase_overlap_us=shared, phase_unassigned_us=rest, gap_us=gap)


def analyze(events, synthetic=False, source="chrome-json", group=None, indices=None):
    require(0 < len(events) <= tl.MAX_EVENTS)
    counts, groups, hosts, hardware = Counter(), defaultdict(list), [], set()
    for e in events:
        require(isinstance(e, dict))
        if e.get("ph") == "M" and e.get("name") == "process_name":
            args = e.get("args")
            if isinstance(args, dict) and tl.key_text(args.get("name")).startswith("ascend_hardware"):
                pid = tl.field(e, {}, ("pid",))
                if pid is not None:
                    hardware.add(pid)
    for e in events:
        if e.get("ph") != "X":
            counts["non_x"] += 1
            continue
        start, dur = tl.ticks(e.get("ts")), tl.ticks(e.get("dur"))
        require(dur >= 0)
        if dur == 0:
            counts["zero_duration"] += 1
            continue
        args = e.get("args", {})
        require(isinstance(args, dict))
        pid = tl.field(e, {}, ("pid",))
        category = bucket(e, args, pid in hardware)
        if category is None:
            counts["unclassified"] += 1
            continue
        if category == "host":
            tid = tl.field(e, {}, ("tid",))
            hosts.append((start, start + dur, pid, tid, tl.key_text(e.get("cat")), e.get("name")))
            counts["host"] += 1
            continue
        device = tl.field(e, args, ("Device Id", "Device ID", "device", "device_id", "deviceId"))
        rank = tl.field(e, args, ("rank", "Rank", "Rank Id", "rank_id", "global_rank"))
        groups[pid, device, rank].append((start, start + dur, category))
        require(len(groups) <= tl.MAX_GROUPS)
        counts["device"] += 1
    require(hosts or groups)
    summaries = [group_summary(i, rows) for i, rows in enumerate(groups.values(), 1)]
    host_us = tl.us(tl.host_coverage([h[:2] for h in hosts])(max(h[1] for h in hosts))) if hosts else 0
    warnings = []
    if counts["unclassified"]:
        warnings.append("部分完整事件未归类，请核对导出范围。")
    if group is not None:
        require(type(group) is int and 1 <= group <= len(summaries))
    selected = group or (1 if len(summaries) == 1 else None)
    scope, hint, active, hotspots = "unknown", "unknown", None, []
    if selected:
        record = summaries[selected - 1]
        scope, hint = "device", record["bottleneck"]
        active, hotspots = record["active_us"], record["hotspots"]
        if hint == "unknown":
            warnings.append("首位类别不明、并列，或重叠与空白不小于首位独占时间。")
    elif summaries:
        warnings.append("检测到多个设备分组，需用 --group 选择，不能叠加。")
    else:
        scope, hint, active = "host", "host", host_us
        hotspots = [dict(category="host", active_us=host_us, exclusive_us=host_us,
                         share_pct=100.0, events=len(hosts))]
        warnings.append("缺少可识别的设备活动，主机时间可能包含等待。")
    extra, action = {}, ACTIONS[hint]
    if scope == "host":
        cpu = cpu_summary(hosts, host_us, not counts["unclassified"] and not hardware, indices or {})
        extra["cpu"] = cpu
        warnings.append("CPU 算子和阶段各自按主机活动时间统计，两表不能相加。缺少线程标识时仅取并集。")
        if indices is not None:
            warnings.append("源码索引从 0 开始。操作名匹配仅供排查，须核实实际调用路径。")
        if cpu["focus"] != "unknown":
            action = "若确认是纯 CPU 负载，" + ACTIONS[cpu["focus"]] + "有加速卡时先补采设备活动。"
    warnings.append("事件归类为启发式线索，不能据此估算提速，须关闭剖析后复测。")
    return dict(schema=SCHEMA, synthetic=synthetic, source=source, signal_scope=scope, bottleneck=hint,
                active_us=active, selected_group=selected, host_active_us=host_us, counts=dict(counts),
                groups=summaries, hotspots=hotspots, next_step=action, warnings=warnings, **extra)


def demo():
    return analyze([dict(ph="X", cat=cat, ts=start, dur=length, name=name)
                    for cat, start, length, name in (("cpu_op", 0, 100, "enqueue"),
                                                    ("kernel", 0, 20, "GEMM"),
                                                    ("kernel", 10, 50, "HCCL_AllReduce"),
                                                    ("gpu_memcpy", 60, 5, "copy"))], synthetic=True)


def self_test():
    report = demo()
    assert report["synthetic"] and report["bottleneck"] == "communication"
    assert report["active_us"] == 65 and report["hotspots"][0]["exclusive_us"] == 40
    assert report["host_active_us"] == 100
    csv_data = "Device_id,Op Name,Task Type,Task Start Time(us),Task Duration(us)\n0,Gemm,AI_CORE,1,2\n"
    assert analyze(list(csv_events(csv_data)))["bottleneck"] == "compute"
    phase = dict(ph="X", cat="cpu_op", pid=1, tid=1, name="prefill", ts=0, dur=10)
    cpu = analyze([phase, dict(phase, name="matmul", dur=8)], indices={"matmul": [0]})["cpu"]
    assert cpu["focus"] == "compute" and cpu["operations"][0]["source_indices"] == [0]
    assert cpu["operations"][0]["share_pct"] == 80 and cpu["phases"][0]["exclusive_us"] == 10
    print("PASS · 流式时间线分类、CSV 单位、主机隔离和独占时间")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("file", type=Path, nargs="?")
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--self-test", action="store_true")
    parser.add_argument("--group", type=int, help="select a device group, numbered from 1")
    parser.add_argument("--source-map", type=Path, help="local engine-map or start JSON for CPU source indices")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        require(not args.source_map or args.file is not None)
        if args.self_test:
            self_test()
            return 0
        if args.demo:
            require(args.group in (None, 1))
            report = demo()
        else:
            indices = source_indices(args.source_map) if args.source_map else None
            report = analyze(*read_profile(args.file), group=args.group, indices=indices)
    except (ValueError, OSError, RecursionError, OverflowError, DecimalException, csv.Error, zlib.error, EOFError):
        print("无法分析。检查文件、源码映射、单位标注、完整事件、分组序号和大小限制。", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print("合成演示" if report["synthetic"] else "本地时间线")
        print("优先核查", report["bottleneck"], report["next_step"])
        if "cpu" in report:
            cpu = report["cpu"]
            for key in ("operation", "phase"):
                for item in cpu[key + "s"]:
                    links = item.get("source_indices")
                    print(f'  CPU {item[key]} 独占 {item["exclusive_us"]} µs  占主机活动 {item["share_pct"]:.2f}%',
                          f'候选源码索引 {links}' if links else "")
        for item in report["groups"]:
            print(f'分组 {item["group"]}  活动 {item["active_us"]} µs  重叠 {item["overlap_us"]} µs')
            for row in item["hotspots"]:
                print(f'  {row["category"]} 独占 {row["exclusive_us"]} µs  占活动 {row["share_pct"]:.2f}%')
        for warning in report["warnings"]:
            print(warning)
    return 0


if __name__ == "__main__":
    sys.exit(main())
