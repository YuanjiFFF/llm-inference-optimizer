#!/usr/bin/env python3
"""Offline overlap estimates for Chrome JSON X events. Input ts and dur are microseconds.
Use one aligned capture per file, omitting warm-up and annotations when possible.
Only fixed categories and aggregate durations are returned. No kernel names or arguments.
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from inspect_model import read

MAX_BYTES = 24 * 1024 * 1024
MAX_EVENTS = 150_000
MAX_GROUPS = 256
HOST = {"cpu_op", "cpu", "host", "cuda_runtime", "cuda_driver", "hip_runtime", "runtime",
        "npu_runtime", "acl_api", "cann_api", "python_function", "python"}
DEVICE = {"kernel", "compute", "device", "gpu_kernel", "npu_kernel", "cuda_kernel",
          "xpu_kernel", "aicore", "ai_core", "aivector", "ai_cpu", "aicpu", "gpu", "npu"}
COPY = {"gpu_memcpy", "gpu_memset", "memcpy", "memset", "copy", "sdma", "dma", "h2d", "d2h"}
COMM = {"communication", "collective", "comm", "hccl", "nccl", "rccl", "mccl"}
FAMILIES = (
    ("communication", r"nccl|hccl|rccl|mccl|all_?(reduce|gather|to_?all)|reduce_?scatter|broadcast"),
    ("transfer", r"memcpy|memset|sdma"),
    ("attention", r"flash_?att|attention|fmha|paged_?att|flash_?decod"),
    ("state", r"delta_?rule|gated_?delta|selective_?scan|conv1d|gdn|causal_?conv"),
    ("matrix", r"gem[mv]|mat_?mul|cublas|batchmatmul"),
    ("normalization", r"layer_?norm|rms_?norm|softmax"),
    ("routing", r"moe_?(route|sort|dispatch)|top_?k|permute"),
    ("elementwise", r"elementwise|silu|gelu|swiglu|rotary"),
)
COMPUTE = {x[0] for x in FAMILIES[2:]} | {"other_compute"}
RULES = [(fam, re.compile(pattern)) for fam, pattern in FAMILIES]
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]{1,3})?")


class InputError(ValueError):
    pass


def ticks(value):
    """Round once to nanoseconds. Avoid subtracting large floating epoch timestamps."""
    if type(value) not in (int, float, Decimal, str):
        raise InputError("时间必须是微秒数值。")
    raw = str(value).strip()
    if len(raw) > 48 or not NUMBER.fullmatch(raw):
        raise InputError("时间字段无效。")
    d = Decimal(raw)
    if not d.is_finite() or abs(d) >= Decimal("1e19"):
        raise InputError("时间数值越界。")
    return int((d * 1000).to_integral_value())


def load(path):
    def unique(items):
        data = dict(items)
        if len(data) != len(items):
            raise InputError("JSON 含有重复键。")
        return data

    def invalid(_):
        raise InputError("JSON 含有无效数值。")

    try:
        trace = json.loads(read(path, MAX_BYTES), object_pairs_hook=unique,
                           parse_float=Decimal, parse_constant=invalid)
    except InputError:
        raise
    except (OSError, ValueError, RecursionError, InvalidOperation, OverflowError):
        raise InputError("请提供不超过 24 MiB 的普通 Chrome JSON 文件，过大时先导出短稳态片段。") from None
    if isinstance(trace, dict):
        trace = trace.get("traceEvents")
    if not isinstance(trace, list) or not 0 < len(trace) <= MAX_EVENTS:
        raise InputError("需要顶层数组或 traceEvents 数组，最多 150000 个事件。")
    return trace


def key_text(s):
    return s[:128].strip().lower().replace(" ", "_") if isinstance(s, str) else ""


def category(event, args, hardware_pid):
    # Host wrappers can carry collective names. They never count as device work.
    cat = key_text(event.get("cat"))
    if cat in HOST:
        return "host"
    if cat in {"user_annotation", "gpu_user_annotation", "annotation", "nvtx"}:
        return None
    task = key_text(args.get("Task Type", args.get("task_type")))
    if cat in COMM or task in COMM:
        return "communication"
    if cat in COPY or task in COPY:
        return "transfer"
    if cat not in DEVICE and task not in DEVICE and not hardware_pid:
        return None
    name = event.get("name", "")
    name = name[:2048].lower() if isinstance(name, str) else ""
    for family, rule in RULES:
        if rule.search(name):
            return family
    if cat == "compute" or task == "compute":
        return "other_compute"
    return "unknown_device"


def field(event, args, names):
    """Preserve group separation without publishing user-provided text."""
    values = set()
    for source in (event, args):
        for name in names:
            if name not in source or source[name] is None:
                continue
            val = source[name]
            if type(val) not in (int, str) or not 0 < len(str(val)) <= 128:
                raise InputError("设备或进程标识无效。")
            values.add(str(val))
    if len(values) > 1:
        raise InputError("同一事件含有互相冲突的设备或进程标识。")
    return next(iter(values), None)


def public_number(value):
    return int(value) if value and re.fullmatch(r"[0-9]{1,5}", value) else None


def host_coverage(intervals):
    """Prefix integral of host-interval union. Any track, never a causal attribution."""
    spans = []
    for start, end in sorted(intervals):
        if spans and start <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([start, end])
    starts, prefix = [], [0]
    for start, end in spans:
        starts.append(start)
        prefix.append(prefix[-1] + end - start)

    def covered_before(t):
        i = bisect_right(starts, t) - 1
        if i < 0:
            return 0
        return prefix[i] + min(spans[i][1], t) - starts[i]
    return covered_before


def us(t):
    return t / 1000


def summarize(intervals, window, covered, top):
    # Sweep per stream group. Multiple overlapping instances of one class count once.
    edges, counts = [], Counter()
    for start, end, cls in intervals:
        counts[cls] += 1
        edges.extend(((start, 1, cls), (end, -1, cls)))
    edges.sort()
    lo, hi = window or (edges[0][0], edges[-1][0])
    live, union, alone = Counter(), Counter(), Counter()
    gap = longest = touches_host = multi = overlap = gap_count = 0
    last = lo
    edges.append((hi, 0, ""))
    for t, delta, cls in edges:
        length = t - last
        if length > 0:
            if not live:
                gap += length
                gap_count += 1
                longest = max(longest, length)
                touches_host += covered(t) - covered(last)
            else:
                for kind in live:
                    union[kind] += length
                if len(live) == 1:
                    alone[next(iter(live))] += length
                else:
                    multi += length
                if "communication" in live and not COMPUTE.isdisjoint(live):
                    overlap += length
            last = t
        if delta:
            live[cls] += delta
            if not live[cls]:
                del live[cls]
    span = hi - lo
    exclusive = sum(alone.values())
    if live or exclusive + multi + gap != span:
        raise RuntimeError("时间分区校验失败。")
    order = sorted(counts, key=lambda k: (-alone[k], -union[k], k))
    ranking = [dict(family=k, events=counts[k], union_us=us(union[k]), exclusive_us=us(alone[k]))
               for k in order[:top]]
    first = order[0]
    if gap > max(alone[first], multi):
        advice = "先查事件覆盖范围，再将设备空白与主机提交、同步和批次等待对齐。"
    elif multi >= alone[first]:
        advice = "多类事件重合较多，先查流依赖、异步等待和融合算子归类。"
    elif first == "communication":
        advice = "对齐各 rank 进入集合通信的时间，分开排查负载不均、同步与传输。"
    elif first == "transfer":
        advice = "核实拷贝方向、数据量和依赖，验证缓存复用及异步拷贝。"
    elif first == "unknown_device":
        advice = "先在本地核对未知设备事件与原始算子映射，暂不归因。"
    else:
        advice = "核对独占时间最大的算子族、真实形状与调用频次，再取热点的带宽和计算计数器。"
    return dict(span_us=us(span), device_union_us=us(span-gap), exclusive_sum_us=us(exclusive),
                multi_family_us=us(multi), gap_us=us(gap), gap_count=gap_count, largest_gap_us=us(longest),
                gap_touching_any_host_us=us(touches_host), communication_union_us=us(union["communication"]),
                communication_with_compute_us=us(overlap),
                communication_without_known_compute_us=us(union["communication"]-overlap),
                communication_alone_us=us(alone["communication"]), families=ranking,
                omitted_families=len(order)-len(ranking), investigate=advice)


def analyze(events, window_us=None, top=6):
    if not 1 <= top <= 20:
        raise InputError("--top 范围为 1 到 20。")
    window = tuple(map(ticks, window_us)) if window_us else None
    if window and window[0] >= window[1]:
        raise InputError("窗口终点必须大于起点。")
    groups, hosts, stats, hardware = defaultdict(list), [], Counter(), set()
    for event in events:
        if not isinstance(event, dict) or event.get("ph") != "M" or event.get("name") != "process_name":
            continue
        args = event.get("args")
        if isinstance(args, dict) and key_text(args.get("name")).startswith("ascend_hardware"):
            pid = field(event, {}, ("pid",))
            if pid is not None:
                hardware.add(pid)
    for event in events:
        if not isinstance(event, dict):
            stats["invalid"] += 1
            continue
        if event.get("ph") != "X":
            stats["non_x"] += 1
            continue
        args = event.get("args") or {}
        try:
            if not isinstance(args, dict):
                raise InputError("无效参数。")
            start, duration = ticks(event.get("ts")), ticks(event.get("dur"))
            pid = field(event, {}, ("pid",))
            if duration <= 0:
                raise InputError("持续时间过短或无效。")
            end = start + duration
            if window:
                start, end = max(start, window[0]), min(end, window[1])
                if start >= end:
                    stats["outside_window"] += 1
                    continue
            kind = category(event, args, pid in hardware)
            if not kind:
                stats["unclassified_x"] += 1
                continue
            if kind == "host":
                hosts.append((start, end))
                stats["host"] += 1
                continue
            device = field(event, args, ("Device Id", "Device ID", "device", "device_id", "deviceId"))
            rank = field(event, args, ("rank", "Rank", "Rank Id", "rank_id", "global_rank"))
        except (InputError, InvalidOperation, OverflowError):
            stats["invalid"] += 1
            continue
        groups[pid, device, rank].append((start, end, kind))
        if len(groups) > MAX_GROUPS:
            raise InputError("设备分组过多，请按进程或卡导出。")
        stats["device"] += 1
        if kind == "unknown_device":
            stats["unknown_device_subset"] += 1
    if not groups:
        raise InputError("窗口内未识别到有效设备事件。检查 X、ts、dur、cat 和 Task Type，不能据此判定设备空闲。")
    covered, result, pids = host_coverage(hosts), [], {}
    for index, ((pid, dev, rank), rows) in enumerate(groups.items(), 1):
        result.append(dict(group=index, pid_alias=pids.setdefault(pid, len(pids)+1) if pid else None,
                           device=public_number(dev), rank=public_number(rank), events=len(rows),
                           **summarize(rows, window, covered, top)))
    return dict(scope="explicit_window" if window else "first_to_last_device_event_per_group",
                input_events=len(events), counts=dict(stats), groups=result,
                notes=["按进程、设备和 rank 分组，流内外取并集。缺标签可能合并或拆散轨道，数字为空时需核对。各组不能相加。",
                       "只读 Chrome JSON 的 X 事件，ts 与 dur 按微秒，取整至纳秒。按名称启发式归类，未知和融合算子需回查。",
                       "exclusive_us 是该组仅此类事件出现的时间。设备并集等于所有独占时段加多类重叠时段。各类并集不可相加。",
                       "通信未覆盖已识别计算的时段也可能含拷贝和未知算子。主机覆盖取文件内任意主机轨的并集。",
                       "空白只表示缺少已识别设备事件。时间交叠无法证明依赖、关键路径或可节省耗时。先按阶段和稳态切片，再做无剖析对照。"])


def self_test():
    def event(name, ts, dur, cat="kernel", pid=5, **args):
        return dict(ph="X", pid=pid, cat=cat, ts=ts, dur=dur, name=name, args=dict(device=0, **args))
    rows = [event("secret_gemm", 0, 10), event("gemm", 1, 3), event("ncclAllReduce", 5, 10),
            event("dma", 8, 4, "gpu_memcpy"), event("flash_attn", 20, 10),
            event("NCCL_secret", 17, 6, "cpu_op", pid=17), event("secret", 18, 2, "cuda_runtime"),
            event("blank", 15, 5, "user_annotation"), event("bad", False, 1)]
    result = analyze(rows)
    g = result["groups"][0]
    assert g["span_us"] == 30 and g["gap_us"] == 5 and g["gap_touching_any_host_us"] == 3
    assert g["multi_family_us"] == 7 and g["exclusive_sum_us"] == 18
    assert g["communication_alone_us"] == 3 and g["communication_with_compute_us"] == 5
    assert g["communication_without_known_compute_us"] == 5 and "secret" not in json.dumps(result)
    assert result["counts"]["invalid"] == 1 and result["counts"]["unclassified_x"] == 1
    w = analyze(rows, [8, 19], top=1)["groups"][0]
    assert w["span_us"] == 11 and w["gap_us"] == 4 and w["communication_with_compute_us"] == 2
    assert len(w["families"]) == 1 and w["families"][0]["family"] == "communication"
    extra = [dict(ph="M", name="process_name", pid=9, args={"name":"Ascend Hardware"}),
             dict(ph="X", name="HCCL_All_Reduce", ts="1000000000000000.003", dur="0.002",
                  pid=9, args={"Device Id":0}),
             dict(ph="X", name="MatMul", ts="1000000000000000.004", dur="0.002",
                  pid=9, args={"Device Id":0, "Task Type":"AI_CORE"}),
             event("gemm", 1, 9, rank=1), event("gemm", 1, 9, rank=2),
             dict(ph="X", name="MatMul", ts=1, dur=9, pid=5, args={"Device Id":1,"Task Type":"AI_CORE"})]
    out = analyze(rows+extra)["groups"]
    assert len(out) == 5 and out[1]["communication_with_compute_us"] == 0.001
    with TemporaryDirectory() as d:
        f = Path(d)/"short.json"
        for data in (rows, {"traceEvents": rows, "displayTimeUnit":"ns"}):
            f.write_text(json.dumps(data), encoding="utf-8")
            assert analyze(load(f)) == result
        for bad in ('{"traceEvents":[]}', '[{"ts":1,"ts":2}]', '[{"ph":"X","ts":NaN}]', '[]'):
            f.write_text(bad, encoding="utf-8")
            try:
                load(f)
            except InputError:
                continue
            raise AssertionError("malformed input accepted")
    print("PASS · 时间线并集、嵌套与重叠、跨卡隔离、主机空白、窗口裁剪、精度及去标识")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--trace", type=Path, help="Chrome JSON 数组或 traceEvents，至多 24 MiB 和 150000 个事件")
    mode.add_argument("--self-test", action="store_true")
    parser.add_argument("--window-us", nargs=2, metavar=("START", "END"), help="按文件内 ts 裁剪，单位微秒")
    parser.add_argument("--top", type=int, default=6, help="按独占时间列出每组前几类，默认 6")
    args = parser.parse_args()
    try:
        if args.self_test:
            self_test()
        else:
            report = analyze(load(args.trace), args.window_us, args.top)
            print(json.dumps(report, ensure_ascii=False, indent=2))
    except InputError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
