#!/usr/bin/env python3
"""Audit comparable LLM benchmark runs locally. Python 3.10+ standard library.
See references/benchmark.md. Input files are data only. This tool never launches a service.
"""
import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import split_eval
    from .probe import percentile as p95, token_latencies
else:
    import split_eval
    from probe import percentile as p95, token_latencies

median = statistics.median


def require(test, msg):
    if not test:
        raise ValueError(msg)


def strict_json(text):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            require(key not in obj, "duplicate JSON key")
            obj[key] = value
        return obj

    def number(value):
        result = float(value)
        require(math.isfinite(result), "non-finite JSON number")
        return result

    return json.loads(text, object_pairs_hook=unique, parse_float=number, parse_constant=number)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def known(x):
    return isinstance(x, str) and x.strip().lower() not in {"", "?", "-", "todo", "unknown", "待填"}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, separators=(",", ":"),
                                     sort_keys=True, allow_nan=False).encode()).hexdigest()


def verify_client(record, arm, work):
    warnings = work["warnings"]
    client = record.get("client", {})
    timing = client.get("timing_policy", "legacy")
    require(known(timing) and timing == work.setdefault("timing_policy", timing),
            "mixed client timing policies, rerun both arms with the same client")
    if "client" not in record:
        warnings.add("部分记录缺 client，无法核验模型、构建、采样、负载或评分口径，仅供初筛")
        return
    if client.get("build") is None:
        warnings.add("部分记录未提供 --build，构建仅据计划，待核实")
    else:
        require(client["build"] == arm["build"], "client build differs from plan")
    model = client["model_sha"]
    require(known(model), "missing request model")
    work["models"].add(model)
    if "request_model" in arm:
        require(known(arm["request_model"]) and model == hashlib.sha256(arm["request_model"].encode()).hexdigest(),
                "request_model differs from --model")
    if "server_model" in arm:
        require(known(arm["server_model"]), "missing server_model")
        model = hashlib.sha256(arm["server_model"].encode()).hexdigest()
    for row in record["requests"]:
        if row.get("server_model_sha") is None:
            warnings.add("部分请求缺服务端模型名，需对照服务日志")
        else:
            require(row["server_model_sha"] == model, "response model differs, verify server_model")
    gen = client["generation"]
    require(isinstance(gen, dict) and {"temperature","n","ignore_eos","add_special_tokens","stream"} <= gen.keys()
            and gen["ignore_eos"] is (record["mode"] == "replay"), "generation settings inconsistent with mode")
    if "return_token_ids" in gen:
        require(gen["return_token_ids"] is True and all(
            x.get("token_timing") is not None for x in record["requests"]), "missing requested token timing")
    require(known(client["load"]) and finite(client["timeout_s"]) and client["timeout_s"] > 0, "invalid load or timeout")
    score, labels = client["scoring"], client["labels_sha"]
    if score == "none":
        require(labels is None, "unexpected scoring labels")
        if any(x.get("correct") is not None for x in record["requests"]):
            warnings.add("使用外部评分，请核对评分器版本和答案清单")
    else:
        require(record["mode"] == "natural" and known(score) and known(labels)
                and all(type(x.get("correct")) is bool for x in record["requests"]), "incomplete scoring")
    for key in ("generation", "load", "timeout_s", "scoring", "labels_sha"):
        value = digest(client[key])
        require(value == work.setdefault(key, value), "client settings differ: " + key)


def summarize(rows, c, mode, expected):
    require(isinstance(rows, list) and len(rows) == expected, "incomplete question set")
    signature, events, durations, first, gaps = [], [], [], [], []
    visible, longest, whitespace = [], [], set()
    correct, wrong, repeats, cut = set(), set(), set(), set()
    lengths, answers, starts, ends = {}, {}, [], []
    tokens = {}
    for x in rows:
        q = x["id"]
        require(known(q) and x["ok"] is True and not x.get("retried"), "failed or retried request")
        inp, out, cap = (x[k] for k in ("input_tokens", "output_tokens", "target"))
        require(known(x["input_sha"]) and all(type(v) is int and v > 0 for v in (inp, out, cap)),
                "invalid input, target or output count")
        require(out <= cap and x["finish"] in ("length", "stop"), "stop reason or output overflow")
        require(mode != "replay" or out == cap, "replay budget mismatch")
        require(x["finish"] != "length" or out == cap, "length stop before cap")
        require(mode != "natural" or not signature or signature[0][3] == cap,
                "natural runs require one output limit")
        signature.append([q, x["input_sha"], inp, cap])
        start, head, end = (x[k] for k in ("start_ms", "first_ms", "end_ms"))
        require(all(finite(t) for t in (start, head, end)) and 0 <= start <= head <= end and start < end,
                "invalid timestamps")
        require(not starts or start >= starts[-1], "input IDs not in actual start order")
        starts.append(start)
        ends.append(end)
        events += [(start, 1), (end, -1)]
        first.append(head - start)
        durations.append(end - start)
        if x.get("whitespace_only") is True:
            require(x.get("diagnose_whitespace") is True and x.get("require_token_ids") is True
                    and x.get("token_ids_sha256") and x.get("answer_sha256") and x.get("visible_chunks")==0
                    and x.get("first_visible_ms") is None and x.get("max_gap_ms") is None
                    and x.get("correct") is not True,"invalid whitespace evidence")
            whitespace.add(q)
        elif any(k in x for k in ("first_visible_ms","visible_chunks","max_gap_ms")):
            shown, chunks, pause = (x[k] for k in ("first_visible_ms","visible_chunks","max_gap_ms"))
            require(finite(shown) and head<=shown<=end and type(chunks) is int and chunks>=1,
                    "invalid first visible timestamp")
            visible.append(shown-start)
            if chunks>1:
                require(finite(pause) and 0<=pause<=end-shown+1e-6,"invalid maximum visible gap")
                longest.append(pause)
            else:
                require(pause is None,"gap for a single visible chunk")
        second = x["second_ms"]
        if second is not None:
            require(finite(second) and head <= second <= end, "invalid second event")
            gaps.append(second - head)
        lengths[q] = out
        answer = x.get("answer_sha256")
        if answer is not None:
            require(isinstance(answer, str) and re.fullmatch(r"[0-9a-fA-F]{64}", answer),
                    "invalid answer_sha256")
            answers[q] = answer.lower()
        sequence = x.get("token_ids_sha256")
        if sequence is not None:
            require(isinstance(sequence, str) and re.fullmatch(r"[0-9a-fA-F]{64}", sequence),
                    "invalid token_ids_sha256")
            tokens[q] = sequence.lower()
        else:
            require(not x.get("require_token_ids"), "missing token_ids_sha256")
        require(type(x["repeat"]) is bool, "missing repetition check")
        if x["repeat"]:
            repeats.add(q)
        if x["finish"] == "length":
            cut.add(q)
        if mode == "natural" and x.get("correct") is not None:
            require(type(x["correct"]) is bool, "correct must be boolean")
            (correct if x["correct"] else wrong).add(q)
    require(len({item[0] for item in signature}) == expected, "duplicate id")
    active = peak = 0
    events.sort()
    for _, delta in events:
        active += delta
        peak = max(peak, active)
    require(peak == c, f"actual peak {peak} differs from requested concurrency {c}")
    wall = (events[-1][0] - events[0][0]) / 1000
    outputs = sum(lengths.values())
    refill = p95([s - e for s,e in zip(starts[c:], sorted(ends))])
    scored = len(correct) + len(wrong) == expected
    return dict(work=digest(signature), wall_s=wall, output=outputs, tok_s=outputs/wall, qps=expected/wall,
                lengths=lengths, answers=answers, tokens=tokens, whitespace=whitespace,
                avg_inflight=sum(durations)/(wall*1000), refill_p95=refill,
                slow_refill=refill is not None and refill >= median(durations),
                visible_p95=p95(visible) if len(visible)==expected else None, gap_p95=p95(longest),
                gap_n=len(longest), first_p50=median(first), first_p95=p95(first), second_p95=p95(gaps),
                second_n=len(gaps), e2e_p95=p95(durations), repetitions=len(repeats), capped=len(cut),
                accuracy=len(correct)/expected if scored else None, answer_rate=len(correct)/wall if scored else None,
                correct=correct, wrong=wrong, repeated_ids=repeats, capped_ids=cut, **token_latencies(rows))


def read_arm(root, arm, common, work):
    require(known(arm["build"]), "missing build or version")
    require(isinstance(arm["files"], list) and arm["files"], "no run files")
    controls = arm["controls"]
    for key in ("hardware", "model_revision", "precision", "tokenizer", "runtime_policy", "load_policy"):
        require(known(controls[key]), "missing controlled condition: " + key)
    for key in ("tp", "max_running"):
        require(type(controls[key]) is int and controls[key] > 0, "invalid " + key)
    for key in ("quantized", "speculative"):
        require(type(controls[key]) is bool, "invalid " + key)
    require(digest(controls) == digest(common["arms"]["base"]["controls"]),
            "controls differ: separate profiles before comparison")
    result = {}
    for name in arm["files"]:
        path = (root / name).resolve()
        require(path.is_relative_to(root) and path.is_file(), "use an existing local file in the experiment")
        require(path not in work.setdefault("used", set()), "a run file was used twice")
        work["used"].add(path)
        with path.open(encoding="utf-8-sig") as src:
            for line_no, text in enumerate(src, 1):
                try:
                    record = strict_json(text)
                    require(record.get("client", {}).get("load") != "scheduled-arrival-v1"
                            and all("scheduled_ms" not in q for q in record["requests"]),
                            "scheduled arrivals require service_report.py")
                    key = c, n = record["concurrency"], record["round"]
                    require(type(c) is int and type(n) is int and key not in result, "invalid or duplicate round")
                    require(record["mode"] == common["mode"], "natural/replay mixed")
                    stats = summarize(record["requests"], c, common["mode"], common["count"])
                    verify_client(record, arm, work)
                    if common.get("bracket") or work.get("tuning"):
                        t,u=record.get("utc_start_ns"),record.get("utc_end_ns")
                        require(type(t) is int and type(u) is int and 0<t<u and
                                (u-t)/1e9+0.001>=stats["wall_s"],"missing or invalid A-B-A timestamps or trial clock")
                        require(record.get("client",{}).get("build")==arm["build"],"A-B-A needs client build or trial label")
                        if work.get("tuning"):
                            require(record["client"]["scoring"] == "exact-strip-v1" and
                                    all(item.get("server_model_sha") for item in record["requests"]),
                                    "tuning requires exact scoring and response model identity")
                        stats["utc"]=(t,u)
                    if work.get("frozen") is not None:
                        split_eval.check_inputs(record, work["frozen"])
                    require(stats["work"] == work.setdefault("identity", stats["work"]),
                            "input IDs, order or per-question budgets changed")
                    result[key] = stats
                except (ValueError, TypeError, KeyError, AttributeError) as exc:
                    raise ValueError(f"{path.name} line {line_no}: {exc}") from exc
    expected = {(c, t) for c in common["levels"] for t in range(1, common["rounds"]+1)}
    require(set(result) == expected, "missing or extra rounds / concurrency levels")
    return result


def diff(a, b):
    return (b / a - 1) * 100 if a else None


def reverses(values):
    return min(values) < 0 < max(values)


def interaction_effect(t):
    a_off = diff(t["base"], t["candidate"])
    a_on = diff(t["b_only"], t["both"])
    b_off = diff(t["base"], t["b_only"])
    b_on = diff(t["candidate"], t["both"])
    return dict(a_without_b_pct=a_off, a_with_b_pct=a_on, b_without_a_pct=b_off,
                b_with_a_pct=b_on, a_reverses=reverses([a_off, a_on]),
                b_reverses=reverses([b_off, b_on]))


def review_pairs(groups, refs, target, warnings):
    """Compare like-numbered rounds. Pairing does not prove interleaved execution."""
    rates = {k: [row["tok_s"] for row in runs] for k, runs in groups.items()}
    ranges = {k: [min(series), max(series)] for k, series in rates.items()}
    changed, missing = set(), set()
    pairs = []
    for i, (a, b) in enumerate(zip(groups["base"], groups["candidate"])):
        left, right = a["answers"], b["answers"]
        different = {q for q in left.keys() & right.keys() if left[q] != right[q]}
        absent_a = a["lengths"].keys() - left.keys()
        absent_b = b["lengths"].keys() - right.keys()
        changed.update(different)
        missing.update(absent_a, absent_b)
        pair = dict(round=i+1, base_tok_s=a["tok_s"], candidate_tok_s=b["tok_s"],
                    throughput_pct=diff(a["tok_s"], b["tok_s"]),
                    answer_changed_ids=sorted(different), missing_base_ids=sorted(absent_a),
                    missing_candidate_ids=sorted(absent_b))
        if refs:
            fastest = max(rates[k][i] for k in refs)
            pair.update(fastest_refs=[k for k in refs if rates[k][i] == fastest],
                        fastest_ref_tok_s=fastest, vs_fastest_pct=diff(fastest, b["tok_s"]))
            if target is not None:
                required = fastest * (1 + target/100)
                require(finite(required), "target overflow")
                pair.update(required_tok_s=required, met=b["tok_s"] >= required)
        pairs.append(pair)
    if changed:
        warnings.append(f"{len(changed)} 题可见文本摘要变化，核对逐题输出与状态")
    if missing:
        warnings.append(f"{len(missing)} 题有缺失摘要，无法完整核对输出一致性")
    deltas = [p["throughput_pct"] for p in pairs]
    variation = dict(min=min(deltas), median=median(deltas), max=max(deltas),
                     faster=sum(v > 0 for v in deltas), tied=deltas.count(0),
                     slower=sum(v < 0 for v in deltas))
    if reverses(deltas):
        warnings.append("逐轮对基线的吞吐变化有正有负，收益未稳定，需复测")
    if refs and target is None:
        external_deltas = [p["vs_fastest_pct"] for p in pairs]
        if reverses(external_deltas):
            warnings.append("对当轮最快参照的变化有正有负，需复测")
        elif all(v < 0 for v in external_deltas) and median(rates["candidate"]) > max(median(rates[k]) for k in refs):
            warnings.append("候选的吞吐中位数更高，但每轮均慢于当轮最快参照，核查波动来源")
    gate = None
    if refs and target is not None:
        # Preserve the historical ratio of medians independently of per-round checks.
        threshold = max(median(rates[k]) for k in refs) * (1 + target/100)
        candidate = median(rates["candidate"])
        hits = sum(p["met"] for p in pairs)
        gate = dict(kind="median_arithmetic", required_tok_s=threshold,
                    remaining_pct=max(0, diff(candidate, threshold)), met=candidate >= threshold,
                    rounds_met=hits, rounds_total=len(pairs))
        if hits < len(pairs):
            status = "中位数过线，但" if gate["met"] else ""
            warnings.append(f"{status}逐轮对最快外部参照仅 {hits}/{len(pairs)} 轮过线，未证实稳定达标")
    return dict(throughputs=rates, throughput_ranges=ranges, paired_pct=variation,
                paired_by_round=pairs, answer_changed_ids=sorted(changed),
                answer_missing_ids=sorted(missing), target=gate)


def review_tokens(arms, warnings):
    """Compare like-numbered rounds within an optimization, excluding external references."""
    changed, missing, by_round, seen, unstable = set(), set(), [], {}, set()
    for i, runs in enumerate(zip(*arms.values()), 1):
        mismatch, absent = set(), set()
        for q in runs[0]["lengths"]:
            values = {r["tokens"][q] for r in runs if q in r["tokens"]}
            lengths = {r["lengths"][q] for r in runs}
            if len(values)>1 or len(lengths)>1:
                mismatch.add(q)
            if any(q not in r["tokens"] for r in runs):
                absent.add(q)
            if len(values)==1:
                value=next(iter(values))
                if seen.setdefault(q,value)!=value:
                    unstable.add(q)
        changed.update(mismatch)
        missing.update(absent)
        by_round.append(dict(round=i,changed_ids=sorted(mismatch),missing_ids=sorted(absent)))
    if changed:
        warnings.append(f"{len(changed)} 题输出 token 序列或长度不同，文本相同也要逐步复核")
    if missing:
        warnings.append(f"{len(missing)} 题缺少输出 token ID 摘要，不能证明逐 token 一致")
    if unstable:
        warnings.append(f"{len(unstable)} 题输出 token 序列跨轮变化，复核确定性与状态")
    status = "different" if changed else "missing" if missing else "unstable" if unstable else "matched"
    return dict(status=status,arms=list(arms),changed_ids=sorted(changed),missing_ids=sorted(missing),
                unstable_ids=sorted(unstable),by_round=by_round)


def bracket_rows(arms, mode, warnings):
    """Chronological A-B-A. Workload and clocks checked separately from quality."""
    rows = []
    for i, (a, b, z) in enumerate(zip(arms["base"], arms["candidate"], arms["after"]),1):
        require(a["utc"][1] <= b["utc"][0] and b["utc"][1] <= z["utc"][0]
                and (i == 1 or arms["after"][i-2]["utc"][1] <= a["utc"][0]),
                "A-B-A timestamps overlap or are out of order")
        metric = "tok_s" if mode=="replay" else "answer_rate"
        scores = [item[metric] for item in (a,b,z)]
        fields=("answers","tokens","lengths","correct","wrong","repeated_ids","capped_ids")
        changed = [key for key in fields if a[key]!=z[key]]
        missing = any(len(t["answers"])!=len(t["lengths"]) for t in (a,b,z))
        missing_tokens = any(len(t["tokens"])!=len(t["lengths"]) for t in (a,b,z))
        suspect = any(b[k]!=a[k] for k in fields)
        if None in scores:
            decision = "unscored"
        elif changed or missing or suspect:
            decision = "review_outputs"
        elif missing_tokens:
            decision = "unverified_ids"
        elif scores[1] > max(scores[0],scores[2]):
            decision = "above_both"
        elif scores[1] < min(scores[0],scores[2]):
            decision = "below_both"
        else:
            decision = "within_controls"
        tail = [k for k in ("first_p95","second_p95","visible_p95","e2e_p95","gap_p95")
                if all(t[k] is not None for t in (a,b,z)) and b[k]>max(a[k],z[k])]
        rows.append(dict(round=i,metric=metric,before=scores[0],candidate=scores[1],after=scores[2],
                         verdict=decision,control_changed=changed,missing_answers=missing,
                         missing_token_ids=missing_tokens,
                         drift_sensitive=(None if None in scores else
                             abs(scores[2]-scores[0])>0 and
                             abs(scores[2]-scores[0])>=abs(scores[1]-max(scores[0],scores[2]))),
                         candidate_output_review=suspect,tail_above_both=tail,
                         control_change_pct=diff(scores[0],scores[2]) if None not in scores else None,
                         conservative_pct=diff(max(scores[0],scores[2]),scores[1]) if None not in scores else None))
    if any(x["conservative_pct"] is not None and x["conservative_pct"]<=0 for x in rows):
        warnings.append("至少一轮未超过两侧较快的基线，不确认为稳定收益")
    if any(x["verdict"] in ("unverified_ids","review_outputs","unscored") for x in rows):
        warnings.append("证据缺失或输出有异，速度排序不能证明交付质量")
    for x in rows:
        if x["tail_above_both"]:
            warnings.append(f'第{x["round"]}轮延迟超过前后两个对照，复核 '+", ".join(x["tail_above_both"]))
    return rows


def bracket_summary(rows, warnings):
    changes=[abs(t["control_change_pct"]) for t in rows if t["control_change_pct"] is not None]
    gains=[t["conservative_pct"] for t in rows if t["conservative_pct"] is not None]
    sensitive=[t["round"] for t in rows if t["drift_sensitive"]]
    if sensitive:
        warnings.append("前后基线差值达到或超过候选与较快基线的差值，复测第"
                        + "、".join(map(str,sensitive))+"轮")
    return dict(median_conservative_pct=median(gains) if len(gains)==len(rows) else None,
                max_abs_control_change_pct=max(changes) if len(changes)==len(rows) else None,
                drift_sensitive_rounds=sensitive)


def check_windows(runs):
    windows=sorted(x["utc"] for group in runs.values() for x in group.values())
    require(all(i[1]<=j[0] for i,j in zip(windows,windows[1:])), "A-B-A requires isolated runs")


def evaluate(path, frozen=None, *, target_pct=None, trial_data=None):
    plan = strict_json(path.read_text(encoding="utf-8-sig"))
    require(plan["mode"] in ("natural", "replay"), "mode must be natural or replay")
    require(all(type(plan[k]) is int and plan[k] >= 1 for k in ("rounds", "count")), "invalid sample size")
    levels = plan["levels"]
    require(isinstance(levels, list) and levels and all(type(c) is int and 0 < c <= plan["count"] for c in levels)
            and len(levels) == len(set(levels)), "invalid levels")
    # Older templates prefilled a percentage. Never inherit it from a saved plan.
    target = target_pct
    require(target is None or (finite(target) and target >= 0), "invalid target")
    arms = plan["arms"]
    require(isinstance(arms, dict) and {"base", "candidate"} <= set(arms), "base and candidate required")
    require(arms["base"]["build"] != arms["candidate"]["build"], "identical build labels")
    require(known(plan["variable"]), "specify the single intended change or label a stack comparison")
    bracket=plan.get("bracket",False)
    require(type(bracket) is bool,"bracket must be true or false")
    if bracket:
        require(set(arms)=={"base","candidate","after"} and not plan.get("interaction") and target is None,
                "A-B-A requires exactly base, candidate and after")
        require({k:v for k,v in arms["base"].items() if k!="files"}==
                {k:v for k,v in arms["after"].items() if k!="files"},"after must restore the same baseline")
    paired = plan.get("interaction", False)
    require(type(paired) is bool, "interaction must be true or false")
    if paired:
        require(plan["mode"] == "replay", "interaction requires replay")
        require(set(arms) == {"base", "candidate", "b_only", "both"}, "expected four interaction arms")
        require(len({a["build"] for a in arms.values()}) == 4, "distinct build labels required")
    else:
        require(not ({"b_only", "both"} & set(arms)), "reserved labels require interaction=true")
    work = {"warnings": set(), "models": set(), "frozen": frozen, "tuning": trial_data is not None}
    runs = {label: read_arm(path.parent.resolve(), arm, plan, work) for label, arm in arms.items()}
    compilers = [arm.get("compiler",arm["controls"].get("compiler")) for arm in arms.values()]
    if not all(map(known,compilers)):
        work["warnings"].add("部分组缺编译器或编译参数记录，复核实际构建及上游高性能基线")
    elif len(set(compilers))>1:
        work["warnings"].add("编译记录不同，属于整套配置对照，不能把收益单独归给代码改动")
    require(len(work["models"]) <= 1 or all("request_model" in arm for arm in arms.values()),
            "request models differ, verify and declare request_model for each arm")
    if bracket:
        check_windows(runs)
    refs = [] if paired or bracket else sorted(set(arms) - {"base", "candidate"})
    if target is not None:
        require(plan["mode"] == "replay" and refs,
                "--target-pct requires equal-length replay with an external comparator")
    items = []
    for c in levels:
        def group(k):
            return [runs[k][c, t] for t in range(1, plan["rounds"] + 1)]
        def values(k, m):
            return [one[m] for one in group(k)]
        def med(k, m):
            series = values(k, m)
            return None if None in series else median(series)
        metrics = ("tok_s", "qps", "output", "wall_s", "first_p50", "first_p95", "second_p95",
                   "second_n", "e2e_p95", "answer_rate", "accuracy", "repetitions", "capped",
                   "avg_inflight", "refill_p95", "visible_p95", "gap_p95", "gap_n",
                   "id_ttft_p95_ms", "client_tpot_p95_ms", "id_ttft_n", "client_tpot_n",
                   "bundled_first_n", "prompt_ids_verified_n")
        data = {k:{m:med(k,m) for m in metrics} for k in arms}
        a, b = data["base"], data["candidate"]
        warnings = sorted(work["warnings"])
        blanks={k:sorted(set().union(*values(k,"whitespace"))) for k in arms}
        repeated_by_arm={k:sorted(set().union(*values(k,"repeated_ids"))) for k in arms}
        if any(repeated_by_arm.values()):
            warnings.append("发现疑似重复输出。即使两侧都重复也要单独复核有效内容，不自动判错")
        capped_arms={k:sum(values(k,"capped")) for k in arms} if plan["mode"]=="natural" else {}
        for k,total in capped_arms.items():
            count=plan["rounds"]*plan["count"]
            if total==count:
                warnings.append(f"{k} 所有 {total} 条都触顶，未观察到自然停止。分开复核输出预算和终止规则，不能推断完整回答耗时")
        if any(blanks.values()):
            warnings.append("存在纯空白续写，只能分析工作量。不可作为有效回答，缺失可见首段，不据此通过服务验收。")
        for k in arms:
            if any(values(k, "slow_refill")):
                warnings.append(f"{k} 补位间隔 P95 达到单题耗时中位数，检查客户端负载")
        if plan["count"]<20:
            warnings.append("每轮少于 20 个请求，最近秩 P95 为该轮最大值。分项指标还受有效样本数影响")
        if plan["rounds"] < 3:
            warnings.append("少于三轮，仅作初筛")
        if max(values("base","tok_s")) >= min(values("candidate","tok_s")) and \
           max(values("candidate","tok_s")) >= min(values("base","tok_s")):
            warnings.append("两组吞吐范围重叠")
        if b["tok_s"] < a["tok_s"]:
            warnings.append("吞吐回退")
        for key, label in (("first_p95","首段"), ("second_p95","第一至第二段间隔"), ("e2e_p95","全程")):
            if a[key] is None or b[key] is None:
                warnings.append(label + "样本不足")
            elif b[key] > a[key]:
                warnings.append(label + " P95 增加")
        if a["visible_p95"] is None or b["visible_p95"] is None:
            warnings.append("缺首个可见文字时间，不能用非空首段证明体验提升")
        elif b["visible_p95"]>a["visible_p95"]:
            warnings.append("首个可见文字等待 P95 增加")
        if a["gap_n"]!=b["gap_n"]:
            warnings.append("最长停顿的覆盖数不同")
        if a["gap_p95"] is not None and b["gap_p95"] is not None and b["gap_p95"]>a["gap_p95"]:
            warnings.append("最长可见停顿 P95 增加")
        if a["second_n"] != b["second_n"]:
            warnings.append("第二段覆盖数不同")
        coverage = values("base","client_tpot_n") + values("candidate","client_tpot_n")
        if any(coverage) and min(coverage) < plan["count"]:
            warnings.append("客户端 TPOT 只覆盖部分请求，先核对样本、分块和输出长度")
        if any(any(values(k,"bundled_first_n")) for k in arms):
            warnings.append("首包合并了多个 ID，客户端 TPOT 已排除整个首包")
        lost, gained, repeated, cut, changed = set(), set(), set(), set(), set()
        changes = []
        if plan["mode"] == "natural":
            for turn, (left,right) in enumerate(zip(group("base"),group("candidate")), 1):
                before, after = left["lengths"], right["lengths"]
                delta = {q:[n,after[q]] for q,n in before.items() if n != after[q]}
                changed.update(delta)
                detail = dict(round=turn, output_changes=delta)
                for key, ids, total in (
                    ("lost_ids", left["correct"] & right["wrong"], lost),
                    ("gained_ids", left["wrong"] & right["correct"], gained),
                    ("new_repeat_ids", right["repeated_ids"] - left["repeated_ids"], repeated),
                    ("new_cap_ids", right["capped_ids"] - left["capped_ids"], cut),
                ):
                    detail[key] = sorted(ids)
                    total.update(ids)
                changes.append(detail)
            if a["answer_rate"] is None or b["answer_rate"] is None:
                warnings.append("评分不全，质量未验证")
            elif b["answer_rate"] < a["answer_rate"]:
                warnings.append("每秒答对数下降")
            if lost: warnings.append(f"原对变错 {len(lost)} 题")
            if gained: warnings.append(f"原错变对 {len(gained)} 题")
            if repeated: warnings.append(f"新增疑似重复 {len(repeated)} 题")
            if cut: warnings.append(f"新增触顶 {len(cut)} 题")
            if changed: warnings.append(f"{len(changed)} 题生成量不同，需等长回放")
        effect = None
        if paired:
            effect = interaction_effect({k:v["tok_s"] for k,v in data.items()})
            for key, name in (("a_reverses", "A"), ("b_reverses", "B")):
                if effect[key]:
                    warnings.append(name + " 的实测收益随另一开关变号，复测后再选组合")
            for x,y in (("b_only","both"), ("base","b_only"), ("candidate","both")):
                v,w = values(x,"tok_s"),values(y,"tok_s")
                if max(min(v),min(w)) <= min(max(v),max(w)):
                    warnings.append(f"{x} 和 {y} 吞吐范围重叠")
                if data[y]["e2e_p95"] > data[x]["e2e_p95"]:
                    warnings.append(f"{x} 到 {y} 全程 P95 增加")
        comparisons = {k: diff(data[k]["tok_s"], b["tok_s"]) for k in refs}
        pairs = review_pairs({k: group(k) for k in arms}, refs,
                             target if plan["mode"] == "replay" else None, warnings)
        internal={k:group(k) for k in arms if k not in refs}
        tokens=review_tokens(internal,warnings)
        bracketed=bracket_rows(internal,plan["mode"],warnings) if bracket else None
        summary=bracket_summary(bracketed,warnings) if bracket else None
        output_verified=(tokens["status"]=="matched" and not pairs["answer_changed_ids"]
                         and not pairs["answer_missing_ids"] and all(
                             run["answers"]==internal["base"][i]["answers"]
                             for batch in internal.values() for i,run in enumerate(batch)))
        stop_changed={k:sorted(set().union(*(t["capped_ids"] ^ internal["base"][i]["capped_ids"]
                         for i,t in enumerate(g)))) for k,g in internal.items()}
        if any(stop_changed.values()):
            warnings.append("相同长度也要核对停止原因，内部构建之间出现停止标记差异")
            output_verified=False
        if pairs["target"] is not None:
            pairs["target"]["output_verified"]=output_verified
            pairs["target"]["met_with_output_evidence"]=pairs["target"]["met"] and output_verified and not any(blanks.values())
        items.append(dict(concurrency=c, metrics=data, bracket=bracketed, **pairs,
                          bracket_summary=summary, whitespace_ids=blanks, repeated_ids_by_arm=repeated_by_arm, stop_changed_ids=stop_changed, capped_total=capped_arms, token_evidence=tokens, output_verified=output_verified,
                          load_by_round={k:[{m:r[m] for m in ("avg_inflight", "refill_p95", "id_ttft_n",
                                         "client_tpot_n", "bundled_first_n", "prompt_ids_verified_n")}
                                         for r in group(k)] for k in arms},
                          throughput_pct=diff(a["tok_s"],b["tok_s"]), qps_pct=diff(a["qps"],b["qps"]),
                          vs_refs_pct=comparisons, review=warnings, interaction=effect,
                          changes_by_round=changes, output_changed_ids=sorted(changed),
                          lost_ids=sorted(lost), gained_ids=sorted(gained),
                          new_repeat_ids=sorted(repeated), new_cap_ids=sorted(cut)))
    crossovers = []
    if reverses([i["throughput_pct"] for i in items]):
        crossovers.append("A" if paired else "候选")
    if paired and reverses([i["interaction"]["a_with_b_pct"] for i in items]):
        crossovers.append("B 开启时的 A")
    if trial_data is not None:
        trial_data.update(runs=runs, plan=plan,
                          settings={k:work.get(k) for k in ("generation","timing_policy","labels_sha",
                                                            "load","timeout_s","scoring")})
    return dict(holdout_sha256=split_eval.digest(frozen) if frozen is not None else None,
                scope="closed_loop_comparison_only", crossovers=crossovers, mode=plan["mode"],
                workload=work["identity"], target_pct=target, rounds=plan["rounds"],
                ignored_legacy_target="target_pct" in plan,
                builds={k:v["build"] for k,v in arms.items()}, variable=plan["variable"], results=items)


def render_pairs(report):
    rows = report["results"]
    print()
    print('| 并发 | 基线范围 | 候选范围 | 配对变化 最小/中位/最大 | 快/平/慢轮数 | 文本变化/缺失题数 | 输出 token ID |')
    print('|---:|---:|---:|---:|---:|---:|---|')
    states={"different":"不同","missing":"缺证据","matched":"一致","unstable":"跨轮变化"}
    for row in rows:
        spans = ["–".join(f"{v:.2f}" for v in row["throughput_ranges"][k])
                 for k in ("base", "candidate")]
        stats = row["paired_pct"]
        delta = "/".join(f"{stats[k]:+.2f}%" for k in ("min", "median", "max"))
        print(f'| {row["concurrency"]} | {spans[0]} | {spans[1]} | {delta} | '
              f'{stats["faster"]}/{stats["tied"]}/{stats["slower"]} | '
              f'{len(row["answer_changed_ids"])}/{len(row["answer_missing_ids"])} | '
              f'{states[row["token_evidence"]["status"]]} |')
    print()
    external = bool(rows[0]["vs_refs_pct"])
    gated = rows[0]["target"] is not None
    extra = (" 最快外部 | 对最快变化 |" if external else "") + (" 当轮门槛 | 过线 |" if gated else "")
    print("| 并发 | 轮 | 基线 | 候选 | 对基线变化 |" + extra)
    print("|" + "---:|" * (5 + 2*external + 2*gated))
    for row in rows:
        for p in row["paired_by_round"]:
            extra = ""
            if external:
                extra = f' {p["fastest_ref_tok_s"]:.2f} | {p["vs_fastest_pct"]:+.2f}% |'
            if gated:
                hit = "是" if p["met"] else "否"
                extra += f' {p["required_tok_s"]:.2f} | {hit} |'
            print(f'| {row["concurrency"]} | {p["round"]} | {p["base_tok_s"]:.2f} | '
                  f'{p["candidate_tok_s"]:.2f} | {p["throughput_pct"]:+.2f}% |{extra}')
    print()
    if rows[0].get("bracket"):
        print("下表按同一客户端时钟检查 A→B→A。等长看输出 token/s，自然看每秒答对数。")
        print("| 并发 | 轮 | 前基线 | 候选 | 后基线 | 判断 |")
        print("|---:|---:|---:|---:|---:|---|")
        labels={"above_both":"高于两侧","below_both":"低于两侧","within_controls":"基线波动内",
                "review_outputs":"复核输出","unscored":"缺少评分","unverified_ids":"缺 ID 证据"}
        for row in rows:
            for q in row["bracket"]:
                values=" | ".join("—" if q[k] is None else f'{q[k]:.3f}' for k in ("before","candidate","after"))
                print(f'| {row["concurrency"]} | {q["round"]} | {values} | {labels[q["verdict"]]} |')
        for row in rows:
            summary = row["bracket_summary"]
            def pct(k):
                val=summary[k]
                return "未定义" if val is None else f"{val:.2f}%"
            print(f'- 并发 {row["concurrency"]}，相对每轮较快基线的变化中位数为 '
                  f'{pct("median_conservative_pct")}，前后基线最大绝对变化为 '
                  f'{pct("max_abs_control_change_pct")}。')
        print("时序检查不能证明机器状态一致。另查运行时、缓存和延迟。")
    else:
        print("按轮号配对，需另查实际执行顺序。用 --json 查看逐轮摘要变化与缺失的题号。")


def render(report):
    print(f'{report["mode"]} · {report["rounds"]} 轮 · 吞吐为输出 token/s，延迟为毫秒')
    gated = report["target_pct"] is not None
    if report.get("ignored_legacy_target"):
        print("旧计划中的百分比已忽略。如需核对本次明确指定的要求，请用 --target-pct。")
    if gated:
        print(f'本次指定的外部吞吐提升要求为 {report["target_pct"]:g}%。')
        print("过线仅指吞吐算术比较。输出一致性、任务质量需单独验证。")
    suffix = " 外部中位数目标还需 | 逐轮过线 |" if gated else ""
    print('| 并发 | 平均在途 前/后 | 基线 | 候选 | 吞吐变化 | QPS变化 | 首段 P95 前/后 | 全程 P95 前/后 |'+suffix)
    print("|" + "---:|" * (10 if gated else 8))
    for row in report["results"]:
        a,b=(row['metrics'][k] for k in ("base","candidate"))
        tail = ""
        if gated:
            gate = row["target"]
            tail = f' {gate["remaining_pct"]:.2f}% | {gate["rounds_met"]}/{report["rounds"]} |'
        print(f'| {row["concurrency"]} | {a["avg_inflight"]:.2f}/{b["avg_inflight"]:.2f} | '
              f'{a["tok_s"]:.2f} | {b["tok_s"]:.2f} | '
              f'{row["throughput_pct"]:+.2f}% | {row["qps_pct"]:+.2f}% | '
              f'{a["first_p95"]:.1f}/{b["first_p95"]:.1f} | {a["e2e_p95"]:.1f}/{b["e2e_p95"]:.1f} |{tail}')
    if report["holdout_sha256"]:
        print("已与冻结验收清单核对。历史使用情况需独立确认。")
    for row in report["results"]:
        a,b=(row["metrics"][k] for k in ("base","candidate"))
        def show(key):
            return "/".join("—" if v is None else f"{v:.1f}" for v in (a[key],b[key]))
        if a["id_ttft_n"] or b["id_ttft_n"]:
            print(f'- 并发 {row["concurrency"]}，首个输出 ID 等待 P95 前后为 {show("id_ttft_p95_ms")} ms，'
                  f'客户端 TPOT P95 为 {show("client_tpot_p95_ms")} ms/token，'
                  f'TPOT 样本数中位数为 {a["client_tpot_n"]}/{b["client_tpot_n"]}，'
                  f'核实输入 ID 的请求数中位数为 {a["prompt_ids_verified_n"]}/{b["prompt_ids_verified_n"]}。')
        if any(item["visible_p95"] is not None for item in (a,b)):
            print(f'- 并发 {row["concurrency"]}，首段可见文字 P95 前后为 {show("visible_p95")} ms，'
                  f'最长停顿 P95 为 {show("gap_p95")} ms，间隔样本数中位数为 {show("gap_n")}。')
    render_pairs(report)
    if report["mode"] == "natural":
        print()
        print('| 并发 | 正确率 前/后 | 每秒答对 前/后 | 原对变错 | 原错变对 | 长度变化题数 |')
        print('|---:|---:|---:|---:|---:|---:|')
        for row in report["results"]:
            def pair(key, spec):
                vals = [row["metrics"][arm][key] for arm in ("base", "candidate")]
                return "/".join(format(v, spec) if v is not None else "—" for v in vals)
            complete = all(row["metrics"][k]["accuracy"] is not None for k in ("base", "candidate"))
            counts = [len(row[k]) if complete else "—" for k in ("lost_ids","gained_ids")]
            print(f'| {row["concurrency"]} | {pair("accuracy", ".1%")} | {pair("answer_rate", ".2f")} | '
                  f'{counts[0]} | {counts[1]} | {len(row["output_changed_ids"])} |')
    if report["results"][0]["interaction"]:
        print()
        print('| 并发 | 只开 B | 同开 A+B | A 单独收益 | 已开 B 再开 A | B 单独收益 | 已开 A 再开 B |')
        print('|---:|---:|---:|---:|---:|---:|---:|')
        for row in report["results"]:
            e, m = row["interaction"], row["metrics"]
            print(f'| {row["concurrency"]} | {m["b_only"]["tok_s"]:.2f} | {m["both"]["tok_s"]:.2f} | '
                  f'{e["a_without_b_pct"]:+.2f}% | {e["a_with_b_pct"]:+.2f}% | '
                  f'{e["b_without_a_pct"]:+.2f}% | {e["b_with_a_pct"]:+.2f}% |')
    for condition in report["crossovers"]:
        print(f'- {condition} 的吞吐变化在不同并发下方向相反，分档复核')
    for row in report["results"]:
        if row["review"]: print(f'- {row["concurrency"]} 并发复核：'+'，'.join(row["review"]))
    if report["mode"] == "natural": print('自然输出用于服务体验。请结合答题、重复、截断与实际输出量解读。')
    else: print('回放只衡量等工作量性能。质量需要单独验证。')
    print('结果仅适用于这组固定并发测试。上线前还需验证服务负载与质量。')


def demo(root, mode="replay", paired=False):
    conditions = dict(hardware="simulated", model_revision="toy-v1",precision="BF16",
                      tokenizer="toy-v1",runtime_policy="uncached",load_policy="refill-v1",
                      tp=1,max_running=2,quantized=False,speculative=False)
    plan = dict(variable="synthetic test", mode=mode, count=4, levels=[2], rounds=3, arms={})
    cases = (("base",100), ("candidate",80), ("ref",110))
    if paired:
        plan["interaction"] = True
        cases = (("base",100),("candidate",115),("b_only",120),("both",114))
    for label, ms in cases:
        name=label+".jsonl"
        plan["arms"][label]=dict(build=label+"-synthetic",controls=conditions,files=[name])
        client=dict(model_sha=hashlib.sha256(b"toy").hexdigest(), build=label+"-synthetic",
                    generation=dict(temperature=0,n=1,ignore_eos=mode=="replay",add_special_tokens=False,stream=True),
                    load="continuous-refill-v1", timeout_s=600,
                    scoring="exact-strip-v1" if mode=="natural" else "none",
                    labels_sha=digest(["ok"]*4) if mode=="natural" else None)
        with (root/name).open("w") as f:
            for r in (1,2,3):
                req=[]
                for i in range(4):
                    step=8000/ms + (r-2)*0.05 if paired else ms+r
                    t=(i//2)*step
                    row=dict(id=str(i),input_sha=digest([i]),input_tokens=1,target=4,
                             output_tokens=4,ok=True,finish="length",start_ms=t,first_ms=t+10,
                             second_ms=t+20,end_ms=t+step,repeat=False,server_model_sha=client["model_sha"])
                    row["answer_sha256"] = hashlib.sha256(b"ok").hexdigest()
                    row["token_ids_sha256"] = digest([1,2,3,4])
                    if mode=="natural":
                        row.update(correct=True,finish="stop")
                        if label=="candidate" and i==0:
                            row.update(correct=False,finish="length",repeat=True,
                                       token_ids_sha256=digest([5,6,7,8]),
                                       answer_sha256=hashlib.sha256(b"x"*32).hexdigest())
                    req.append(row)
                f.write(json.dumps(dict(mode=mode,concurrency=2,round=r,client=client,requests=req))+"\n")
    p=root/"plan.json"
    p.write_text(json.dumps(plan,indent=2),encoding="utf8")
    return p


def template():
    arms={}
    for role in ("base","candidate"):
        controls=dict(hardware="TODO",model_revision="TODO",precision="BF16",tp=1,
                      tokenizer="TODO",runtime_policy="TODO",load_policy="TODO",max_running=1,
                      quantized=False,speculative=False)
        arms[role] = dict(build="TODO",controls=controls,files=[role+".jsonl"])
    return dict(variable="TODO",mode="replay",count=4,levels=[1],rounds=3,arms=arms)


def test_pairs(root):
    def series(*values):
        return [dict(tok_s=v, answers={}, lengths={}) for v in values]

    groups = dict(base=series(80, 80, 80), candidate=series(135, 135, 135),
                  x=series(175, 100, 100), y=series(100, 175, 100), z=series(100, 100, 175))
    warnings = []
    ungated = review_pairs(groups, ["x", "y", "z"], None, warnings)
    require(ungated["target"] is None and all(p["vs_fastest_pct"] < 0 and "met" not in p
            for p in ungated["paired_by_round"]) and any("每轮均慢于" in w for w in warnings),
            "rotating comparators without a threshold")
    warnings = []
    result = review_pairs(groups, ["x", "y", "z"], 12.5, warnings)
    gate = result["target"]
    require(gate["met"] and gate["rounds_met"] == 0 and any("0/3" in w for w in warnings)
            and [p["fastest_refs"] for p in result["paired_by_round"]] == [["x"], ["y"], ["z"]]
            and all(p["vs_fastest_pct"] < 0 for p in result["paired_by_round"]), "rotating fastest ref")
    groups["base"] = series(80, 135, 150)
    result = review_pairs(groups, [], None, [])
    stats = result["paired_pct"]
    require(stats["faster"] == stats["slower"] == stats["tied"] == 1 and stats["median"] == 0
            and result["throughput_ranges"]["base"] == [80, 150], "paired spread")

    path = demo(root, "natural")
    for name in ("base", "candidate"):
        data = root / (name + ".jsonl")
        runs = [strict_json(line) for line in data.read_text().splitlines()]
        for run in runs:
            swapped = name == "candidate" and run["round"] == 2
            for i, q in enumerate(run["requests"]):
                text = ("ABDC" if swapped else "ABCD")[i]
                q.update(correct=i < 2, repeat=False, finish="stop",
                         answer_sha256=hashlib.sha256(text.encode()).hexdigest())
        if name == "candidate":
            runs[0]["requests"][0].pop("answer_sha256")
        data.write_text("".join(json.dumps(run)+"\n" for run in runs))
    row = evaluate(path)["results"][0]
    require(not row["lost_ids"] and not row["output_changed_ids"]
            and row["answer_changed_ids"] == ["2", "3"] and row["answer_missing_ids"] == ["0"]
            and row["paired_by_round"][0]["missing_candidate_ids"] == ["0"]
            and row["paired_by_round"][1]["answer_changed_ids"] == ["2", "3"]
            and not row["paired_by_round"][2]["answer_changed_ids"], "same-score answer swap")


def expect_rejected(path, expect):
    try:
        evaluate(path)
    except ValueError as exc:
        require(expect in str(exc), "unexpected rejection: "+str(exc))
    else:
        raise ValueError("guard failed: "+expect)


def bracket_demo(root, mode="replay"):
    path=demo(root,mode)
    plan=strict_json(path.read_text())
    plan["bracket"]=True
    arms=plan["arms"]
    del arms["ref"]
    arms["after"]=dict(arms["base"],files=["after.jsonl"])
    for i,k in enumerate(("base","candidate","after")):
        src=root/("base.jsonl" if k=="after" else k+".jsonl")
        rows=[strict_json(x) for x in src.read_text().splitlines()]
        for n,r in enumerate(rows):
            t=(n*3+i+1)*10**9
            r.update(utc_start_ns=t,utc_end_ns=t+400000000)
        (root/(k+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))
    path.write_text(json.dumps(plan))
    return path


def test_bracket(root):
    path=bracket_demo(root)
    row=evaluate(path)["results"][0]
    require(not row["vs_refs_pct"] and all(r["verdict"]=="above_both" for r in row["bracket"]), "after as reference")
    after=root/"after.jsonl"
    original=after.read_text()
    data=[strict_json(s) for s in original.splitlines()]
    def update():
        after.write_text("".join(json.dumps(r)+"\n" for r in data))
    for q in data[0]["requests"]:
        for field in ("start_ms","first_ms","second_ms","end_ms"):
            q[field]*=.65
    update()
    drift=evaluate(path)["results"][0]
    require(drift["bracket"][0]["verdict"]=="within_controls" and
            drift["bracket_summary"]["drift_sensitive_rounds"]==[1] and
            drift["bracket_summary"]["median_conservative_pct"]>0,"missed drift")
    data[0]["requests"][0]["answer_sha256"]="0"*64
    update()
    require(evaluate(path)["results"][0]["bracket"][0]["control_changed"]==["answers"],"control mismatch")
    data[0]["utc_start_ns"]=1999999999
    update()
    expect_rejected(path,"isolated")
    del data[0]["utc_start_ns"]
    update()
    expect_rejected(path,"timestamps")
    natural=evaluate(bracket_demo(root,"natural"))["results"][0]["bracket"]
    require(natural[0]["metric"]=="answer_rate" and natural[0]["verdict"]=="review_outputs","quality")


def test_token_evidence(root):
    """Equal decoded text is insufficient, even when the two sequences are the same length."""
    for bracket in (True,False):
        plan=bracket_demo(root) if bracket else demo(root)
        def compare():
            return evaluate(plan,target_pct=None if bracket else 0)["results"][0]
        for name in (["base","candidate","after"] if bracket else ["base","candidate","ref"]):
            path=root/(name+".jsonl")
            data=[strict_json(line) for line in path.read_text().splitlines()]
            for r in data:
                r["requests"][0].update(output_tokens=2,target=2,
                     token_ids_sha256=digest([100,255]),answer_sha256=hashlib.sha256(b"the").hexdigest())
            path.write_text("".join(json.dumps(r)+"\n" for r in data))
        row=compare()
        require(row["token_evidence"]["status"]=="matched" and row["output_verified"],"positive IDs")
        path=root/"candidate.jsonl"
        data=[strict_json(line) for line in path.read_text().splitlines()]
        for status,value in (("missing",None),("different",digest([373,85]))):
            data[1]["requests"][0]["token_ids_sha256"]=value
            path.write_text("".join(json.dumps(r)+"\n" for r in data))
            row=compare()
            require(not row["answer_changed_ids"] and not row["output_verified"] and
                    row["token_evidence"]["status"]==status,"token evidence "+status)
            if bracket:
                require(row["bracket"][1]["verdict"]!="above_both","unverified IDs passed A-B-A")
            else:
                require(not row["target"]["met_with_output_evidence"],"unverified IDs passed normal")


def self_test():
    # A diagnostic sample may carry measured work but no visible answer.
    record=dict(id="line",ok=True,input_tokens=3,output_tokens=2,target=2,input_sha="abc",finish="length",
                start_ms=0,first_ms=1,second_ms=2,end_ms=3,first_visible_ms=None,max_gap_ms=None,
                visible_chunks=0,token_ids_sha256=digest([198,198]),answer_sha256=digest("blank"),
                whitespace_only=True,diagnose_whitespace=True,require_token_ids=True,repeat=False)
    a=summarize([record],1,"replay",1)
    require(a["whitespace"]=={"line"} and a["visible_p95"] is None,"missing blank classification")
    for field in ("diagnose_whitespace","token_ids_sha256","require_token_ids"):
        try:summarize([dict(record,**{field:None})],1,"replay",1)
        except ValueError:pass
        else:raise ValueError("accepted missing diagnostic evidence")
    arms={k:[dict(a,utc=(2*i,2*i+1),second_p95=2 if i==1 else 1)]
          for i,k in enumerate(("base","candidate","after"))}
    require(bracket_rows(arms,"replay",[])[0]["tail_above_both"]==["second_p95"],"missed second P95")
    with TemporaryDirectory() as td:
        test_bracket(Path(td))
        test_token_evidence(Path(td))
    with TemporaryDirectory() as folder:
        root=Path(folder)
        r=evaluate(demo(root))["results"][0]
        require(abs(r["throughput_pct"]-(102/82-1)*100)<1e-8, "throughput calculation")
        require("target_pct" not in template() and r["target"] is None and
                all("met" not in p and "vs_fastest_pct" in p for p in r["paired_by_round"]),
                "unrestricted comparison")
        path=root/"plan.json"
        old=strict_json(path.read_text())
        old["target_pct"]=55
        path.write_text(json.dumps(old))
        legacy=evaluate(path)
        require(legacy["ignored_legacy_target"] and legacy["target_pct"] is None and
                legacy["results"][0]["target"] is None, "legacy template leaked a threshold")
        explicit=evaluate(path,target_pct=12.5)["results"][0]["target"]
        require(explicit["met"] and explicit["remaining_pct"]==0,"explicit target")
        require(not evaluate(path,target_pct=60)["results"][0]["target"]["met"],"explicit miss")
        require(evaluate(path,target_pct=0)["results"][0]["target"] is not None,"zero is explicit")
        frozen=[dict(id=str(i),prompt_token_ids=[i],target=4) for i in range(4)]
        require(evaluate(root/"plan.json",frozen)["holdout_sha256"]==split_eval.digest(frozen),"frozen replay")
        for mistaken in (frozen[::-1],[dict(frozen[0],target=2),*frozen[1:]]):
            try:
                evaluate(root/"plan.json",mistaken)
            except ValueError:
                continue
            raise ValueError("accepted changed replay data")
        probe_rows=json.loads((root/"base.jsonl").read_text().splitlines()[0])["requests"]
        for x in probe_rows:
            x.update(first_visible_ms=x["start_ms"]+20,visible_chunks=2,max_gap_ms=50)
        probe_stats=summarize(probe_rows,2,"replay",4)
        require(probe_stats["visible_p95"]==20 and probe_stats["gap_p95"]==50,"visible timing")
        path=demo(root,"natural")
        natural=evaluate(path)["results"][0]
        require(natural["target"] is None and natural["lost_ids"]==["0"] and
                natural["new_repeat_ids"]==["0"], "quality guard")
        require(natural["metrics"]["candidate"]["accuracy"]==.75 and
                natural["metrics"]["candidate"]["avg_inflight"]==2, "quality and load")
        plan=json.loads(path.read_text())
        for name, arm in plan["arms"].items():
            data=root/arm["files"][0]
            runs=[json.loads(line) for line in data.read_text().splitlines()]
            alias="alias" if name=="candidate" else "toy"
            arm["request_model"]=alias
            for run in runs:
                model=hashlib.sha256(alias.encode()).hexdigest()
                run["client"]["model_sha"]=model
                for req in run["requests"]:
                    req["server_model_sha"]=model
            runs[1]["requests"][1 if name=="base" else 2]["output_tokens"]=2
            if name=="base":
                runs[1]["requests"][1]["correct"]=False
            if name=="ref":
                runs[0].pop("client")
                runs[1]["client"]["build"]=None
            data.write_text("".join(json.dumps(x)+chr(10) for x in runs))
        path.write_text(json.dumps(plan))
        row=evaluate(path)["results"][0]
        require(row["gained_ids"]==["1"] and row["output_changed_ids"]==["1","2"] and
                row["changes_by_round"][1]["output_changes"]=={"1":[2,4],"2":[4,2]}, "equal-total swap")
        require(any("缺 client" in w for w in row["review"]) and any("--build" in w for w in row["review"]),
                "missing metadata")
        rows=runs[0]["requests"]
        for req in rows[2:]:
            for key in ("start_ms","first_ms","second_ms","end_ms"):
                req[key]+=500
        load=summarize(rows,2,"natural",4)
        require(load["avg_inflight"]<1 and load["refill_p95"]==500 and load["slow_refill"], "idle slots")
        combo = evaluate(demo(root,paired=True))["results"][0]
        effect = combo["interaction"]
        require(effect["a_reverses"] and abs(effect["a_with_b_pct"]+5)<1e-8 and
                abs(effect["a_without_b_pct"]-15)<1e-8 and combo["target"] is None, "interaction")
        inverse = interaction_effect(dict(base=100,candidate=90,b_only=120,both=132))
        require(inverse["a_reverses"] and inverse["a_with_b_pct"] > 0, "inverse interaction")
        require(reverses([3, -2, 0]) and not reverses([1, 0, 2]), "crossovers")
        test_pairs(root)
        for file, key in (("plan.json", "controls"), ("candidate.jsonl", "requests")):
            path = demo(root)
            data = root / file
            prefix = json.dumps(key) + ":"
            data.write_text(data.read_text().replace(prefix, prefix+" null, "+prefix, 1))
            expect_rejected(path, "duplicate JSON key")
        cases=[
            ("scheduled arrivals",lambda a,x:x[0]["client"].update(load="scheduled-arrival-v1")),
            ("scheduled arrivals",lambda a,x:x[1]["requests"][1].update(scheduled_ms=0)),
            ("answer_sha256",lambda a,x:x[1]["requests"][2].update(answer_sha256="bad")),
            ("token_ids_sha256",lambda a,x:x[1]["requests"][2].update(token_ids_sha256="bad")),
            ("token_ids_sha256",lambda a,x:x[1]["requests"][2].update(token_ids_sha256=None,
                                                                      require_token_ids=True)),
            ("non-finite JSON",lambda a,x:a.update(extra=math.nan)),
            ("non-finite JSON",lambda a,x:x[0]["client"].update(extra=math.inf)),
            ("non-finite JSON",lambda a,x:x[0]["requests"][0].update(extra=-math.inf)),
            ("controls differ",lambda a,x:a["arms"]["candidate"]["controls"].update(max_running=4)),
            ("budget",lambda a,x:x[0]["requests"][0].update(output_tokens=2)),
            ("input IDs",lambda a,x:x[0]["requests"].reverse()),
            ("peak",lambda a,x:x[0].update(concurrency=1)),
            ("failed",lambda a,x:x[1]["requests"][0].update(ok=False)),
            ("mixed",lambda a,x:x[0].update(mode="natural")),
            ("missing",lambda a,x:x.pop()),
            ("duplicate id",lambda a,x:x[0]["requests"][0].update(id="1")),
            ("identical build",lambda a,x:a["arms"]["candidate"].update(build=a["arms"]["base"]["build"])),
            ("twice",lambda a,x:a["arms"]["candidate"].update(files=["base.jsonl"])),
            ("start order",lambda a,x:x[0]["requests"][0].update(start_ms=1)),
            ("client build",lambda a,x:x[0]["client"].update(build="other")),
            ("generation",lambda a,x:x[0]["client"]["generation"].update(temperature=1)),
            ("scoring",lambda a,x:x[0]["client"].update(scoring="exact-strip-v1")),
            ("request_model",lambda a,x:a["arms"]["candidate"].update(request_model="other")),
            ("response model",lambda a,x:x[1]["requests"][1].update(server_model_sha=digest(0))),
            ("request models",lambda a,x:x[0]["client"].update(model_sha=digest(1))),
            ("labels_sha",lambda a,x:x[0]["client"].update(labels_sha=digest(2))),
        ]
        for expect,alter in cases:
            path=demo(root,"natural" if expect=="labels_sha" else "replay")
            plan=json.loads(path.read_text())
            data=root/"candidate.jsonl"
            runs=[json.loads(line) for line in data.read_text().splitlines()]
            alter(plan,runs)
            if expect=="request models":
                for req in runs[0]["requests"]:
                    req["server_model_sha"]=digest(1)
            path.write_text(json.dumps(plan))
            data.write_text("".join(json.dumps(x)+chr(10) for x in runs))
            expect_rejected(path, expect)
    print("PASS · 合成对照、邻接基线与时序检查")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("plan", nargs="?",type=Path)
    choice.add_argument("--demo",action="store_true")
    choice.add_argument("--demo-interaction",action="store_true")
    choice.add_argument("--demo-bracket",action="store_true")
    choice.add_argument("--template-bracket",action="store_true")
    choice.add_argument("--template",action="store_true")
    choice.add_argument("--self-test",action="store_true")
    parser.add_argument("--json",action="store_true")
    parser.add_argument("--target-pct",type=float, help="optional requirement for this invocation only")
    parser.add_argument("--data",type=Path)
    parser.add_argument("--manifest",type=Path)
    opts=parser.parse_args()
    if opts.target_pct is not None and not opts.plan:
        parser.error("--target-pct 仅用于指定实测计划")
    if bool(opts.data)!=bool(opts.manifest) or (opts.data and not opts.plan):
        parser.error("--data 与 --manifest 须配合实测计划使用")
    try:
        if opts.self_test:
            self_test()
            return
        if opts.template or opts.template_bracket:
            sample=template()
            if opts.template_bracket:
                sample["bracket"]=True
                sample["arms"]["after"]=dict(sample["arms"]["base"])
                for key,arm in sample["arms"].items():
                    arm["build"]="trial-v1" if key=="candidate" else "baseline-v1"
                    arm["files"]=[f"{key}-c{level}-r{n}.jsonl" for level in sample["levels"]
                                  for n in range(1,sample["rounds"]+1)]
            print(json.dumps(sample,ensure_ascii=False,indent=2))
            return
        if opts.demo or opts.demo_interaction or opts.demo_bracket:
            with TemporaryDirectory() as td:
                result=evaluate(bracket_demo(Path(td)) if opts.demo_bracket else demo(Path(td),paired=opts.demo_interaction))
                result["synthetic"]=True
                if not opts.json: print("演示数据，未运行推理服务。")
        else:
            frozen=split_eval.frozen_inputs(opts.data,opts.manifest) if opts.data else None
            result=evaluate(opts.plan, frozen, target_pct=opts.target_pct)
        if opts.json: print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
        else: render(result)
    except (OSError,KeyError,TypeError,ValueError,AttributeError,OverflowError,RecursionError) as exc:
        parser.error(f"无法直接比较：{exc}")


if __name__=="__main__":
    main()
