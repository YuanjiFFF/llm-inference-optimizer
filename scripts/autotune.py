#!/usr/bin/env python3
"""Budgeted, resumable one-change experiments. Local decisions never deploy a service."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile

SCHEMA = "autotune-v1"
FOCUS = {"compute", "communication", "memory", "prefill", "decode", "attention", "host", "unknown"}
GOALS = {"tok_s", "correct_per_s", "e2e_p95_ms"}
LIMITS = {"e2e_p95_ms", "peak_mib", "first_p95_ms"}
MAX_BYTES = 8 * 1024 * 1024


def need(ok, why):
    if not ok:
        raise ValueError(why)


def unique(pairs):
    result = dict(pairs)
    need(len(result) == len(pairs), "duplicate field")
    return result


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def sha(value):
    return hashlib.sha256(encode(value)).hexdigest()


def decode(raw):
    need(len(raw) <= MAX_BYTES, "file too large")
    obj = json.loads(raw, object_pairs_hook=unique)
    need(isinstance(obj, dict), "expected a JSON object")
    encode(obj)
    return obj


def load(path):
    with path.open("rb") as f:
        return decode(f.read(MAX_BYTES + 1))


def number(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def label(x):
    return isinstance(x, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,95}", x)


def template():
    return dict(context=dict(model="model-rev1", engine="engine-rev1", hardware="device-tp1",
                             precision="bf16", workload="mixed-c8-rev1"),
                goal="tok_s", budget=6, repeats=3, limits={},
                space=dict(prefill_chunk=dict(focus="prefill", values=[512, 1024, 2048]),
                           graph_batch=dict(focus="decode", values=[8, 16, 32]),
                           prefetch=dict(focus="memory", values=[False, True])))


def validate(plan):
    need(set(plan) == set(template()), "use the --template fields exactly")
    ctx = plan["context"]
    need(isinstance(ctx, dict) and set(ctx) == set(template()["context"]) and
         all(label(x) for x in ctx.values()), "pin model, engine, hardware, precision and workload aliases")
    need(plan["goal"] in GOALS, "unknown goal")
    for k, lo, hi in (("repeats", 2, 30), ("budget", 1, 128)):
        need(type(plan[k]) is int and lo <= plan[k] <= hi, f"{k} must be in {lo}..{hi}")
    limits = plan["limits"]
    need(isinstance(limits, dict) and limits.keys() <= LIMITS and all(map(number, limits.values())),
         "limits must be positive e2e_p95_ms, first_p95_ms or peak_mib")
    space = plan["space"]
    need(isinstance(space, dict) and 1 <= len(space) <= 32, "supply 1..32 dimensions")
    for name, spec in space.items():
        need(re.fullmatch(r"[a-z][a-z0-9_]{0,39}", name) and
             not re.search(r"quant|dtype|precision|speculat|weight|model|prompt|seed|sampling|output|temperature|eos", name),
             "only reversible performance knobs belong in space")
        need(set(spec) == {"focus", "values"} and spec["focus"] in FOCUS, "invalid dimension")
        choices = spec["values"]
        need(type(choices) is list and 2 <= len(choices) <= 32 and
             all(type(v) is type(choices[0]) and (type(v) is bool or
                 (type(v) is int and 0 <= v < 2**53) or label(v)) for v in choices)
             and len(set(choices)) == len(choices), "expected distinct homogeneous integer, bool or enum values")


def profile_hint(report):
    need(report.get("schema") == "profile-trace-v1" and report.get("synthetic") is False
         and report["bottleneck"] in FOCUS, "use a measured profile-trace report")
    return dict(focus=report["bottleneck"], source=sha(report))


def starting(plan):
    return {k: spec["values"][0] for k, spec in plan["space"].items()}


def pick(plan, best, history, focus):
    """Coordinate search. Changes are relative to the retained config, never the last failed trial."""
    seen = {sha(starting(plan))} | {sha(t["candidate"]) for t in history}
    last = history[-1] if history else None
    if last and last["decision"] == "retry":
        return last["changed"], last["candidate"], "repeat_mixed_pairs"
    options = []
    for key, spec in sorted(plan["space"].items()):
        past = [t for t in history if t["changed"] == key]
        matched = focus != "unknown" and focus == spec["focus"]
        wins = [t["gain_pct"] for t in past if t["decision"] == "keep"]
        # Try an untested dimension before repeating failed ones. Learn only within this plan.
        confidence = (1 + len(wins)) / (2 + len(past))
        rank = (2 if matched else 0) + confidence + (0.25 if not past else 0)
        if wins:
            rank += min(0.5, statistics.median(wins) / 100)
        vals = spec["values"]
        for i, v in enumerate(vals):
            candidate = {**best, key: v}
            if sha(candidate) in seen:
                continue
            reason = "profile_" + focus if matched else ("explore" if not past else "history")
            options.append(((-rank, abs(i - vals.index(best[key])), key, i), key, candidate, reason))
    if options:
        return min(options)[1:]
    return None


def propose(plan, best, history, hint):
    if len(history) >= plan["budget"]:
        return None
    focus = hint["focus"] if hint else "unknown"
    choice = pick(plan, best, history, focus)
    if choice is None:
        return None
    key, candidate, why = choice
    request = dict(trial=len(history)+1, context=plan["context"], goal=plan["goal"], limits=plan["limits"],
                   base=best, candidate=candidate, changed=key, reason=why,
                   order=["AB" if (i + len(history)) % 2 == 0 else "BA" for i in range(plan["repeats"])])
    request["ticket"] = sha([SCHEMA, plan, request, hint, [t["proof"] for t in history]])
    return request


def metric(row, plan):
    need(set(row) <= {"workload_sha256", "output_sha256", "count", "correct", "failures"} | GOALS | LIMITS,
         "unexpected measurement field")
    for name in ("workload_sha256", "output_sha256"):
        need(isinstance(row[name], str) and re.fullmatch("[0-9a-f]{64}", row[name]), "missing evidence digest")
    for name in ("count", "correct", "failures"):
        need(type(row[name]) is int and row[name] >= 0, "invalid sample count")
    need(row["count"] > 0 and row["correct"] + row["failures"] <= row["count"], "inconsistent counts")
    for name in (GOALS | LIMITS) & set(row):
        need(number(row[name]) or type(row[name]) in (int, float) and row[name] == 0,
             "invalid metric " + name)
    return (row["workload_sha256"], row["count"], row["output_sha256"], row["correct"])


def decide(plan, request, reply, reference):
    need(set(reply) == {"ticket", "state_ok", "restored", "pairs"}, "unexpected or synthetic trial envelope")
    need(reply["ticket"] == request["ticket"], "stale trial ticket")
    need(reply.get("restored") is True, "restore not confirmed, inspect the isolated runner before resuming")
    need(type(reply["state_ok"]) is bool, "state verification must be explicit")
    reasons = set()
    if not reply["state_ok"]:
        reasons.add("state_mismatch")
    pairs = reply.get("pairs")
    if pairs == [] and reasons:
        return "rollback", sorted(reasons), [], reference
    need(type(pairs) is list and len(pairs) == plan["repeats"], "incomplete paired evidence")
    gains = []
    for pair, order in zip(pairs, request["order"]):
        need(set(pair) == {"order", "base", "candidate"}, "unexpected pair field")
        need(pair["order"] == order, "execution order differs from ticket")
        a, b = pair["base"], pair["candidate"]
        before, after = metric(a, plan), metric(b, plan)
        need(not a["failures"] and before == (reference or before), "baseline failed or drifted")
        reference = before
        need(before[:2] == after[:2], "workload changed")
        if before != after:
            reasons.add("quality_or_output_changed")
        if b["failures"]:
            reasons.add("request_failure")
        for name in {plan["goal"], *plan["limits"]}:
            need(number(a[name]), "missing or nonpositive baseline metric " + name)
        if b["failures"] or (plan["goal"] == "correct_per_s" and not b["correct"]):
            reasons.add("unusable_candidate")
            continue
        for name in {plan["goal"], *plan["limits"]}:
            need(number(b[name]), "missing or nonpositive metric " + name)
        for name, limit in plan["limits"].items():
            if b[name] > limit:
                reasons.add("limit_" + name)
        left, right = a[plan["goal"]], b[plan["goal"]]
        gain = (right - left) / left * (100 if plan["goal"] != "e2e_p95_ms" else -100)
        need(math.isfinite(gain), "invalid percentage")
        gains.append(gain)
    if reasons:
        return "rollback", sorted(reasons), gains if len(gains) == len(pairs) else [], reference
    if min(gains) > 0:
        return "keep", ["every_pair_improved"], gains, reference
    if max(gains) > 0 and request["reason"] != "repeat_mixed_pairs" and request["trial"] < plan["budget"]:
        return "retry", ["mixed_pairs"], gains, reference
    return "rollback", ["mixed_pairs" if max(gains) > 0 else "no_gain"], gains, reference


def replay(plan, events, hint=None, synthetic=False):
    validate(plan)
    need(type(events) is list and len(events) <= plan["budget"], "invalid history length")
    best, history, reference = starting(plan), [], None
    previous = None
    for event in events:
        context = event["hint"]
        req = propose(plan, best, history, context)
        need(req is not None, "event after search completed")
        reply = event["reply"]
        decision, reasons, gains, reference = decide(plan, req, reply, reference)
        if decision == "keep":
            best = req["candidate"]
        previous = None if decision == "keep" else context
        history.append(dict(trial=req["trial"], changed=req["changed"], candidate=req["candidate"],
                            base=req["base"], reason=req["reason"], decision=decision, reasons=reasons,
                            gains_pct=gains, gain_pct=statistics.median(gains) if gains else None,
                            retained=best, proof=sha(event)))
    hint = hint or previous
    trial = propose(plan, best, history, hint)
    return dict(schema=SCHEMA, synthetic=synthetic, goal=plan["goal"], budget=plan["budget"],
                plan_sha256=sha(plan), retained=best, history=history, next_trial=trial,
                status="measure" if trial else "independent_validation_required",
                stop_reason=None if trial else ("budget" if len(events) == plan["budget"] else "neighborhood_exhausted"),
                release_authorized=False), hint

def from_comparison(path, req):
    """Revalidate raw logs without trusting a hand-edited summary."""
    if __package__:
        from . import compare
    else:
        import compare
    data = {}
    report = compare.evaluate(path, trial_data=data)
    cfg = data["plan"]
    need(not cfg.get("synthetic") and not report.get("holdout_sha256") and cfg["mode"] == "natural"
         and cfg["variable"] == req["changed"] and len(cfg["levels"]) == 1
         and cfg["rounds"] == len(req["order"]), "use a matching single-load natural trial")
    need(report["builds"] == {"base":"a-" + req["ticket"], "candidate":"b-" + req["ticket"]},
         "use the ticket build labels on both clients")
    controls = cfg["arms"]["base"]["controls"]
    ctx = req["context"]
    need(controls["hardware"] == ctx["hardware"] and controls["model_revision"] == ctx["model"]
         and controls["precision"].lower() == ctx["precision"].lower(), "context mismatch")
    need("peak_mib" not in req["limits"], "a memory budget needs a device-aware adapter")
    level = cfg["levels"][0]
    fingerprint = sha([report["workload"], controls, level, data["settings"]])
    pairs, end = [], 0
    for i, order in enumerate(req["order"], 1):
        pair = {"order":order}
        for symbol in order:
            name = {"A":"base", "B":"candidate"}[symbol]
            row = data["runs"][name][level, i]
            start, finish = row["utc"]
            need(start >= end, "unexpected order or overlapping trials")
            end = finish
            need(len(row["tokens"]) == len(row["answers"]) == cfg["count"] and
                 row["accuracy"] is not None, "missing output or scoring evidence")
            unsafe = bool(row["repetitions"] or row["whitespace"] or row["capped"])
            if name == "base":
                need(not unsafe, "baseline contains a repeat, whitespace-only answer or truncation")
            sig = sha([row["answers"], row["tokens"], row["lengths"], sorted(row["correct"]), unsafe])
            values = dict(workload_sha256=fingerprint, output_sha256=sig, failures=0,
                          count=cfg["count"], correct=len(row["correct"]), tok_s=row["tok_s"],
                          correct_per_s=row["answer_rate"], e2e_p95_ms=row["e2e_p95"])
            if row["visible_p95"] is not None:
                values["first_p95_ms"] = row["visible_p95"]
            pair[name] = values
        pairs.append(pair)
    return dict(ticket=req["ticket"], restored=True, state_ok=True, pairs=pairs)


def cpu_lab():
    """Use real local CPU timings and cache traces with the bundled synthetic weights."""
    import check_trace
    import lab
    import time
    with tempfile.TemporaryDirectory() as temp:
        weights, _, _ = lab.fixture(Path(temp).resolve())
    plan = template()
    plan.update(space={"cache":dict(focus="memory", values=["reference","stale","cached"])},
                budget=3, repeats=4)
    plan["context"].update(model="tide-tiny", engine="brook", hardware="cpu", precision="f32", workload="toy3")
    ref_trace = []
    lab.run(weights, "reference", ref_trace)
    answers = lab.run(weights, "reference")

    def measure(config):
        start = time.perf_counter()
        for _ in range(5):
            out = lab.run(weights, config["cache"])
        duration = (time.perf_counter()-start) / 5
        return dict(workload_sha256=sha(lab.JOBS), output_sha256=sha(out), count=len(answers),
                    correct=sum(out[k] == v for k,v in answers.items()), failures=0,
                    tok_s=lab.STEPS * len(answers) / duration)

    events = []
    while True:
        result, _ = replay(plan, events, synthetic=True)
        req = result["next_trial"]
        if not req:
            result["scope"] = "measured_cpu_synthetic_weights"
            result["pairs"] = [e["reply"]["pairs"] for e in events]
            return result
        mode = req["candidate"]["cache"]
        trace = []
        lab.run(weights, mode, trace)
        ok = not check_trace.compare(ref_trace, trace)["failed"] and lab.run(weights, mode, jobs=lab.JOBS[::-1]) == answers
        pairs = []
        if ok:
            for order in req["order"]:
                pair = {"order":order}
                for letter in order:
                    arm = {"A":"base","B":"candidate"}[letter]
                    pair[arm] = measure(req[arm])
                pairs.append(pair)
        events.append(dict(hint=None, reply=dict(ticket=req["ticket"], state_ok=ok, restored=True, pairs=pairs)))


def synth(req):
    """Deliberately exhibit a quality failure, a mixed result, and a retained change."""
    step = req["trial"]
    pairs = []
    for i, order in enumerate(req["order"]):
        before = dict(workload_sha256=sha("fixture"), output_sha256=sha("answers"),
                      tok_s=100, e2e_p95_ms=50, count=8, correct=7, failures=0)
        speed = {1:115, 2:150, 3:(98 if i == 1 else 105), 4:99, 5:109}.get(step, 94)
        after = dict(before, tok_s=speed)
        if step == 2:
            after.update(output_sha256=sha("changed"), correct=6)
        pairs.append(dict(order=order, base=before, candidate=after))
    return dict(ticket=req["ticket"], state_ok=True, restored=True, pairs=pairs)


def demo():
    plan, events = template(), []
    hint = dict(focus="prefill", source="synthetic")
    while True:
        report, used = replay(plan, events, hint, synthetic=True)
        if not report["next_trial"]:
            return report
        events.append(dict(hint=used, reply=synth(report["next_trial"])))
        hint = None


def read_state(path, plan):
    if not path.exists():
        return dict(schema=SCHEMA, plan_sha256=sha(plan), events=[], runner=None)
    data = load(path)
    need(data.get("schema") == SCHEMA and data["plan_sha256"] == sha(plan), "plan or context changed, use a fresh state file")
    need(data.get("checksum") == sha([data["events"], data["runner"]]), "history checksum changed")
    return data


def save(path, data):
    data["checksum"] = sha([data["events"], data["runner"]])
    raw = encode(data)
    need(len(raw) <= MAX_BYTES, "state too large, keep runner output to metric summaries")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        finally:
            f.close()
            if sys.exc_info()[0]:
                temp.unlink(missing_ok=True)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def lock(path):
    marker = path.with_name(path.name + ".lock")
    with marker.open("x") as f:
        f.write(str(os.getpid()))
    try:
        yield
    finally:
        marker.unlink(missing_ok=True)


def execute(path, ticket, timeout):
    # Only a trusted, explicit CLI argument may select executable code.
    with tempfile.TemporaryFile() as dest:
        proc = subprocess.run([sys.executable, "-B", str(path.resolve())], input=encode(ticket),
                              stdout=dest, stderr=subprocess.DEVNULL, timeout=timeout,
                              env=dict(os.environ, PYTHONUTF8="1"))
        need(proc.returncode == 0, "runner failed, check its local diagnostics")
        dest.seek(0)
        return decode(dest.read(MAX_BYTES + 1))


def session(args, plan):
    path = args.state
    need(not path.is_symlink(), "state may not be a symlink")
    pending = path.with_name(path.name + ".pending")
    state = read_state(path, plan)
    events = state["events"]
    if pending.exists() or pending.is_symlink():
        need(args.confirm_restored and not pending.is_symlink() and
             load(pending).get("plan_sha256") == sha(plan), "pending run, verify restoration before --confirm-restored")
        pending.unlink()
    elif args.confirm_restored:
        raise ValueError("no interrupted trial")
    hint = profile_hint(load(args.profile)) if args.profile else None
    result, hint = replay(plan, events, hint)
    if not (args.runner or args.feedback or args.compare_plan):
        return result
    runner = args.runner
    if runner:
        need(runner.is_file() and runner.suffix == ".py", "use a trusted local Python runner")
        identity = hashlib.sha256(runner.read_bytes()).hexdigest()
    else:
        identity = "compare" if args.compare_plan else "external"
    need(state["runner"] in (None, identity), "runner changed, start a separate experiment")
    state["runner"] = identity
    if not result["next_trial"]:
        need(not (args.feedback or args.compare_plan), "search already complete")
        return result
    for _ in range(args.steps or plan["budget"]):
        trial = result["next_trial"]
        if trial is None:
            break
        if runner:
            need(hashlib.sha256(runner.read_bytes()).hexdigest() == identity, "runner changed")
            with pending.open("xb") as f:
                f.write(encode(dict(plan_sha256=sha(plan), ticket=trial["ticket"])))
            reply = execute(runner, trial, args.timeout)
        elif args.compare_plan:
            reply = from_comparison(args.compare_plan, trial)
        else:
            reply = load(args.feedback)
        events.append(dict(hint=hint, reply=reply))
        result, hint = replay(plan, events)
        save(path, state)
        if not runner:
            break
        pending.unlink()
    return result


def self_test():
    result = demo()
    need([e["decision"] for e in result["history"]] == ["keep","rollback","retry","rollback","keep","rollback"],
         "decision sequence")
    need(result["history"][1]["retained"] == result["history"][2]["base"] == result["history"][0]["retained"],
         "retained candidate changed after rollback")
    need(result["next_trial"] is None and not result["release_authorized"], "budget termination")
    req = replay(template(), [])[0]["next_trial"]
    for change in ({"ticket":"stale"}, {"restored":False}, {"state_ok":1}, {"pairs":[]}):
        try:
            decide(template(), req, {**synth(req), **change}, None)
        except ValueError:
            continue
        raise ValueError("bad evidence accepted")
    print("PASS · paired search, rollback, retry and budget")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    for flag in ("self-test", "template", "demo", "cpu-lab"):
        mode.add_argument("--"+flag, action="store_true")
    mode.add_argument("--plan", type=Path)
    p.add_argument("--state", type=Path, help="private JSON history for this plan")
    p.add_argument("--profile", type=Path, help="measured profile-trace JSON for the current incumbent")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--feedback", type=Path, help="consume one externally measured ticket")
    action.add_argument("--compare-plan", type=Path, help="audit actual probe logs for the current ticket")
    p.add_argument("--state-verified", action="store_true", help="verified numerical and cache correctness")
    p.add_argument("--restored", action="store_true", help="verified isolation, restoration and health")
    action.add_argument("--runner", type=Path, help="execute a trusted isolated Python adapter, JSON stdin/stdout")
    action.add_argument("--confirm-restored", action="store_true", help="clear interrupted trial after manual recovery")
    p.add_argument("--steps", type=int, help="limit trials to run now, within the remaining budget")
    p.add_argument("--timeout", type=int, default=600, help="seconds per runner invocation")
    p.add_argument("--json", action="store_true", help="JSON is the default")
    args = p.parse_args()
    try:
        need(bool(args.compare_plan) == args.state_verified == args.restored,
             "use --compare-plan, --state-verified and --restored together")
        if not args.plan:
            need(not any((args.state, args.profile, args.runner, args.feedback, args.compare_plan, args.confirm_restored,
                          args.steps is not None)), "experiment options require --plan")
            if args.self_test:
                return self_test()
            result = cpu_lab() if args.cpu_lab else (demo() if args.demo else template())
        else:
            need(args.state and 1 <= args.timeout <= 86400, "provide --state and a valid timeout")
            need(args.steps is None or args.runner and args.steps > 0, "--steps requires --runner and a positive integer")
            plan = load(args.plan)
            validate(plan)
            if args.runner or args.feedback or args.compare_plan or args.confirm_restored:
                os.umask(0o077)
                with lock(args.state):
                    result = session(args, plan)
            else:
                result = session(args, plan)
        print(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False))
    except subprocess.TimeoutExpired:
        p.error("runner timed out, check isolated resources and restoration before resuming")
    except (ValueError, TypeError, KeyError, OSError, OverflowError, AttributeError, RecursionError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
