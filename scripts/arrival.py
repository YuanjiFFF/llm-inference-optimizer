#!/usr/bin/env python3
"""Finite, scheduled natural requests for a local streaming completions server."""
import argparse
import asyncio
import json
import math
import os
import re
import sys
import time
from pathlib import Path

if __package__:
    from . import probe
else:
    import probe


def schedule(args, jobs):
    if args.rps is not None:
        probe.require(math.isfinite(args.rps) and args.rps > 0, "invalid RPS")
        times = [i * 1000.0 / args.rps for i in range(len(jobs))]
    else:
        times = []
        with args.data.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line, object_pairs_hook=probe.unique_fields)
                i = len(times)
                probe.require(isinstance(row, dict) and i < len(jobs) and row.get("id") == jobs[i][0]["id"],
                              "input order changed while reading schedule")
                t = row.get("scheduled_ms")
                probe.require(type(t) in (float, int), "scheduled_ms must be a number")
                times.append(float(t))
        probe.require(len(times) == len(jobs), "input changed while reading schedule")
    last = 0.0
    for t in times:
        probe.require(math.isfinite(t) and t >= last, "scheduled_ms must be finite, nonnegative and sorted")
        last = t
    return times


async def replay(client, url, jobs, times, cap, capture=probe.capture):
    """One timer, a FIFO of already due indices, and at most cap independent senders."""
    queue = asyncio.Queue()
    results = [None] * len(jobs)
    workers = min(cap, len(jobs))
    origin = time.perf_counter()

    async def release():
        for i, due in enumerate(times):
            while True:
                actual = (time.perf_counter() - origin) * 1000
                if actual >= due:
                    break
                await asyncio.sleep((due - actual) / 1000)
            queue.put_nowait((i, actual))
        for _ in range(workers):
            queue.put_nowait(None)

    async def sender():
        while True:
            event = await queue.get()
            if event is None:
                return
            i, released = event
            result = await capture(client, url, jobs[i], origin, i)
            result.update(scheduled_ms=times[i], release_ms=released,
                          dispatch_lag_ms=released-times[i],
                          client_queue_ms=result["start_ms"]-released,
                          client_wait_ms=result["start_ms"]-times[i])
            results[i] = result

    await asyncio.gather(release(), *(sender() for _ in range(workers)))
    return results


async def run(args, jobs, times, out):
    import aiohttp
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if os.environ.get("LLM_PROBE_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["LLM_PROBE_KEY"]
    url = args.url.rstrip("/") + "/v1/completions"
    client_info = dict(
        load="scheduled-arrival-v1", rps=args.rps, timing_policy=probe.TIMING_POLICY,
        schedule_sha=probe.sha(json.dumps(times, separators=(",", ":"), allow_nan=False)),
        build=args.build, model_sha=probe.sha(args.model), timeout_s=args.timeout,
        generation=probe.generation_settings(args),
        scoring="exact-strip-v1" if args.score_exact else "none",
        labels_sha=probe.sha(json.dumps([job[3] for job in jobs])) if args.score_exact else None)
    failed = 0
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=args.concurrency),
        timeout=aiohttp.ClientTimeout(total=args.timeout), headers=headers,
        cookie_jar=aiohttp.DummyCookieJar(), trust_env=False
    ) as client:
        for turn in range(args.start_round, args.start_round + args.rounds):
            results = await replay(client, url, jobs, times, args.concurrency)
            record = dict(mode="natural", concurrency=args.concurrency, client=client_info,
                          planned_count=len(jobs), planned_rounds=args.rounds,
                          start_round=args.start_round, round=turn, requests=results)
            out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            out.flush()
            errors = sum(not x["ok"] for x in results)
            failed += errors
            print(f"round {turn}: {len(results)} offered, {errors} failed", file=sys.stderr)
    return int(bool(failed))


async def self_test():
    inflight = peak = 0
    finished = []

    async def fake(client, url, job, origin, index):
        nonlocal inflight, peak
        started = (time.perf_counter()-origin)*1000
        inflight += 1
        peak = max(peak, inflight)
        if index == 0:
            await later_finished.wait()
        await asyncio.sleep(.002)
        if index == 1:
            later_finished.set()
        finished.append(index)
        inflight -= 1
        return dict(id=index, start_ms=started, end_ms=(time.perf_counter()-origin)*1000, ok=index != 1)

    later_finished = asyncio.Event()
    jobs = list(range(6))
    times = schedule(argparse.Namespace(rps=2000), jobs)
    probe.require(times == [0., .5, 1., 1.5, 2., 2.5], "fixed-rate offset")
    times[:4] = [0.]*4
    rows = await asyncio.wait_for(replay(None, None, jobs, times, 2, fake), timeout=5)
    probe.require(peak == 2 and finished[0] == 1, "inflight limit or blocking")
    probe.require([r["id"] for r in rows] == jobs and not rows[1]["ok"], "order or error loss")
    probe.require([r["scheduled_ms"] for r in rows] == times, "adjusted arrival schedule")
    probe.require(rows[2]["client_queue_ms"] > 0 and rows[2]["start_ms"] >= rows[1]["end_ms"],
                  "slow requests not queued")
    for r in rows:
        probe.require(r["scheduled_ms"] <= r["release_ms"] <= r["start_ms"] <= r["end_ms"],
                      "clock order")
        probe.require(math.isclose(r["client_wait_ms"], r["dispatch_lag_ms"] + r["client_queue_ms"]),
                      "client wait breakdown")
    print("PASS · fixed rate, bursts, capped inflight, delay, completion reordering and preserved failures")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--rps", type=float, help="offered requests/second, regular spacing")
    mode.add_argument("--schedule", action="store_true", help="use sorted input scheduled_ms values")
    for flag in ("url", "model", "build"):
        p.add_argument("--"+flag)
    for flag in ("data", "out"):
        p.add_argument("--"+flag, type=Path)
    p.add_argument("--concurrency", type=int, help="client-side maximum simultaneous requests")
    p.add_argument("--score-exact", action="store_true")
    probe.token_id_options(p)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--start-round", type=int, default=1)
    p.add_argument("--limit", type=int, default=512)
    p.add_argument("--timeout", type=int, default=600, help="seconds after send, excluding client queue")
    a = p.parse_args()
    if a.self_test:
        return asyncio.run(self_test())
    if not all((a.url, a.data, a.out, a.concurrency, (a.model or "").strip(), (a.build or "").strip())):
        p.error("--url --model --build --data --out --concurrency are required")
    match = re.fullmatch(r"http://(?:127\.0\.0\.1|\[::1\]):([0-9]{1,5})/?", a.url)
    if not match or not (1 <= int(match[1]) <= 65535):
        p.error("expected a loopback origin such as http://127.0.0.1:8000")
    if min(a.concurrency, a.rounds, a.start_round, a.timeout, a.limit) < 1:
        p.error("concurrency, rounds, start-round, timeout and limit must be positive")
    os.umask(0o077)
    try:
        import aiohttp
        a.mode = "natural"
        # Here concurrency is a ceiling. A small schedule need not fill it.
        jobs = probe.prepare(argparse.Namespace(**{**vars(a), "concurrency": 1}))
        times = schedule(a, jobs)
        with a.out.open("x", encoding="utf-8") as out:
            return asyncio.run(run(a, jobs, times, out))
    except ImportError:
        p.error("install aiohttp in the benchmark client environment")
    except (ValueError, OSError, OverflowError) as error:
        p.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
