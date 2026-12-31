#!/usr/bin/env python3
"""Closed-loop SSE benchmark for a local /v1/completions endpoint. Python 3.10+."""
import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

TIMING_POLICY = "sse-frame-received-v2"


def require(condition, code):
    if not condition:
        raise ValueError(code)


def unique_fields(pairs):
    row = dict(pairs)
    require(len(row) == len(pairs), "duplicate_json_key")
    return row


# All SSE payloads are strings. Reuse one decoder in the client event loop
# instead of rebuilding a scanner for the duplicate-key hook on every frame.
decode_frame = json.JSONDecoder(object_pairs_hook=unique_fields).decode


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def repeated_suffix(ids):
    """Flag exact short cycles near the end. Never use a flag as a quality score."""
    n=len(ids)
    for period in range(1,min(16,n//4)+1):
        i=n-1
        while i>=period and ids[i]==ids[i-period]:
            i-=1
        length=n-1-i+period
        if length>=max(8,4*period):
            return {"period":period,"tokens":length}
    return None


def token_id_options(parser):
    parser.add_argument("--require-token-ids", action="store_true",
                        help="validate complete streaming output IDs without changing the payload")
    parser.add_argument("--return-token-ids", action="store_true",
                        help="send return_token_ids=true and require complete delta token IDs")


def generation_settings(args):
    settings = dict(temperature=0, n=1, ignore_eos=args.mode == "replay",
                    add_special_tokens=False, stream=True)
    if getattr(args, "return_token_ids", False):
        settings["return_token_ids"] = True
    return settings


def percentile(values, q=.95):
    """Nearest-rank percentile. An empty sample has no latency."""
    return sorted(values)[math.ceil(q * len(values)) - 1] if values else None


def token_latencies(rows):
    """Client delivery times for successful streams with complete delta IDs.

    Ignore control frames, the terminal usage event and [DONE]. A bundled
    first delivery excludes all of its IDs from the post-first interval.
    """
    firsts, tpots = [], []
    bundled = verified = 0
    for row in rows:
        if not row["ok"]:
            continue
        require(type(row.get("prompt_ids_verified", False)) is bool, "invalid prompt ID status")
        verified += row.get("prompt_ids_verified", False)
        timing = row.get("token_timing")
        if timing is None:  # Legacy log or a text-only endpoint.
            continue
        require(isinstance(timing, dict) and isinstance(row.get("token_ids_sha256"), str)
                and re.fullmatch(r"[0-9a-fA-F]{64}", row["token_ids_sha256"]), "missing token ID evidence")
        first, last = timing.get("first_ms"), timing.get("last_ms")
        initial, chunks, count = timing.get("first_count"), timing.get("chunks"), row["output_tokens"]
        require(all(type(v) in (int, float) and math.isfinite(v) for v in (first, last))
                and row["start_ms"] <= first <= last <= row["end_ms"], "invalid token timing")
        require(type(initial) is int and type(chunks) is int and 1 <= initial <= count
                and 1 <= chunks <= 1 + count - initial and (chunks == 1) == (initial == count)
                and (chunks != 1 or first == last), "invalid token chunk counts")
        firsts.append(first - row["start_ms"])
        bundled += initial > 1
        if count > initial and last > first:
            tpots.append((last - first) / (count - initial))
    return dict(id_ttft_n=len(firsts), id_ttft_p95_ms=percentile(firsts),
                client_tpot_n=len(tpots), client_tpot_p95_ms=percentile(tpots),
                bundled_first_n=bundled, prompt_ids_verified_n=verified)


def prepare(args):
    jobs, seen = [], set()
    generation = generation_settings(args)
    with args.data.open(encoding="utf-8-sig") as source:
        for line, value in enumerate(source, 1):
            if not value.strip():
                continue
            row = json.loads(value, object_pairs_hook=unique_fields)
            require(isinstance(row, dict), f"line {line}: expected object")
            key, ids = row.get("id"), row.get("prompt_token_ids")
            require(isinstance(key, str) and key.strip() and key not in seen,
                    f"line {line}: missing or duplicate id")
            require(isinstance(ids, list) and ids and all(type(x) is int and x >= 0 for x in ids),
                    f"line {line}: invalid prompt_token_ids")
            seen.add(key)
            replay = args.mode == "replay"
            target = row.get("target") if replay else args.limit
            require(type(target) is int and 1 <= target <= args.limit,
                    f"line {line}: target outside 1..{args.limit}")
            body = dict(model=args.model, prompt=ids, max_tokens=target,
                        stream_options={"include_usage": True}, **generation)
            if replay:
                body["min_tokens"] = target
            meta = dict(id=key, input_sha=sha(json.dumps(ids, separators=(",", ":"))),
                        input_tokens=len(ids), target=target)
            if getattr(args, "require_token_ids", False) or generation.get("return_token_ids"):
                meta["require_token_ids"] = True
                if getattr(args,"diagnose_whitespace",False):
                    meta["diagnose_whitespace"]=True
            expected = row.get("expected_text") if args.score_exact else None
            if args.score_exact:
                require(isinstance(expected, str) and expected.strip(), f"line {line}: expected_text required")
                expected = expected.strip()
            jobs.append((meta, json.dumps(body).encode("utf-8"), replay, expected))
    require(len(jobs) >= args.concurrency, "fewer requests than requested concurrency")
    return jobs


async def events(content):
    """Yield SSE data frames, including [DONE]. Do not count chunks as tokens."""
    parts = []
    async for raw in content:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            parts.append(line[5:].lstrip(" "))
        elif not line and parts:
            yield "\n".join(parts)
            parts.clear()
    if parts:
        yield "\n".join(parts)


async def capture(client, url, job, origin, index):
    meta, payload, replay, expected = job
    record = dict(meta, output_tokens=None, ok=False, finish=None, first_ms=None,
                  second_ms=None, repeat=False, answer_sha256=None, token_ids_sha256=None, failure=None,
                  first_visible_ms=None, visible_chunks=0, max_gap_ms=None)
    chunks, usage, done = [], {}, False
    text = None
    # Optional extension: consume only *new* completion IDs, including hidden EOS.
    # Text fragments can span several tokens or arrive separately from the IDs.
    token_ids, saw_ids = [], False
    response_alias = last_visible = stream_id = timing = None

    def check_prompt(ids):
        if ids is not None:
            require(type(ids) is list and len(ids) == meta["input_tokens"]
                    and all(type(i) is int and i >= 0 for i in ids)
                    and sha(json.dumps(ids, separators=(",", ":"))) == meta["input_sha"],
                    "prompt_token_ids_mismatch")
            record["prompt_ids_verified"] = True

    def elapsed():
        return (time.perf_counter() - origin) * 1000

    record["start_ms"] = elapsed()
    try:
        async with client.post(url, data=payload, allow_redirects=False) as response:
            require(response.status == 200, f"HTTP_{response.status}")
            require(response.content_type == "text/event-stream", "not_SSE")
            async for data in events(response.content):
                received_ms = elapsed()
                if data.strip() == "[DONE]":
                    # Keep final client-side hashing and scoring out of response latency.
                    record["end_ms"] = received_ms
                    done = True
                    break
                obj = decode_frame(data)
                require(isinstance(obj, dict), "invalid_frame")
                require(not obj.get("error"), "server_error")
                check_prompt(obj.get("prompt_token_ids"))
                if obj.get("id") is not None:
                    event_id = obj["id"]
                    require(isinstance(event_id,str) and event_id.strip()
                            and stream_id in (None,event_id), "response_id_changed")
                    stream_id=event_id
                if obj.get("model") is not None:
                    alias = obj["model"]
                    require(isinstance(alias, str) and alias and response_alias in (None, alias),
                            "response_model_changed")
                    if response_alias is None:
                        record["server_model_sha"] = sha(alias)
                    response_alias = alias
                if obj.get("usage"):
                    current = obj["usage"]
                    require(isinstance(current,dict), "bad_usage")
                    if "prompt_tokens" in current:
                        require(type(current["prompt_tokens"]) is int
                                and current["prompt_tokens"] == meta["input_tokens"], "prompt_count")
                    if "total_tokens" in current:
                        total = current["total_tokens"]
                        prompt = current.get("prompt_tokens")
                        amount = current.get("completion_tokens")
                        require(all(type(v) is int and v>=0 for v in (total,prompt,amount))
                                and total==prompt+amount, "total_tokens_mismatch")
                    amount = current.get("completion_tokens")
                    if amount is not None:
                        require(type(amount) is int and amount>=(record["output_tokens"] or 0),
                                "decreasing_output_count")
                        record["output_tokens"] = amount
                    usage.update(current)
                choices = obj.get("choices", [])
                require(isinstance(choices,list) and len(choices)<=1, "multiple_choices")
                for choice in choices:
                    require(isinstance(choice, dict), "invalid_choice")
                    check_prompt(choice.get("prompt_token_ids"))
                    idx=choice.get("index",0)
                    require(type(idx) is int and idx == 0, "multiple_choices")
                    fragment = choice.get("text")
                    if fragment is None:
                        fragment = ""
                    require(isinstance(fragment, str), "invalid_fragment")
                    delta = choice.get("token_ids")
                    if delta is not None:
                        require(type(delta) is list and all(type(i) is int and i >= 0 for i in delta),
                                "invalid_token_ids")
                        require(not delta or record["finish"] is None, "tokens_after_finish")
                        require(len(token_ids) + len(delta) <= meta["target"], "token_ids_count")
                        saw_ids = True
                        if delta:
                            if timing is None:
                                timing = dict(first_ms=received_ms, first_count=len(delta), chunks=0)
                            timing["last_ms"] = received_ms
                            timing["chunks"] += 1
                        token_ids.extend(delta)
                    if fragment:
                        require(record["finish"] is None, "invalid_fragment")
                        now = received_ms
                        if len(chunks) < 2:
                            record[("first_ms", "second_ms")[len(chunks)]] = now
                        if fragment.strip():
                            if last_visible is None:
                                record["first_visible_ms"] = now
                            else:
                                record["max_gap_ms"] = max(record["max_gap_ms"] or 0, now-last_visible)
                            record["visible_chunks"] += 1
                            last_visible = now
                        chunks.append(fragment)
                    if choice.get("finish_reason"):
                        require(choice["finish_reason"] in ("stop", "length"), "invalid_finish")
                        require(record["finish"] in (None,choice["finish_reason"]), "conflicting_finish")
                        record["finish"] = choice["finish_reason"]
        require(done and record["finish"] in ("stop", "length"), "incomplete_stream")
        text = "".join(chunks)
        if not text.strip():
            require(chunks and meta.get("diagnose_whitespace") and meta.get("require_token_ids") and saw_ids,
                    "no_visible_text")
            record["whitespace_only"]=True
        count = usage.get("prompt_tokens")
        require(type(count) is int and count == meta["input_tokens"], "prompt_count")
        n = record["output_tokens"]
        require(n is not None and 1 <= n <= meta["target"], "output_count")
        if "total_tokens" in usage:
            require(usage["total_tokens"] == count+n, "total_tokens_mismatch")
        if record["finish"] == "length" or replay:
            require(n == meta["target"], "unexpected_stop")
        if saw_ids:
            require(len(token_ids) == n, "token_ids_count")
            record["token_ids_sha256"] = sha(json.dumps(token_ids, separators=(",", ":")))
            record["token_cycle"]=repeated_suffix(token_ids)
            record["token_timing"] = timing
        else:
            require(not meta.get("require_token_ids"), "missing_token_ids")
        record["answer_sha256"] = sha(text)
        if expected is not None:
            record["correct"] = text.strip() == expected
        record["ok"] = True
    except Exception as exc:
        # Keep all failed rows but never log response bodies, credentials or prompts.
        code = str(exc) if type(exc) is ValueError else type(exc).__name__
        record["failure"] = code if re.fullmatch(r"[A-Za-z0-9_]{1,64}",code) else "client_error"
        print(f"row {index + 1}: {record['failure']}", file=sys.stderr)
    finally:
        if "end_ms" not in record:
            record["end_ms"] = elapsed()
    record.setdefault("server_model_sha", None)
    if text is None:
        text = "".join(chunks)
    record["repeat"] = bool(record.get("token_cycle")) or bool(re.search(r"(\S)\1{31,}", text))
    return record


async def benchmark(args, jobs, destination):
    import aiohttp
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if os.environ.get("LLM_PROBE_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["LLM_PROBE_KEY"]
    url = args.url.rstrip("/") + "/v1/completions"
    failed = 0
    # Bind the run to its declared build and request settings without storing paths or answers.
    client_info = dict(model_sha=sha(args.model), build=args.build, timing_policy=TIMING_POLICY,
                       generation=generation_settings(args),
                       load="continuous-refill-v1", timeout_s=args.timeout,
                       scoring="exact-strip-v1" if args.score_exact else "none",
                       labels_sha=sha(json.dumps([job[3] for job in jobs])) if args.score_exact else None)
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=args.concurrency),
        timeout=aiohttp.ClientTimeout(total=args.timeout), headers=headers,
        cookie_jar=aiohttp.DummyCookieJar(), trust_env=False
    ) as client:
        for turn in range(args.start_round, args.start_round + args.rounds):
            results = [None] * len(jobs)
            queue = iter(enumerate(jobs))
            begin_ns = time.time_ns()
            origin = time.perf_counter()

            async def worker():
                for index, job in queue:
                    results[index] = await capture(client, url, job, origin, index)

            await asyncio.gather(*(worker() for _ in range(args.concurrency)))
            row = dict(mode=args.mode, concurrency=args.concurrency, round=turn, client=client_info, requests=results,
                       utc_start_ns=begin_ns, utc_end_ns=time.time_ns())
            destination.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            destination.flush()
            bad = sum(not entry["ok"] for entry in results)
            failed += bad
            print(f"round {turn}: {len(jobs)} requests, {bad} failed", file=sys.stderr)
    return int(failed > 0)


async def self_test():
    import contextlib
    import io

    class Mock:
        status=200
        content_type="text/event-stream"

        def __init__(self, frames):
            self.content=self.lines(frames)

        async def lines(self, frames):
            for event in frames:
                data=event if isinstance(event,str) else json.dumps(event)
                yield ("data: "+data+chr(10)).encode()
                yield bytes([10])

        def post(self,*a,**kwargs):
            return self

        async def __aenter__(self):
            return self

        async def __aexit__(self,*a):
            return False

    job=({"id":"anon","input_tokens":1,"target":8},b"{}",False,"AB")
    frames=[dict(id="one",choices=[{"text":s}]) for s in (" ","A","B")]
    frames += [dict(choices=[{"finish_reason":"stop"}]),
               dict(usage=dict(prompt_tokens=1,completion_tokens=3,total_tokens=4)), "[DONE]"]
    async def test(data, sample=job):
        with contextlib.redirect_stderr(io.StringIO()):
            return await capture(Mock(data),"mock",sample,time.perf_counter(),0)

    require(repeated_suffix([198]*64)==dict(period=1,tokens=64) and
            repeated_suffix([13,21]+[4,9,6]*4)==dict(period=3,tokens=12) and
            repeated_suffix([1,2]*3) is None and repeated_suffix(list(range(65))) is None,
            "periodic continuation evidence")
    x=await test(frames)
    require(x["ok"] and x["correct"] and x["first_visible_ms"]>=x["first_ms"]
            and x["visible_chunks"]==2 and x["max_gap_ms"] is not None,"visible stream")
    require(x["token_ids_sha256"] is None, "no IDs for text-only frames")
    strict=(dict(job[0],require_token_ids=True),*job[1:])
    require((await test(frames,strict))["failure"]=="missing_token_ids","strict evidence")
    def part(text, ids):
        return dict(choices=[dict(text=text,token_ids=ids)])
    end=[frames[3],dict(usage=dict(prompt_tokens=1,completion_tokens=2,total_tokens=3)),"[DONE]"]
    a=await test([part("the",[100,255]),*end],strict)
    b=await test([part("",[373]),part("the",[85]),*end],strict)
    require(a["ok"] and b["ok"] and a["answer_sha256"]==b["answer_sha256"]
            and a["token_ids_sha256"]==sha("[100,255]") and b["token_ids_sha256"]==sha("[373,85]")
            and "token_ids" not in a, "same text, different token sequence")
    single=token_latencies([a])
    require(single["client_tpot_p95_ms"] is None and single["bundled_first_n"]==1,
            "one delivery cannot measure decode time")
    grouped=dict(b, start_ms=10, end_ms=900, output_tokens=5,
                 token_timing=dict(first_ms=15, last_ms=51, first_count=2, chunks=3))
    metrics=token_latencies([grouped])
    require(metrics["client_tpot_p95_ms"]==12 and metrics["id_ttft_p95_ms"]==5,
            "exclude all first IDs and trailing usage")
    for change in (dict(first_ms=9), dict(last_ms=901), dict(last_ms=11),
                   dict(first_count=True), dict(chunks=1), dict(chunks=5)):
        try:
            token_latencies([dict(grouped, token_timing={**grouped["token_timing"], **change})])
        except ValueError:
            continue
        raise AssertionError("accepted inconsistent token delivery evidence")
    simultaneous = dict(grouped, token_timing=dict(grouped["token_timing"], last_ms=15))
    require(token_latencies([simultaneous])["client_tpot_n"] == 0, "zero interval")
    echoed=(dict(strict[0],input_sha=sha("[12]")),*strict[1:])
    match=await test([dict(part("the",[100,255]),prompt_token_ids=[12]),*end],echoed)
    require(match["ok"] and match["prompt_ids_verified"] and "prompt_token_ids" not in match,
            "prompt evidence")
    mismatch=await test([dict(part("the",[100,255]),prompt_token_ids=[13]),*end],echoed)
    require(mismatch["failure"]=="prompt_token_ids_mismatch","prompt changed at same length")
    for bad_frame in (part(chr(0xd800),[1,2]),dict(model=chr(0xd800))):
        result=await test([bad_frame,*end])
        require(not result["ok"] and result["failure"]=="UnicodeEncodeError","invalid Unicode escaped")
        json.dumps(result,ensure_ascii=False).encode()
    diagnostic=(dict(strict[0],diagnose_whitespace=True),*strict[1:])
    whitespace=[part("  ",[198,198]),*end]
    blank=await test(whitespace,diagnostic)
    require(blank["ok"] and blank["whitespace_only"] and blank["first_visible_ms"] is None
            and not blank["correct"] and not (await test(whitespace,strict))["ok"],"blank guard")
    require(not (await test([part("",[1,2]),*end],diagnostic))["ok"],"empty guard")
    for bad in ([True],[-1],[1.5],"123",123):
        require((await test([part("the",bad),*end]))["failure"]=="invalid_token_ids","invalid IDs")
    for reason,data in (
        ("token_ids_count",[part("the",[100]),*end]),
        ("token_ids_count",[part("t",[100]),part("he",[100,255]),*end]),
        ("token_ids_count",[part("the",[]),*end]),
        ("tokens_after_finish",[part("the",[100]),end[0],part("",[255]),*end[1:]]),
        ("response_id_changed",[frames[0],dict(frames[1],id="two"),*frames[2:]]),
        ("total_tokens_mismatch",[*frames[:-2],dict(usage=dict(frames[-2]["usage"],total_tokens=9)),"[DONE]"]),
        ("prompt_count",[dict(usage=dict(prompt_tokens=9)),*frames]),
        ("invalid_fragment",[dict(choices=[dict(text=False)]),*frames]),
        ("invalid_fragment",[*frames[:-1],frames[1],"[DONE]"]),
        ("multiple_choices",[dict(choices=[{},{}]),*frames]),
        ("incomplete_stream",frames[:-1]),
        ("duplicate_json_key",['{"id":"a","id":"b"}',*frames]),
        ("duplicate_json_key",['{"choices":[{"text":"a","text":"b"}]}',*frames]),
        ("JSONDecodeError",['{"choices":[',*frames]),
        ("no_visible_text",[frames[0],*frames[3:]])):
        r=await test(data)
        require(not r["ok"] and r["failure"]==reason,"stream check "+reason)
    require((await test(frames))["ok"], "decoder must recover after a malformed frame")
    print("PASS · 流式响应身份、可见片段、计数、完整性和冲突字段")
    return 0


def main():
    if sys.argv[1:]==["--self-test"]:
        return asyncio.run(self_test())
    parser = argparse.ArgumentParser(description=__doc__,epilog="Offline validation: --self-test")
    parser.add_argument("--url", required=True, help="http://127.0.0.1:PORT or http://[::1]:PORT")
    parser.add_argument("--model", required=True)
    parser.add_argument("--build", help="non-sensitive label for this server build and configuration")
    token_id_options(parser)
    parser.add_argument("--diagnose-whitespace",action="store_true",
                        help="diagnostic only: retain all-whitespace continuations with complete IDs, never empty responses")
    parser.add_argument("--score-exact", action="store_true",
                        help="natural mode only, compare stripped text to expected_text")
    parser.add_argument("--mode", required=True, choices=["natural", "replay"])
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--concurrency", required=True, type=int)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--start-round", type=int, default=1, help="first round number for interleaved runs")
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--timeout", type=int, default=600, help="per-request timeout, seconds")
    args = parser.parse_args()
    if args.diagnose_whitespace and not (args.require_token_ids or args.return_token_ids):
        parser.error("--diagnose-whitespace requires --require-token-ids or --return-token-ids")
    if args.score_exact and args.mode != "natural":
        parser.error("--score-exact requires natural mode")
    if not args.model.strip() or (args.build is not None and not args.build.strip()):
        parser.error("empty model or build")
    match = re.fullmatch(r"http://(?:127\.0\.0\.1|\[::1\]):([0-9]{1,5})/?", args.url)
    if not match or not (1 <= int(match[1]) <= 65535):
        parser.error("expected a loopback origin such as http://127.0.0.1:8000")
    if min(args.concurrency, args.rounds, args.start_round, args.limit, args.timeout) < 1:
        parser.error("concurrency, rounds, start-round, limit and timeout must be positive")
    os.umask(0o077)
    try:
        import aiohttp  # fail before opening the output file
        jobs = prepare(args)
        with args.out.open("x", encoding="utf-8") as out:
            return asyncio.run(benchmark(args, jobs, out))
    except ImportError:
        parser.error("install aiohttp in the benchmark client environment")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
