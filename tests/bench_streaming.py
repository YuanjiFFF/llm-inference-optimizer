"""Paired CPU microbenchmark of probe.capture with buffered synthetic SSE.

Run from a source checkout. No network, model, sleep, or performance threshold.
By default only the JSON decoder varies. With --baseline, compare complete
capture functions from two trusted checkouts. This measures no inference speed.
"""
import argparse
import asyncio
from contextlib import nullcontext
from functools import partial
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from statistics import median
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import probe

TOKENS = 512
REQUESTS = 48
PAIRS = 12


class BufferedStream:
    status = 200
    content_type = "text/event-stream"

    def __init__(self, ids):
        self.lines = []
        for i in range(TOKENS):
            choice = dict(index=0, text="ab"[i % 2], finish_reason="stop" if i == TOKENS - 1 else None)
            if ids:
                choice["token_ids"] = [i]
            self.event(dict(id="trial", model="toy", choices=[choice]))
        self.event(dict(choices=[], usage=dict(prompt_tokens=2, completion_tokens=TOKENS,
                                              total_tokens=TOKENS + 2)))
        self.lines.extend((b"data: [DONE]\n", b"\n"))

    def event(self, frame):
        self.lines.extend((b"data: " + json.dumps(frame).encode() + b"\n", b"\n"))

    async def frames(self):
        for line in self.lines:
            yield line

    def post(self, *args, **kwargs):
        self.content = self.frames()
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


async def measure(ids, baseline):
    stream = BufferedStream(ids)
    job = (dict(id="trial", input_tokens=2, target=TOKENS, require_token_ids=ids),
           b"{}", False, "ab" * (TOKENS // 2))
    methods = {"baseline": baseline or probe, "candidate": probe}
    legacy = partial(json.loads, object_pairs_hook=probe.unique_fields)
    times = {name: [] for name in methods}
    reference = None
    for pair in range(-2, PAIRS):  # Two warm-up pairs, then alternate execution order.
        order = list(methods)
        if pair % 2:
            order.reverse()
        for name in order:
            change = baseline is None and name == "baseline"
            decoder = patch.object(probe, "decode_frame", legacy) if change else nullcontext()
            with decoder:
                capture = methods[name].capture
                begin = time.process_time_ns()
                for i in range(REQUESTS):
                    row = await capture(stream, "mock", job, time.perf_counter(), i)
                    signature = tuple(row[k] for k in ("ok", "correct", "finish", "output_tokens",
                                      "token_ids_sha256", "answer_sha256", "repeat", "failure",
                                      "server_model_sha", "visible_chunks"))
                    if reference is None:
                        reference = signature
                    if signature != reference or not row["ok"] or not row["correct"] or row["output_tokens"] != TOKENS:
                        raise RuntimeError("synthetic capture changed")
                elapsed = time.process_time_ns() - begin
            if pair >= 0:
                times[name].append(elapsed / REQUESTS / 1e6)
    reductions = [100 * (1 - b / a) for a, b in zip(times["baseline"], times["candidate"])]
    return dict(with_output_ids=ids, cpu_ms_per_request_by_pair=times, wins=sum(v > 0 for v in reductions),
                median_cpu_ms_per_request={k: median(v) for k, v in times.items()},
                paired_reduction_pct=reductions, median_paired_reduction_pct=median(reductions))


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="import and execute a trusted local scripts/probe.py")
    path = parser.parse_args().baseline
    baseline = None
    if path is not None:
        if not path.is_file() or path.suffix != ".py":
            parser.error("expected a trusted local Python file")
        spec = importlib.util.spec_from_file_location("baseline_probe", path)
        baseline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(baseline)
    print(json.dumps(dict(scope="synthetic buffered SSE client CPU only", python=sys.version.split()[0],
                          comparison="full capture" if baseline else "per-frame vs reused JSON decoder",
                          baseline_sha256=sha256(path.read_bytes()).hexdigest() if path else None,
                          candidate_sha256=sha256(Path(probe.__file__).read_bytes()).hexdigest(),
                          tokens=TOKENS, requests_per_arm_per_pair=REQUESTS, pairs=PAIRS,
                          results=[await measure(ids, baseline) for ids in (False, True)]), indent=2))


if __name__ == "__main__":
    asyncio.run(main())
