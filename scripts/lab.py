#!/usr/bin/env python3
"""Offline CPU lab with synthetic weights and a deliberate cache reuse bug."""
import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
import random
import struct
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import check_trace
import checkpoint
import start

D, VOCAB = 4, 8
SHAPES = {"embedding": [VOCAB, D], "key": [D, D], "value": [D, D]}
JOBS = (("A", 0, [0, 3, 4]), ("B", 1, [5, 1]), ("C", 0, [6, 2, 7, 3]))
STEPS = 16


def require(ok, stage):
    if not ok:
        raise ValueError(stage)


def dot(x, y):
    return sum(a*b for a,b in zip(x,y))


class BrookEngine:
    model_registry = {"TideTiny": SHAPES}

    def load_weights(self, weights):
        self.w = weights
        self.slots = {}

    def attention(self, query, kv_cache):
        scores = [dot(query,k)/math.sqrt(D) for k,v in kv_cache]
        peak = max(scores)
        p = [math.exp(s-peak) for s in scores]
        denom = sum(p)
        return [sum(a*v[j] for a,(_,v) in zip(p,kv_cache))/denom for j in range(D)]

    def forward(self, prefix, cache=None):
        # Last query sees only the supplied causal prefix. Identity Q, tied output head.
        w = self.w
        old = 0 if cache is None else len(prefix)-1
        state = [] if cache is None else cache
        for token in prefix[old:]:
            x = w["embedding"][token]
            state.append(([dot(x,r) for r in w["key"]], [dot(x,r) for r in w["value"]]))
        query = w["embedding"][prefix[-1]]
        attended = self.attention(query, state)
        return state, [dot(attended,r) for r in w["embedding"]]

    def schedule(self, slot, prompt, mode):
        if mode == "reference":
            return None
        if mode == "cached" or slot not in self.slots:
            self.slots[slot] = []  # Reset on handover. The faulty branch skips this.
        cache = self.slots[slot]
        for end in range(1,len(prompt)):
            self.forward(prompt[:end], cache)
        return cache


def fixture(root):
    model, engine = root/"tide", root/"brook"
    model.mkdir()
    engine.mkdir()
    cfg = dict(architectures=["TideTiny"], model_type="tide", hidden_size=D, vocab_size=VOCAB,
               num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1, dtype="float32")
    (model/"config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (engine/"pyproject.toml").write_text('[project]\nname = "brook"\nversion = "0.1"\n', encoding="utf-8")
    # The scanner sees a source snapshot of the actual bundled example. Never import that copy.
    (engine/"runner.py").write_text(inspect.getsource(BrookEngine), encoding="utf-8")
    rng, data, header = random.Random(71), bytearray(), {}
    for name, shape in SHAPES.items():
        n, offset = math.prod(shape), len(data)
        data.extend(struct.pack(f"<{n}f", *(rng.randint(-8,8)/8 for _ in range(n))))
        header[name] = dict(dtype="F32", shape=shape, data_offsets=[offset,len(data)])
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw)%8)
    file = model/"model.safetensors"
    file.write_bytes(struct.pack("<Q",len(raw)) + raw + data)
    scan = start.collect(root, {"goal":"port"})
    require({k:v["path"] for k,v in scan["selected"].items()} == {"model":"tide","framework":"brook"},
            "project_discovery")
    sites = scan["implementation"]["sites"]
    locations = {k:v["locations"][0] for k,v in sites.items() if v["locations"]}
    require({"registration","loading","forward","attention","scheduler","state"} <= locations.keys(),
            "missing_source_sites")
    arch = scan["static"]["config"]["architectures"][0]
    audit = checkpoint.audit(model, shapes=True)
    require(audit["status"]=="verified_headers" and audit["checkpoint"]==BrookEngine.model_registry[arch],
            "weight_layout")
    # Read only the tiny fixture we just generated. The public auditor reads headers only.
    binary = file.read_bytes()[8+len(raw):]
    require(binary == data,"fixture_payload")
    weights = {}
    for name, spec in header.items():
        a,b = spec["data_offsets"]
        weights[name] = list(struct.iter_unpack(f"<{D}f",binary[a:b]))
    return weights, dict(architecture=arch,framework="brook",locations=locations), audit


def run(weights, mode, trace=None, jobs=JOBS):
    engine = BrookEngine()
    engine.load_weights(weights)
    replies = {}
    for rid,slot,prompt in jobs:
        prefix = list(prompt)
        cache = engine.schedule(slot, prompt, mode)
        for step in range(STEPS):
            state, logits = engine.forward(prefix, cache)
            if trace is not None:
                sha = hashlib.sha256(bytes(prefix)).hexdigest()
                flat = [x for kv in state[:len(prefix)] for row in kv for x in row]
                for node, values in (("kv_length",[len(state)]),("kv",flat),("logits",logits)):
                    trace.append(json.dumps(dict(id=rid, step=step, layer=0, node=node, input_sha=sha,
                                      shape=[len(values)],indices=list(range(len(values))),values=values)))
                prefix.append((step+prompt[-1]) % VOCAB)  # fixed continuation isolates internal errors
            else:
                prefix.append(max(range(VOCAB),key=logits.__getitem__))
        replies[rid] = prefix[len(prompt):]
    return replies


def demo():
    with TemporaryDirectory() as tmp:
        w, discovery, audit = fixture(Path(tmp).resolve())
    ref, faulty, fixed = [], [], []
    for mode, output in (("reference",ref), ("stale",faulty), ("cached",fixed)):
        run(w,mode,output)
    problem = check_trace.compare(ref,faulty)
    first = problem["first"]
    require(first and (first["id"],first["step"],first["node"])==("C",0,"kv_length"),"fault_location")
    repair = check_trace.compare(ref,fixed)
    require(not repair["failed"],"state_replay")
    expected = run(w,"reference")
    require(expected == run(w,"cached") == run(w,"cached",jobs=JOBS[::-1]),"free_generation")
    times = []
    for mode in ("reference","cached","reference"):
        t = perf_counter()
        for _ in range(3):
            out = run(w,mode)
        elapsed = (perf_counter()-t)*1000/3
        require(expected == out and elapsed>0,"timed_replay")
        times.append(elapsed)
    a,b,c = times
    return dict(synthetic=True, scope="单头因果注意力，合成 F32 权重，Python 浮点计算。仅测本机 CPU，不代表真实服务或加速卡性能。",
                discovery=discovery, checkpoint=audit, fault=dict(injected="slot_0_not_reset",first=first),
                repair=dict(action="reset_on_slot_handover",requests=len(JOBS),greedy_tokens=len(JOBS)*STEPS,
                            reversed_order_equal=True, replay=repair),
                timing=dict(order=["full_prefix","cached","full_prefix"],ms_per_workload=times,
                            repetitions_per_arm=3, faster_than_both=b<min(a,c),
                            change_vs_mean_reference_pct=round(100*(2*b/(a+c)-1),3),
                            limits="每轮计全部请求及提示处理，不含磁盘和追踪。单次 A-B-A 仅演示计时，未判定稳定收益。"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--demo",action="store_true")
    action.add_argument("--self-test",action="store_true")
    args = p.parse_args()
    try:
        result = demo()
    except (ValueError, KeyError, RuntimeError, OSError, TypeError, IndexError):
        print(json.dumps(dict(synthetic=True, error="lab_failed")))
        return 1
    if args.self_test:
        result = dict(self_test="pass",synthetic=True,device="cpu")
    print(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
    return 0


if __name__=="__main__":
    sys.exit(main())
