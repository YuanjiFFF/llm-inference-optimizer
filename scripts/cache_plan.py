#!/usr/bin/env python3
"""Plan probes for confirmed convolution + recurrent and full K/V layers. No model import."""
import argparse
import json
from pathlib import Path

from check_trace import validate_coverage, require, unique, MAX_PLAN_BYTES
from inspect_model import read, layer_order


def load(path):
    return json.loads(read(path, MAX_PLAN_BYTES).decode("utf-8-sig"), object_pairs_hook=unique)


def plan(config, chunk=None, requests=None, samples=None):
    require(isinstance(config, dict), "配置须为对象")
    text = config.get("text_config", config)
    require(isinstance(text, dict), "文本配置无效")
    types = text.get("layer_types")
    require(isinstance(types, list) and 0 < len(types) <= 49999
            and all(isinstance(x, str) for x in types)
            and set(types) == {"linear_attention", "full_attention"},
            "仅支持显式列出 linear_attention 和 full_attention 两类层的配置")
    n = text.get("num_hidden_layers")
    require(type(n) is int and n == len(types), "请核实层数和完整层序")
    linear = [i for i, kind in enumerate(types) if kind == "linear_attention"]
    full = [i for i, kind in enumerate(types) if kind == "full_attention"]
    nodes = dict(conv=linear, recurrent=linear, k=full, v=full, logits=[n])
    if requests is not None:
        require(chunk is None, "生成覆盖文件时不传分块长度")
        coverage = dict(requests=requests, nodes=nodes, min_samples=samples)
        validate_coverage(coverage)
        return coverage
    require(samples is None, "采样下限仅用于覆盖计划")
    edges = set()
    for value in (text.get("linear_conv_kernel_dim"), chunk):
        if value is not None:
            require(type(value) is int and 1 <= value < 2**31, "窗口或分块长度无效")
            edges.update(k for k in (value-1, value, value+1) if k > 0)
    return dict(nodes=nodes, per_step=2*n+1, layer_sha256=layer_order(types, None)["sha256"],
                prefix_candidates=sorted(edges), append_candidates=[1, 2],
                scope="核实实际窗口及分块，按上下文上限选取长度。用整段重算对照有状态续写，再固定输入回放后续步骤。此输出是建议，尚未执行测试。")


def self_test():
    cfg = dict(num_hidden_layers=3, layer_types=["linear_attention", "full_attention", "linear_attention"],
               linear_conv_kernel_dim=4)
    p = plan({"text_config": cfg}, 64)
    require(p["prefix_candidates"] == [3, 4, 5, 63, 64, 65] and p["per_step"] == 7, "边界错误")
    req = [dict(id="p4", step=0, input_sha="a"*64)]
    c = plan(cfg, requests=req, samples=4)
    require(c["nodes"] == dict(conv=[0,2], recurrent=[0,2], k=[1], v=[1], logits=[3]), "层序错误")
    large = dict(num_hidden_layers=300, layer_types=["linear_attention", "full_attention"]*150)
    require(plan(large)["nodes"]["k"][-1] == 299, "展示截断影响计划")
    for arg in ((dict(cfg, num_hidden_layers=4),), (dict(cfg, layer_types=["x"]*3),),
                (cfg, 0), (cfg, None, [], 2), (cfg, None, req, 0), (cfg, None, req+req, 1),
                (cfg, 32, req, 1), (cfg, None, req), (dict(text_config=None),)):
        try:
            plan(*arg)
        except ValueError:
            continue
        raise RuntimeError("误接受非法配置或输入")
    print("PASS · 混合状态覆盖计划与边界检查")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--config", type=Path)
    p.add_argument("--layout", choices=["conv-gdn-kv"], help="已确认的实际状态布局")
    p.add_argument("--chunk", type=int, help="实现中核实的分块长度")
    p.add_argument("--requests", type=Path, help="独立的请求步骤 JSON 数组")
    p.add_argument("--min-samples", type=int)
    args = p.parse_args()
    try:
        if args.self_test:
            require(all(v is None for k,v in vars(args).items() if k != "self_test"), "请单独自测")
            return self_test()
        require(args.layout and args.config, "须指定配置及核实过的布局")
        requests = None
        if args.requests is not None:
            requests = load(args.requests)
            require(type(requests) is list, "需要独立的请求步骤数组")
        result = plan(load(args.config), args.chunk, requests, args.min_samples)
        output = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        require(len(output.encode("utf-8"))+2 <= MAX_PLAN_BYTES, "输出过大，请分批")
        print(output)
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        p.error(str(exc) if type(exc) is ValueError else "文件无效或无法读取，请检查配置和请求清单")


if __name__ == "__main__":
    main()
