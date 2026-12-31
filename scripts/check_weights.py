#!/usr/bin/env python3
"""Check tensor names and shape transforms in a JSON manifest. No model loading."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

DEMO = {
    "tp": 2,
    "checkpoint": {"q": [8, 8], "k": [8, 4], "v": [8, 4], "norm": [8]},
    "targets": {"qkv_local": [8, 8], "scale": [8]},
    "rules": [
        {"sources": ["q", "k", "v"], "target": "qkv_local", "transpose": True,
         "shard_axis": 0, "concat_axis": 0},
        {"sources": ["norm"], "target": "scale", "shard_axis": None},
    ],
}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON 键重名 {key!r}")
        result[key] = value
    return result


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def valid_name(x):
    return isinstance(x, str) and bool(x.strip())


def validate(m):
    keys = {"tp", "checkpoint", "targets", "rules"}
    require(isinstance(m, dict) and set(m) == keys, "顶层需为 tp、checkpoint、targets、rules")
    require(type(m["tp"]) is int and m["tp"] >= 1, "tp 须为正整数")
    for section in ("checkpoint", "targets"):
        tensors = m[section]
        require(isinstance(tensors, dict) and tensors, f"{section} 须为非空名称到形状的映射")
        for name, shape in tensors.items():
            require(valid_name(name) and isinstance(shape, list) and shape and
                    all(type(d) is int and d > 0 for d in shape),
                    f"{section}.{name!r} 须有非空名称及正整数维度列表")
    require(isinstance(m["rules"], list), "rules 须为列表")
    for i, r in enumerate(m["rules"]):
        fields = {"sources", "target", "shard_axis"}
        require(isinstance(r, dict) and fields <= set(r) <= fields | {"transpose", "concat_axis"},
                f"rules[{i}] 缺少必要字段或有未知字段")
        require(isinstance(r["sources"], list) and r["sources"] and
                all(valid_name(s) for s in r["sources"]) and valid_name(r["target"]),
                f"rules[{i}] 需提供非空 sources 名称列表和 target 名称")
        require(type(r.get("transpose", False)) is bool, f"rules[{i}].transpose 须为布尔值")
        require((len(r["sources"]) > 1) == ("concat_axis" in r),
                f"rules[{i}] 仅多源合并时必须指定 concat_axis")
        for key in ("shard_axis", "concat_axis"):
            if key not in r or (key == "shard_axis" and r[key] is None):
                continue
            require(type(r[key]) is int and r[key] >= 0, f"rules[{i}].{key} 须为非负整数")


def local_shape(r, src, tp):
    shapes = []
    for name in r["sources"]:
        shape = list(src[name])
        if r.get("transpose"):
            require(len(shape) == 2, f"{name} 只支持二维转置")
            shape.reverse()
        axis = r["shard_axis"]
        if axis is not None:
            require(axis < len(shape), f"{name} 分片轴 {axis} 越界")
            require(shape[axis] % tp == 0, f"{name} 轴 {axis} 长度 {shape[axis]} 无法被 TP={tp} 整除")
            shape[axis] //= tp
        shapes.append(shape)
    out = shapes[0]
    if len(shapes) > 1:
        axis = r["concat_axis"]
        require(axis < len(out), f"合并轴 {axis} 越界")
        for shape in shapes[1:]:
            require(len(shape) == len(out) and all(a == b for i, (a, b) in
                    enumerate(zip(out, shape)) if i != axis), f"非合并维度不符 {shapes}")
        out = list(out)
        out[axis] = sum(s[axis] for s in shapes)
    return out


def audit(m):
    validate(m)
    src, dst = m["checkpoint"], m["targets"]
    used, written, errors = set(), set(), []
    for i, rule in enumerate(m["rules"]):
        target = rule["target"]
        tag = f"rules[{i}] → {target}"
        if target in written:
            errors.append(f"{tag} 重复写入")
        written.add(target)
        if target not in dst:
            errors.append(f"{tag} 目标不存在")
        missing = False
        for name in rule["sources"]:
            if name in used:
                errors.append(f"{tag} 重复读取 {name}，共享权重需单独核对")
            used.add(name)
            if name not in src:
                errors.append(f"{tag} 缺少源张量 {name}")
                missing = True
        if missing:
            continue
        try:
            got = local_shape(rule, src, m["tp"])
        except ValueError as error:
            errors.append(f"{tag} {error}")
            continue
        if target in dst and got != dst[target]:
            errors.append(f"{tag} 推导形状 {got}，实际声明 {dst[target]}")
    errors.extend(f"未使用源张量 {name}" for name in sorted(src.keys() - used))
    errors.extend(f"未映射目标 {name}" for name in sorted(dst.keys() - written))
    return errors


def self_test():
    require(not audit(DEMO), "合成示例未通过")
    cases = [
        (lambda m: m["targets"].update(scale=[9]), "推导形状"),
        (lambda m: m.update(tp=3), "整除"),
        (lambda m: m["checkpoint"].pop("q"), "缺少源"),
        (lambda m: m["rules"][0].update(transpose=False), "非合并维度"),
        (lambda m: m["rules"].append(m["rules"][1]), "重复写入"),
        (lambda m: m["rules"][0].update(shard_axis=2), "越界"),
        (lambda m: m["targets"].update(bias=[1]), "未映射目标"),
        (lambda m: m["checkpoint"].update(unused=[2]), "未使用源"),
        (lambda m: m["rules"][0].update(sources=["q", "k", "k"]), "重复读取"),
        (lambda m: m["rules"][1].update(transpose=True), "二维转置"),
        (lambda m: m["checkpoint"].update(k=[8, 3], v=[8, 5]), "整除"),
    ]
    for modify, expected in cases:
        m = copy.deepcopy(DEMO)
        modify(m)
        require(any(expected in s for s in audit(m)), f"未识别 {expected}")
    try:
        json.loads('{"k":1,"k":2}', object_pairs_hook=unique_object)
    except ValueError:
        pass
    else:
        raise ValueError("未识别重复键")
    print(f"PASS · {len(cases)+2} 项合成元数据检查")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("manifest", nargs="?", help="JSON 文件或 - 从标准输入读取")
    modes.add_argument("--demo", action="store_true", help="输出可直接送入检查器的合成 JSON")
    modes.add_argument("--self-test", action="store_true", help="运行内置自测")
    args = parser.parse_args()
    try:
        if args.demo:
            print(json.dumps(DEMO, ensure_ascii=False, indent=2))
        elif args.self_test:
            self_test()
        else:
            text = sys.stdin.read() if args.manifest == "-" else Path(args.manifest).read_text(encoding="utf-8-sig")
            manifest = json.loads(text, object_pairs_hook=unique_object)
            errors = audit(manifest)
            if errors:
                print(*errors, sep="\n", file=sys.stderr)
                return 1
            print(f"结构通过 · {len(manifest['targets'])} 个目标。仍需核对数值、权重顺序和各卡实际切片。")
        return 0
    except (OSError, ValueError) as exc:
        print(f"输入或自测错误 · {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
