#!/usr/bin/env python3
"""Bounded metadata audit of a single, little-endian GGUF v3 model. No tensor reads."""
import argparse
import io
import json
import math
import os
import re
import stat
import struct
from collections import Counter
from pathlib import Path

from inspect_model import obj

LIMIT = 64 << 20
FORMATS = {0:"B", 1:"b", 2:"H", 3:"h", 4:"I", 5:"i", 6:"f", 7:"B", 10:"Q", 11:"q", 12:"d"}
TYPES = dict(enumerate(("F32 F16 Q4_0 Q4_1 - - Q5_0 Q5_1 Q8_0 Q8_1 Q2_K Q3_K Q4_K Q5_K Q6_K "
                       "Q8_K IQ2_XXS IQ2_XS IQ3_XXS IQ1_S IQ4_NL IQ3_S IQ2_S IQ4_XS I8 I16 I32 I64 "
                       "F64 IQ1_M BF16 - - - TQ1_0 TQ2_0 - - - MXFP4 NVFP4 Q1_0 Q2_0 F8_E4M3").split()))
WIDTH = dict(F32=4, F16=2, BF16=2, I8=1, I16=2, I32=4, I64=8, F64=8)
# Names in llama.cpp's Granite converter. Compare stored numbers, not execution semantics.
INTS = {"block_count":"num_hidden_layers", "context_length":"max_position_embeddings",
        "embedding_length":"hidden_size", "feed_forward_length":"intermediate_size",
        "attention.head_count":"num_attention_heads", "attention.head_count_kv":"num_key_value_heads",
        "expert_count":"num_local_experts", "expert_used_count":"num_experts_per_tok",
        "vocab_size":"vocab_size"}
FLOATS = {"attention.scale":"attention_multiplier", "embedding_scale":"embedding_multiplier",
          "residual_scale":"residual_multiplier", "logit_scale":"logits_scaling",
          "attention.layer_norm_rms_epsilon":"rms_norm_eps", "rope.freq_base":"rope_theta"}
ARCH = {"granite", "granitemoe", "llama", "qwen2", "qwen2moe", "qwen3", "qwen3moe",
        "gemma", "gemma2", "gemma3", "gpt2", "deepseek", "deepseek2", "phi3", "mamba"}


class InvalidHeader(ValueError):
    """Report only fixed, non-sensitive diagnostic messages."""


def need(ok, reason):
    if not ok:
        raise InvalidHeader(reason)


def config_audit(arch, values, cfg):
    if cfg is None:
        return None
    need(isinstance(cfg, dict), "配置必须是 JSON 对象")
    if arch not in ("granite", "granitemoe") or cfg.get("model_type") != arch:
        return dict(status="not_comparable", reason="模型类型不同或无已确认的字段映射")
    good, bad, skipped = [], [], []
    for field, name in (INTS | FLOATS).items():
        a, b = values.get(field), cfg.get(name)
        if a is None or b is None:
            skipped.append(field)
            continue
        need(type(b) in (int, float) and abs(b) <= 1e100 and
             (field not in INTS or type(b) is int), "配置数值无效")
        same = a == b if field in INTS else math.isclose(a, b, rel_tol=1e-6, abs_tol=0)
        (good if same else bad).append(field)
    return dict(status="different" if bad else ("checked" if good else "not_comparable"),
                matched=good, mismatched=bad, skipped=skipped)


def parse(f, size, config=None):
    def take(n):
        need(0 <= n <= min(LIMIT, size)-f.tell(), "头部越界或超过 64 MiB")
        b = f.read(n)
        need(len(b) == n, "头部截断")
        return b

    def val(fmt):
        return struct.unpack("<"+fmt, take(struct.calcsize("<"+fmt)))[0]

    def string(cap=1<<20):
        n = val("Q")
        need(n <= cap, "字符串长度超过限制")
        return take(n).decode("utf-8")

    def name(cap):
        s = string(cap)
        need(re.fullmatch(r"[A-Za-z0-9_.+-]+", s), "名称为空或包含不支持的字符")
        return s

    def value(t, key):
        if t in FORMATS:
            x = val(FORMATS[t])
            need(math.isfinite(x) and (t != 7 or x in (0,1)), "标量无效")
            return bool(x) if t == 7 else x
        if t == 8:
            if key == "general.architecture":
                return string(64)
            string()
            return None
        need(t == 9, "未知元数据类型")
        subtype, n = val("I"), val("Q")
        need(n <= 2_000_000 and (subtype in FORMATS or subtype == 8), "数组过大或类型不支持")
        if subtype == 8:
            for _ in range(n):
                string()
        else:
            # Skip arrays such as tokenizer scores. Their values are outside this audit.
            count = n*struct.calcsize("<"+FORMATS[subtype])
            need(count <= min(LIMIT, size)-f.tell(), "元数据数组越界")
            f.seek(count, 1)
        return None

    need(take(4) == b"GGUF" and val("I") == 3, "仅支持小端 GGUF v3")
    n, nkv = val("Q"), val("Q")
    need(0 < n <= 100000 and 0 < nkv <= 65536, "张量或元数据计数超限")
    meta = {}
    for _ in range(nkv):
        key = name(256)
        need(key not in meta, "重复元数据键")
        meta[key] = value(val("I"), key)
    arch = meta.get("general.architecture")
    need(isinstance(arch, str) and re.fullmatch("[a-z0-9_-]{1,64}",arch), "架构声明无效")
    for field, expected in (("split.no",0), ("split.count",1), ("split.tensors.count",n)):
        x = meta.get(field, expected)
        need(type(x) is int and x == expected, "需要完整单分片模型")
    align = meta.get("general.alignment",32)
    need(type(align) is int and 8 <= align <= 65536 and not align & (align-1), "对齐无效")
    values, unsupported = {}, []
    for field in INTS | FLOATS:
        key = arch+"."+field
        if key not in meta:
            continue
        x = meta[key]
        if x is None and arch not in ("granite", "granitemoe"):
            unsupported.append(field)
            continue
        if field in INTS:
            allow_zero = field in ("expert_count","expert_used_count") and arch != "granitemoe"
            need(type(x) is int and x >= (0 if allow_zero else 1), "整型架构元数据无效")
        else:
            need(type(x) in (float, int) and math.isfinite(x), "倍率或浮点元数据无效")
        if arch in ("granitemoe","granite") and field == "logit_scale":
            need(x != 0, "Granite 输出缩放除数不能为零")
        values[field] = x
    if "expert_count" in values and "expert_used_count" in values:
        need(values["expert_used_count"] <= values["expert_count"], "top-k 超过专家数")
    seen, offsets, counts = set(), [], Counter()
    for _ in range(n):
        tensor = name(64)
        need(tensor not in seen, "重复张量名")
        seen.add(tensor)
        rank = val("I")
        need(1 <= rank <= 4, "维度数量无效")
        elems = math.prod(val("Q") for _ in range(rank))
        need(0 < elems < 2**63, "张量元素数无效")
        dtype, off = TYPES.get(val("I"), "-"), val("Q")
        need(dtype != "-" and off % align == 0, "未知类型或偏移未对齐")
        counts[dtype] += 1
        offsets.append((off, elems*WIDTH.get(dtype,0)))
    start = (f.tell()+align-1)//align*align
    need(start <= min(size,LIMIT), "数据起点越界")
    end, unknown = 0, 0
    for off, length in sorted(offsets):
        need(end <= off < size-start and off+length <= size-start, "偏移重复、重叠或越界")
        end = off+max(length,1)
        unknown += int(not length)
    return dict(version=3, architecture=arch if arch in ARCH else "unlisted", tensors=n,
                metadata_count=nkv, metadata=values, unsupported_fields=unsupported,
                dtype_counts=dict(counts), data_offset=start, file_bytes=size, alignment=align,
                ranges_verified=not unknown, unverified_tensors=unknown,
                config_audit=config_audit(arch, values, config), runtime_verified=False,
                scope="只检查头部。未计算长度的类型只查起点，实际范围未验证。未验证权重内容、分词、运行精度或推理等价性。")


def inspect(path, config=None):
    need(stat.S_ISREG(path.lstat().st_mode), "模型须为普通文件")
    fd = os.open(path, os.O_RDONLY | getattr(os,"O_NOFOLLOW",0) | getattr(os,"O_NONBLOCK",0))
    with os.fdopen(fd, "rb", buffering=0) as f:
        info = os.fstat(fd)
        need(stat.S_ISREG(info.st_mode), "模型须为普通文件")
        return parse(f, info.st_size, config)


def self_test():
    def u(n):
        return struct.pack("<I",n)
    def q(n):
        return struct.pack("<Q",n)
    def s(x):
        return q(len(x))+x
    arch = s(b"general.architecture")+u(8)+s(b"granitemoe")
    experts = s(b"granitemoe.expert_count")+u(4)+u(8)
    def tensor(name=b"a", dim=8, dtype=0, off=0):
        return s(name)+u(1)+q(dim)+u(dtype)+q(off)
    def file(t=(tensor(),), kv=(arch,experts), size=32):
        head = b"GGUF"+u(3)+q(len(t))+q(len(kv))+b"".join(kv+t)
        return head+b"\0"*((-len(head))%32+size)
    def audit(data, cfg=None):
        return parse(io.BytesIO(data),len(data),cfg)
    cfg = dict(model_type="granitemoe", num_local_experts=8)
    a = audit(file((tensor(),tensor(b"b",16,1,32),tensor(b"c",16,30,64)),size=96),cfg)
    need(a["ranges_verified"] and a["config_audit"]["matched"] == ["expert_count"], "范围或配置错误")
    need(audit(file(),dict(cfg,num_local_experts=7))["config_audit"]["status"]=="different", "未发现配置差异")
    need(not audit(file((tensor(dtype=2),)))["ranges_verified"], "未知长度误判")
    bad = [file()[:-1], file((tensor(),tensor())), file((tensor(),tensor(b"b"))),
           file(kv=(arch,arch)), file(kv=(arch,experts,s(b"granitemoe.expert_used_count")+u(4)+u(9))),
           file(kv=(arch, s(b"granitemoe.logit_scale")+u(6)+u(0))),
           file(kv=(arch, s(b"split.count")+u(2)+b"\2\0")),
           file(kv=(arch, s(b"bad")+u(9)+u(8)+q(2**62))), file(kv=(q(2**62),)), b"bad"]
    bad += [file((t,)) for t in (tensor(b""),tensor(dim=0),tensor(dim=2**63),tensor(dtype=99),
                                  tensor(off=32),tensor(off=1),tensor(dtype=30,dim=17),tensor(dtype=1,dim=17))]
    for blob in bad:
        try:
            audit(blob)
        except ValueError:
            continue
        raise RuntimeError("未拒绝无效 GGUF")
    print(f"PASS · GGUF 头部、配置与范围检查，含 {len(bad)} 个反例")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", nargs="?", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        if args.model or args.config:
            p.error("请单独自测")
        self_test()
        return 0
    if not args.model:
        p.error("请指定模型")
    try:
        config = obj(args.config, 4<<20) if args.config else None
        result = inspect(args.model,config)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return int((result["config_audit"] or {}).get("status") == "different")
    except InvalidHeader as exc:
        p.error(str(exc))
    except (ValueError, RecursionError, OSError, OverflowError):
        p.error("无法读取或核验文件，请检查文件格式、头部边界和配置")


if __name__ == "__main__":
    raise SystemExit(main())
