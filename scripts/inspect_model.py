#!/usr/bin/env python3
"""Read a local config and find possible inference entry points. No model imports."""
import argparse
import hashlib
import json
import os
import re
import stat
import struct
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

MIB = 1024 * 1024
INDEX_LIMIT = 256
EXPERT_COUNTS = ("n_routed_experts", "num_routed_experts", "num_experts", "moe_num_experts",
                 "num_local_experts", "n_shared_experts", "num_shared_experts")
EXPERT_K = ("num_experts_per_tok", "num_experts_per_token", "moe_top_k", "router_top_k")
SCALES = ("embedding_multiplier", "attention_multiplier", "residual_multiplier",
          "logits_scaling", "routed_scaling_factor")
FIELDS = ("num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads",
          "num_key_value_heads", "head_dim", "moe_intermediate_size", "shared_expert_intermediate_size",
          "max_position_embeddings", "vocab_size", "tie_word_embeddings", "sliding_window",
          "kv_lora_rank", "qk_rope_head_dim", "v_head_dim",
          "linear_conv_kernel_dim", "linear_num_key_heads", "linear_num_value_heads",
          "linear_key_head_dim", "linear_value_head_dim",
          "mamba_d_state", "conv_kernel", "full_attention_interval")
ROLES = {
    "registry": rb"register_model|model_registry|modelregistry|model_mapping|model_architectures",
    "weights": rb"load_weights|load_checkpoint|weight_loader|load_state_dict|weights_iterator|read_checkpoint|memory_map_weights|mmap_weights",
    "forward": rb"def forward\b|::forward\(|fn forward\b|execute_model|model_runner|\bforward\s*\(",
    "scheduler": rb"class \w*Scheduler|::schedule\(|def schedule\b|schedule_batch|running_batch",
    "state": rb"kv_cache|kvcache|past_key_values|conv_state|recurrent_state|block_table|slot_mapping|key_cache|value_cache",
    "parallel": rb"tensor_parallel|all_reduce|allreduce|columnparallellinear|rowparallellinear",
}
SUFFIXES = {".py", ".cpp", ".cxx", ".cc", ".h", ".hpp", ".rs", ".cu", ".c", ".go"}
SKIP = {"venv", "node_modules", "build", "dist", "__pycache__", "vendor", "third_party"}


def safe(s):
    return (isinstance(s, str) and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+-]{0,95}", s)
            and not re.search(r"(?i)(?:sk-|gh[pousr]_|github_pat_|hf_|AKIA)[\w-]{12,}", s))


def read(path, limit):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("not plain file")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as src:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError("file type or size")
        data = src.read(limit + 1)
        if len(data) > limit:
            raise ValueError("size")
        return data


def obj(path, limit):
    def unique(pairs):
        d = dict(pairs)
        if len(d) != len(pairs):
            raise ValueError("duplicate keys")
        return d
    data = json.loads(read(path, limit), object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise ValueError("object required")
    return data


def position_fields(cfg, nested=False):
    """Summarize explicit declarations only, with bounded numeric M-RoPE sections."""
    result={}
    for k in ("rope_theta","rotary_emb_base","rotary_dim","partial_rotary_factor",
              "rotary_pct","n_positions","n_ctx"):
        if type(cfg.get(k)) in (int,float) and 0 < cfg[k] <= 2**48:
            result[k]=cfg[k]
    for k in ("rope_interleaved","rotary_interleaved","mrope_interleaved","alibi"):
        if type(cfg.get(k)) is bool:
            result[k]=cfg[k]
    if cfg.get("position_embedding_type") in ("learned","absolute","learned_absolute",
            "relative","relative_key","relative_key_query","alibi","rotary","rope","none"):
        result["position_embedding_type"]=cfg["position_embedding_type"]
    if nested:
        for k in ("type","rope_type"):
            if k in cfg:
                result[k]=cfg[k] if cfg[k] in ("default","linear","dynamic","dynamic_ntk","llama3",
                                               "longrope","yarn","mrope","su","ntk") else "other"
        for k in ("factor","low_freq_factor","high_freq_factor","original_max_position_embeddings",
                  "attention_factor","beta_fast","beta_slow"):
            if type(cfg.get(k)) in (int,float) and 0 < cfg[k] <= 2**48:
                result[k]=cfg[k]
        for k in ("short_factor","long_factor"):
            if isinstance(cfg.get(k),list):
                result[k+"_count"]=len(cfg[k])
    section=cfg.get("mrope_section")
    if isinstance(section,list):
        result["mrope_section_count"]=len(section)
        if 0 < len(section) <= 16 and all(type(n) is int and 0 <= n <= 65536 for n in section):
            result["mrope_section"]=list(section)
    return result


def layer_order(layers, interval):
    """Fingerprint all validated names. Bound the preview independently of layer count."""
    digest = hashlib.sha256(json.dumps(layers, separators=(",", ":")).encode("ascii")).hexdigest()
    order = dict(count=len(layers), first=layers[0], last=layers[-1], sha256=digest,
                 changes=0, first_change_indices=[], indices_by_type={}, indices_truncated=False)
    # An interval is a convention to check against the loader, never a replacement for the list.
    check_interval = interval and ("full_attention" in layers or "linear_attention" in layers)
    for i, name in enumerate(layers):
        if i and name != layers[i-1]:
            order["changes"] += 1
            if order["changes"] <= 8:
                order["first_change_indices"].append(i)
        groups = order["indices_by_type"]
        if i < INDEX_LIMIT and (name in groups or len(groups) < 16):
            groups.setdefault(name, []).append(i)
        else:
            order["indices_truncated"] = True
        if check_interval and ((name == "full_attention") != ((i+1) % interval == 0)):
            order.setdefault("first_interval_mismatch", i)
    return order


def summarize(cfg):
    summary = {k: cfg[k] for k in FIELDS if type(cfg.get(k)) is int
               and k!="tie_word_embeddings" and 0 <= cfg[k] <= 2**48}
    for key in ("tie_word_embeddings", "attn_output_gate"):
        if type(cfg.get(key)) is bool:
            summary[key]=cfg[key]
    # Preserve declaration names. A rank-local count is not a global routing width.
    for key in (*EXPERT_COUNTS, *EXPERT_K, *SCALES, "norm_topk_prob", "router_pre_softmax"):
        value = cfg.get(key)
        if value is None:
            continue
        if key in SCALES:
            ok = type(value) in (int, float) and 0 < value <= 2**48
        elif key in EXPERT_COUNTS or key in EXPERT_K:
            ok = type(value) is int and (1 if key in EXPERT_K else 0) <= value <= 2**48
        else:
            ok = type(value) is bool
        if ok:
            summary[key] = value
        else:
            summary.setdefault("unverified_numeric_fields", []).append(key)
    if cfg.get("scoring_func") in ("softmax", "sigmoid"):
        summary["scoring_func"] = cfg["scoring_func"]
    if cfg.get("mamba_ssm_dtype") in ("float16","float32","bfloat16","fp16","fp32","bf16",
                                       "torch.float16","torch.float32","torch.bfloat16","auto"):
        summary["mamba_ssm_dtype"]=cfg["mamba_ssm_dtype"]
    summary.update(position_fields(cfg))
    for name in ("rope_scaling","rope_parameters"):
        if name not in cfg:
            continue
        item=cfg[name]
        if item is None:
            summary[name]=None
        elif isinstance(item,dict):
            block=position_fields(item,nested=True)
            for layer in ("full_attention","sliding_attention","local_attention","global_attention"):
                if isinstance(item.get(layer),dict):
                    block[layer]=position_fields(item[layer],nested=True)
            summary[name]=block or {"unrecognized":True}
        else:
            summary[name]={"invalid":True}
    for k in ("model_type", "torch_dtype", "dtype"):
        if safe(cfg.get(k)):
            summary[k] = cfg[k]
    if isinstance(cfg.get("architectures"), list):
        summary["architectures"] = [s for s in cfg["architectures"][:8] if safe(s)]
    if cfg.get("model_type")=="gpt2" or any(x.startswith("GPT2") for x in summary.get("architectures",[])):
        for alias,canonical in (("n_head","num_attention_heads"),("n_embd","hidden_size"),
                                ("n_layer","num_hidden_layers"),("n_positions","max_position_embeddings")):
            value=cfg.get(alias)
            if type(value) is int and 0 < value <= 2**48:
                if canonical not in cfg:
                    summary[canonical]=value
                    summary.setdefault("field_sources",{})[canonical]=alias
                elif summary.get(canonical)!=value:
                    summary.setdefault("alias_conflicts",[]).append([canonical,alias])
    layers = cfg.get("layer_types")
    if isinstance(layers, list) and layers and all(safe(s) for s in layers):
        summary["layer_types"] = dict(Counter(layers).most_common(16))
        summary["layer_order"] = layer_order(layers, summary.get("full_attention_interval"))
    elif layers is not None:
        summary["invalid_layer_types"] = True
    if isinstance(cfg.get("vision_config"),dict):
        summary["vision_declared"]=True
    quant = cfg.get("quantization_config")
    summary["quantization_fields"] = [k for k in ("quantization_config", "quantization", "quant_method",
                                     "load_in_8bit", "load_in_4bit", "compression_config") if k in cfg]
    method = quant.get("quant_method") if isinstance(quant, dict) else cfg.get("quant_method")
    if safe(method):
        summary["quant_method"] = method
    return summary


def index_summary(model):
    try:
        weights = obj(model / "model.safetensors.index.json", 16 * MIB)["weight_map"]
        if not isinstance(weights, dict) or not weights or not all(
                isinstance(name, str) and name and isinstance(v, str) and v.endswith(".safetensors")
                for name, v in weights.items()):
            raise ValueError("bad index")
        return {"status": "index_only", "tensors": len(weights),
                "declared_shards": len(set(weights.values()))}
    except FileNotFoundError:
        return {"status": "no_default_index"}
    except (OSError, KeyError, ValueError, RecursionError):
        return {"status": "unreadable_invalid_or_oversized"}


RAW_HEADER = struct.Struct("<7i")


def raw_layout(path):
    """Test the legacy llama2.c layout. Its seven integers carry no magic or model identity."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("expected regular file")
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("expected regular file")
        data = os.read(fd, RAW_HEADER.size)
    finally:
        os.close(fd)
    if len(data) != RAW_HEADER.size:
        return dict(selection="invalid_header")
    dim, ff, layers, heads, kv, signed_vocab, length = RAW_HEADER.unpack(data)
    vocab = abs(signed_vocab)
    if (min(dim, ff, layers, heads, kv, vocab, length) <= 0 or vocab >= 2**31
            or dim % heads or heads % kv or (dim // heads) % 2):
        return dict(selection="invalid_header")
    width = dim // heads
    # Embeddings, two RMS vectors per layer, Q/K/V/O, three FFN matrices,
    # final RMS, two old RoPE tables, and (negative vocab only) a separate output head.
    count = vocab * dim * (1 if signed_vocab > 0 else 2)
    count += layers * (2 * dim + 2 * dim**2 + 2 * dim * width * kv + 3 * dim * ff)
    count += dim + length * width
    if st.st_size != RAW_HEADER.size + count * 4:
        return dict(selection="size_mismatch")
    dims = dict(hidden_size=dim, intermediate_size=ff, num_hidden_layers=layers,
                num_attention_heads=heads, num_key_value_heads=kv, head_dim=width,
                vocab_size=vocab, max_position_embeddings=length,
                tie_word_embeddings=signed_vocab > 0)
    return dict(selection="single", format="llama2.c-v0", storage_layout="float32_le",
                dimensions=dims, file_bytes=st.st_size, evidence="header_and_size_only")


def raw_candidate(folder, names=None, headers=False):
    """Bounded direct directory only. Name and size hints never establish a file format."""
    item = dict(runtime_verified=False)
    try:
        if names is None:
            names = set()
            with os.scandir(folder) as entries:
                for i, entry in enumerate(entries):
                    if i >= 5000:
                        return None
                    if not entry.name.startswith("."):
                        names.add(entry.name)
        bins = [n for n in names if n.lower().endswith(".bin")]
        weights = [n for n in bins if not re.match(r"^(?:tok(?:enizer)?|vocab)(?:[0-9_.-]|$)", n, re.I)]
        if not weights:
            return None
        if len(weights) != 1:
            return dict(item, selection="ambiguous")
        name = weights[0]
        path = folder / name
        st = path.lstat()
        if not stat.S_ISREG(st.st_mode):
            return dict(item, selection="incomplete")
        if not headers:
            # Avoid selecting arbitrary data files or ordinary PyTorch checkpoints.
            named = re.search(r"(?:\d+[kmbt]|^(?:model|weights|checkpoint|llama))[-_.0-9]*\.bin$", name, re.I)
            if not named or st.st_size <= RAW_HEADER.size or (st.st_size - RAW_HEADER.size) % 4:
                return None
            return dict(item, selection="unverified", evidence="name_and_size_only")
        item.update(raw_layout(path))
        if item["selection"] == "single" and any(n.lower().endswith((".safetensors", ".gguf")) for n in names):
            item.update(selection="conflict", conflicts=["multiple_weight_formats"])
        return item
    except (OSError, ValueError):
        return dict(item, selection="incomplete")


def inspect_raw(model, report, headers, source_config):
    item = raw_candidate(model, headers=headers)
    if not item:
        return
    if item["selection"] == "single":
        conflicts = set()
        if "config_unreadable_invalid_or_oversized" in report["issues"]:
            conflicts.add("config")
        for section in ("config", "text_config"):
            config = report.get(section, {})
            original = source_config if section == "config" else source_config.get("text_config")
            for key, value in item["dimensions"].items():
                if key in config and config[key] != value:
                    conflicts.add(key)
                if (isinstance(original, dict) and key in original and
                        (type(original[key]) is not type(value) or original[key] != value)):
                    conflicts.add(key)
            if config.get("alias_conflicts"):
                conflicts.add("alias_conflicts")
        if conflicts:
            item.update(selection="conflict", conflicts=sorted(conflicts))
        elif "missing_config" in report["issues"]:
            report["issues"].remove("missing_config")
    elif "config" in report and item["selection"] != "conflict":
        # A normal model directory may contain unrelated files such as PyTorch shards.
        return
    report["raw_checkpoint"] = item
    if item["selection"] != "single":
        report["issues"].append("raw_checkpoint_" + item["selection"])


def scan(root, names):
    patterns = ROLES.copy()
    if names:
        patterns["declared_name"] = (rb"\b(?:" + b"|".join(re.escape(s.encode()) for s in sorted(names)) + rb")\b")
    patterns = {k: re.compile(v, re.I) for k, v in patterns.items()}
    hits = {k: [] for k in patterns}
    queue = [root]
    nfiles = total = entries = skipped = 0
    limited = False
    own_scripts = Path(__file__).resolve().parent
    while queue and not limited:
        current = queue.pop(0)
        if current.absolute() == own_scripts:
            continue
        try:
            children = []
            with os.scandir(current) as it:
                for e in it:
                    entries += 1
                    if entries > 12000:
                        limited = True
                        break
                    if safe(e.name) and e.name not in SKIP:
                        children.append(e.name)
        except OSError:
            skipped += 1
            continue
        for name in sorted(children):
            p = current / name
            rel = p.relative_to(root)
            try:
                mode = p.lstat().st_mode
                if stat.S_ISDIR(mode):
                    if len(rel.parts) <= 12:
                        queue.append(p)
                    else:
                        skipped += 1
                    continue
                if not stat.S_ISREG(mode) or p.suffix.lower() not in SUFFIXES:
                    continue
                if nfiles >= 3000 or total >= 32 * MIB:
                    limited = True
                    break
                data = read(p, 512 * 1024)
                # A portable helper embeds inference keywords, even after a rename.
                if p.suffix.lower()==".py" and b"# inference-agent-cli: built-in diagnostics" in data[:130].splitlines():
                    continue
            except (OSError, ValueError):
                skipped += 1
                continue
            nfiles += 1
            total += len(data)
            for key, pattern in patterns.items():
                if len(hits[key]) < 4:
                    match = pattern.search(data)
                    if match:
                        hits[key].append({"file": rel.as_posix(), "line": 1 + data.count(b"\n", 0, match.start())})
    return {"files_read": nfiles, "skipped": skipped, "budget_exhausted": limited, "hints": hits}


def inspect(model, framework, headers=False):
    report = {"evidence": "static_hints_only", "runtime_verified": False, "issues": []}
    names = set()
    if model is None or model.is_symlink() or not model.is_dir():
        report["issues"].append("model_directory_unavailable")
    else:
        report["index"] = index_summary(model)
        cfg = {}
        try:
            cfg = obj(model / "config.json", 2 * MIB)
            if not cfg:
                raise ValueError("empty config")
            report["config"] = summarize(cfg)
            if isinstance(cfg.get("text_config"), dict):
                report["text_config"] = summarize(cfg["text_config"])
            for section in ("config", "text_config"):
                block = report.get(section, {})
                names.update(block.get("architectures", []))
                if block.get("model_type"):
                    names.add(block["model_type"])
            if not names:
                report["issues"].append("no_architecture_identifier")
        except FileNotFoundError:
            report["issues"].append("missing_config")
        except (OSError, ValueError, RecursionError):
            report["issues"].append("config_unreadable_invalid_or_oversized")
        inspect_raw(model, report, headers, cfg)
    if framework is None or framework.is_symlink() or not framework.is_dir():
        report["issues"].append("framework_directory_unavailable")
    else:
        report["framework"] = scan(framework, names)
        if not report["framework"]["files_read"]:
            report["issues"].append("no_source_files_read")
    return report


def demo(root):
    (root / "config.json").write_text(json.dumps({"architectures": ["ToyLM"], "text_config": {
        "model_type": "toy_text", "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "dtype": "bfloat16", "layer_types": ["full_attention", "linear_attention"]}}))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"q": "toy.safetensors"}}))
    (root / "toy.py").write_text('raise RuntimeError("never run")\n# register_model ToyLM\n'
                                 'def load_weights(): pass\ndef forward(kv_cache): pass\nclass Scheduler: pass\n')
    out = inspect(root, root)
    out["synthetic"] = True
    return out


def self_test(root):
    def check(ok):
        if not ok:
            raise ValueError("self-test failed")
    out = demo(root)
    check("rope_theta" not in out["text_config"] and "rope_scaling" not in out["text_config"])
    sample=summarize({"rope_theta":100000.0,"rope_interleaved":False,
                      "rope_parameters":{"full_attention":{"rope_theta":5e5,"rope_type":"default"}},
                      "rope_scaling":{"factor":8.0,"type":"linear","secret":"never","extra":[1,2]},
                      "tie_word_embeddings":True})
    check(sample["rope_scaling"]=={"factor":8.,"type":"linear"} and sample["rope_interleaved"] is False)
    check(sample["rope_parameters"]["full_attention"]["rope_theta"]==500000)
    check(sample["rope_theta"]==100000 and sample["tie_word_embeddings"] is True)
    bad=summarize({"rope_theta":float("inf"),"rope_interleaved":1,"tie_word_embeddings":2,
                   "rope_scaling":{"factor":True,"type":"NEVER_SHARE","key":"SECRET"}})
    check("rope_theta" not in bad and "tie_word_embeddings" not in bad and "rope_interleaved" not in bad)
    check(bad["rope_scaling"]=={"type":"other"})
    gpt=summarize(dict(model_type="gpt2",n_head=12,n_embd=768,n_layer=6,n_positions=1024))
    check(gpt["num_attention_heads"]==12 and gpt["hidden_size"]==768 and
          gpt["num_hidden_layers"]==6 and gpt["max_position_embeddings"]==1024)
    check("rope_theta" not in gpt and "tie_word_embeddings" not in gpt)
    check("hidden_size" not in summarize(dict(model_type="other",n_embd=512)))
    check(summarize(dict(model_type="gpt2",hidden_size=768,n_embd=512))["alias_conflicts"])
    layers = (["linear_attention"]*3 + ["full_attention"])*6
    original = summarize(dict(layer_types=layers, full_attention_interval=4, linear_key_head_dim=64,
                              linear_value_head_dim=96, mamba_ssm_dtype="float32", attn_output_gate=True,
                              rope_parameters=dict(mrope_section=[11,11,10], mrope_interleaved=True)))
    order = original["layer_order"]
    check(order["indices_by_type"]["full_attention"] == [3,7,11,15,19,23])
    check(not order["indices_truncated"] and "first_interval_mismatch" not in order)
    check(original["linear_key_head_dim"] == 64 and original["linear_value_head_dim"] == 96
          and original["mamba_ssm_dtype"] == "float32" and original["attn_output_gate"] is True)
    check(original["rope_parameters"] == dict(mrope_section_count=3, mrope_section=[11,11,10],
                                               mrope_interleaved=True))
    layers[19], layers[20] = layers[20], layers[19]
    moved = summarize(dict(layer_types=layers, full_attention_interval=4))["layer_order"]
    check(order["first_change_indices"] == moved["first_change_indices"] and order["sha256"] != moved["sha256"])
    check(moved["first_interval_mismatch"] == 19)
    long = ["linear_attention"] * INDEX_LIMIT + ["full_attention"]
    tail = layer_order(long, None)
    check(tail["indices_truncated"] and len(tail["indices_by_type"]["linear_attention"]) == INDEX_LIMIT)
    check(tail["sha256"] != layer_order(long[:-1] + ["linear_attention"], None)["sha256"])
    check(layer_order(["block"+str(i) for i in range(17)], None)["indices_truncated"])
    for layers in ([], ["linear_attention", False], "full_attention", ["sk-NeverPrintThis"]):
        bad = summarize(dict(layer_types=layers, attn_output_gate=1, mamba_ssm_dtype="NeverPrintThis",
                             mrope_interleaved=0, mrope_section=[0,True], linear_value_head_dim=True))
        check(bad == dict(invalid_layer_types=True, mrope_section_count=2, quantization_fields=[]))
    check("mrope_section" not in summarize(dict(mrope_section=[1]*17)))
    granite = dict(num_local_experts=32, num_experts_per_tok=8, embedding_multiplier=12.0,
                   attention_multiplier=0.015625, residual_multiplier=0.22, logits_scaling=6.0)
    check(summarize(granite) == dict(granite, quantization_fields=[]))
    invalid = dict(num_experts_per_tok=0, num_local_experts=True, n_shared_experts=-1,
                   logits_scaling=float("inf"), embedding_multiplier=float("nan"),
                   router_pre_softmax="secret", norm_topk_prob=1, attention_multiplier=False)
    result = summarize(invalid)
    check(set(result["unverified_numeric_fields"]) == set(invalid) and not result.keys() & invalid.keys())
    check("secret" not in json.dumps(result))
    check(summarize(dict(norm_topk_prob=False, n_shared_experts=0, num_experts=None)) ==
          dict(norm_topk_prob=False, n_shared_experts=0, quantization_fields=[]))
    check(not out["issues"] and out["text_config"]["num_key_value_heads"] == 2)
    check(out["framework"]["hints"]["declared_name"][0]["line"] == 2 and out["index"]["tensors"] == 1)
    check("never run" not in json.dumps(out) and str(root) not in json.dumps(out))
    helper=root/"renamed.py"
    helper.write_bytes(b"#!/usr/bin/env python3\r\n# inference-agent-cli: built-in diagnostics\r\n"
                       b"# model_registry load_weights def forward kv_cache")
    revised=inspect(root,root)
    check(revised["framework"]["files_read"]==1 and "renamed.py" not in json.dumps(revised))
    cfg = root / "config.json"
    cfg.write_text('{"model_type":"toy","quantization_config":{"quant_method":"int8"},"key":"NEVER_SHARE"}')
    out = inspect(root, root)
    check(out["config"]["quant_method"] == "int8" and "NEVER_SHARE" not in json.dumps(out))
    cfg.write_text('{"model_type":1,"model_type":2}')
    check(bool(inspect(root, root)["issues"]))
    cfg.unlink()
    check("missing_config" in inspect(root, root)["issues"])
    (root / "large.py").write_bytes(b"#" * (512 * 1024 + 1))
    if os.name == "posix":
        cfg.symlink_to(root / "model.safetensors.index.json")
        (root / "link.py").symlink_to(root / "toy.py")
        out = inspect(root, root)
        check("config" not in out and out["framework"]["files_read"] == 1)
    check(inspect(root, root)["framework"]["skipped"] >= 1)
    # Header plus a sparse placeholder of the expected size tests layout only.
    binary = root / "legacy"
    binary.mkdir()
    with (binary / "model.bin").open("wb") as stream:
        stream.write(RAW_HEADER.pack(64, 172, 5, 8, 4, 512, 512))
        stream.truncate(1056540)
    check(raw_candidate(binary)["selection"] == "unverified")
    item = raw_candidate(binary, headers=True)
    check(item["selection"] == "single" and item["dimensions"]["head_dim"] == 8)
    check(not item["runtime_verified"])
    return {"self_test": "pass", "synthetic": True}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--framework", type=Path)
    ap.add_argument("--headers", action="store_true", help="check one legacy llama2.c binary header and file size")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.demo or args.self_test:
        if args.model or args.framework:
            ap.error("choose demonstration or real paths")
        with TemporaryDirectory() as tmp:
            result = (demo if args.demo else self_test)(Path(tmp))
    elif args.model and args.framework:
        result = inspect(args.model, args.framework, headers=args.headers)
    else:
        ap.error("--model and --framework are required together")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(bool(result.get("issues")))


if __name__ == "__main__":
    sys.exit(main())
