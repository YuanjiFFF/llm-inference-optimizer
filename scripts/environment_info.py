"""Local runtime hints. Device presence and masks never prove availability."""
import argparse
import json
import os
import re
import stat
import sys
from importlib import metadata

PACKAGES = ("torch", "torch-npu", "transformers", "safetensors", "vllm",
            "vllm-ascend", "sglang", "triton", "onnxruntime", "onnxruntime-gpu",
            "torch-musa","torch-mlu","torch-supa","vllm-metax")
MASKS = {
    "nvidia": ("NVIDIA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"),
    "ascend": ("ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES", "NPU_VISIBLE_DEVICES"),
    "rocm": ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"),
}


def _count(raw):
    """Count simple lists; all, ranges, duplicates and invalid masks are unknown."""
    raw = raw.strip()
    if raw.lower() in ("", "-1", "none", "void"):
        return 0
    ids = [part.strip() for part in raw.split(",")]
    if len(ids) == len(set(ids)) and all(re.fullmatch(
            r"[0-9]+|(?:GPU|MIG|NPU)-[a-fA-F0-9-]+|MIG-GPU-[a-fA-F0-9-]+/[0-9]+/[0-9]+", i) for i in ids):
        return len(ids)
    return None


def _node_counts():
    counts = {"nvidia": 0, "ascend": 0, "drm_render": 0}
    if not sys.platform.startswith("linux"):
        return {}
    try:
        with os.scandir("/dev") as it:
            for entry in it:
                match = re.fullmatch(r"(nvidia|davinci)[0-9]+", entry.name)
                if match and stat.S_ISCHR(entry.stat(follow_symlinks=False).st_mode):
                    counts["ascend" if match[1] == "davinci" else "nvidia"] += 1
        if os.path.isdir("/dev/dri"):
            with os.scandir("/dev/dri") as it:
                for entry in it:
                    if re.fullmatch(r"renderD[0-9]+", entry.name) and stat.S_ISCHR(
                            entry.stat(follow_symlinks=False).st_mode):
                        counts["drm_render"] += 1  # May include non-compute devices.
    except OSError:
        return {}
    return counts


def _visibility(env, nodes):
    counts, warnings = {}, []
    for family, keys in MASKS.items():
        group = {key: _count(env[key]) for key in keys if key in env}
        counts.update(group)
        known = {value for value in group.values() if value is not None}
        if len(known) > 1:
            warnings.append(f"{family}:mask_counts_differ")
        if family in nodes and known and max(known) > nodes[family]:
            warnings.append(f"{family}:mask_exceeds_node_count")
    return {"visible_counts": counts, "possible_conflicts": warnings}


def backend_clues(packages, nodes):
    signatures = {
        "ascend": ("torch-npu","vllm-ascend"),
        "musa": ("torch-musa",), "mlu": ("torch-mlu",),
        "supa": ("torch-supa",), "metax": ("vllm-metax",), "nvidia": (),
    }
    signals = {}
    for family, names in signatures.items():
        reasons = [n for n in names if n in packages]
        if nodes.get(family):
            reasons.append("device_nodes")
        if reasons:
            signals[family] = reasons
    return signals


def detect():
    packages = {}
    for name in PACKAGES:
        try:
            version = metadata.version(name).partition("+")[0]
            if re.fullmatch(r"[0-9]{1,5}(?:\.[0-9]{1,10}){0,5}(?:(?:a|b|rc|\.dev|\.post)[0-9]{1,10})?", version):
                packages[name] = version
            else:
                packages[name] = "present"
        except Exception:
            continue  # Missing or unreadable metadata is not a runtime failure.
    nodes = _node_counts()
    return {"evidence": "hints_only", "scope": "current_process_environment",
            "runtime_verified": False, "device_availability": "not_checked", "os": sys.platform,
            "python": ".".join(map(str, sys.version_info[:3])), "packages": packages,
            "device_nodes": nodes, "backend_hints":backend_clues(packages,nodes), **_visibility(os.environ, nodes)}


def _test():
    info = detect()
    if (info["device_availability"] != "not_checked" or info["runtime_verified"]
            or info["scope"] != "current_process_environment"):
        raise RuntimeError("environment scope check failed")
    env = {"CUDA_VISIBLE_DEVICES": "GPU-abc123", "NVIDIA_VISIBLE_DEVICES": "0,1",
           "ASCEND_RT_VISIBLE_DEVICES": "4,5", "UNRELATED": "never_print"}
    result = _visibility(env, {"ascend": 1, "nvidia": 2})
    if set(backend_clues({"torch-supa":"present","torch-mlu":"present"},{"ascend":1}))!={"supa","mlu","ascend"}:
        raise RuntimeError("backend hints collapsed")
    if (result["visible_counts"] != {"CUDA_VISIBLE_DEVICES": 1, "NVIDIA_VISIBLE_DEVICES": 2,
                                     "ASCEND_RT_VISIBLE_DEVICES": 2}
            or result["possible_conflicts"] != ["nvidia:mask_counts_differ", "ascend:mask_exceeds_node_count"]
            or any(_count(v) is not None for v in ("all", "1-3", "0,0", "0,,1"))
            or any(_count(v) != 0 for v in ("", "-1", "none", "void"))):
        raise RuntimeError("visibility checks failed")
    return {"self_test": "pass"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    print(json.dumps(_test() if parser.parse_args().self_test else detect(), indent=2))
