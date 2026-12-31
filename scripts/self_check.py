#!/usr/bin/env python3
"""Run the bundled offline checks without scanning the caller's project."""
from pathlib import Path
import subprocess
import sys

CHECKS = ("inspect_model", "environment_info", "extensions", "start", "check_weights",
          "check_trace", "cache_plan", "check_routes", "gguf_info", "split_eval", "probe", "compare", "arrival", "service_report",
          "engine_map", "checkpoint", "capacity", "timeline", "progress", "baseline", "lab", "device_cases", "page_probe", "office_probe", "vision_probe",
          "profile_trace", "autotune", "media_report", "report")


def main():
    root = Path(__file__).resolve().parent
    failed = []
    for name in CHECKS:
        try:
            task = subprocess.run([sys.executable, "-B", str(root/(name+".py")), "--self-test"],
                                  cwd=root.parent, stdin=subprocess.DEVNULL, timeout=45)
            if task.returncode:
                failed.append(name)
        except (OSError, subprocess.TimeoutExpired):
            failed.append(name)
    if failed:
        print("未通过的检查 " + ", ".join(failed), file=sys.stderr)
        return 1
    print(f"{len(CHECKS)} 组离线检查通过。含合成 CPU 演示。未加载用户模型或调用推理服务。")
    return 0


if __name__=="__main__":
    sys.exit(main())
