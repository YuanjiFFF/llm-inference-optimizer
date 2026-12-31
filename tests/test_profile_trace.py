"""Exercise the profiler through its public command interface."""
import gzip
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

PROBE = Path(__file__).resolve().parents[1] / "scripts" / "profile_trace.py"


class ProfileTests(unittest.TestCase):
    def run_case(self, value, *args, error=False, source_map=None):
        with TemporaryDirectory() as d:
            target = Path(d) / "private-path"
            if isinstance(value, bytes):
                target.write_bytes(value)
            else:
                target.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")
            if source_map is not None:
                source = Path(d) / "secret-map.json"
                source.write_text(json.dumps(source_map), encoding="utf-8")
                args += ("--source-map", str(source))
            result = subprocess.run([sys.executable, "-B", str(PROBE), str(target), "--json", *args],
                                    capture_output=True, encoding="utf-8", timeout=10)
        for marker in ("secret", "private-path", "Traceback"):
            self.assertNotIn(marker, result.stdout + result.stderr)
        self.assertEqual(result.returncode, 2 if error else 0, result.stderr)
        if not error:
            return json.loads(result.stdout)

    def test_compressed_trace(self):
        events = [dict(ph="X", ts=0, dur=25, name="secret_nccl", cat="cpu_op"),
                  dict(ph="X", ts=1, dur=10, name="secret_gemm", cat="kernel"),
                  dict(ph="X", ts=5, dur=3, name="gemm", cat="kernel"),
                  dict(ph="X", ts=10, dur=3, name="hccl", cat="kernel")]
        result = self.run_case(gzip.compress(json.dumps(dict(traceEvents=events)).encode()))
        self.assertEqual(result["host_active_us"], 25)
        self.assertEqual((result["active_us"], result["bottleneck"]), (12, "compute"))
        self.assertEqual(result["hotspots"][0]["exclusive_us"], 9)
        self.assertEqual(result["groups"][0]["overlap_us"], 1)
        self.assertFalse(result["synthetic"])
        self.assertNotIn("cpu", result)

    def test_cpu_named_operations_and_phases(self):
        op = dict(ph="X", cat="cpu_op", pid=1, tid=2, name="matmul", ts=1, dur=55)
        rows = [op, dict(op, name="prefill", ts=0, dur=60), dict(op, name="decode", ts=60, dur=40),
                dict(op, name="matmul", ts=61, dur=25), dict(op, name="softmax", ts=88, dur=10)]
        source = dict(kernels=[dict(operation=name, path="secret.c", line=3, patterns=["secret"])
                              for name in ("matmul", "softmax", "matmul")])
        for mapping in (source, {"implementation": source}):
            result = self.run_case(rows, source_map=mapping)
            self.assertEqual((result["bottleneck"], result["host_active_us"]), ("host", 100))
            cpu = result["cpu"]
            self.assertEqual(cpu["focus"], "compute")
            self.assertEqual(cpu["operations"][0], dict(operation="matmul", active_us=80,
                             exclusive_us=80, share_pct=80, events=2, source_indices=[0, 2]))
            self.assertEqual((cpu["unassigned_us"], cpu["overlap_us"]), (10, 0))
            self.assertEqual([(r["phase"], r["exclusive_us"]) for r in cpu["phases"]],
                             [("prefill", 60), ("decode", 40)])
            self.assertEqual((cpu["phase_overlap_us"], cpu["phase_unassigned_us"]), (0, 0))

    def test_cpu_threads_and_nesting(self):
        # Drop parent time only for well-nested events on a known thread.
        top = dict(ph="X", cat="cpu_op", pid=1, tid=2, name="aten::matmul", ts=0, dur=100)
        child = dict(top, name="aten::mm", ts=10, dur=80)
        inner = dict(top, name="softmax", ts=15, dur=5)
        cpu = self.run_case([child, inner, top])["cpu"]
        self.assertEqual({r["operation"]: r["exclusive_us"] for r in cpu["operations"]},
                         {"matmul": 20, "gemm": 75, "softmax": 5})
        self.assertEqual(sum(r["events"] for r in cpu["operations"]), 3)
        self.assertEqual(cpu["overlap_us"], 0)
        # A concurrent duplicate does not increase the measured wall-clock time.
        cpu = self.run_case([top, dict(top, tid=4), dict(child, tid=3)])["cpu"]
        self.assertEqual((cpu["overlap_us"], cpu["focus"]), (80, "unknown"))
        self.assertEqual(sum(r["exclusive_us"] for r in cpu["operations"]), 20)
        # No thread identity, and two conflicting labels for one span.
        for inside in (dict(child, tid=None), dict(child, ts=0, dur=100)):
            cpu = self.run_case([top, inside])["cpu"]
            self.assertEqual((cpu["overlap_us"], cpu["focus"]), (inside["dur"], "unknown"))
        cpu = self.run_case([top, dict(child, ts=60, dur=50)])["cpu"]
        self.assertEqual((cpu["overlap_us"], cpu["unassigned_us"]), (40, 0))
        self.assertEqual(sum(r["exclusive_us"] for r in cpu["operations"]), 70)

    def test_cpu_suppress_uncertain_focus(self):
        op = dict(ph="X", cat="cpu_op", pid=1, tid=2, name="matmul", ts=0, dur=10)
        after = dict(op, ts=10, dur=1)
        for row in (dict(after, pid=2), dict(after, cat="cuda_runtime"), dict(after, ts=30),
                    dict(after, cat="secret"), dict(after, name="softmax", dur=10)):
            self.assertEqual(self.run_case([op, row])["cpu"]["focus"], "unknown")
        for wrapper in ("host_api", "cuda_runtime", "driver"):
            self.assertEqual(self.run_case([dict(op, cat=wrapper)])["cpu"]["operations"], [])
        for value in ({"kernels": [{"operation": []}]}, {"kernels": [{}] * 13},
                      {"kernels": [], "implementation": {"kernels": []}}, {"secret": "path"}):
            self.run_case([op], source_map=value, error=True)

    def test_cpu_csv_overlapping_phases(self):
        data = ("Name,Category,ProcessId,ThreadId,Start(us),Duration(us)\n"
                "prefill,cpu_op,1,2,0,75\ndecode,cpu_op,1,3,50,50\n"
                "matmul,cpu_op,1,2,0,60\nsoftmax,cpu_op,1,3,55,30\n")
        cpu = self.run_case(data)["cpu"]
        self.assertEqual((cpu["phase_overlap_us"], cpu["overlap_us"]), (25, 5))
        self.assertEqual((cpu["phase_unassigned_us"], cpu["unassigned_us"]), (0, 15))
        self.assertEqual([(r["phase"], r["exclusive_us"]) for r in cpu["phases"]],
                         [("prefill", 50), ("decode", 25)])

    def test_ascend_csv(self):
        data = ("Device_id,Op Name,Task Type,Task Start Time(us),Task Duration(ns)\r\n"
                "0,secret_flash_attn,AI_CORE,1000000000000000.001,2000\r\n"
                "1,secret_allreduce,HCCL,1000000000000000.001,1000\r\n")
        report = self.run_case(data)
        self.assertEqual(report["bottleneck"], "unknown")
        self.assertIsNone(report["active_us"])
        self.assertEqual(self.run_case(data, "--group", "1")["bottleneck"], "attention")
        report = self.run_case(data, "--group", "2")
        self.assertEqual((report["bottleneck"], report["active_us"]), ("communication", 1))
        self.run_case(data, "--group", "3", error=True)

    def test_ambiguous_signals(self):
        host = dict(ph="X", cat="cpu_op", ts=0, dur=3, name="secret_allreduce")
        self.assertEqual(self.run_case([host])["bottleneck"], "host")
        rows = [dict(host, cat="kernel", name="gemm"), dict(host, cat="kernel")]
        self.assertEqual(self.run_case(rows)["bottleneck"], "unknown")
        self.assertEqual(self.run_case([dict(rows[0], name="secret")])["bottleneck"], "unknown")

    def test_bad_inputs(self):
        for text in ("Name,Device,Start,Duration(us)\nsecret,0,1,2",
                     "Name,Device,Start(us),Start(ns),Duration(us)\nsecret,0,1,1,2",
                     "Name,Device,Start(us),Duration(us)\nsecret,0,1,-2",
                     '{"traceEvents":[],"traceEvents":[]}', '[{"ph":"X","ts":NaN}]',
                     '[{"ph":"X","cat":"kernel","dur":-2,"ts":0}]', b"\x1f\x8bsecret"):
            self.run_case(text, error=True)


if __name__ == "__main__":
    unittest.main()
