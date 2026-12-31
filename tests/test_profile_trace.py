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
    def run_case(self, value, *args, error=False):
        with TemporaryDirectory() as d:
            target = Path(d) / "private-path"
            if isinstance(value, bytes):
                target.write_bytes(value)
            else:
                target.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")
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
