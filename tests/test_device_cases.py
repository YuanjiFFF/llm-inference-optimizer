"""Exercise hardware plans without importing a runtime or probing the host."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts" / "device_cases.py"


class DeviceCases(unittest.TestCase):
    def run_plan(self, hardware, *args, fail=False):
        p = subprocess.run([sys.executable, "-B", str(CLI), "--summary", "--plan",
                            "--hardware", hardware, *args], capture_output=True,
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                           encoding="utf-8", timeout=15)
        self.assertNotIn("Traceback", p.stderr)
        self.assertEqual(p.returncode, 2 if fail else 0, p.stderr)
        if not fail:
            plan = json.loads(p.stdout)["plan"]
            self.assertFalse(plan["verified_on_target"])
            self.assertTrue(plan["external_only"])
            return plan

    def test_vendor_hint_never_supplies_an_exact_benchmark(self):
        for card, scope in [("Biren BR166C", "vendor_only"), ("BR166", "device"),
                            ("昇腾910B", "vendor_only"), ("Biren S4000", "unmatched")]:
            with self.subTest(card=card):
                plan = self.run_plan(card, "--bottleneck", "compute")
                self.assertEqual(plan["scope"], scope)
                self.assertEqual(plan["exact_benchmark_ids"], [])
        plan = self.run_plan("S4000", "--modality", "vl")
        self.assertEqual(plan["reference_ids"], [])
        self.assertEqual(plan["exact_benchmark_ids"], [])

    def test_parallelism_gate_and_evidence_filter(self):
        for tp, variable in [("1", "trace_communication"), ("4", "collective")]:
            plan = self.run_plan("910B3", "--tp", tp, "--bottleneck", "communication")
            self.assertEqual(plan["variable"], variable)
        plan = self.run_plan("MTT-S4000", "--modality", "operator", "--bottleneck", "attention")
        self.assertEqual(plan["variable"], "kv_block_size")
        self.assertIn("s4000-mla-decode", plan["exact_benchmark_ids"])
        self.assertNotIn("s4000-ngram", plan["exact_benchmark_ids"])
        self.run_plan("S4000", "--tp", "0", fail=True)

    def test_profile_handoff(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "profile.json"
            report = dict(schema="profile-trace-v1", bottleneck="attention", synthetic=False)
            path.write_text(json.dumps(report), encoding="utf-8")
            plan = self.run_plan("S4000", "--profile", path)
            self.assertEqual(plan["variable"], "kv_block_size")
            self.assertRegex(plan["profile_sha256"], r"^[0-9a-f]{64}$")
            for field in (dict(synthetic=True), dict(bottleneck="arbitrary"), dict(schema="bad")):
                path.write_text(json.dumps({**report, **field}), encoding="utf-8")
                self.run_plan("S4000", "--profile", path, fail=True)


if __name__ == "__main__":
    unittest.main()
