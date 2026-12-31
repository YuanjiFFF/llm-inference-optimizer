"""Replay raw closed-loop logs into a ticket, including adversarial order and quality."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import autotune
import compare


class RawLogs(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = compare.demo(self.root, "natural")
        self.trial = autotune.template()
        self.trial["context"].update(hardware="simulated", model="toy-v1")
        self.req = autotune.replay(self.trial, [])[0]["next_trial"]
        cfg = json.loads(self.path.read_text())
        cfg["variable"] = self.req["changed"]
        del cfg["arms"]["ref"]
        self.logs = {}
        for name, symbol in (("base", "A"), ("candidate", "B")):
            tag = symbol.lower() + "-" + self.req["ticket"]
            cfg["arms"][name]["build"] = tag
            entries = []
            for i, text in enumerate((self.root / (name+".jsonl")).read_text().splitlines()):
                run = json.loads(text)
                run["client"]["build"] = tag
                start = (1 + 2*i + self.req["order"][i].index(symbol)) * 10**9
                run.update(utc_start_ns=start, utc_end_ns=start + 500_000_000)
                if name == "candidate":
                    run["requests"][0].update({k: self.logs["base"][i]["requests"][0][k] for k in
                                              ("finish", "correct", "repeat", "answer_sha256", "token_ids_sha256")})
                entries.append(run)
            self.logs[name] = entries
        self.path.write_text(json.dumps(cfg))
        self.write_logs()

    def write_logs(self):
        for name, entries in self.logs.items():
            (self.root / (name+".jsonl")).write_text("".join(json.dumps(row)+"\n" for row in entries))

    def test_read_logs_from_cli(self):
        plan = self.root / "search.json"
        plan.write_text(json.dumps(self.trial))
        state = self.root / "trial-state.json"
        command = [sys.executable, "-B", ROOT/"inference_agent.py", "autotune", "--plan", plan,
                   "--state", state, "--compare-plan", self.path]
        bad = subprocess.run(command, capture_output=True, timeout=15)
        self.assertEqual(bad.returncode, 2)
        self.assertFalse(state.exists())
        good = subprocess.run(command + ["--state-verified", "--restored"], capture_output=True, timeout=15)
        self.assertEqual(good.returncode, 0, good.stderr)
        result = json.loads(good.stdout)
        self.assertEqual(result["retained"], self.req["candidate"])
        self.assertEqual(result["history"][0]["decision"], "keep")
        self.assertFalse(result["release_authorized"])

    def test_noisy_clock_and_unrelated_ticket(self):
        with self.assertRaises(ValueError):
            autotune.from_comparison(self.path, dict(self.req, ticket="bad"))
        self.logs["candidate"][1].update(utc_start_ns=5_000_000_000, utc_end_ns=6_000_000_000)
        self.write_logs()
        with self.assertRaises(ValueError):
            autotune.from_comparison(self.path, self.req)

    def test_hidden_token_difference(self):
        self.logs["candidate"][1]["requests"][2]["token_ids_sha256"] = "f"*64
        self.write_logs()
        evidence = autotune.from_comparison(self.path, self.req)
        verdict = autotune.decide(self.trial, self.req, evidence, None)
        self.assertEqual(verdict[0], "rollback")
        self.assertIn("quality_or_output_changed", verdict[1])

    def test_cpu_example_and_combined_report(self):
        src = self.root / "cpu.json"
        out = self.root / "report.html"
        for argv in (["autotune", "--cpu-lab"], ["report", src, "--out", out]):
            run = subprocess.run([sys.executable, "-B", ROOT/"inference_agent.py", *argv],
                                 cwd=self.root, capture_output=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr)
            if argv[0] == "autotune":
                result = json.loads(run.stdout)
                self.assertTrue(result["synthetic"])
                self.assertEqual(result["history"][0]["decision"], "rollback")
                self.assertNotEqual(result["retained"]["cache"], "stale")
                self.assertTrue(result["pairs"][1])
                src.write_bytes(run.stdout)
        self.assertIn("<svg", out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
