"""Autotuner regression tests with temporary, deterministic measurement fixtures."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "autotune.py"
sys.path.insert(0, str(ROOT))
from scripts import autotune


def feedback(ticket, **changes):
    baseline = dict(workload_sha256="a" * 64, output_sha256="b" * 64, count=10, correct=9,
                    failures=0, tok_s=100, e2e_p95_ms=100, first_p95_ms=15, peak_mib=50,
                    correct_per_s=9)
    candidate = dict(baseline, tok_s=115, e2e_p95_ms=90, correct_per_s=10)
    candidate.update(changes)
    return dict(ticket=ticket["ticket"], restored=True, state_ok=True,
                pairs=[dict(order=o, base=baseline.copy(), candidate=candidate.copy())
                       for o in ticket["order"]])


class Decisions(unittest.TestCase):
    def setUp(self):
        self.plan = dict(autotune.template(), limits={"peak_mib": 60, "first_p95_ms": 20})
        self.ticket = autotune.replay(self.plan, [])[0]["next_trial"]

    def decide(self, reply):
        return autotune.decide(self.plan, self.ticket, reply, None)

    def test_faster_but_unsafe_rolls_back(self):
        for changes, reason in [
            (dict(correct=8), "quality_or_output_changed"),
            (dict(output_sha256="c" * 64), "quality_or_output_changed"),
            (dict(peak_mib=61), "limit_peak_mib"),
            (dict(first_p95_ms=21), "limit_first_p95_ms"),
            (dict(correct=0, failures=10, tok_s=0, correct_per_s=0), "request_failure"),
        ]:
            with self.subTest(reason=reason):
                reply = feedback(self.ticket)
                reply["pairs"][-1]["candidate"].update(changes)
                decision, reasons, gains, _ = self.decide(reply)
                self.assertEqual(decision, "rollback")
                self.assertIn(reason, reasons)
                if reason == "request_failure":
                    self.assertEqual(gains, [])
        reply = dict(feedback(self.ticket), state_ok=False, pairs=[])
        self.assertIn("state_mismatch", self.decide(reply)[1])

    def test_minimize_latency_and_handle_zero_correct(self):
        self.plan["goal"] = "e2e_p95_ms"
        self.ticket = autotune.replay(self.plan, [])[0]["next_trial"]
        decision, _, gains, _ = self.decide(feedback(self.ticket, tok_s=85))
        self.assertEqual(decision, "keep")
        self.assertEqual(gains, [10] * self.plan["repeats"])
        self.plan["goal"] = "correct_per_s"
        self.ticket = autotune.replay(self.plan, [])[0]["next_trial"]
        self.assertEqual(self.decide(feedback(self.ticket, correct=0, correct_per_s=0))[0], "rollback")

    def test_reject_synthetic_extra_fields_and_incomparable_results(self):
        for layer in ("reply", "pair", "arm"):
            with self.subTest(layer=layer):
                reply = feedback(self.ticket)
                pair = reply["pairs"][0]
                target = {"reply": reply, "pair": pair, "arm": pair["candidate"]}[layer]
                target["synthetic"] = True
                with self.assertRaises(ValueError):
                    self.decide(reply)
        for changes in (dict(workload_sha256="f" * 64), dict(count=20), dict(failures=True),
                        dict(raw_answer="sensitive"), dict(tok_s=float("inf"))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.decide(feedback(self.ticket, **changes))
        reply = feedback(self.ticket)
        reply["pairs"].reverse()
        reply["pairs"][0]["order"] = self.ticket["order"][1]
        with self.assertRaises(ValueError):
            self.decide(reply)


class CLI(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.plan = dict(autotune.template(), budget=3)
        self.write("plan.json", self.plan)
        self.state = self.root / "session.json"

    def write(self, name, data):
        (self.root / name).write_text(json.dumps(data), encoding="utf-8")

    def cli(self, *args, error=False):
        result = subprocess.run([sys.executable, "-B", SCRIPT, "--plan", "plan.json", "--state",
                                 self.state.name, *args], cwd=self.root, capture_output=True,
                                encoding="utf-8", timeout=15)
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(result.returncode, 2 if error else 0, result.stderr)
        return result.stderr if error else json.loads(result.stdout)

    def submit(self, reply, *args, error=False):
        self.write("feedback.json", reply)
        return self.cli("--feedback", "feedback.json", *args, error=error)

    def test_external_resume_rollback_and_budget(self):
        ticket = self.cli()["next_trial"]
        self.assertFalse(self.state.exists())
        self.assertEqual(ticket["order"], ["AB", "BA", "AB"])
        accepted = self.submit(feedback(ticket))
        self.assertEqual(accepted["retained"], ticket["candidate"])
        self.assertEqual(accepted["next_trial"]["base"], accepted["retained"])
        self.assertEqual(self.cli(), accepted)
        before = self.state.read_bytes()
        self.submit(feedback(ticket), error=True)
        self.assertEqual(self.state.read_bytes(), before)
        second = accepted["next_trial"]
        self.assertEqual(second["order"], ["BA", "AB", "BA"])
        rejected = self.submit(feedback(second, tok_s=200, correct=7))
        self.assertEqual(rejected["history"][-1]["decision"], "rollback")
        self.assertEqual(rejected["retained"], accepted["retained"])
        third = rejected["next_trial"]
        self.assertEqual(third["base"], accepted["retained"])
        self.assertNotEqual(third["candidate"], second["candidate"])
        self.assertEqual([k for k, v in third["base"].items() if v != third["candidate"][k]],
                         [third["changed"]])
        final = self.submit(feedback(third))
        self.assertEqual(final["stop_reason"], "budget")
        self.assertIsNone(final["next_trial"])
        self.assertFalse(final["release_authorized"])
        self.assertEqual(self.cli(), final)

    def test_retry_mixed_results_only_once(self):
        first = self.cli()["next_trial"]
        for expected in ("retry", "rollback"):
            trial = self.cli()["next_trial"]
            self.assertEqual(trial["candidate"], first["candidate"])
            reply = feedback(trial)
            reply["pairs"][0]["candidate"]["tok_s"] = 80
            result = self.submit(reply)
            self.assertEqual(result["history"][-1]["decision"], expected)
            self.assertEqual(result["retained"], first["base"])
        self.assertNotEqual(result["next_trial"]["candidate"], first["candidate"])

    def test_profile_hint_and_history_binding(self):
        profile = dict(schema="profile-trace-v1", synthetic=True, bottleneck="memory")
        self.write("trace.json", profile)
        args = ("--profile", "trace.json")
        self.cli(*args, error=True)
        self.write("trace.json", dict(profile, synthetic=False))
        trial = self.cli(*args)["next_trial"]
        self.assertEqual(trial["changed"], "prefetch")
        self.submit(feedback(trial), *args)
        self.write("plan.json", dict(self.plan, context=dict(self.plan["context"], precision="fp16")))
        self.cli(error=True)
        self.write("plan.json", self.plan)
        state = json.loads(self.state.read_text(encoding="utf-8"))
        state["events"][0]["reply"]["pairs"][0]["candidate"]["tok_s"] = 999
        self.write(self.state.name, state)
        self.cli(error=True)

    def test_runner_timeout_recovery_and_identity(self):
        runner = self.root / "runner.py"
        ticket = self.cli()["next_trial"]
        runner.write_text("import threading\nthreading.Event().wait(4)\n", encoding="utf-8")
        pending = self.root / (self.state.name + ".pending")
        args = ("--runner", runner.name, "--steps", "1")
        self.assertIn("timed out", self.cli(*args, "--timeout", "1", error=True))
        self.assertTrue(pending.is_file())
        self.assertFalse(self.state.exists())
        self.cli(error=True)
        self.assertEqual(self.cli("--confirm-restored")["next_trial"], ticket)
        self.assertFalse(pending.exists())
        runner.write_text("import json, sys\n"
                          "request = json.load(sys.stdin)\n"
                          f"reply = {feedback(ticket)!r}\n"
                          "assert request['ticket'] == reply['ticket']\n"
                          "print(json.dumps(reply))\n", encoding="utf-8")
        accepted = self.cli(*args)
        self.assertEqual(len(accepted["history"]), 1)
        self.assertEqual(accepted["retained"], ticket["candidate"])
        self.assertFalse(pending.exists())
        runner.write_text("raise RuntimeError('must not run')\n", encoding="utf-8")
        self.cli(*args, error=True)
        self.assertFalse(pending.exists())
        self.assertEqual(self.cli(), accepted)


if __name__ == "__main__":
    unittest.main()
