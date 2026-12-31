"""Verify the CLI on real outputs of the five synthetic demo producers."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def cli(name, *args, code=0):
    result = subprocess.run([sys.executable, "-B", str(SCRIPTS / (name+".py")), *args],
                            capture_output=True, encoding="utf-8", timeout=20)
    if result.returncode != code or "Traceback" in result.stderr:
        raise AssertionError(result.stderr)
    return result.stdout


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "view.html"

    def test_inputs(self):
        inputs = []
        for name in ("autotune", "profile_trace", "media_report", "compare", "service_report"):
            flags = [] if name == "autotune" else ["--json"]
            obj = json.loads(cli(name, "--demo", *flags))
            secret = "unsafe<script>private-data</script>"
            obj.update(build=secret, warnings=[secret])
            if name == "autotune":
                obj["history"][0]["changed"] = secret
            path = self.root / ("private-data-" + name + ".json")
            path.write_text(json.dumps(obj), encoding="utf-8")
            inputs.append(path)
        cli("report", *inputs, "--out", self.out, "--lang", "en")
        page = self.out.read_text("utf-8")
        self.assertEqual(page.count("<details open"), 5)
        self.assertEqual(page.count("<em>Synthetic</em>"), 5)
        self.assertIn("Rollback", page)
        self.assertIn("TPOT P95", page)
        self.assertIn("default-src 'none'", page)
        for key in ("private-data", "<script", "https://", "http://", "prefill_chunk"):
            self.assertNotIn(key, page)

    def test_demo_and_no_overwrite(self):
        cli("report", "--demo", "--out", self.out)
        page = self.out.read_text("utf-8")
        self.assertIn("实验决策", page)
        self.assertIn("<svg", page)
        cli("report", "--demo", "--out", self.out, "--lang", "en", code=2)
        self.assertEqual(page, self.out.read_text("utf-8"))

    def test_cpu_and_retry_evidence(self):
        trace = self.root / "events.json"
        trace.write_text(json.dumps([
            dict(ph="X", pid=1, tid=1, cat="cpu_op", name="prefill", ts=0, dur=100),
            dict(ph="X", pid=1, tid=1, cat="cpu_op", name="matmul", ts=1, dur=80),
        ]))
        profile = self.root / "cpu.json"
        profile.write_text(cli("profile_trace", trace, "--json"))
        tune = self.root / "trials.json"
        tune.write_text(cli("autotune", "--demo"))
        cli("report", tune, profile, "--out", self.out, "--lang", "en")
        page = self.out.read_text(encoding="utf-8")
        for label in ("Pooled median", "Aggregate change", "Noise margin", "matmul", "80%", "prefill"):
            self.assertIn(label, page)
        data = json.loads(profile.read_text())
        data["cpu"]["operations"][0]["operation"] = "private-name"
        profile.write_text(json.dumps(data))
        cli("report", profile, "--out", self.root/"invalid.html", code=2)

    def test_invalid_inputs(self):
        source = self.root / "x.json"
        for raw in ("[]", '{"trials": NaN}', '{"key":3,"key":4}', '{"kind":"media"}',
                    '{"schema":"autotune-v1","goal":"tok_s","history":[],"budget":"<x>"}'):
            source.write_text(raw, encoding="utf-8")
            cli("report", source, "--out", self.out, code=2)
            self.assertFalse(self.out.exists())


if __name__=="__main__":
    unittest.main()
