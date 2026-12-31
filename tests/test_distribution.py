"""Offline checks for the two READMEs, the standalone build and project adapters."""
from pathlib import Path
import json
import os
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "inference_agent.py"
SLUG = "llm-inference-optimizer"


def run(script, *args, ok=True):
    proc = subprocess.run(
        [sys.executable, "-B", str(script), *args],
        stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8",
        env=dict(os.environ, PYTHONIOENCODING="utf-8"), timeout=45,
    )
    if (proc.returncode == 0) != ok or "Traceback" in proc.stderr:
        raise AssertionError(f"{args} exited {proc.returncode}\n{proc.stderr}")
    return proc.stdout if ok else proc.stderr


class DistributionTests(unittest.TestCase):
    def test_rebuild(self):
        with TemporaryDirectory() as tmp:
            rebuilt = Path(tmp) / "standalone.py"
            run(ROOT / "scripts/portable.py", "build", "--out", rebuilt)
            self.assertEqual(rebuilt.read_text("utf-8"), CLI.read_text("utf-8"))
            self.assertEqual(run(rebuilt, "guide"), (ROOT / "inference_agent.md").read_text("utf-8"))
            self.assertIn("inference_agent.py environment-info", run(rebuilt, "docs", "backends"))

    def test_readmes(self):
        commands = []
        for language, filename in (("en", "README.md"), ("zh", "README.zh-CN.md")):
            doc = (ROOT / filename).read_text("utf-8")
            headings = {s.lower().replace(" ", "-") for s in re.findall(r"^## (.+)$", doc, re.M)}
            for link in re.findall(r"\]\(([^)]+)\)", doc):
                if link.startswith("#"):
                    self.assertIn(link[1:], headings)
                elif not link.startswith("https://"):
                    self.assertTrue((ROOT / link).exists(), link)
            blocks = re.findall(r"```bash\n(.*?)\n```", doc, re.S)
            commands.append([b.replace("--summary " + language, "--summary LANG") for b in blocks])
            self.assertIn(f"python3 inference_agent.py lab --demo --summary {language}", blocks[0])
            expected = re.search(r"```text\n(.*?)\n```", doc, re.S).group(1)
            self.assertEqual(run(CLI, "lab", "--demo", "--summary", language).strip(), expected)
        self.assertEqual(commands[0], commands[1])

    def test_adapters(self):
        for agent, folder in (("codex", ".agents"), ("agents", ".agents"), ("claude", ".claude"),
                              ("gemini", ".gemini"), ("opencode", ".opencode")):
            with self.subTest(agent=agent), TemporaryDirectory() as tmp:
                root = Path(tmp) / "test project"
                target = root / folder / "skills" / SLUG
                args = ("install", "--agent", agent, "--project", root)
                self.assertIn("--project", run(CLI, *args, "--dry-run", ok=False))
                root.mkdir()
                self.assertFalse(json.loads(run(CLI, *args, "--dry-run"))["written"])
                self.assertFalse(any(root.iterdir()))
                self.assertTrue(json.loads(run(CLI, *args))["written"])
                self.assertEqual({f.name for f in target.iterdir()}, {"SKILL.md", CLI.name})
                self.assertEqual((target / CLI.name).read_bytes(), CLI.read_bytes())
                skill = target / "SKILL.md"
                self.assertIn("name: " + SLUG, skill.read_text("utf-8"))
                self.assertTrue(json.loads(run(target / CLI.name, "lab", "--demo"))["synthetic"])
                skill.write_text("local edits", encoding="utf-8")
                run(CLI, *args, ok=False)
                self.assertEqual(skill.read_text("utf-8"), "local edits")

    def test_empty_project(self):
        with TemporaryDirectory() as tmp:
            for card, scope in (("S4000", "device"), ("BR166C", "vendor_only")):
                scan = json.loads(run(CLI, "start", "--project", tmp, "--goal", "optimize",
                                      "--hardware", card))
                self.assertEqual(scan["device_evidence"]["scope"], scope)
                self.assertFalse(scan["runtime_verified"])
                self.assertEqual(scan["environment"]["device_availability"], "not_checked")
                self.assertFalse(any(Path(tmp).iterdir()))


if __name__ == "__main__":
    unittest.main()
