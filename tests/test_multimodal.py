"""Exercise the complete local media pipeline without model downloads or external services."""
import base64
import importlib.util
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "media_report.py"
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")


class MockVision(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        parts = body["messages"][0]["content"]
        sizes = []
        for part in parts[:-1]:
            png = base64.b64decode(part["image_url"]["url"].split(",")[1], validate=True)
            sizes.append(struct.unpack_from(">II", png, 16))
        self.server.observations.append((sizes, parts[-1]["text"], self.headers.get("Authorization")))
        events = [dict(model=body["model"], choices=[dict(delta=dict(content=t), finish_reason=end)])
                  for t, end in [("  ", None), ("0042", "stop")]]
        events.append(dict(choices=[], usage=dict(prompt_tokens=50, completion_tokens=2, total_tokens=52)))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for frame in events:
            self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


class MediaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), MockVision)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.server.observations = []
        (self.root / "sheet.png").write_bytes(PNG)
        for name, value in [("question", "private-prompt"), ("gold", "0042"), ("wrong", "42")]:
            (self.root / name).write_text(value, encoding="utf-8")

    def run_cases(self, cases, *flags, code=0):
        manifest = self.root / "cases.jsonl"
        lines = [dict(id=f"private-case-{i}", prompt_file="question", **case) for i, case in enumerate(cases)]
        manifest.write_text("\n".join(map(json.dumps, lines)), encoding="utf-8")
        output = subprocess.run([sys.executable, "-B", SCRIPT, "--manifest", manifest, "--model",
                                 "private-model", "--url", f"http://127.0.0.1:{self.server.server_port}",
                                 "--json", *flags], cwd=self.root, timeout=20, capture_output=True,
                                encoding="utf-8", env=dict(os.environ, LLM_PROBE_KEY="test-secret"))
        self.assertEqual(output.returncode, code, output.stderr)
        for private in ("sheet.png", "private-", '"0042"', "test-secret", "Traceback"):
            self.assertNotIn(private, output.stdout + output.stderr)
        return json.loads(output.stdout) if output.stdout else None

    def test_preview_and_ordered_images(self):
        cases = [dict(images=["sheet.png"], expected_file="gold"),
                 dict(images=["sheet.png", "sheet.png"], expected_file="wrong")]
        dry = self.run_cases(cases)
        self.assertEqual(self.server.observations, [])
        self.assertIsNone(dry["summary"]["correct"])
        self.assertEqual(dry["summary"]["prepared"], 2)
        live = self.run_cases(cases, "--send", "--rounds", "2", code=1)
        self.assertEqual([len(obs[0]) for obs in self.server.observations], [1, 2, 1, 2])
        self.assertTrue(all(obs[1:] == ("private-prompt", None) for obs in self.server.observations))
        summary = live["summary"]
        self.assertEqual((summary["submitted"], summary["failed"], summary["correct_pct"]), (4, 2, 50))
        self.assertAlmostEqual(summary["correct_per_s"] * summary["wall_s"], 2)
        self.assertEqual(live["rows"][1]["failure"], "answer_mismatch")
        self.assertEqual(live["rows"][0]["request_sha256"], dry["rows"][0]["request_sha256"])
        self.assertIsNone(summary["output_tok_s"])

    @unittest.skipUnless(importlib.util.find_spec("pymupdf"), "optional PDF renderer missing")
    def test_whole_scanned_pdf(self):
        import pymupdf
        with pymupdf.open() as doc:
            for width in (31, 53):
                page = doc.new_page(width=width, height=33)
                page.insert_image(page.rect, stream=PNG)
            doc.save(self.root / "scan.pdf")
        live = self.run_cases([dict(pdf="scan.pdf", expected_file="gold")], "--send")
        self.assertEqual(self.server.observations[0][0], [(62, 66), (106, 66)])
        stats = live["summary"]
        self.assertEqual((stats["completed_pages"], stats["output_tokens"], stats["correct"]), (2, 2, 1))
        self.assertGreater(stats["render_p95_ms"], 0)
        self.assertGreaterEqual(stats["e2e_p95_ms"], stats["first_visible_p95_ms"])
        self.assertGreater(stats["e2e_p95_ms"], stats["service_p95_ms"])

    def test_no_partial_document_or_unsafe_path(self):
        result = self.run_cases([dict(images=["sheet.png", "absent.png"])], "--send", code=1)
        self.assertEqual(result["summary"]["attempted"], 0)
        self.assertIsNone(result["summary"]["e2e_p95_ms"])
        for path in ("../other.png", "/other.png", "https://example.invalid/other.png"):
            self.run_cases([dict(images=[path])], "--send", code=2)
        self.assertEqual(self.server.observations, [])


if __name__ == "__main__":
    unittest.main()
