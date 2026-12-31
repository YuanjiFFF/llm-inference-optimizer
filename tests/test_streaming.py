"""Exercise the shipped CLI with a disposable loopback SSE server and synthetic IDs."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CLI = Path(__file__).resolve().parents[1] / "inference_agent.py"


class Stream(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path != "/v1/completions":
            return self.send_error(404)
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = request["prompt"]
        case = prompt[0]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.end_headers()

        def event(data):
            raw = data if isinstance(data, str) else json.dumps(data)
            self.wfile.write(("data: " + raw + "\r\n\r\n").encode())
            self.wfile.flush()

        self.wfile.write(b": heartbeat\r\n\r\n")
        echo = [999, 999] if case == 3 else prompt
        include_ids = request.get("return_token_ids") and case != 6
        for i, text in enumerate(("first-", "second")):
            choice = {"index": 0, "text": text}
            if case == 4 and not i:
                choice["text"] = chr(0xd800)
            if include_ids:
                choice["token_ids"] = [707 + 2*i, 708 + 2*i]
            if i:
                choice["finish_reason"] = "stop"
            frame = {"model": request["model"], "choices": [choice]}
            if not i and include_ids and case != 7:
                frame["prompt_token_ids"] = echo
            event(frame)
            if case == 3:
                return
            time.sleep(.003)
        if case != 5:
            event({"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 4, "total_tokens": 6}})
            event("[DONE]")


@unittest.skipUnless(importlib.util.find_spec("aiohttp"), "install aiohttp for loopback tests")
class Streaming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Stream)
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args, code=0):
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        env.pop("LLM_PROBE_KEY", None)
        result = subprocess.run([sys.executable, "-B", str(CLI), *args], cwd=self.root,
                                env=env, capture_output=True, encoding="utf-8", timeout=30)
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(result.returncode, code, result.stderr)
        return result.stdout if code == 0 else result.stderr

    def collect(self, command, label, cases, *options, code=0):
        data = "".join(json.dumps(dict(id=str(i), prompt_token_ids=[case, 11], target=4,
                                       expected_text="first-second")) + "\n"
                       for i, case in enumerate(cases))
        (self.root / "inputs.jsonl").write_text(data, encoding="utf-8")
        path = self.root / (label + ".jsonl")
        mode = ("--rps", "500") if command == "arrival" else ("--mode", "natural")
        self.cli(command, "--model", "demo", "--build", label, "--url", self.url,
                 "--data", "inputs.jsonl", "--out", path, "--concurrency", "1",
                 "--rounds", "1", "--score-exact", "--timeout", "5", *mode, *options, code=code)
        raw = path.read_text("utf-8")
        for private in ("first-second", '"prompt_token_ids"', "[707,", "first-", '"token_ids"'):
            self.assertNotIn(private, raw)
        return json.loads(raw)

    def test_request_ids_and_compare(self):
        controls = dict(hardware="cpu", model_revision="demo", precision="mock", tokenizer="toy",
                        runtime_policy="unit-test", load_policy="closed", tp=1, max_running=1,
                        quantized=False, speculative=False)
        plan = dict(variable="mock build", mode="natural", count=2, levels=[1], rounds=1, arms={})
        for label in ("base", "candidate"):
            record = self.collect("probe", label, [1, 2], "--return-token-ids")
            self.assertTrue(record["client"]["generation"]["return_token_ids"])
            plan["arms"][label] = dict(build=label, controls=controls, files=[label+".jsonl"])
        (self.root / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
        report = json.loads(self.cli("compare", "plan.json", "--json"))
        row = report["results"][0]["metrics"]["candidate"]
        self.assertEqual((row["prompt_ids_verified_n"], row["bundled_first_n"], row["client_tpot_n"]),
                         (2, 2, 2))
        self.assertGreater(row["client_tpot_p95_ms"], 0)
        self.assertEqual(report["results"][0]["load_by_round"]["base"][0]["id_ttft_n"], 2)
        del record["client"]["timing_policy"]
        (self.root / "candidate.jsonl").write_text(json.dumps(record), encoding="utf-8")
        self.assertIn("mixed client timing", self.cli("compare", "plan.json", code=2))
        del record["client"]
        (self.root / "candidate.jsonl").write_text(json.dumps(record), encoding="utf-8")
        self.assertIn("mixed client timing", self.cli("compare", "plan.json", code=2))

    def test_output_ids_do_not_prove_prompt_identity(self):
        self.collect("arrival", "echo", [1, 7], "--return-token-ids")
        report = json.loads(self.cli("service-report", "echo.jsonl", "--json", "--total-ms", "30000"))
        row = report["rounds"][0]
        self.assertEqual((row["on_time"], row["good"]), (2, None))
        self.assertEqual((row["id_ttft_n"], row["prompt_ids_verified_n"]), (2, 1))

    def test_bad_streams_do_not_abort_round(self):
        record = self.collect("arrival", "mixed", [3, 4, 5, 6, 1], "--return-token-ids", code=1)
        self.assertEqual([r["failure"] for r in record["requests"]],
                         ["prompt_token_ids_mismatch", "UnicodeEncodeError", "incomplete_stream",
                          "missing_token_ids", None])
        report = json.loads(self.cli("service-report", "mixed.jsonl", "--json", "--first-ms", "30000",
                                     "--total-ms", "30000"))
        row = report["rounds"][0]
        self.assertEqual((row["submitted"], row["failed"], row["correct"], row["on_time"], row["good"]),
                         (5, 4, 1, 1, 1))
        self.assertEqual((row["good_pct"], row["client_tpot_n"]), (20, 1))
        self.assertAlmostEqual(row["on_time_per_s"] * row["wall_s"], 1.0)

    def test_text_only_and_strict_compatibility(self):
        legacy = self.collect("probe", "text", [1])
        self.assertNotIn("return_token_ids", legacy["client"]["generation"])
        self.assertNotIn("token_timing", legacy["requests"][0])
        strict = self.collect("probe", "strict", [1], "--require-token-ids", code=1)
        self.assertEqual(strict["requests"][0]["failure"], "missing_token_ids")


if __name__ == "__main__":
    unittest.main()
