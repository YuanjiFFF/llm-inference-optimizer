"""Read-only discovery and layout checks for the magicless llama2.c checkpoint."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import inspect_model
import start


class RawModel(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.model = self.root / "model"
        self.model.mkdir()
        self.file = self.model / "stories260K.bin"
        self.engine = self.root / "engine"
        self.engine.mkdir()
        (self.engine/"run.c").write_text("void read_checkpoint();\nfloat* forward(){ k = state->key_cache; }\n")

    def write(self, words=(64, 172, 5, 8, 4, 512, 512), size=1056540):
        # Sparse payload, deliberately no real weights. This must never count as a successful load.
        with self.file.open("wb") as f:
            f.write(struct.pack("<7i", *words))
            f.truncate(size)

    def scan(self, headers=True):
        return start.collect(self.root, {"goal": "optimize", "concurrency":[1]}, headers=headers)

    def test_default_clue_does_not_read_checkpoint_or_execute_source(self):
        self.write()
        (self.model/"tok512.bin").write_bytes(b"tokenizer")
        (self.engine/"custom.py").write_text("raise RuntimeError('never run')")
        with patch.object(inspect_model, "raw_layout", side_effect=AssertionError):
            result = self.scan(False)
        self.assertEqual(result["selected"]["model"]["path"], "model")
        self.assertEqual(result["selected"]["framework"]["path"], "engine")
        self.assertEqual(result["static"]["raw_checkpoint"]["selection"], "unverified")
        self.assertNotIn("dimensions", result["static"]["raw_checkpoint"])
        self.assertNotIn("precision", result["extension_facts"]["matched"])
        self.assertFalse(result["actions_executed"])
        self.assertFalse(result["runtime_verified"])

    def test_layout_cli_and_route(self):
        self.write()
        (self.model/"tok512.bin").write_bytes(b"tokenizer")
        result = self.scan()
        raw = result["static"]["raw_checkpoint"]
        self.assertEqual(raw["selection"], "single")
        self.assertEqual(raw["format"], "llama2.c-v0")
        self.assertEqual(raw["storage_layout"], "float32_le")
        self.assertEqual(raw["dimensions"], dict(hidden_size=64, intermediate_size=172,
                         num_hidden_layers=5, num_attention_heads=8, num_key_value_heads=4, head_dim=8,
                         vocab_size=512, max_position_embeddings=512, tie_word_embeddings=True))
        self.assertFalse(raw["runtime_verified"])
        self.assertNotIn("header_audit", result["static"])
        self.assertNotIn("config", result["static"])
        self.assertNotIn("precision", result["extension_facts"]["matched"])
        self.assertTrue(any(c["role"] == "sharding" for c in result["implementation"]["checks"]))
        self.assertIn("kernels", result["implementation"])
        actual = subprocess.check_output([sys.executable, "-B", str(SCRIPTS/"inspect_model.py"),
                                         "--model", str(self.model), "--framework", str(self.engine), "--headers"])
        self.assertEqual(json.loads(actual)["raw_checkpoint"], raw)
        self.assertNotIn(self.file.name, actual.decode("utf-8"))

    def test_negative_vocab_separate_output_head_and_bounded_read(self):
        self.write((64,172,5,8,4,-512,512), 1056540 + 512*64*4)
        with patch.object(os, "read", wraps=os.read) as reads:
            result = inspect_model.raw_candidate(self.model, headers=True)
        self.assertEqual(len(reads.call_args_list), 1)
        self.assertEqual(reads.call_args.args[1], 28)
        self.assertFalse(result["dimensions"]["tie_word_embeddings"])

    def test_no_tokenizer_arbitrary_or_ambiguous_auto_selection(self):
        (self.model/"tokenizer.bin").write_bytes(bytes(128))
        (self.model/"archive.bin").write_bytes(bytes(128))
        for headers in (False, True):
            self.assertFalse(start.discover(self.root, headers)[0]["model"])
        self.write()
        self.assertEqual(inspect_model.raw_candidate(self.model, headers=True)["selection"], "ambiguous")
        self.assertFalse(start.discover(self.root, True)[0]["model"])

    def test_broken_input(self):
        for words, size, status in (
            ((64,172,5,8,4,512,512), 17, "invalid_header"),
            ((64,172,5,8,4,512,512), 1056536, "size_mismatch"),
            ((64,172,5,8,4,512,512), 1056544, "size_mismatch"),
            ((64,172,5,8,3,512,512), 1056540, "invalid_header"),
            ((64,172,5,0,4,512,512), 1056540, "invalid_header"),
            ((64,172,5,8,4,-2147483648,512), 1056540, "invalid_header"),
        ):
            with self.subTest(size=size, words=words):
                self.write(words, size)
                report = inspect_model.raw_candidate(self.model, headers=True)
                self.assertEqual(report["selection"], status)
                self.assertNotIn("dimensions", report)
                self.assertFalse(start.discover(self.root, True)[0]["model"])

    def test_config_disagreement(self):
        self.write()
        for value in [12, "5"]:
            (self.model/"config.json").write_text(json.dumps(dict(model_type="toy", text_config=dict(num_hidden_layers=value))))
            result = self.scan()
            raw = result["static"]["raw_checkpoint"]
            self.assertEqual(raw["selection"], "conflict")
            self.assertEqual(raw["conflicts"], ["num_hidden_layers"])
            self.assertIn("raw_checkpoint_conflict", result["static"]["issues"])
            self.assertFalse(any(c["role"] == "sharding" for c in result["implementation"]["checks"]))
        (self.model/"config.json").unlink()
        (self.model/"other.gguf").touch()
        self.assertEqual(self.scan()["static"]["raw_checkpoint"]["selection"], "conflict")

    @unittest.skipUnless(os.name == "posix", "POSIX special files")
    def test_symlinks_and_pipes_are_never_read(self):
        self.write()
        other = self.model/"linked.bin"
        other.symlink_to(self.file)
        with patch.object(inspect_model, "raw_layout", side_effect=AssertionError):
            self.assertFalse(start.discover(self.root, True)[0]["model"])
            other.unlink()
            self.file.unlink()
            os.mkfifo(self.file)
            self.assertFalse(start.discover(self.root, True)[0]["model"])
            self.assertEqual(inspect_model.raw_candidate(self.model, headers=True)["selection"], "incomplete")


if __name__ == "__main__":
    unittest.main()
