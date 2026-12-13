"""CPU-only checks. No CUDA, network, model or inference required."""
import ast
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import v01


class DeploymentTests(unittest.TestCase):
    def test_source_and_cli(self):
        src = Path("third_party/mini-sglang")
        v01.verify_source(src)
        tree = ast.parse((src / "python/minisgl/server/args.py").read_text(encoding="utf-8"))
        flags = {arg.value for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument"
                 for arg in node.args if isinstance(arg, ast.Constant)}
        args = v01.command("/path to/model")[3:]
        self.assertFalse(set(args[::2]) - flags)
        self.assertNotIn("--dummy-weight", args)
        self.assertEqual(args[1], "/path to/model")

    def test_budget(self):
        config = json.loads(Path("results/v01-host/qwen-config.json").read_text())
        self.assertEqual(v01.kv_bytes(config), 112 * 1024)
        self.assertEqual(v01.kv_bytes(config) * v01.PAGES, 224 * 1024**2)

    def test_command_config(self):
        args = v01.command("/model")
        flags = {flag: args[i + 1] for i, flag in enumerate(args) if flag.startswith("--") and i + 1 < len(args)}
        self.assertEqual(flags["--attn"], "fi")
        self.assertEqual(flags["--page-size"], "1")
        self.assertEqual(flags["--num-pages"], str(v01.PAGES))
        self.assertEqual(flags["--tp-size"], "1")
        self.assertEqual(flags["--max-running-requests"], "1")

    def test_gpu_uuid_format(self):
        self.assertIsNotNone(v01.UUID_RE.fullmatch(
            "GPU-12345678-1234-1234-1234-123456789abc"))
        self.assertIsNone(v01.UUID_RE.fullmatch("0"))
        self.assertIsNone(v01.UUID_RE.fullmatch("GPU-not-a-uuid"))

    def test_pins_are_fixed(self):
        self.assertIn("torch==2.9.0", v01.PINS)
        self.assertIn("flashinfer-python==0.5.3", v01.PINS)

    @patch.object(v01, "request")
    def test_history_using_test_doubles(self, request):
        def reply(text):
            return {"choices": [{"message": {"role": "assistant", "content": text}}]}
        first = "<think>\n\n</think>\nOK"
        request.side_effect = [reply(t) for code in ("731", "482", "965") for t in (first, code)]
        log = io.StringIO()
        with patch("sys.stdout", new_callable=io.StringIO):
            v01.smoke("fixture", log)
        records = [json.loads(row) for row in log.getvalue().splitlines()]
        self.assertEqual(len(records), 6)
        for i in (0, 2, 4):
            self.assertEqual(len(records[i]["request"]["messages"]), 1)
            messages = records[i+1]["request"]["messages"]
            self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user"])
            self.assertEqual(messages[1]["content"], first)
            self.assertNotIn(records[i+1]["response"]["choices"][0]["message"]["content"],
                             messages[2]["content"])

    @patch.object(v01, "request", return_value={"choices": [{"message": {"role": "assistant", "content": ""}}]})
    def test_reject_empty(self, request):
        log = io.StringIO()
        with self.assertRaises(ValueError), patch("sys.stdout", new_callable=io.StringIO):
            v01.smoke("fixture", log)
        self.assertIn("error", json.loads(log.getvalue()))

    @patch.object(v01, "request", side_effect=TimeoutError("test"))
    def test_timeout_is_recorded(self, request):
        log = io.StringIO()
        with self.assertRaises(TimeoutError):
            v01.smoke("fixture", log)
        self.assertIn("TimeoutError", json.loads(log.getvalue())["error"])
