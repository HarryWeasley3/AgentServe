"""CPU-only checks. No CUDA, network, model or inference required."""
import ast
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from scripts import v01, workflow

GPU = "GPU-12345678-1234-1234-1234-123456789abc"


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

    def test_deployment_uses_installed_cpython312(self):
        with tempfile.TemporaryDirectory() as d, patch.object(v01, "VENV", Path(d) / "venv"), \
                patch.object(v01, "check_output") as probe, patch.object(v01, "check") as create:
            src = "/opt/python3.12"
            probe.side_effect = [src, json.dumps(["cpython", [3, 12, 12], d, d]),
                                 json.dumps(["cpython", [3, 12, 12], str(v01.VENV), d])]
            self.assertEqual(v01.ensure_venv({}), str(v01.venv_python()))
            self.assertIn("cpython@3.12", probe.call_args_list[0].args)
            create.assert_called_once_with("uv", "venv", "--no-python-downloads",
                                           "--python", src, str(v01.VENV), env={})

    def test_no_fallback_when_python312_missing(self):
        with tempfile.TemporaryDirectory() as d, patch.object(v01, "VENV", Path(d) / "venv"), \
                patch.object(v01, "check_output") as probe, patch.object(v01, "check") as create:
            probe.side_effect = v01.subprocess.CalledProcessError(1, "uv")
            with self.assertRaisesRegex(RuntimeError, "3.12"):
                v01.ensure_venv({})
            probe.assert_called_once()
            create.assert_not_called()

    def test_wrong_override_or_existing_venv_is_preserved(self):
        with tempfile.TemporaryDirectory() as d, patch.object(v01, "VENV", Path(d) / "venv"), \
                patch.object(v01, "check_output") as probe, patch.object(v01, "check") as create:
            src = "/opt/python3.10"
            probe.side_effect = [src, json.dumps(["cpython", [3, 10, 12], d, d]),
                                 json.dumps(["cpython", [3, 13, 1], str(v01.VENV), d])]
            with self.assertRaisesRegex(RuntimeError, "3.12"):
                v01.ensure_venv({"AGENTSERVE_PYTHON": src})
            self.assertIn(src, probe.call_args_list[0].args)
            v01.VENV.mkdir()
            with self.assertRaisesRegex(RuntimeError, "3.12"):
                v01.ensure_venv({})
            create.assert_not_called()
            self.assertTrue(v01.VENV.exists())

    def test_env_is_single_gpu_and_never_downloads_python(self):
        # Windows 上清空再恢复 os.environ 会丢失 Git 所需的空字符串变量。
        environ = dict(v01.os.environ, CUDA_VISIBLE_DEVICES="0,1", PYTHONPATH="wrong")
        with patch.object(v01, "cuda_home", return_value="/cuda"), patch.object(
                v01.os, "environ", environ):
            env = v01.base_env(GPU)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], GPU)
        self.assertEqual(env["UV_PYTHON_DOWNLOADS"], "never")
        self.assertNotIn("PYTHONPATH", env)

    def test_file_sha256_multiple_chunks(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "weights"
            data = b"abc" * 400000
            path.write_bytes(data)
            self.assertEqual(v01.file_sha256(path), hashlib.sha256(data).hexdigest())

    def test_all_creates_environment_before_prepare(self):
        with tempfile.TemporaryDirectory() as d, patch.object(v01, "VENV", Path(d)), \
                patch.object(v01, "verify_source"), patch.object(v01, "verify_commit"), \
                patch.object(v01.os, "umask"), patch.object(v01, "base_env", return_value={}), \
                patch.object(v01.sys, "argv", ["v01.py", "all", "--gpu", GPU, "--out", d]), \
                patch.object(v01, "env_install") as install, patch.object(v01, "check") as check, \
                patch.object(v01.os, "execve") as execute, patch("sys.stdout", new_callable=io.StringIO):
            def create_env(out, uuid):
                v01.venv_python().parent.mkdir()
                v01.venv_python().touch()
            install.side_effect = create_env
            v01.main()
            install.assert_called_once_with(Path(d), GPU)
            self.assertEqual(check.call_args.args[2], "prepare")
            self.assertEqual(execute.call_args.args[1][2], "run")
            check.side_effect = RuntimeError("prepare failed")
            install.side_effect = None
            with self.assertRaisesRegex(RuntimeError, "prepare failed"):
                v01.main()
            execute.assert_called_once()

    def test_preflight_rejects_wrong_device_and_low_memory(self):
        with patch.object(v01, "check_output") as probe, patch.object(v01, "check_gpu") as gpu, \
                patch("sys.stdout", new_callable=io.StringIO):
            probe.return_value = '{"gpus": []}'
            with self.assertRaisesRegex(RuntimeError, "gpustat"):
                v01.preflight(GPU)
            probe.assert_called_once_with([str(v01.VENV / "bin" / "gpustat"), "--json"])
            gpu.assert_not_called()
            probe.return_value = json.dumps({"gpus": [{"uuid": GPU}]})
            gpu.return_value = {"free_mib": 8191}
            with self.assertRaisesRegex(RuntimeError, "显存不足"):
                v01.preflight(GPU)
            gpu.return_value = {"free_mib": 24000, "utilization_pct": 0}
            probe.return_value = json.dumps({"gpus": [{"uuid": GPU, "utilization.gpu": 0}]})
            with patch.object(v01, "compute_apps", return_value=[{"pid": 123}]) as apps:
                with self.assertRaisesRegex(RuntimeError, "空闲"):
                    v01.preflight(GPU)
                apps.return_value = []
                self.assertEqual(v01.preflight(GPU), gpu.return_value)
                apps.assert_called_with(GPU)

    def test_visible_device_checks_uuid_and_count(self):
        torch = Mock()
        torch.cuda.device_count.return_value = 1
        props = torch.cuda.get_device_properties.return_value
        props.uuid, props.name = GPU[4:], "NVIDIA GeForce RTX 4090"
        with patch.dict(v01.sys.modules, {"torch": torch}), patch.object(
                v01.os, "environ", {"CUDA_VISIBLE_DEVICES": GPU}):
            self.assertIs(v01.visible_device(GPU), props)
            with patch.object(props, "name", "NVIDIA GeForce RTX 3060"):
                with self.assertRaisesRegex(RuntimeError, "RTX 4090"):
                    v01.visible_device(GPU)
            props.uuid = "wrong"
            with self.assertRaisesRegex(RuntimeError, "UUID"):
                v01.visible_device(GPU)
            torch.cuda.device_count.return_value = 2
            with self.assertRaisesRegex(RuntimeError, "一张"):
                v01.visible_device(GPU)

    def test_rmsnorm_width_matches_input(self):
        # 在进入 CUDA 算子前截获实参，仅验证形状。
        torch, fi = MagicMock(), Mock()
        torch.__version__ = "test"
        x = torch.ones.return_value
        (x @ x).sum.return_value.item.return_value = 4096
        torch.randn.side_effect = lambda *size, **kwargs: Mock(shape=size)
        fi.rmsnorm.side_effect = RuntimeError("shape captured")
        with patch.dict(v01.sys.modules, {"torch": torch, "flashinfer": fi}), \
                patch.object(v01, "visible_device"), patch("sys.stdout", new_callable=io.StringIO), \
                self.assertRaisesRegex(RuntimeError, "shape captured"):
            v01.smoke_ops(GPU)
        a, w, _ = fi.rmsnorm.call_args.args
        self.assertEqual(a.shape[-1], 1024)
        self.assertEqual(w.shape, (a.shape[-1],))

    def test_reap_group_leader_before_check(self):
        proc = Mock(pid=123)
        def signal_group(pid, sig):
            self.assertEqual(pid, proc.pid)
            if sig == 0:
                proc.poll.assert_called_once()
                raise ProcessLookupError
        with patch.object(v01.signal, "SIGKILL", 9, create=True), \
                patch.object(v01.os, "killpg", create=True, side_effect=signal_group):
            self.assertTrue(v01.stop_group(proc))

    def test_verified_transfer_requires_cleanup_and_complete_responses(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            common = {"commit": "abc", "gpu": {"uuid": GPU}}
            env = dict(common, upstream=v01.COMMIT, python="Python 3.12.12")
            v01.write_json(dest / "env.json", env)
            v01.write_json(dest / "prepare.json", dict(common, revision=v01.REV,
                                                       weight_sha256=v01.WEIGHT_SHA256))
            cleanup = dict(commit="abc", gpu_uuid=GPU, released=True, process_group_stopped=True)
            v01.write_json(dest / "cleanup.json", cleanup)
            (dest / "commit.txt").write_text("abc")
            for name in ("env.exit", "prepare.exit", "run.exit", "exit.txt"):
                (dest / name).write_text("0")
            for name in ("env.remote.log", "prepare.remote.log", "run.remote.log",
                         "server.log", "dependencies.txt"):
                (dest / name).write_text("fixture")
            (dest / "gpu.csv").write_text("fixture, 100, 80, 20, 30\n")
            rows = [json.dumps(dict(case=c, turn=t, response={"test": True}))
                    for c in (1, 2, 3) for t in (1, 2)]
            def verify_fixture():
                (dest / "responses.jsonl").write_text("\n".join(rows))
                manifest = "".join(f"{v01.file_sha256(p)}  {p.name}\n" for p in dest.iterdir()
                                   if p.name != "SHA256SUMS")
                (dest / "SHA256SUMS").write_text(manifest)
                workflow.verify_v01(dest, "abc", 0, GPU)
            verify_fixture()
            v01.write_json(dest / "env.json", dict(env, python="Python 3.10.12"))
            with self.assertRaisesRegex(ValueError, "Python 3.12"):
                verify_fixture()
            v01.write_json(dest / "env.json", env)
            (dest / "gpu.csv").write_text("nvidia-smi error")
            with self.assertRaisesRegex(ValueError, "sample"):
                verify_fixture()
            (dest / "gpu.csv").write_text("fixture, 100, 80, 20, 30\n")
            rows.pop()
            with self.assertRaisesRegex(ValueError, "responses"):
                verify_fixture()
            v01.write_json(dest / "cleanup.json", dict(cleanup, released=False))
            with self.assertRaisesRegex(ValueError, "cleanup"):
                verify_fixture()

    def test_failed_stage_transfer_and_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            for name, data in {"commit.txt": "abc", "exit.txt": "2", "env.exit": "2",
                               "env.remote.log": "test failure"}.items():
                (dest / name).write_text(data)
            manifest = "".join(f"{v01.file_sha256(p)}  {p.name}\n" for p in dest.iterdir())
            (dest / "SHA256SUMS").write_text(manifest)
            workflow.verify_v01(dest, "abc", 2, GPU)
            with self.assertRaisesRegex(ValueError, "commit"):
                workflow.verify_v01(dest, "def", 2, GPU)
            (dest / "env.remote.log").write_text("edited")
            with self.assertRaisesRegex(ValueError, "checksum"):
                workflow.verify_v01(dest, "abc", 2, GPU)

    def test_offline_workflow_keeps_deployment_and_verification(self):
        with patch.object(workflow.subprocess, "run", return_value=Mock(returncode=0)) as run, \
                patch.object(workflow, "fetch", return_value=Path("fixture")), \
                patch.object(workflow, "verify_v01") as verify, \
                patch.object(workflow, "published", return_value="abc"), \
                patch("sys.stdout", new_callable=io.StringIO):
            workflow.run_v01("abc", GPU, offline=True)
            script = run.call_args.kwargs["input"].decode("ascii")
            self.assertIn("HF_HUB_OFFLINE=1", script)
            self.assertIn("UV_OFFLINE=1", script)
            self.assertIn("hf-verified-" + v01.REV[:8], script)
            self.assertTrue(script.endswith(workflow.REMOTE_V01))
            verify.assert_called_once_with(Path("fixture"), "abc", 0, GPU)
            workflow.run_v01("abc", GPU)
            self.assertEqual(run.call_args.kwargs["input"], workflow.REMOTE_V01.encode("ascii"))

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

    @patch.object(v01, "request")
    def test_punctuation_mismatch_preserves_original_response(self, request):
        text = "<think>\n\n</think>\n\nOK."
        request.return_value = {"choices": [{"message": {"role": "assistant", "content": text}}]}
        log = io.StringIO()
        with self.assertRaises(ValueError), patch("sys.stdout", new_callable=io.StringIO):
            v01.smoke("fixture", log)
        record = json.loads(log.getvalue())
        self.assertIn("error", record)
        self.assertEqual(record["response"]["choices"][0]["message"]["content"], text)
