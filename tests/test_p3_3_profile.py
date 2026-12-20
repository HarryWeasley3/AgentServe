"""CPU tests for the opt-in P3.3 diagnostic boundaries (no CUDA required)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import p3_3_profile as profile


class Obj:
    def __init__(self, log=None, name="x"):
        self.log = [] if log is None else log
        self.name = name

    def forward(self, value=1):
        self.log.append(self.name)
        return value + 1

    def forward_inplace(self, value=1):
        return value


class Scheduler:
    def __init__(self):
        self.engine = types.SimpleNamespace()
        self.engine.log = []
        self.engine.name = "engine"
        self.engine.model = types.SimpleNamespace()
        self.engine.model.model = Obj(name="trunk")
        self.engine.model.model.layers = types.SimpleNamespace(op_list=[])
        self.engine.forward_batch = types.MethodType(Obj.forward, self.engine)
        self.engine.attn_backend = Obj(name="fi")
        self.engine.attn_backend._initialize_metadata_once = types.MethodType(
            Obj.forward, self.engine.attn_backend)
        self.decode_manager = Obj(name="filter")
        self.decode_manager.filter_reqs = types.MethodType(Obj.forward, self.decode_manager)
        self.log = []

    def _prepare_batch(self, value):
        return value

    def _forward(self, value):
        self.log.append("forward")
        self.engine.forward_batch()
        self.engine.model.model.forward()
        return value


def batch(seq=41, tokens=128):
    req = types.SimpleNamespace(extend_len=tokens, cached_len=1024, uid=7)
    return types.SimpleNamespace(
        reqs=[req], phase="prefill", p2_batch_seq=seq, p1_skip_output=True)


class P33ProfileTest(unittest.TestCase):
    def setUp(self):
        self.torch = types.ModuleType("torch")
        self.torch.cuda = types.SimpleNamespace(nvtx=None)
        self.patch = mock.patch.dict(sys.modules, {"torch": self.torch})
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_default_off_and_invalid_level(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(profile.install_from_env(Scheduler()))
        with mock.patch.dict(os.environ, {profile.ENV_LEVEL: "invalid"}):
            with self.assertRaises(ValueError):
                profile.install_from_env(Scheduler())

    def test_stages_preserve_return_and_batch_metadata(self):
        scheduler = Scheduler()
        recorder = profile.SpanRecorder()
        facts = profile.install(scheduler, recorder, level="stages")
        item = types.SimpleNamespace(batch=batch())
        self.assertEqual(scheduler._forward(item), item)
        rows = {row["name"]: row for row in recorder.rows}
        self.assertEqual(rows["p33.forward_outer_v02"]["batch_seq"], 41)
        self.assertEqual(rows["p33.forward_outer_v02"]["tokens"], 128)
        self.assertEqual(rows["model_trunk"]["context"], 1024)
        self.assertGreaterEqual(rows["p33.forward_outer_v02"]["wall_ns"],
                                rows["model_trunk"]["wall_ns"])
        self.assertEqual(facts["num_layers"], 0)
        self.assertIn("thread_cpu_ns", rows["p33.forward_outer_v02"])

    def test_layers_ops_and_exception_flush(self):
        scheduler = Scheduler()
        layers = [Obj(name=f"layer-{index}") for index in range(28)]
        for layer in layers:
            for attr in ("input_layernorm", "self_attn", "post_attention_layernorm", "mlp"):
                setattr(layer, attr, Obj(name=attr))
            layer.self_attn.qkv_proj = Obj()
            layer.self_attn.attn = Obj()
            layer.self_attn.o_proj = Obj()
            layer.mlp.gate_up_proj = Obj()
            layer.mlp.down_proj = Obj()
            layer.mlp.act_fn = Obj().forward
        scheduler.engine.model.model.layers.op_list = layers
        scheduler.engine.model.model.embed_tokens = Obj()
        scheduler.engine.model.model.norm = Obj()
        scheduler.engine.kv_cache = Obj()
        scheduler.engine.kv_cache.store_kv = types.MethodType(Obj.forward, scheduler.engine.kv_cache)
        for layer in layers:
            layer.self_attn.q_norm = Obj()
            layer.self_attn.k_norm = Obj()
            layer.self_attn.rotary = Obj()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "nested" / "spans.json"
            recorder = profile.SpanRecorder(str(output))
            facts = profile.install(scheduler, recorder, level="ops")
            self.assertEqual(facts["num_layers"], 28)
            scheduler.engine.model.model.forward()
            for layer in layers:
                layer.forward()
            scheduler.engine.forward_batch()
            scheduler.decode_manager.filter_reqs()
            scheduler.engine.attn_backend._initialize_metadata_once()
            recorder.close()
            recorder.close()
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["rows"]), 4 + 28)
            failing = Obj()
            failing.forward = mock.Mock(side_effect=RuntimeError("sentinel"))
            profile.SpanRecorder().span("failure")(failing.forward)
            wrapped = profile.SpanRecorder().span("failure")(failing.forward)
            with self.assertRaisesRegex(RuntimeError, "sentinel"):
                wrapped()

    def test_control_snapshot_is_boundary_checked_and_does_not_change_result(self):
        scheduler = Scheduler()
        with tempfile.TemporaryDirectory() as tmp:
            control = Path(tmp) / "flush.json"
            output = Path(tmp) / "snapshot.json"
            recorder = profile.SpanRecorder(str(output))
            profile.install(scheduler, recorder, level="stages", control=str(control))
            control.write_text('{"flush_id": 1}', encoding="utf-8")
            item = types.SimpleNamespace(batch=batch())
            for _ in range(63):
                self.assertEqual(scheduler._forward(item), item)
            self.assertFalse(output.exists())
            self.assertEqual(scheduler._forward(item), item)
            self.assertTrue(output.exists())
            self.assertFalse(recorder._closed)
            snapshot = json.loads(output.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(snapshot["rows"]), 64)

    def test_install_from_env_writes_metadata_once(self):
        scheduler = Scheduler()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "spans.json"
            with mock.patch.dict(os.environ, {
                    profile.ENV_LEVEL: "stages", profile.ENV_OUTPUT: str(output)}):
                with mock.patch("p3_3_profile.signal.signal"):
                    recorder = profile.install_from_env(scheduler)
            self.assertIsNotNone(recorder)
            self.assertIs(scheduler._p33_recorder, recorder)
            meta = json.loads((Path(str(output) + ".meta.json")).read_text(
                encoding="utf-8"))
            self.assertEqual(meta["level"], "stages")
            self.assertEqual(meta["env_level"], "stages")
            self.assertEqual(meta["pid"], os.getpid())

    def test_nvtx_branch_still_calls_forward_and_restore_undoes_wrapping(self):
        scheduler = Scheduler()
        calls = []

        class Range:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        class Nvtx:
            def range(self, label):
                calls.append(label)
                return Range()

        self.torch.cuda = types.SimpleNamespace(nvtx=Nvtx())
        recorder = profile.SpanRecorder()
        original_forward = scheduler._forward
        original_engine = scheduler.engine.forward_batch
        profile.install(scheduler, recorder, level="stages", with_nvtx=True)
        item = types.SimpleNamespace(batch=batch())
        self.assertEqual(scheduler._forward(item), item)
        self.assertTrue(any(label.startswith("p33.forward.seq=") for label in calls))
        self.assertGreaterEqual(len(recorder.rows), 3)
        profile.restore(scheduler)
        self.assertEqual(scheduler.engine.forward_batch, original_engine)
        self.assertEqual(scheduler._forward, original_forward)


if __name__ == "__main__":
    unittest.main()
