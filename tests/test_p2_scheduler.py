"""CPU tests for P2/P3 scheduler policy composition (standard library only)."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import p2_scheduler  # noqa: E402


def batch(phase: str) -> SimpleNamespace:
    return SimpleNamespace(
        phase=phase, is_prefill=(phase == "prefill"), reqs=[],
    )


class DecodeReq:
    def __init__(self, uid: int) -> None:
        self.uid = uid


class FakePrefillManager:
    def __init__(self, available: bool, *, pending=None) -> None:
        self.available = available
        self.pending_list = list(pending or [])
        self.calls: list[int] = []

    @property
    def runnable(self) -> bool:
        return bool(self.available)

    def schedule_next_batch(self, budget: int):
        self.calls.append(int(budget))
        return batch("prefill") if self.available else None


class FakeDecodeManager:
    def __init__(self, available: bool) -> None:
        self.available = available
        self.calls = 0
        self.running_reqs = set()

    @property
    def runnable(self) -> bool:
        return bool(self.available)

    def schedule_next_batch(self):
        self.calls += 1
        return batch("decode") if self.available else None


class FakeRoundRobin(p2_scheduler.RoundRobinMixin):
    def __init__(self, prefill: bool, decode: bool) -> None:
        self.prefill_manager = FakePrefillManager(prefill)
        self.decode_manager = FakeDecodeManager(decode)
        self.prefill_budget = 16
        self._p2_prefer_decode = False
        self.p2_last_decision = None
        self.prepared = []

    def _prepare_batch(self, chosen):
        self.prepared.append(chosen)
        return SimpleNamespace(batch=chosen)


def phases(scheduler, steps: int):
    result = []
    for _ in range(steps):
        forward = scheduler._select_next_batch()
        result.append(forward.batch.phase if forward is not None else None)
    return result


class TestRoundRobinPolicy(unittest.TestCase):
    def test_contended_prefill_and_decode_take_turns(self):
        scheduler = FakeRoundRobin(True, True)
        self.assertEqual(phases(scheduler, 6), ["prefill", "decode"] * 3)
        self.assertEqual(scheduler.prefill_manager.calls, [16, 16, 16])
        self.assertEqual(scheduler.decode_manager.calls, 3)

    def test_prefill_does_not_wait_when_decode_is_empty(self):
        scheduler = FakeRoundRobin(True, False)
        self.assertEqual(phases(scheduler, 3), ["prefill"] * 3)
        self.assertEqual(scheduler.decode_manager.calls, 0)

    def test_blocked_prefill_does_not_prevent_decode(self):
        scheduler = FakeRoundRobin(False, True)
        self.assertEqual(phases(scheduler, 3), ["decode"] * 3)

    def test_decode_can_take_a_turn_as_soon_as_it_becomes_runnable(self):
        scheduler = FakeRoundRobin(True, False)
        self.assertEqual(phases(scheduler, 3), ["prefill"] * 3)
        scheduler.decode_manager.available = True
        self.assertEqual(phases(scheduler, 2), ["decode", "prefill"])

    def test_idle_does_not_prepare_a_batch(self):
        scheduler = FakeRoundRobin(False, False)
        self.assertIsNone(scheduler._select_next_batch())
        self.assertEqual(scheduler.prepared, [])


def pending(input_len: int, *, greedy: bool = True, cached: int | None = None):
    chunked = SimpleNamespace(cached_len=cached) if cached is not None else None
    return SimpleNamespace(
        input_len=input_len, chunked_req=chunked,
        sampling_params=SimpleNamespace(is_greedy=greedy),
    )


def slack_config(**overrides):
    values = dict(
        policy=p2_scheduler.POLICY_SLACK,
        slo_ms=50.0,
        margin_ms=5.0,
        candidates=(128, 256, 512),
        max_decode_streak=8,
        init_decode_ms=10.0,
    )
    values.update(overrides)
    return p2_scheduler.PolicyConfig(**values)


def cost_model():
    model = p2_scheduler.CostModel(initial_decode_ms=10.0)
    model.prefill[(False, 128, 0)] = 20.0
    model.prefill[(False, 256, 0)] = 30.0
    model.prefill[(False, 512, 0)] = 40.0
    model.decode[(1, 0)] = 10.0
    model.decode[(2, 0)] = 10.0
    return model


def plan(**overrides):
    values = dict(
        now=100.0,
        prefill_runnable=True,
        decode_runnable=True,
        decode_uids=[1],
        last_token_times={1: 100.0},
        inflight_token_eta={},
        inflight_gpu_finish=None,
        pending_list=[pending(1000)],
        prefill_budget=512,
        config=slack_config(),
        cost_model=cost_model(),
        decode_streak=0,
        p1_mode="off",
        p1_overlap=True,
        supports_hidden_only=False,
    )
    values.update(overrides)
    return p2_scheduler.plan_slack(**values)


class TestSlackDecision(unittest.TestCase):
    def test_no_decode_schedules_full_prefill(self):
        result = plan(decode_runnable=False, decode_uids=[])
        self.assertEqual(result.decision, "prefill")
        self.assertEqual(result.chunk_budget, 512)
        self.assertEqual(result.reason, "no_decode")

    def test_no_prefill_schedules_decode(self):
        result = plan(prefill_runnable=False, pending_list=[])
        self.assertEqual(result.decision, "decode")
        self.assertEqual(result.reason, "no_prefill")

    def test_picks_largest_chunk_fitting_time_budget(self):
        # SLO 50 ms, margin 5 ms, decode 10 ms, last token now -> 35 ms slack.
        # 128/256 fit; 512 does not.
        result = plan()
        self.assertEqual(result.decision, "prefill")
        self.assertEqual(result.chunk_budget, 256)
        self.assertEqual(result.fields["slack_ms"], 35.0)
        self.assertEqual(result.fields["expected_tokens"], 256)

    def test_insufficient_slack_prefers_decode(self):
        result = plan(config=slack_config(slo_ms=20.0))
        self.assertEqual(result.decision, "decode")
        self.assertEqual(result.reason, "no_slack")

    def test_starvation_guard_forces_smallest_chunk(self):
        result = plan(config=slack_config(slo_ms=20.0),
                      decode_streak=8)
        self.assertEqual(result.decision, "prefill")
        self.assertTrue(result.forced)
        self.assertEqual(result.chunk_budget, 128)
        self.assertEqual(result.reason, "starvation_guard")

    def test_earliest_deadline_and_inflight_token_eta(self):
        # uid1 has an in-flight token at 170 ms deadline; uid2's previous token
        # was at 95 -> deadline 145. Effective now is the in-flight GPU finish
        # at 119, leaving 11 ms (145 - 119 - decode 10 - margin 5).
        result = plan(
            now=100.110,
            prefill_budget=512,
            decode_uids=[1, 2],
            last_token_times={1: 100.100, 2: 100.095},
            inflight_token_eta={1: 100.120},
            inflight_gpu_finish=100.119,
        )
        self.assertEqual(result.decision, "decode")
        self.assertAlmostEqual(result.fields["slack_ms"], 11.0, places=3)
        self.assertAlmostEqual(
            result.fields["earliest_deadline_rel_ms"], 35.0, places=3)

    def test_p1_skip_prediction(self):
        req = pending(1000)
        self.assertTrue(p2_scheduler.predict_p1_skip(
            [req], 128, p1_mode="skip_output", p1_overlap=True,
            supports_hidden_only=True))
        self.assertFalse(p2_scheduler.predict_p1_skip(
            [req], 1000, p1_mode="skip_output", p1_overlap=True,
            supports_hidden_only=True))
        self.assertFalse(p2_scheduler.predict_p1_skip(
            [req], 128, p1_mode="off", p1_overlap=True,
            supports_hidden_only=True))
        self.assertFalse(p2_scheduler.predict_p1_skip(
            [pending(1000, greedy=False)], 128, p1_mode="skip_output",
            p1_overlap=True, supports_hidden_only=True))

    def test_expected_tokens_across_pending_list(self):
        pending_list = [pending(100, cached=80), pending(500)]
        self.assertEqual(
            p2_scheduler.expected_prefill_tokens(pending_list, 100), 100)
        self.assertEqual(
            p2_scheduler.expected_prefill_tokens(pending_list, 2000), 520)


class TestCostModel(unittest.TestCase):
    def test_fallback_ewma_and_skip_separation(self):
        model = p2_scheduler.CostModel(
            alpha=0.5, initial_prefill_overhead_ms=2.0,
            initial_prefill_ms_per_token=0.1, initial_decode_ms=12.0)
        self.assertAlmostEqual(model.predict_prefill(128, False), 14.8)
        model.observe_prefill(128, False, 20.0)
        self.assertEqual(model.predict_prefill(128, False), 20.0)
        model.observe_prefill(128, False, 24.0)
        self.assertAlmostEqual(model.predict_prefill(128, False), 22.0)
        self.assertNotIn((False, 64, 0), model.prefill)
        self.assertTrue(model.prefill[(False, 128, 0)] == 22.0)
        model.observe_prefill(128, True, 10.0)
        self.assertEqual(model.predict_prefill(128, True), 10.0)
        self.assertEqual(model.predict_prefill(128, False), 22.0)
        model.observe_decode(1, 9.0)
        self.assertEqual(model.predict_decode(1), 9.0)
        self.assertEqual(model.predict_decode(2), 24.0)

    def test_context_buckets_use_nearest_lower_then_exact(self):
        model = p2_scheduler.CostModel()
        model.prefill[(False, 128, 0)] = 10.0
        model.prefill[(False, 128, 1024)] = 20.0
        self.assertEqual(model.predict_prefill(128, False, 512), 10.0)
        self.assertEqual(model.predict_prefill(128, False, 1024), 20.0)
        self.assertEqual(model.predict_prefill(128, False, 2048), 20.0)
        self.assertTrue(model.observe_prefill(128, False, 27.0, 4096))
        self.assertEqual(model.predict_prefill(128, False, 4096), 27.0)

    def test_first_use_jit_outlier_does_not_poison_model(self):
        model = p2_scheduler.CostModel(
            alpha=0.2, initial_prefill_overhead_ms=9.0,
            initial_prefill_ms_per_token=0.05, initial_decode_ms=15.0)
        before = model.predict_prefill(14, False)
        self.assertFalse(model.observe_prefill(14, False, 129228.0))
        self.assertEqual(model.predict_prefill(14, False), before)
        self.assertTrue(model.observe_prefill(14, False, 10.0))
        self.assertEqual(model.predict_prefill(14, False), 10.0)
        self.assertFalse(model.observe_decode(1, 8030.0))
        self.assertEqual(model.predict_decode(1), 15.0)
        self.assertTrue(model.observe_decode(1, 11.0))
        self.assertEqual(model.predict_decode(1), 11.0)

    def test_calibration_file_format(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            path.write_text(json.dumps({
                "prefill": {"false": {"128": 21.0}, "true": {"128": 11.0}},
                "decode": {"1": 8.0},
            }), encoding="utf-8")
            model = p2_scheduler.CostModel()
            model.load_calibration(str(path))
        self.assertEqual(model.predict_prefill(128, False), 21.0)
        self.assertEqual(model.predict_prefill(128, True), 11.0)
        self.assertEqual(model.predict_decode(1), 8.0)

    def test_prediction_source_history_and_snapshot_restore(self):
        model = p2_scheduler.CostModel(
            initial_prefill_overhead_ms=9.0,
            initial_prefill_ms_per_token=0.05,
            initial_decode_ms=15.0)
        value, info = model.predict_prefill_detail(128, False, 0)
        self.assertAlmostEqual(value, 15.4)
        self.assertEqual(info["source"], "initial")
        self.assertEqual(info["available_history"], 0)
        model.observe_prefill(128, False, 20.0, 0)
        model.observe_prefill(128, False, 24.0, 0)
        value, info = model.predict_prefill_detail(128, False, 0)
        self.assertEqual(value, 20.8)
        self.assertEqual(info["source"], "exact")
        self.assertEqual(info["entry_updates"], 2)
        self.assertEqual(info["bucket_entries"], 1)
        self.assertEqual(info["available_history"], 2)
        value, info = model.predict_prefill_detail(128, False, 1024)
        self.assertEqual(info["source"], "borrow_lower_context")
        self.assertEqual(value, 20.8)
        self.assertEqual(info["source_context_bucket"], 0)
        snapshot = model.snapshot()
        model.observe_prefill(128, False, 28.0, 1024)
        model.observe_decode(1, 12.0, 0)
        self.assertEqual(model.table_sizes()["decode_updates"], 1)
        model.restore(snapshot, prefill=True, decode=False)
        self.assertEqual(model.table_sizes()["prefill_entries"], 1)
        self.assertEqual(model.table_sizes()["decode_updates"], 1)
        model.restore(snapshot, prefill=False, decode=True)
        self.assertEqual(model.table_sizes()["decode_entries"], 0)
        self.assertEqual(model.table_sizes()["decode_updates"], 0)
        self.assertEqual(model.table_sizes()["prefill_entries"], 1)
        described = model.describe()
        self.assertEqual(described["prefill_table"][0]["updates"], 2)


class TestSlackRuntime(unittest.TestCase):
    def make(self, *, prefill: bool, decode: bool):
        class Runtime(p2_scheduler.SlackStealingMixin):
            def __init__(self) -> None:
                self.prefill_manager = FakePrefillManager(
                    prefill, pending=[pending(1000)])
                self.decode_manager = FakeDecodeManager(decode)
                self.decode_manager.running_reqs = {
                    DecodeReq(1)} if decode else set()
                self.prefill_budget = 512
                self.engine = SimpleNamespace(supports_hidden_only=False)
                self.p1_mode = "off"
                self.p1_overlap_scheduling = True
                self.p2_config = slack_config()
                self.p2_last_decision = None
                self._p2_cost_model = cost_model()
                self._p2_last_token_times = {1: time.perf_counter()}
                self._p2_inflight = None
                self._p2_pending_timing = []
                self._p2_decode_streak = 0
                self._p2_batch_seq = 0
                self._p2_prepared = []

            def _prepare_batch(self, chosen):
                self._p2_prepared.append(chosen)
                return SimpleNamespace(batch=chosen)

        return Runtime()

    def test_runtime_calls_prefill_once_and_records_decision(self):
        runtime = self.make(prefill=True, decode=True)
        forward = runtime._select_next_batch()
        self.assertEqual(forward.batch.phase, "prefill")
        self.assertEqual(len(runtime.prefill_manager.calls), 1)
        self.assertEqual(runtime.p2_last_decision["chunk_budget"], 256)
        self.assertEqual(runtime._p2_decode_streak, 0)

    def test_runtime_falls_back_to_decode_once_if_prefill_returns_none(self):
        runtime = self.make(prefill=True, decode=True)

        def empty(_budget):
            runtime.prefill_manager.calls.append(512)
            return None

        runtime.prefill_manager.schedule_next_batch = empty
        forward = runtime._select_next_batch()
        self.assertEqual(forward.batch.phase, "decode")
        self.assertEqual(len(runtime.prefill_manager.calls), 1)
        self.assertEqual(runtime.decode_manager.calls, 1)
        self.assertEqual(runtime.p2_last_decision["decision"],
                         "decode_fallback")
        self.assertEqual(runtime._p2_decode_streak, 1)


class TestCostControl(unittest.TestCase):
    class Recorder:
        def __init__(self):
            self.events = []

        def emit(self, event, **fields):
            self.events.append({"e": event, **fields})

    def make(self, retention="reset_all"):
        runtime = object.__new__(p2_scheduler.SlackStealingMixin)
        runtime._p2_cost_model = p2_scheduler.CostModel(
            initial_prefill_overhead_ms=9.0,
            initial_prefill_ms_per_token=0.05,
            initial_decode_ms=15.0)
        runtime._p2_retention = retention
        runtime._p2_repeat_id = "0"
        runtime._p2_episode_id = None
        runtime._p2_baseline = None
        runtime._p2_control_cmd = None
        runtime._p2_control_error = None
        runtime.v02_recorder = self.Recorder()
        return runtime

    def test_baseline_and_reset_all_restores_tables_and_update_counts(self):
        runtime = self.make("reset_all")
        model = runtime._p2_cost_model
        model.observe_prefill(128, False, 20.0, 0)
        runtime._p2_apply_control({
            "cmd": 1, "action": "baseline", "episode_id": 0,
            "next_episode_id": 1, "repeat_id": 0})
        self.assertEqual(runtime._p2_episode_id, 1)
        self.assertEqual(runtime._p2_baseline["prefill_updates"][
            (False, 128, 0)], 1)
        model.observe_prefill(128, False, 28.0, 0)
        model.observe_decode(1, 12.0, 0)
        runtime._p2_apply_control({
            "cmd": 2, "action": "episode_end", "episode_id": 1,
            "next_episode_id": 2, "repeat_id": 0})
        self.assertEqual(runtime._p2_episode_id, 2)
        self.assertEqual(model.table_sizes()["prefill_entries"], 1)
        self.assertEqual(model.table_sizes()["decode_entries"], 0)
        self.assertEqual(model.table_sizes()["prefill_updates"], 1)
        event = runtime.v02_recorder.events[-1]
        self.assertEqual(event["action"], "episode_end")
        self.assertEqual(event["restored"], ["prefill", "decode"])
        self.assertEqual(event["state"]["prefill_updates"], 2)

    def test_reset_decode_keeps_prefill_and_retain_all_keeps_both(self):
        runtime = self.make("reset_decode")
        model = runtime._p2_cost_model
        runtime._p2_apply_control({
            "cmd": 1, "action": "baseline", "episode_id": 0,
            "next_episode_id": 1, "repeat_id": 0})
        model.observe_prefill(256, False, 30.0, 0)
        model.observe_decode(1, 12.0, 0)
        runtime._p2_apply_control({
            "cmd": 2, "action": "episode_end", "episode_id": 1,
            "next_episode_id": None, "repeat_id": 0})
        self.assertEqual(model.table_sizes()["prefill_entries"], 1)
        self.assertEqual(model.table_sizes()["decode_entries"], 0)
        self.assertEqual(
            runtime.v02_recorder.events[-1]["restored"], ["decode"])
        runtime = self.make("retain_all")
        model = runtime._p2_cost_model
        runtime._p2_apply_control({
            "cmd": 1, "action": "baseline", "episode_id": 0,
            "next_episode_id": 1, "repeat_id": 0})
        model.observe_prefill(256, False, 30.0, 0)
        model.observe_decode(1, 12.0, 0)
        runtime._p2_apply_control({
            "cmd": 2, "action": "episode_end", "episode_id": 1,
            "next_episode_id": None, "repeat_id": 0})
        self.assertEqual(model.table_sizes()["prefill_entries"], 1)
        self.assertEqual(model.table_sizes()["decode_entries"], 1)
        self.assertEqual(runtime.v02_recorder.events[-1]["restored"], [])


if __name__ == "__main__":
    unittest.main()
