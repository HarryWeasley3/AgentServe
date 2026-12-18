"""CPU tests for P3.2 GPU work/token-delivery correction."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import p2_scheduler  # noqa: E402
import p3_2_replay  # noqa: E402


def _pending(input_len: int = 1000):
    return SimpleNamespace(
        input_len=input_len, chunked_req=None,
        sampling_params=SimpleNamespace(is_greedy=True))


def _config(**overrides):
    values = dict(
        policy=p2_scheduler.POLICY_SLACK, slo_ms=50.0, margin_ms=5.0,
        candidates=(64, 128, 256, 512), max_decode_streak=8,
        init_decode_ms=10.0, gpu_correction=True)
    values.update(overrides)
    return p2_scheduler.PolicyConfig(**values)


def _model():
    model = p2_scheduler.CostModel(initial_decode_ms=10.0)
    model.prefill[(False, 64, 0)] = 10.0
    model.prefill[(False, 128, 0)] = 20.0
    model.prefill[(False, 256, 0)] = 30.0
    model.prefill[(False, 512, 0)] = 40.0
    model.decode[(1, 0)] = 10.0
    model.decode[(2, 0)] = 10.0
    return model


def _plan(**overrides):
    values = dict(
        now=100.0, prefill_runnable=True, decode_runnable=True,
        decode_uids=[1], last_token_times={1: 100.0},
        inflight_token_eta={}, inflight_gpu_finish=None,
        pending_list=[_pending()], prefill_budget=512, config=_config(),
        cost_model=_model(), decode_streak=0,
        p1_mode="off", p1_overlap=True, supports_hidden_only=False,
    )
    values.update(overrides)
    return p2_scheduler.plan_slack(**values)


class TestGpuWorkTracker(unittest.TestCase):
    def test_event_done_but_predicted_future_clears_all(self):
        tracker = p2_scheduler.GpuWorkTracker()
        item = tracker.add(
            batch_seq=1, phase="decode", submit_begin_perf=100.0,
            predicted_ms=30.0)
        self.assertAlmostEqual(item.predicted_finish_at_submit, 100.03)
        tracker.mark_not_ready(1, 100.010)
        state = tracker.snapshot(100.010)
        self.assertGreater(state["remaining_gpu_old_ms"], 0)
        self.assertFalse(state["overdue_unfinished"])
        tracker.complete(1, 5.0, 100.010)
        state = tracker.snapshot(100.010)
        self.assertEqual(state["remaining_gpu_used_ms"], 0.0)
        self.assertEqual(state["remaining_gpu_old_ms"], 0.0)
        self.assertEqual(state["remaining_gpu_corrected_ms"], 0.0)
        self.assertTrue(state["all_gpu_complete"])
        self.assertEqual(state["correction_reason"], "all_completed_reset")

    def test_predicted_past_but_event_not_ready_is_overdue(self):
        tracker = p2_scheduler.GpuWorkTracker()
        tracker.add(batch_seq=1, phase="prefill",
                    submit_begin_perf=100.0, predicted_ms=10.0)
        tracker.mark_not_ready(1, 100.020)
        state = tracker.snapshot(100.020)
        self.assertEqual(state["remaining_gpu_used_ms"], 0.0)
        self.assertTrue(state["overdue_unfinished"])
        self.assertEqual(state["correction_reason"], "overdue_unfinished")
        plan = _plan(now=100.020, remaining_gpu_ms=0.0,
                     overdue_unfinished=True)
        self.assertEqual(plan.decision, "decode")
        self.assertEqual(plan.reason, "gpu_overdue_unfinished")
        guard = _plan(now=100.020, remaining_gpu_ms=0.0,
                      overdue_unfinished=True, decode_streak=8)
        self.assertEqual(guard.decision, "prefill")
        self.assertTrue(guard.forced)
        self.assertEqual(guard.reason, "starvation_guard")
        self.assertTrue(guard.fields["overdue_starvation_guard"])

    def test_completed_actual_error_propagates_to_unfinished_suffix(self):
        tracker = p2_scheduler.GpuWorkTracker()
        tracker.add(batch_seq=1, phase="prefill",
                    submit_begin_perf=100.0, predicted_ms=10.0)
        tracker.add(batch_seq=2, phase="prefill",
                    submit_begin_perf=100.005, predicted_ms=10.0)
        tracker.complete(1, 30.0, 100.015)
        state = tracker.snapshot(100.015)
        self.assertAlmostEqual(state["remaining_gpu_old_ms"], 5.0)
        self.assertAlmostEqual(state["remaining_gpu_corrected_ms"], 25.0)
        self.assertAlmostEqual(state["remaining_gpu_used_ms"], 25.0)
        self.assertEqual(state["correction_reason"],
                         "completion_history_raises")

    def test_multiple_p1_skips_and_queue_reset(self):
        tracker = p2_scheduler.GpuWorkTracker()
        for seq in range(1, 4):
            tracker.add(batch_seq=seq, phase="prefill",
                        submit_begin_perf=100.0 + seq * 0.005,
                        predicted_ms=8.0, token_uids=())
            tracker.mark_not_ready(seq, 100.100)
        self.assertEqual(tracker.snapshot(100.100)["inflight_count"], 3)
        tracker.complete(1, 20.0, 100.101)
        self.assertEqual(tracker.snapshot(100.101)["inflight_count"], 2)
        tracker.complete(2, 20.0, 100.102)
        tracker.complete(3, 20.0, 100.103)
        state = tracker.snapshot(100.103)
        self.assertTrue(state["all_gpu_complete"])
        self.assertEqual(state["remaining_gpu_used_ms"], 0.0)
        tracker.add(batch_seq=4, phase="decode",
                    submit_begin_perf=100.130, predicted_ms=5.0)
        self.assertAlmostEqual(
            tracker.snapshot(100.130)["remaining_gpu_old_ms"], 5.0)

    def test_query_error_is_distinct_and_not_done(self):
        tracker = p2_scheduler.GpuWorkTracker()
        tracker.add(batch_seq=1, phase="decode",
                    submit_begin_perf=100.0, predicted_ms=10.0)
        tracker.mark_query_error(1, "RuntimeError: inject", 100.020)
        state = tracker.snapshot(100.020)
        self.assertTrue(state["overdue_unfinished"])
        self.assertEqual(state["event_query_error_count"], 1)
        self.assertEqual(state["correction_reason"], "overdue_unfinished")
        self.assertEqual(tracker.query_errors_for(1), 1)
        tracker.complete(1, 4.0, 100.021)
        self.assertTrue(tracker.snapshot(100.021)["all_gpu_complete"])

    def test_gpu_correction_env_switch(self):
        self.assertFalse(p2_scheduler.config_from_env({}).gpu_correction)
        self.assertTrue(p2_scheduler.config_from_env({
            p2_scheduler.GPU_CORRECTION_ENV: "1"}).gpu_correction)
        self.assertFalse(p2_scheduler.config_from_env({
            p2_scheduler.GPU_CORRECTION_ENV: "off"}).gpu_correction)


class TestTokenDelivery(unittest.TestCase):
    def test_gpu_done_does_not_deliver_token_and_caps_stale_eta(self):
        tokens = p2_scheduler.TokenDeliveryTracker()
        tokens.add(1, [7], 100.200)
        etas, sources = tokens.latest_eta_by_uid(100.100, 0.002)
        self.assertAlmostEqual(etas[7], 100.200)
        self.assertEqual(sources[7], "inflight_eta")
        tokens.mark_gpu_done(1, 100.110)
        etas, sources = tokens.latest_eta_by_uid(100.100, 0.002)
        self.assertAlmostEqual(etas[7], 100.102)
        self.assertEqual(sources[7], "gpu_done_capped")
        self.assertEqual(tokens.pending_count(), 1)
        tokens.remove_batch(1)
        self.assertEqual(tokens.pending_count(), 0)

    def test_latest_pending_token_per_uid_and_multi_uid_deadline(self):
        tokens = p2_scheduler.TokenDeliveryTracker()
        tokens.add(1, [1], 100.150)
        tokens.add(2, [1, 2], 100.180)
        tokens.add(3, [2], 100.120)
        etas, sources = tokens.latest_eta_by_uid(100.100, 0.002)
        self.assertAlmostEqual(etas[1], 100.180)
        self.assertAlmostEqual(etas[2], 100.120)
        self.assertEqual(sources[2], "inflight_eta")
        plan = _plan(
            decode_uids=[1, 2],
            now=100.100, last_token_times={1: 100.100, 2: 100.050},
            inflight_token_eta=etas,
            deadline_sources={1: "inflight_token_eta",
                              2: "inflight_token_eta"})
        self.assertEqual(plan.fields["deadline_uid"], 2)
        self.assertEqual(plan.fields["deadline_source"],
                         "inflight_token_eta")


class TestDeadlineAndGuards(unittest.TestCase):
    def test_deadline_source_prefers_inflight_and_reports_earliest(self):
        result = _plan(
            now=100.110, decode_uids=[1, 2],
            last_token_times={1: 100.100, 2: 100.095},
            inflight_token_eta={1: 100.120},
            inflight_gpu_finish=100.119,
            deadline_sources={1: "inflight_token_eta"})
        self.assertAlmostEqual(result.fields["slack_ms"], 11.0, places=3)
        self.assertAlmostEqual(
            result.fields["earliest_deadline_rel_ms"], 35.0, places=3)
        self.assertEqual(result.fields["deadline_uid"], 2)
        self.assertEqual(result.fields["deadline_source"], "last_token_time")

    def test_remaining_gpu_reduces_budget_without_effective_now_double_count(self):
        result = _plan(
            now=100.0, remaining_gpu_ms=20.0, overdue_unfinished=False,
            gpu_observations={"remaining_gpu_old_ms": 20.0,
                              "remaining_gpu_corrected_ms": 20.0})
        # earliest 150, remaining 20, decode 10, margin 5 -> 15 ms slack;
        # only 64 token candidate (10 ms) fits.
        self.assertEqual(result.decision, "prefill")
        self.assertEqual(result.chunk_budget, 64)
        self.assertAlmostEqual(result.fields["slack_ms"], 15.0)
        self.assertEqual(result.fields["remaining_gpu_used_ms"], 20.0)

    def test_deadline_boundary_and_no_decode_semantics(self):
        exact = _plan(now=100.0,
                      inflight_token_eta={1: 100.010},
                      last_token_times={1: 100.0})
        # earliest 60 ms, decode 10, margin 5 -> 45 ms slack.
        self.assertEqual(exact.decision, "prefill")
        self.assertEqual(exact.chunk_budget, 512)
        self.assertAlmostEqual(exact.fields["slack_ms"], 45.0, places=6)
        no_decode = _plan(decode_runnable=False, decode_uids=[])
        self.assertEqual(no_decode.decision, "prefill")
        self.assertEqual(no_decode.chunk_budget, 512)

    def test_old_mode_uses_legacy_inflight_finish(self):
        result = _plan(
            now=100.110, decode_uids=[1, 2],
            last_token_times={1: 100.100, 2: 100.095},
            inflight_token_eta={1: 100.120},
            inflight_gpu_finish=100.119, remaining_gpu_ms=None,
            gpu_observations={"gpu_correction": False})
        self.assertAlmostEqual(result.fields["slack_ms"], 11.0, places=3)
        self.assertEqual(result.fields["gpu_correction"], False)

    def test_replay_candidate_choice_does_not_assume_monotone_buckets(self):
        candidates = [
            {"budget": 64, "predicted_ms": 30.0},
            {"budget": 128, "predicted_ms": 10.0},
            {"budget": 256, "predicted_ms": 40.0},
        ]
        chosen = p3_2_replay._choose(
            20.0, candidates, decode_streak=0,
            max_decode_streak=8, overdue=False)
        self.assertEqual(chosen["decision"], "prefill")
        self.assertEqual(chosen["chunk"], 128)
        blocked = p3_2_replay._choose(
            20.0, candidates, decode_streak=0,
            max_decode_streak=8, overdue=True)
        self.assertEqual(blocked["decision"], "decode")
        self.assertEqual(blocked["reason"], "gpu_overdue_unfinished")
        guard = p3_2_replay._choose(
            20.0, candidates, decode_streak=8,
            max_decode_streak=8, overdue=True)
        self.assertEqual(guard["decision"], "prefill")
        self.assertTrue(guard["forced"])


class _FakeEvent:
    def __init__(self, *, ready=None, elapsed=None, error=None):
        self.ready = ready
        self.elapsed = elapsed
        self.error = error

    def query(self):
        if self.error is not None:
            raise RuntimeError(self.error)
        return self.ready

    def elapsed_time(self, _other):
        return self.elapsed


class _Recorder:
    def __init__(self):
        self.events = []

    def emit(self, event, **fields):
        self.events.append({"e": event, **fields})


class TestPollTimings(unittest.TestCase):
    def _runtime(self):
        runtime = object.__new__(p2_scheduler.SlackStealingMixin)
        runtime._p2_torch = object()
        runtime._p2_gpu_tracker = p2_scheduler.GpuWorkTracker()
        runtime._p2_token_tracker = p2_scheduler.TokenDeliveryTracker()
        runtime._p2_pending_timing = []
        runtime._p2_cost_model = _model()
        runtime.v02_recorder = _Recorder()
        return runtime

    def _item(self, seq, end, start=None):
        start = start or _FakeEvent(elapsed=5.0)
        return {
            "batch_seq": seq, "start": start, "end": end,
            "phase": "decode", "tokens": 0, "batch_size": 1,
            "p1_skip": False, "context_tokens": 1,
            "predicted_ms": 10.0, "decision_predicted_ms": 10.0,
            "decision_prediction_source": "exact",
            "request_uids": [1], "repeat_id": "0", "episode_id": 1,
        }

    def test_not_ready_and_query_error_do_not_complete(self):
        runtime = self._runtime()
        for seq in (1, 2):
            runtime._p2_gpu_tracker.add(
                batch_seq=seq, phase="decode",
                submit_begin_perf=100.0, predicted_ms=10.0)
        runtime._p2_pending_timing = [
            self._item(1, _FakeEvent(ready=False)),
            self._item(2, _FakeEvent(error="inject")),
        ]
        runtime._p2_poll_timings()
        self.assertEqual(len(runtime._p2_pending_timing), 2)
        state = runtime._p2_gpu_tracker.snapshot(100.0)
        self.assertEqual(state["inflight_count"], 2)
        self.assertEqual(state["event_query_error_count"], 1)
        self.assertTrue(any(e["e"] == "p2_gpu_query_error"
                            for e in runtime.v02_recorder.events))

    def test_completed_event_emits_timing_and_clears_gpu_queue(self):
        runtime = self._runtime()
        runtime._p2_gpu_tracker.add(
            batch_seq=1, phase="decode",
            submit_begin_perf=100.0, predicted_ms=10.0)
        runtime._p2_token_tracker.add(1, [1], 110.0)
        runtime._p2_pending_timing = [
            self._item(1, _FakeEvent(ready=True, elapsed=4.5),
                       start=_FakeEvent(elapsed=4.5)),
        ]
        runtime._p2_poll_timings()
        self.assertEqual(runtime._p2_pending_timing, [])
        self.assertTrue(runtime._p2_gpu_tracker.snapshot(110.0)[
            "all_gpu_complete"])
        timing = [e for e in runtime.v02_recorder.events
                  if e["e"] == "p2_timing"]
        self.assertEqual(len(timing), 1)
        self.assertTrue(timing[0]["event_ready"])
        self.assertAlmostEqual(timing[0]["actual_ms"], 4.5)
        # GPU completion is not token delivery.
        self.assertEqual(runtime._p2_token_tracker.pending_count(), 1)

    def test_ewma_outlier_rejection_does_not_hide_gpu_completion(self):
        runtime = self._runtime()
        runtime._p2_gpu_tracker.add(
            batch_seq=1, phase="decode",
            submit_begin_perf=100.0, predicted_ms=10.0)
        runtime._p2_pending_timing = [
            self._item(1, _FakeEvent(ready=True, elapsed=1000.0),
                       start=_FakeEvent(elapsed=1000.0)),
        ]
        runtime._p2_poll_timings()
        self.assertTrue(runtime._p2_gpu_tracker.snapshot(100.0)[
            "all_gpu_complete"])
        timing = [e for e in runtime.v02_recorder.events
                  if e["e"] == "p2_timing"][0]
        self.assertFalse(timing["model_updated"])
        self.assertAlmostEqual(timing["actual_ms"], 1000.0)

    def test_control_refreshes_tail_gpu_event_after_scheduler_idle(self):
        runtime = self._runtime()
        runtime.prefill_manager = SimpleNamespace(runnable=False)
        runtime.decode_manager = SimpleNamespace(runnable=False)
        runtime._p2_inflight = None
        runtime._p2_gpu_tracker.add(
            batch_seq=1, phase="decode",
            submit_begin_perf=100.0, predicted_ms=10.0)
        end = _FakeEvent(ready=False, elapsed=4.0)
        runtime._p2_pending_timing = [
            self._item(1, end, start=_FakeEvent(elapsed=4.0))]
        runtime._p2_control_data = {"cmd": 7}
        applied = []
        runtime._p2_apply_control = lambda data: applied.append(data)
        self.assertTrue(runtime._p2_has_active_work())
        self.assertFalse(runtime._p2_has_scheduler_work())
        self.assertFalse(runtime._p2_try_apply_control())
        self.assertEqual(applied, [])
        end.ready = True
        self.assertTrue(runtime._p2_try_apply_control())
        self.assertEqual(applied, [{"cmd": 7}])
        self.assertIsNone(runtime._p2_control_data)

    def test_control_does_not_poll_while_request_or_cpu_result_active(self):
        runtime = self._runtime()
        runtime.prefill_manager = SimpleNamespace(runnable=True)
        runtime.decode_manager = SimpleNamespace(runnable=False)
        runtime._p2_inflight = None
        runtime._p2_control_data = {"cmd": 8}
        applied = []
        runtime._p2_apply_control = lambda data: applied.append(data)
        self.assertFalse(runtime._p2_try_apply_control())
        self.assertEqual(applied, [])


if __name__ == "__main__":
    unittest.main()
