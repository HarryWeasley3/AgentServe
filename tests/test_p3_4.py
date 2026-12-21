"""P3.4 ARR, decode-priority delivery and 2x2 analysis tests."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import p1_3060  # noqa: E402
import p3_3060  # noqa: E402
import p3_analyze  # noqa: E402
import p3_4_analyze  # noqa: E402
import p3_4_scheduler as arr  # noqa: E402


def pending(n: int, *, greedy: bool = True, cached: int | None = None):
    chunked = SimpleNamespace(cached_len=cached) if cached is not None else None
    return SimpleNamespace(
        input_len=n, chunked_req=chunked,
        sampling_params=SimpleNamespace(is_greedy=greedy))


def plan(**overrides):
    values = dict(
        now=100.0,
        prefill_runnable=True,
        decode_runnable=True,
        decode_uids=[1],
        last_token_times={1: 99.99},
        pending_list=[pending(3000)],
        prefill_budget=2048,
        config=arr.ArrConfig(),
        model=arr.CycleModel(arr.ArrConfig()),
        must_decode=False,
        decode_streak=0,
        p1_mode="skip_output",
        p1_overlap=True,
        supports_hidden_only=True,
    )
    values.update(overrides)
    return arr.plan_adaptive(**values)


class TestPlan(unittest.TestCase):
    def test_no_contention_paths(self):
        first = plan(decode_runnable=False)
        self.assertEqual(first.decision, "prefill")
        self.assertEqual(first.chunk_budget, 2048)
        self.assertEqual(plan(prefill_runnable=False).decision, "decode")
        self.assertEqual(
            plan(prefill_runnable=False, decode_runnable=False).decision,
            "idle")

    def test_must_decode(self):
        result = plan(must_decode=True)
        self.assertEqual(result.decision, "decode")
        self.assertEqual(result.reason, "prefill_turn_complete")

    def test_largest_fitting_candidate(self):
        result = plan()
        self.assertEqual(result.decision, "prefill")
        self.assertEqual(result.chunk_budget, 256)
        self.assertEqual(result.reason, "deadlines_fit")
        self.assertFalse(result.forced)

    def test_no_slack_continues_decode(self):
        result = plan(last_token_times={1: 100.0 - 0.023})
        self.assertEqual(result.decision, "decode")
        self.assertEqual(result.reason, "no_slack")

    def test_no_slack_is_not_overridden_by_exploration(self):
        result = plan(
            last_token_times={1: 100.0 - 0.023}, turns_since_explore=7)
        self.assertEqual(result.decision, "decode")
        self.assertFalse(result.fields["explore"])
        self.assertTrue(result.fields["explore_due"])

    def test_starvation_guard(self):
        result = plan(
            last_token_times={1: 100.0 - 0.023}, decode_streak=8)
        self.assertEqual(result.decision, "prefill")
        self.assertEqual(result.chunk_budget, 64)
        self.assertEqual(result.reason, "starvation_guard")
        self.assertTrue(result.forced)
        self.assertFalse(result.fields["explore"])

    def test_pending_deadline(self):
        model = arr.CycleModel(arr.ArrConfig())
        model.observe_cycle(512, True, 0, 20.0)
        model.observe_pending(512, True, 0, 40.0)
        cfg = arr.ArrConfig(margin_ms=0.0, candidates=(512,))
        last = {1: 100.0 - 0.025}
        result = plan(
            config=cfg, model=model, last_token_times=last,
            pending_token_wait=True, pending_token_uids=[1],
            prefill_budget=512)
        self.assertEqual(result.decision, "decode")
        result = plan(
            config=cfg, model=model, last_token_times=last,
            pending_token_wait=False, pending_token_uids=[1],
            prefill_budget=512)
        self.assertEqual(result.decision, "prefill")

    def test_cold_start_explore_once(self):
        result = plan(turns_since_explore=7)
        self.assertTrue(result.fields["explore"])
        self.assertEqual(result.chunk_budget, 512)
        self.assertEqual(result.reason, "cold_start_explore")
        result = plan(
            turns_since_explore=15, attempted_buckets={(True, 512)})
        self.assertTrue(result.fields["explore"])
        self.assertEqual(result.chunk_budget, 1024)
        result = plan(
            turns_since_explore=23,
            attempted_buckets={(True, 512), (True, 1024), (True, 2048)})
        self.assertFalse(result.fields["explore"])
        self.assertEqual(result.chunk_budget, 256)

    def test_no_candidates_and_context_estimates(self):
        result = plan(prefill_budget=32)
        self.assertEqual(result.decision, "decode")
        self.assertEqual(result.reason, "no_candidates")
        result = plan(pending_list=[pending(3000, cached=2000)])
        self.assertIn("prefill_context_tokens", result.fields)
        self.assertEqual(result.fields["prefill_context_tokens"], 2000)


class TestCycleModel(unittest.TestCase):
    def test_ewma_and_clip(self):
        model = arr.CycleModel(arr.ArrConfig())
        ok, clipped, value = model.observe_cycle(512, True, 3000, 40.0)
        self.assertTrue(ok)
        self.assertFalse(clipped)
        self.assertAlmostEqual(value, 40.0)
        ok, clipped, value = model.observe_cycle(512, True, 3000, 1000.0)
        self.assertTrue(ok)
        self.assertTrue(clipped)
        self.assertAlmostEqual(value, 320.0)
        self.assertAlmostEqual(model.cycle[(True, 512, 4096)], 96.0)

    def test_borrow_lower_context(self):
        model = arr.CycleModel(arr.ArrConfig())
        model.observe_cycle(512, True, 512, 30.0)
        value, info = model.predict_detail(512, True, 4096)
        self.assertEqual(info["source"], "borrow_lower_context")
        self.assertEqual(info["source_context_bucket"], 512)
        self.assertAlmostEqual(value, 30.0)

    def test_initial_and_invalid_observation(self):
        model = arr.CycleModel(arr.ArrConfig())
        value, info = model.predict_detail(512, True, 0)
        self.assertEqual(info["source"], "initial")
        self.assertAlmostEqual(value, 20.0 + 0.04 * 512)
        value, _ = model.predict_detail(512, True, 0, pending=True)
        self.assertAlmostEqual(value, 10.0 + 0.02 * 512)
        updated, clipped, _ = model.observe_cycle(512, True, 0, -1.0)
        self.assertFalse(updated)
        self.assertFalse(clipped)
        self.assertNotIn((True, 512, 0), model.cycle)


class TestConfig(unittest.TestCase):
    def test_config_from_env(self):
        cfg = arr.config_from_env({"AGENTSERVE_ARR_CANDIDATES": "64,128,64"})
        self.assertEqual(cfg.candidates, (64, 128))
        with self.assertRaises(ValueError):
            arr.config_from_env({"AGENTSERVE_ARR_CANDIDATES": "-1"})
        with self.assertRaises(ValueError):
            arr.validate_decode_priority("slack_stealing", True)
        arr.validate_decode_priority("round_robin", True)
        arr.validate_decode_priority("adaptive_round_robin", True)

    def test_dynamic_chunk_validator(self):
        row = {"input_len": 3000, "max_tokens": 1, "key": "k",
               "mode": "skip_output"}
        stats = {
            "arrive_input_len": 3000,
            "prefill_chunk_sizes": [64, 512, 512, 512, 512, 512, 376],
            "prefill_batch_records": [
                {"tokens": 64, "n": 1, "p1_skip": True,
                 "p1_skip_head": True, "scheduled_budget": 64},
                {"tokens": 512, "n": 1, "p1_skip": True,
                 "p1_skip_head": True, "scheduled_budget": 512},
                {"tokens": 512, "n": 1, "p1_skip": True,
                 "p1_skip_head": True, "scheduled_budget": 512},
                {"tokens": 512, "n": 1, "p1_skip": True,
                 "p1_skip_head": True, "scheduled_budget": 512},
                {"tokens": 512, "n": 1, "p1_skip": True,
                 "p1_skip_head": True, "scheduled_budget": 512},
                {"tokens": 512, "n": 1, "p1_skip": True,
                 "p1_skip_head": True, "scheduled_budget": 512},
                {"tokens": 376, "n": 1, "p1_skip": False,
                 "p1_skip_head": False, "scheduled_budget": 2048},
            ],
        }
        self.assertEqual(
            p1_3060._validate_arr_dynamic_chunks(row, stats, 2048, "long"), [])
        self.assertTrue(p1_3060._validate_arr_dynamic_chunks(
            row, dict(stats, prefill_chunk_sizes=[64, 4000]), 2048, "long"))
        self.assertTrue(p1_3060._validate_arr_dynamic_chunks(
            row, dict(stats, prefill_chunk_sizes=[3000]), 2048, "long"))
        self.assertTrue(p1_3060._validate_arr_dynamic_chunks(
            row, dict(stats, prefill_batch_records=[
                {"tokens": 512, "n": 1, "p1_skip": True,
                 "p1_skip_head": True, "scheduled_budget": 256}]),
            2048, "long"))
        records = [dict(item) for item in stats["prefill_batch_records"]]
        records[0]["p1_skip"] = False
        self.assertTrue(p1_3060._validate_arr_dynamic_chunks(
            row, dict(stats, prefill_batch_records=records), 2048, "long"))
        records = [dict(item) for item in stats["prefill_batch_records"]]
        records[-1]["p1_skip"] = True
        records[-1]["p1_skip_head"] = True
        self.assertTrue(p1_3060._validate_arr_dynamic_chunks(
            row, dict(stats, prefill_batch_records=records), 2048, "long"))


class FakeRecorder:
    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []

    def emit(self, event: str, **fields):
        self.events.append({"e": event, **fields})


class FakeStream:
    def __init__(self) -> None:
        self.waits: list[object] = []

    def wait_stream(self, other) -> None:
        self.waits.append(other)


class FakeBatchReq:
    def __init__(self, uid: int) -> None:
        self.uid = uid
        self.extend_len = 0
        self.cached_len = 0
        self.device_len = 1


def decode_batch(uid: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        phase="decode", is_prefill=False, p1_skip_output=False,
        reqs=[FakeBatchReq(uid)])


class EagerScheduler(arr.DecodePriorityMixin):
    """Minimal stand-in for the installed overlap scheduler."""

    p3_4_policy = "round_robin"

    def __init__(self, *, prefill: bool, decode: bool,
                 prefer_decode: bool = False,
                 policy: str | None = None) -> None:
        if policy is not None:
            self.p3_4_policy = policy
        self.prefill_manager = SimpleNamespace(runnable=prefill)
        self.decode_manager = SimpleNamespace(runnable=decode)
        self._p2_prefer_decode = prefer_decode
        self._arr_must_decode = False
        self.stream = FakeStream()
        self.engine = SimpleNamespace(stream=FakeStream())
        self.v02_recorder = FakeRecorder()
        self.processed: list[object] = []
        self.calls: list[object] = []
        self.scheduled = 0
        self.forwarded = 0

    @contextmanager
    def engine_stream_ctx(self):
        yield

    def receive_msg(self, blocking: bool):
        return []

    def _process_one_msg(self, msg) -> None:
        return None

    def _schedule_next_batch(self):
        self.scheduled += 1
        return None

    def _forward(self, forward_input):
        self.forwarded += 1
        return forward_input

    def _process_last_data(self, last_data):
        self.calls.append(last_data)
        if last_data is not None:
            self.processed.append(last_data)
        return None


class TestDecodePriorityDelivery(unittest.TestCase):
    def test_eager_delivery_calls_original_path_once(self):
        scheduler = EagerScheduler(prefill=True, decode=True)
        data = (SimpleNamespace(batch=decode_batch()), None)
        scheduler.overlap_loop(data)
        self.assertEqual(scheduler.calls, [data, None])
        self.assertEqual(scheduler.processed, [data])
        self.assertEqual(scheduler.scheduled, 1)
        events = [e for e in scheduler.v02_recorder.events
                  if e["e"] == "decode_priority_eager"]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["phase"], "decode")
        self.assertEqual(events[0]["token_uids"], [1])
        self.assertEqual(events[0]["request_uids"], [1])
        self.assertIsNotNone(scheduler._p34_last_eager)

    def test_no_eager_without_permitted_prefill(self):
        for kwargs in (
                {"prefill": False, "decode": True},
                {"prefill": True, "decode": False},
                {"prefill": True, "decode": True,
                 "prefer_decode": True}):
            with self.subTest(**kwargs):
                scheduler = EagerScheduler(**kwargs)
                data = (SimpleNamespace(batch=decode_batch()), None)
                scheduler.overlap_loop(data)
                self.assertEqual(scheduler.calls, [data])
                self.assertFalse(
                    [e for e in scheduler.v02_recorder.events
                     if e["e"] == "decode_priority_eager"])

    def test_prefill_last_data_is_not_eager(self):
        scheduler = EagerScheduler(prefill=True, decode=True)
        batch = SimpleNamespace(
            phase="prefill", is_prefill=True, p1_skip_output=False,
            reqs=[])
        data = (SimpleNamespace(batch=batch), None)
        scheduler.overlap_loop(data)
        self.assertEqual(scheduler.calls, [data])
        self.assertFalse(scheduler.v02_recorder.events)

    def test_arr_must_decode_blocks_eager_delivery(self):
        scheduler = EagerScheduler(
            prefill=True, decode=True, policy="adaptive_round_robin")
        scheduler._arr_must_decode = True
        data = (SimpleNamespace(batch=decode_batch()), None)
        scheduler.overlap_loop(data)
        self.assertEqual(scheduler.calls, [data])
        self.assertFalse(scheduler.v02_recorder.events)
        scheduler = EagerScheduler(
            prefill=True, decode=True, policy="adaptive_round_robin")
        data = (SimpleNamespace(batch=decode_batch()), None)
        scheduler.overlap_loop(data)
        self.assertEqual(scheduler.calls, [data, None])
        self.assertTrue(scheduler.v02_recorder.events)


class TestInstall(unittest.TestCase):
    def test_install_returns_base_when_all_switches_off(self):
        class Base:
            pass

        installed = arr.install(
            Base, policy="round_robin", p1_enabled=True,
            decode_priority=False, profile=False)
        self.assertIs(installed, Base)

    def test_install_rejects_decode_priority_with_slack(self):
        class Base:
            pass

        with self.assertRaises(ValueError):
            arr.install(
                Base, policy="slack_stealing", p1_enabled=True,
                decode_priority=True, profile=False)

    def test_install_sets_attributes_and_arr_hook_without_p1(self):
        class Base:
            def _schedule_next_batch(self):
                return self._select_next_batch()

            def _select_next_batch(self):
                return "selected"

        installed = arr.install(
            Base, policy="adaptive_round_robin", p1_enabled=False,
            decode_priority=False, profile=False)
        self.assertEqual(installed.p3_4_policy, "adaptive_round_robin")
        self.assertEqual(installed.p2_policy_name, "adaptive_round_robin")
        self.assertFalse(installed._p34_decode_priority)
        self.assertFalse(installed.p34_profile)
        self.assertTrue(issubclass(installed, arr.AdaptiveRoundRobinMixin))
        self.assertTrue(issubclass(installed, Base))

    def test_install_uses_p1_selection_hook_without_adding_base(self):
        class Base:
            def _schedule_next_batch(self):
                return self._select_next_batch()

            def _select_next_batch(self):
                return "selected"

        installed = arr.install(
            Base, policy="adaptive_round_robin", p1_enabled=True,
            decode_priority=True, profile=True)
        self.assertTrue(issubclass(installed, arr.DecodePriorityMixin))
        self.assertTrue(issubclass(installed, arr.P34ScheduleMixin))
        self.assertTrue(issubclass(installed, arr.P34ObservationMixin))
        self.assertTrue(installed.p34_profile)
        self.assertTrue(installed._p34_decode_priority)
        self.assertEqual(
            installed.__name__,
            "P34DecodePriorityAdaptiveRoundRobinObserved" "Scheduler")


class TestScheduleAnnotation(unittest.TestCase):
    def test_schedule_mixin_annotates_decision_and_consumes_eager(self):
        class Base:
            def _schedule_next_batch(self):
                self.p2_last_decision = {"decision": "prefill"}
                batch = SimpleNamespace(p34_batch_seq=None, reqs=[])
                return SimpleNamespace(batch=batch)

        class Combined(arr.P34ScheduleMixin, Base):
            pass

        scheduler = object.__new__(Combined)
        scheduler._p34_batch_seq_counter = 0
        eager = {"duration_ms": 1.0}
        scheduler._p34_last_eager = eager
        forward = scheduler._schedule_next_batch()
        decision = scheduler.p2_last_decision
        self.assertEqual(decision["batch_seq"], 1)
        self.assertIn("decision_start_perf", decision)
        self.assertIn("decision_end_perf", decision)
        self.assertGreaterEqual(decision["decision_schedule_ms"], 0.0)
        self.assertIs(decision["decode_priority_eager"], eager)
        self.assertIsNone(scheduler._p34_last_eager)
        self.assertEqual(forward.batch.p34_batch_seq, 1)


class FakePrefillManager:
    def __init__(self, runnable: bool, pending_list=None) -> None:
        self.runnable = bool(runnable)
        self.pending_list = list(pending_list or [])
        self.calls: list[int] = []

    def schedule_next_batch(self, budget: int):
        self.calls.append(int(budget))
        return SimpleNamespace(
            phase="prefill", is_prefill=True, p1_skip_output=False, reqs=[])


class FakeDecodeManager:
    def __init__(self, runnable: bool) -> None:
        self.runnable = bool(runnable)
        self.running_reqs = {DecodeReq(1)} if runnable else set()
        self.calls = 0

    def schedule_next_batch(self):
        self.calls += 1
        return SimpleNamespace(
            phase="decode", is_prefill=False, p1_skip_output=False, reqs=[])


class DecodeReq:
    def __init__(self, uid: int) -> None:
        self.uid = uid


class FakeArrBase:
    def _forward(self, forward_input):
        self.forward_calls += 1
        return None

    def _process_last_data(self, last_data):
        if last_data is not None:
            self.processed.append(last_data)
        return None

    def shutdown(self):
        return None


class FakeArrScheduler(arr.AdaptiveRoundRobinMixin, FakeArrBase):
    def __init__(self, *, prefill: bool, decode: bool,
                 pending_list=None, decode_priority: bool = False) -> None:
        self.prefill_manager = FakePrefillManager(prefill, pending_list)
        self.decode_manager = FakeDecodeManager(decode)
        self.prefill_budget = 2048
        self.p1_mode = "skip_output"
        self.p1_overlap_scheduling = True
        self.engine = SimpleNamespace(supports_hidden_only=True)
        self.arr_config = arr.ArrConfig()
        self._arr_model = arr.CycleModel(self.arr_config)
        self._arr_decode_priority = decode_priority
        self.p2_last_decision = None
        self._arr_last_token_times: dict[int, float] = {}
        self._arr_decode_streak = 0
        self._arr_must_decode = False
        self._arr_turns_since_explore = 0
        self._arr_attempted_buckets: set[tuple[bool, int]] = set()
        self._arr_unprocessed = None
        self._arr_cycle_waits = []
        self._arr_pending_obs = None
        self._arr_decision_inflight = None
        self._arr_repeat_id = None
        self._arr_episode_id = None
        self._p34_batch_seq_counter = 0
        self.v02_recorder = FakeRecorder()
        self._prepare_batch = lambda batch: SimpleNamespace(batch=batch)
        self.processed: list[object] = []
        self.forward_calls = 0


class TestAdaptiveRuntime(unittest.TestCase):
    def test_prefill_decode_turn_and_budget(self):
        scheduler = FakeArrScheduler(
            prefill=True, decode=True, pending_list=[pending(3000)])
        scheduler._arr_last_token_times = {1: time.perf_counter() - 0.005}
        first = scheduler._select_next_batch()
        self.assertEqual(first.batch.phase, "prefill")
        self.assertEqual(scheduler.prefill_manager.calls, [256])
        self.assertTrue(scheduler._arr_must_decode)
        decision = scheduler.p2_last_decision
        self.assertEqual(decision["planned_decision"], "prefill")
        self.assertEqual(decision["actual_decision"], "prefill")
        self.assertEqual(decision["chunk_budget"], 256)
        self.assertEqual(decision["decode_streak_before"], 0)

        second = scheduler._select_next_batch()
        self.assertEqual(second.batch.phase, "decode")
        self.assertEqual(
            scheduler.p2_last_decision["planned_decision"], "decode")
        self.assertFalse(scheduler._arr_must_decode)
        self.assertEqual(scheduler._arr_decode_streak, 1)

        third = scheduler._select_next_batch()
        self.assertEqual(third.batch.phase, "prefill")
        self.assertEqual(scheduler.prefill_manager.calls, [256, 256])

    def test_no_contention_uses_full_budget(self):
        scheduler = FakeArrScheduler(
            prefill=True, decode=False, pending_list=[pending(3000)])
        first = scheduler._select_next_batch()
        self.assertEqual(first.batch.phase, "prefill")
        self.assertEqual(scheduler.prefill_manager.calls, [2048])
        self.assertFalse(scheduler._arr_must_decode)
        scheduler = FakeArrScheduler(prefill=False, decode=True)
        second = scheduler._select_next_batch()
        self.assertEqual(second.batch.phase, "decode")
        self.assertEqual(scheduler.decode_manager.calls, 1)

    def test_starvation_guard_forces_minimum_candidate(self):
        scheduler = FakeArrScheduler(
            prefill=True, decode=True, pending_list=[pending(3000)])
        scheduler._arr_last_token_times = {1: time.perf_counter() - 0.023}
        scheduler._arr_decode_streak = 8
        result = scheduler._select_next_batch()
        self.assertEqual(result.batch.phase, "prefill")
        self.assertEqual(scheduler.prefill_manager.calls, [64])
        decision = scheduler.p2_last_decision
        self.assertEqual(decision["reason"], "starvation_guard")
        self.assertTrue(decision["forced"])
        self.assertFalse(decision["explore"])

    def test_decode_priority_arr_skips_pending_wait_observation(self):
        scheduler = FakeArrScheduler(
            prefill=True, decode=True, pending_list=[pending(3000)],
            decode_priority=True)
        scheduler._arr_last_token_times = {1: time.perf_counter() - 0.005}
        scheduler._select_next_batch()
        self.assertIsNone(scheduler._arr_pending_obs)
        self.assertEqual(
            scheduler.p2_last_decision["pending_decode_uids"], [])
        self.assertEqual(
            scheduler.p2_last_decision["decode_priority"], True)

    def test_prefill_observations_carry_batch_seq(self):
        scheduler = FakeArrScheduler(
            prefill=True, decode=True, pending_list=[pending(3000)])
        scheduler._arr_last_token_times = {1: time.perf_counter() - 0.005}
        forward_input = scheduler._select_next_batch()
        decision_seq = scheduler.p2_last_decision["batch_seq"]
        scheduler._forward(forward_input)
        self.assertEqual(len(scheduler._arr_cycle_waits), 1)
        actual = scheduler._arr_cycle_waits[0]["actual_prefill"]
        self.assertEqual(actual["batch_seq"], decision_seq)

        scheduler = FakeArrScheduler(
            prefill=True, decode=True, pending_list=[pending(3000)],
            decode_priority=False)
        scheduler._arr_last_token_times = {1: time.perf_counter() - 0.005}
        scheduler._arr_unprocessed = {
            "batch_seq": 99, "phase": "decode", "token_uids": [1]}
        forward_input = scheduler._select_next_batch()
        self.assertIsNotNone(scheduler._arr_pending_obs)
        scheduler._forward(forward_input)
        self.assertEqual(
            scheduler._arr_pending_obs["actual_prefill"]["batch_seq"],
            scheduler.p2_last_decision["batch_seq"])


class TestProfileWiring(unittest.TestCase):
    def test_driver_profile_groups_and_env(self):
        config = p3_3060.profile_group_config("p3.4")
        self.assertEqual(
            set(config), {"A", "B", "C", "D", "E", "F", "G", "H"})
        self.assertEqual(config["A"]["policy"], "round_robin")
        self.assertFalse(config["A"]["decode_priority"])
        self.assertTrue(config["B"]["decode_priority"])
        self.assertEqual(config["C"]["policy"], "adaptive_round_robin")
        self.assertTrue(config["C"]["decode_priority"])
        self.assertFalse(config["D"]["decode_priority"])
        self.assertEqual(config["C"]["budget"], 2048)
        self.assertEqual(config["E"]["policy"], "round_robin")
        self.assertEqual(config["E"]["budget"], 64)
        self.assertFalse(config["E"]["decode_priority"])
        self.assertEqual(config["F"]["policy"], "round_robin")
        self.assertEqual(config["F"]["budget"], 64)
        self.assertTrue(config["F"]["decode_priority"])
        self.assertEqual(config["G"]["budget"], 2048)
        self.assertFalse(config["G"]["decode_priority"])
        self.assertTrue(config["H"]["decode_priority"])
        item = {"policy": "adaptive_round_robin", "decode_priority": True,
                "slo_ms": 50.0}
        env = p3_3060.apply_profile_env(
            {"AGENTSERVE_DECODE_PRIORITY": "false",
             "AGENTSERVE_ARR_CANDIDATES": "1"}, item, "p3.4")
        self.assertEqual(env[arr.DECODE_PRIORITY_ENV], "true")
        self.assertEqual(env[arr.P34_PROFILE_ENV], "1")
        self.assertEqual(env[arr.ARR_SLO_ENV], "50.0")
        self.assertEqual(env[arr.ARR_CANDIDATES_ENV],
                         p3_3060.ARR_CANDIDATES)
        item_rr = {"policy": "round_robin", "decode_priority": False,
                   "slo_ms": 50.0}
        env = p3_3060.apply_profile_env(env, item_rr, "p3.4")
        self.assertEqual(env[arr.DECODE_PRIORITY_ENV], "false")
        self.assertNotIn(arr.ARR_SLO_ENV, env)
        self.assertNotIn(arr.ARR_CANDIDATES_ENV, env)
        env = p3_3060.apply_profile_env(env, item_rr, "p3.2")
        self.assertNotIn(arr.P34_PROFILE_ENV, env)
        self.assertNotIn(arr.DECODE_PRIORITY_ENV, env)


def _events():
    events = [
        {"e": "boot", "t": 1.0, "scheduler_policy": "adaptive_round_robin",
         "p1_mode": "skip_output", "decode_priority": "true",
         "p34_profile": "1", "max_extend_tokens": 2048,
         "arr_slo_ms": "50.0", "arr_margin_ms": "5.0",
         "arr_candidates": "64,128,256,512,1024,2048",
         "arr_max_decode_streak": "8"},
        {"e": "schedule", "t": 2.0, "phase": "decode",
         "p2": {"policy": "adaptive_round_robin", "batch_seq": 1,
                "planned_decision": "decode", "decision": "decode",
                "actual_decision": "decode", "reason": "no_prefill",
                "prefill_runnable": False, "decode_runnable": True,
                "must_decode": False, "must_decode_before": False,
                "decode_streak_before": 0, "batch_seq": 1,
                "decode_priority": True, "episode_id": 1}},
        {"e": "decode_priority_eager", "t": 2.5, "batch_seq": 1,
         "phase": "decode", "duration_ms": 1.5, "start_perf": 100.0,
         "end_perf": 100.0015, "prefill_runnable": True,
         "decode_runnable": True, "policy": "adaptive_round_robin",
         "repeat_id": "0"},
        {"e": "schedule", "t": 2.6, "phase": "prefill",
         "p2": {"policy": "adaptive_round_robin", "batch_seq": 2,
                "planned_decision": "prefill", "decision": "prefill",
                "actual_decision": "prefill", "reason": "deadlines_fit",
                "chunk_budget": 256, "prefill_runnable": True,
                "decode_runnable": True, "must_decode": False,
                "must_decode_before": False, "decode_streak_before": 0,
                "decode_priority": True, "slack_ms": 35.0,
                "decision_start_perf": 100.002, "episode_id": 1,
                "candidates": [
                    {"budget": 128, "fits": True},
                    {"budget": 256, "fits": True}]}},
        {"e": "arr_cycle_observation", "t": 3.0, "valid": True,
         "actual_ms": 12.0, "predicted_ms": 10.0,
         "predicted_source": "initial", "reason": "deadlines_fit",
         "forced": False, "explore": False, "model_updated": True,
         "outlier_clipped": False, "actual_tokens": 256,
         "actual_p1_skip": True, "actual_context_tokens": 0,
         "pending_token_wait": False, "episode_id": 1},
        {"e": "arr_pending_observation", "t": 3.1, "valid": True,
         "actual_ms": 4.0, "predicted_ms": 5.0,
         "predicted_pending_source": "initial", "reason": "deadlines_fit",
         "model_updated": True, "planned_decision": "prefill",
         "actual_decision": "prefill", "prefill_executed": True,
         "actual_tokens": 256, "episode_id": 1},
        {"e": "p34_gpu", "t": 3.2, "batch_seq": 2, "phase": "prefill",
         "p1_skip": True, "cpu_ms": 11.0, "gpu_ms": 9.0,
         "query_status": "ready"},
    ]
    events.extend([
        {"e": "arrive", "t": 1.1, "uid": 1, "key": "target-key",
         "input_len": 15, "max_tokens": 8, "queued": 0, "decoding": 0},
        {"e": "arrive", "t": 1.2, "uid": 2, "key": "long-key",
         "input_len": 3000, "max_tokens": 1, "queued": 1, "decoding": 0},
        {"e": "match", "t": 1.3, "uid": 1, "input_len": 15, "matched": 0,
         "dt": 0.001},
        {"e": "match", "t": 1.4, "uid": 2, "input_len": 3000, "matched": 0,
         "dt": 0.001},
    ])
    events.extend(
        {"e": "token", "t": 2.1 + index * 0.02, "uid": 1,
         "tok": 100 + index, "finished": 0}
        for index in range(8)
    )
    events.append(
        {"e": "token", "t": 2.15, "uid": 2, "tok": 200, "finished": 1})
    return events


def _write_synthetic_run(root: Path, group: str, *, policy: str,
                         decode_priority: bool) -> Path:
    run_dir = root / "formal" / f"00_r00_{group}"
    run_dir.mkdir(parents=True)
    first = [10 + index for index in range(8)]
    target_chunks = [
        {"kind": "chunk", "has_content": True, "finish_reason": None,
         "t_ms": 10.0 + index * 30.0}
        for index in range(8)
    ]
    target_chunks.append({
        "kind": "chunk", "has_content": True, "finish_reason": "stop",
        "t_ms": 250.0})
    long_chunks = [{
        "kind": "chunk", "has_content": True, "finish_reason": "stop",
        "t_ms": 80.0}]
    rows = [
        {"uid": 1, "request_kind": "target", "request_role": "target",
         "counted": True, "episode_id": 1, "input_len": 15,
         "max_tokens": 8, "c0_perf": 1.0, "e2e_ms": 300.0,
         "first_content_ms": 30.0, "max_output_gap_ms": 30.0,
         "ntokens": 8, "step_delta": 0, "key": "target-key",
         "chunks": target_chunks, "text_sha256": "t",
         "content_chunks": 8, "content_tokens": 8},
        {"uid": 2, "request_kind": "long", "request_role": "long",
         "counted": True, "episode_id": 1, "input_len": 3000,
         "max_tokens": 1, "c0_perf": 1.08, "e2e_ms": 90.0,
         "first_content_ms": 80.0, "ntokens": 1, "steps_delta": 0,
         "key": "long-key", "chunks": long_chunks, "text_sha256": "l",
         "content_chunks": 1, "content_tokens": 1,
         "trigger": {"token_count": 3, "trigger_perf": 1.06,
                     "trigger_event_t": 1.05}},
    ]
    with (run_dir / "rows.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    manifest = {
        "repeat_id": 0, "episode_id": 1, "group": group,
        "policy": policy, "mode": "skip_output", "budget": 2048,
        "slo_ms": 50.0, "retention": "none", "target_uid": 1,
        "long_uid": 2, "target_key": "target-key",
        "long_key": "long-key", "target_input_len": 15,
        "long_input_len": 3000, "target_first_token": 1,
        "long_first_token": 2, "start_control_cmd": None,
        "end_control_cmd": None, "target_prefix_matched": 0,
        "long_prefix_matched": 0, "target_output_tokens": 8,
        "long_output_tokens": 1, "target_scheduler_token_shortfall": 0,
        "target_client_text_sha256": "t",
        "long_client_text_sha256": "l", "validation_errors": [],
    }
    episodes = [{
        "repeat_id": 0, "episode_id": 1, "group": group, "policy": policy,
        "mode": "skip_output", "budget": 2048, "slo_ms": 50.0,
        "retention": "none", "target_uid": 1, "long_uid": 2,
        "target_key": "target-key", "long_key": "long-key",
        "target_input_len": 15, "long_input_len": 3000,
        "target_first_token": 1, "long_first_token": 2,
        "start_control_cmd": None, "end_control_cmd": None,
        "target_prefix_matched": 0, "long_prefix_matched": 0,
        "target_output_tokens": 8, "long_output_tokens": 1,
        "target_scheduler_token_shortfall": 0,
        "target_client_text_sha256": "t", "long_client_text_sha256": "l",
        "validation_errors": [],
    }]
    run = {
        "run_name": run_dir.name, "phase": "formal", "group": group,
        "repeat_id": 0, "policy": policy, "mode": "skip_output",
        "budget": 2048, "slo_ms": 50.0, "episodes_requested": 1,
        "episodes": episodes, "status": "done", "errors": [],
        "cleanup": {"released": True},
        "item": {
            "policy": policy, "decode_priority": decode_priority,
            "mode": "skip_output", "budget": 2048, "slo_ms": 50.0,
            "group": group, "repeat_id": 0,
        },
        "server_config": {"max_running_requests": 2},
    }
    (run_dir / "run.json").write_text(
        json.dumps(run), encoding="utf-8")
    with (run_dir / "scheduler.jsonl").open("w", encoding="utf-8") as handle:
        for event in _events():
            handle.write(json.dumps(event) + "\n")
    return run_dir


class TestAnalyzer(unittest.TestCase):
    def test_analysis_reconstructs_mechanisms_and_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_run(
                root, "C", policy="adaptive_round_robin",
                decode_priority=True)
            result = p3_4_analyze.analyze(root)
            self.assertEqual(result, 0)
            analysis = json.loads(
                (root / "formal" / "p34_analysis.json").read_text(
                    encoding="utf-8"))
            self.assertEqual(analysis["groups"], ["C"])
            group = analysis["group_summaries"]["C"]
            self.assertEqual(group["arr"]["decisions"], 2)
            self.assertEqual(group["eager"]["count"], 1)
            self.assertEqual(group["prediction_pooled"]["cycle"]["valid"], 1)
            self.assertEqual(
                group["prediction_pooled"]["pending"]["valid"], 1)
            self.assertEqual(
                group["gpu"]["categories"]["prefill_skip"]["cpu_count"], 1)
            self.assertTrue(analysis["correctness"]["pass"])
            self.assertTrue((root / "formal" / "p34_analysis.md").exists())
            self.assertTrue((root / "formal" / "p34_episodes.csv").exists())

    def test_boot_mismatch_and_arr_violation_fail_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = _write_synthetic_run(
                root, "C", policy="adaptive_round_robin",
                decode_priority=True)
            with (run_dir / "scheduler.jsonl").open("a", encoding="utf-8") as h:
                h.write(json.dumps({
                    "e": "schedule", "t": 4.0, "phase": "prefill",
                    "p2": {
                        "policy": "adaptive_round_robin", "batch_seq": 3,
                        "planned_decision": "prefill", "decision": "prefill",
                        "actual_decision": "prefill", "reason": "x",
                        "prefill_runnable": True, "decode_runnable": True,
                        "must_decode": False, "must_decode_before": False,
                        "decode_streak_before": 0, "batch_seq": 3,
                        "decode_priority": True}}) + "\n")
            result = p3_4_analyze.analyze(root)
            self.assertEqual(result, 1)
            analysis = json.loads(
                (run_dir.parent / "p34_analysis.json").read_text(
                    encoding="utf-8"))
            self.assertTrue(analysis["correctness"]["arr_invariant_violations"])

    def test_charts_and_baseline_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_run(
                root, "C", policy="adaptive_round_robin",
                decode_priority=True)
            phase = root / "formal"
            self.assertEqual(p3_analyze.analyze(root), 0)
            result = p3_4_analyze.analyze(
                root, baseline=phase / "analysis.json", baseline_group="C")
            self.assertEqual(result, 0)
            analysis = json.loads(
                (phase / "p34_analysis.json").read_text(encoding="utf-8"))
            self.assertTrue(analysis["correctness"]["baseline"]["pass"])
            self.assertIn(
                "target_content_max_gap_all_ms", analysis["charts"])
            self.assertTrue(
                (phase / "curves" / "target_max_gap.svg").exists())
            baseline = json.loads(
                (phase / "analysis.json").read_text(encoding="utf-8"))
            baseline["runs"][0]["correctness"][
                "target_scheduler_token_ids_sha256"]["1"] = "different"
            (phase / "analysis.json").write_text(
                json.dumps(baseline), encoding="utf-8")
            result = p3_4_analyze.analyze(
                root, baseline=phase / "analysis.json", baseline_group="C")
            self.assertEqual(result, 1)
            analysis = json.loads(
                (phase / "p34_analysis.json").read_text(encoding="utf-8"))
            self.assertFalse(analysis["correctness"]["baseline"]["pass"])
            self.assertTrue(analysis["correctness"]["baseline"]["mismatches"])

    def test_legacy_run_without_p34_fields_is_tolerated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = _write_synthetic_run(
                root, "C", policy="round_robin", decode_priority=False)
            run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            run["item"]["decode_priority"] = False
            for episode in run["episodes"]:
                episode["policy"] = "round_robin"
            (run_dir / "run.json").write_text(
                json.dumps(run), encoding="utf-8")
            lines = []
            for event in _events():
                if event.get("e") == "boot":
                    event = dict(event)
                    event["scheduler_policy"] = "round_robin"
                    event.pop("decode_priority")
                    event.pop("p34_profile")
                if event.get("e") == "schedule":
                    event = dict(event)
                    p2 = dict(event.get("p2") or {})
                    p2["policy"] = "round_robin"
                    p2.pop("decode_priority")
                    p2.pop("reason")
                    event["p2"] = p2
                if event.get("e") in (
                        "decode_priority_eager", "arr_cycle_observation",
                        "arr_pending_observation", "p34_gpu"):
                    continue
                lines.append(json.dumps(event))
            (run_dir / "scheduler.jsonl").write_text(
                "\n".join(lines) + "\n", encoding="utf-8")
            result = p3_4_analyze.analyze(root)
            self.assertEqual(result, 0)
            analysis = json.loads(
                (root / "formal" / "p34_analysis.json").read_text(
                    encoding="utf-8"))
            self.assertFalse(
                analysis["correctness"]["boot_mismatches"])

    def test_short_pilot_baseline_scope_and_missing_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_run(
                root, "C", policy="adaptive_round_robin",
                decode_priority=True)
            phase = root / "formal"
            self.assertEqual(p3_analyze.analyze(root), 0)
            baseline_path = phase / "analysis.json"
            baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
            extra = json.loads(json.dumps(
                baseline["runs"][0]["episodes"][0]))
            extra["episode_id"] = 2
            baseline["runs"][0]["episodes"].append(extra)
            baseline_path.write_text(
                json.dumps(baseline), encoding="utf-8")
            result = p3_4_analyze.analyze(
                root, baseline=baseline_path, baseline_group="C")
            self.assertEqual(result, 0)
            analysis = json.loads(
                (phase / "p34_analysis.json").read_text(encoding="utf-8"))
            comparison = analysis["correctness"]["baseline"]
            self.assertEqual(
                comparison["planned_scope"]["00_r00_C"], [1])
            self.assertEqual(
                comparison["runs"]["00_r00_C"]["planned_episode_ids"], [1])
            self.assertNotIn("2", comparison["runs"]["00_r00_C"]["episodes"])

            run_path = phase / "00_r00_C" / "run.json"
            run = json.loads(run_path.read_text(encoding="utf-8"))
            run["episodes_requested"] = 2
            run_path.write_text(json.dumps(run), encoding="utf-8")
            result = p3_4_analyze.analyze(
                root, baseline=baseline_path, baseline_group="C")
            self.assertEqual(result, 1)
            analysis = json.loads(
                (phase / "p34_analysis.json").read_text(encoding="utf-8"))
            kinds = [
                item.get("kind") for item in
                analysis["correctness"]["baseline"]["mismatches"]]
            self.assertIn("missing_observed_episode", kinds)

    def test_observation_and_query_failures_block_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = _write_synthetic_run(
                root, "C", policy="adaptive_round_robin",
                decode_priority=True)
            lines = [
                line for line in
                (run_dir / "scheduler.jsonl").read_text(
                    encoding="utf-8").splitlines()
                if json.loads(line).get("e") != "p34_gpu"]
            (run_dir / "scheduler.jsonl").write_text(
                "\n".join(lines) + "\n", encoding="utf-8")
            result = p3_4_analyze.analyze(root)
            self.assertEqual(result, 1)
            analysis = json.loads(
                (root / "formal" / "p34_analysis.json").read_text(
                    encoding="utf-8"))
            self.assertTrue(analysis["correctness"]["observation_cover"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = _write_synthetic_run(
                root, "C", policy="adaptive_round_robin",
                decode_priority=True)
            with (run_dir / "scheduler.jsonl").open("a", encoding="utf-8") as h:
                h.write(json.dumps({
                    "e": "p34_gpu", "t": 5.0, "batch_seq": 3,
                    "phase": "decode", "p1_skip": False,
                    "cpu_ms": 1.0, "gpu_ms": None,
                    "query_status": "query_error"}) + "\n")
            result = p3_4_analyze.analyze(root)
            self.assertEqual(result, 1)
            analysis = json.loads(
                (root / "formal" / "p34_analysis.json").read_text(
                    encoding="utf-8"))
            self.assertTrue(analysis["correctness"]["gpu_violations"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = _write_synthetic_run(
                root, "C", policy="adaptive_round_robin",
                decode_priority=True)
            lines = []
            for line in (run_dir / "scheduler.jsonl").read_text(
                    encoding="utf-8").splitlines():
                event = json.loads(line)
                if event.get("e") == "arr_cycle_observation":
                    event = dict(event, valid=False, actual_ms=None,
                                 delivered_uids=[],
                                 invalid_reason="test")
                lines.append(json.dumps(event))
            (run_dir / "scheduler.jsonl").write_text(
                "\n".join(lines) + "\n", encoding="utf-8")
            result = p3_4_analyze.analyze(root)
            self.assertEqual(result, 1)
            analysis = json.loads(
                (root / "formal" / "p34_analysis.json").read_text(
                    encoding="utf-8"))
            self.assertTrue(analysis["correctness"]["observation_cover"])


if __name__ == "__main__":
    unittest.main()
