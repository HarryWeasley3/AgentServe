"""P3.5 scheduler regression tests, including the P3.4 D/558 incident."""
import unittest
from contextlib import nullcontext
from types import SimpleNamespace

from tests.test_p3_4 import (
    EagerScheduler, arr, decode_batch, p3_3060, p3_4_analyze, pending, plan,
)


def config(group="C"):
    item = dict(p3_3060.profile_group_config("p3.5")[group], slo_ms=50)
    return arr.config_from_env(p3_3060.apply_profile_env({}, item, "p3.5"))


class ModelTests(unittest.TestCase):
    def test_profiles(self):
        groups = p3_3060.profile_group_config("p3.5")
        items = p3_3060.build_plan("formal", list("ABCD"), 3, 10, 30, 50, groups)
        self.assertEqual("".join(i["group"] for i in items), "ABCDBCDACDAB")
        for item in items:
            self.assertTrue(item["p35"])
            env = p3_3060.apply_profile_env({}, item, "p3.5")
            self.assertEqual(env[arr.P35_ENV], "1")
            p3_3060.apply_profile_env(env, item, "p3.4")
            self.assertNotIn(arr.P35_ENV, env)
            self.assertFalse(arr.config_from_env(env).p35)

    def test_558_first_update_and_recovery(self):
        cfg = config("D")
        model = arr.CycleModel(cfg)
        def gap():
            return (model.predict_detail(128, True, 1088)[0]
                    - model.predict_detail(128, True, 1088, pending=True)[0])
        def sample(n, cycle, wait):
            model.observe_pending(n, True, 1088, wait)
            model.observe_cycle(n, True, 1088, cycle)
        sample(128, 78.9502, 19.3091)
        self.assertAlmostEqual(gap(), 0.8 * 31.84 + 0.2 * 59.6411)
        # Repeated stalls can still disqualify 128. Only 64 is sampled next.
        for _ in range(4):
            sample(128, 78.9502, 19.3091)
        self.assertGreater(gap(), 45)
        for _ in range(16):
            sample(64, 46, 16)
        self.assertLess(gap(), 45)
        result = plan(config=cfg, model=model, pending_token_wait=True,
                      pending_token_uids=[1], prefill_budget=128,
                      pending_list=[pending(3000, cached=1088)])
        self.assertEqual(result.chunk_budget, 128)
        self.assertEqual(result.fields["candidates"][1]["cycle_age"], 16)

    def test_cost_sharing_and_isolation(self):
        model = arr.CycleModel(config())
        def predict():
            return model.predict_detail(512, True, 512)[0]
        initial = predict()
        for _ in range(6):
            model.observe_cycle(64, True, 0, 60)
        self.assertGreater(predict(), initial)
        self.assertEqual(model.predict_detail(512, False, 512)[0], initial)
        self.assertEqual(model.predict_detail(512, True, 512, pending=True)[0], 16)
        for _ in range(12):
            model.observe_cycle(64, True, 0, 20)
        self.assertLess(predict(), initial)
        self.assertEqual(model.predict_detail(64, True, 4096)[1]["age"], 0)
        model.observe_cycle(128, True, 0, float("nan"))
        self.assertEqual(model.predict_detail(64, True, 4096)[1]["age"], 0)

    def test_safe_explore_and_starvation(self):
        for g in "CD":
            cfg = config(g)
            def choose(age, streak=0):
                return plan(config=cfg, model=arr.CycleModel(cfg),
                            turns_since_explore=7, decode_streak=streak,
                            pending_token_wait=g == "D", pending_token_uids=[1],
                            last_token_times={1: 100-age/1000})
            selected = choose(10)
            self.assertEqual(selected.reason, "cold_start_explore")
            self.assertFalse(selected.forced)
            self.assertEqual(selected.chunk_budget, 128 if g == "C" else 512)
            self.assertTrue(all(r["fits_current"] and r["fits_next"]
                                for r in selected.fields["candidates"]
                                if r["budget"] == selected.chunk_budget))
            self.assertEqual(choose(35).decision, "decode")
            starved = choose(35, 8)
            self.assertEqual(starved.reason, "starvation_guard")
            self.assertEqual(starved.chunk_budget, 64)
            self.assertTrue(starved.forced)
            self.assertFalse(starved.fields["explore"])


class TurnTests(unittest.TestCase):
    def run_turn(self, policy, next_uid):
        s = EagerScheduler(prefill=True, decode=True, policy=policy)
        s._p35 = True
        s.engine_stream_ctx = nullcontext()
        s.decode_manager.running_reqs = [SimpleNamespace(uid=1)]
        steps = []
        def schedule():
            seq = len(steps) + 1
            batch = decode_batch(9 if seq == 1 else next_uid)
            batch.p34_batch_seq = seq
            batch.is_prefill = seq == 1
            s.prefill_manager.runnable = False
            steps.append(len(s.processed))
            return SimpleNamespace(batch=batch)
        s._schedule_next_batch = schedule
        previous = (SimpleNamespace(batch=decode_batch()), None)
        for _ in range(4):
            previous = s.overlap_loop(previous)
        self.assertEqual(len(s.processed), 4)
        self.assertEqual(len({id(v) for v in s.processed}), 4)
        self.assertEqual(len(s.engine.stream.waits), 4)
        return steps, s.v02_recorder.events

    def test_close_once_then_overlap(self):
        for policy in ["round_robin", arr.POLICY_ARR]:
            steps, events = self.run_turn(policy, 1)
            self.assertEqual(steps, [1, 1, 3, 3])
            self.assertEqual([e["closes_prefill_seq"] for e in events], [None, 1])

    def test_unrelated_decode(self):
        steps, events = self.run_turn("round_robin", 7)
        self.assertEqual(steps, [1, 1, 2, 3])
        self.assertEqual(len(events), 1)

    def test_analyzer_checks_closing_identity(self):
        events = [
            dict(e="boot", p35="1", decode_priority="true"),
            dict(e="schedule", phase="prefill", decoding=1, p2=dict(batch_seq=3)),
            dict(e="schedule", phase="decode", reqs=[[1]], p2=dict(batch_seq=4)),
            dict(e="decode_priority_eager", phase="decode", token_uids=[1],
                 batch_seq=4, closes_prefill_seq=3),
        ]
        self.assertFalse(p3_4_analyze._eager_summary(events)["violations"])
        self.assertTrue(p3_4_analyze._eager_summary(events[:-1])["violations"])
        events[-1]["closes_prefill_seq"] = 2
        self.assertTrue(p3_4_analyze._eager_summary(events)["violations"])
