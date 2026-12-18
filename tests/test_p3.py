"""CPU-only tests for the P3.1 continuous-service driver scaffolding."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import p3_3060  # noqa: E402
import p3_analyze  # noqa: E402


class TestP3Plan(unittest.TestCase):
    def test_groups_and_balanced_rotation(self):
        items = p3_3060.build_plan(
            "formal", ["A", "B", "C", "D"], repeats=4, episodes=30,
            prompt_episodes=30, slo_ms=50.0)
        self.assertEqual(len(items), 16)
        for repeat in range(4):
            repeat_items = [i for i in items if i["repeat_id"] == repeat]
            self.assertEqual(
                {i["group"] for i in repeat_items}, {"A", "B", "C", "D"})
            self.assertEqual(repeat_items[0]["group"],
                             "ABCD"[repeat])
        self.assertEqual(
            p3_3060.GROUP_CONFIG["A"]["retention"], "reset_all")
        self.assertEqual(
            p3_3060.GROUP_CONFIG["B"]["retention"], "reset_decode")
        self.assertEqual(
            p3_3060.GROUP_CONFIG["C"]["retention"], "retain_all")
        self.assertEqual(
            p3_3060.GROUP_CONFIG["D"]["policy"], "round_robin")

    def test_d_off_is_available_but_not_in_core_default_plan(self):
        self.assertIn("D_off", p3_3060.GROUP_CONFIG)
        plan = p3_3060.build_plan(
            "pilot", ["A", "B", "C", "D"], repeats=1, episodes=3,
            prompt_episodes=30, slo_ms=50.0)
        self.assertEqual(len(plan), 4)
        self.assertTrue(all(item["episodes"] == 3 for item in plan))

    def test_p3_2_profile_groups(self):
        config = p3_3060.P3_2_GROUP_CONFIG
        self.assertEqual(set(config), {"A", "B", "C"})
        self.assertFalse(config["A"]["gpu_correction"])
        self.assertTrue(config["B"]["gpu_correction"])
        self.assertEqual(config["C"]["policy"], "round_robin")
        self.assertEqual(config["A"]["retention"], "retain_all")
        plan = p3_3060.build_plan(
            "pilot", ["A", "B", "C"], repeats=3, episodes=10,
            prompt_episodes=30, slo_ms=50.0, group_config=config)
        self.assertEqual(len(plan), 9)
        self.assertTrue(all(item["episodes"] == 10 for item in plan))
        self.assertTrue(any(item["gpu_correction"] for item in plan))

    def test_control_ack_expectation_follows_retention_not_group_name(self):
        class FakeTail:
            def __init__(self, event):
                self.event = event
            def wait_for_control(self, cmd, timeout):
                return self.event
        for retention, restored in (
                ("retain_all", []),
                ("reset_all", ["prefill", "decode"]),
                ("reset_decode", ["decode"]),
                ("none", [])):
            event = {
                "action": "episode_end", "retention": retention,
                "restored": restored,
            }
            item = {
                "group": "A", "retention": retention,
            }
            self.assertEqual(
                p3_3060._control_ack_event(
                    item, 1, FakeTail(event), 1.0)["restored"],
                restored)


class TestP3ControlTail(unittest.TestCase):
    def test_wait_for_control_reads_only_matching_command(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scheduler.jsonl"
            path.write_text("", encoding="utf-8")
            tail = p3_3060.SchedulerTail(path)
            path.write_text(
                json.dumps({"e": "schedule"}) + "\n"
                + json.dumps({
                    "e": "p2_cost_control", "cmd": 2,
                    "action": "episode_end"}) + "\n",
                encoding="utf-8")
            event = tail.wait_for_control(2, 1.0)
            self.assertEqual(event["action"], "episode_end")
            self.assertEqual(tail.position, path.stat().st_size)
            with self.assertRaises(RuntimeError):
                tail.wait_for_control(3, 0.05)

    def test_target_tail_uses_incremental_position(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scheduler.jsonl"
            events = [
                {"e": "arrive", "uid": 7, "key": "target-key", "t": 1.0},
                {"e": "token", "uid": 7, "t": 1.1},
                {"e": "token", "uid": 7, "t": 1.2},
                {"e": "token", "uid": 7, "t": 1.3},
            ]
            path.write_text(
                "".join(json.dumps(event) + "\n" for event in events),
                encoding="utf-8")
            tail = p3_3060.SchedulerTail(path)
            trigger = tail.wait_for_target_tokens("target-key", 3, 1.0)
            self.assertTrue(trigger["ok"])
            self.assertEqual(trigger["target_uid"], 7)
            self.assertEqual(trigger["token_count"], 3)
            self.assertEqual(trigger["trigger_event_t"], 1.3)
            self.assertEqual(tail.position, path.stat().st_size)


class TestP3Analyzer(unittest.TestCase):
    def test_primary_prediction_prefers_decision_then_forward(self):
        decision_event = {
            "phase": "prefill", "actual_ms": 12.0,
            "decision_predicted_ms": 10.0,
            "decision_prediction_source": "exact",
            "decision_available_history": 3,
            "predicted_ms": 11.0, "prediction_source": "initial",
        }
        forward_event = {
            "phase": "decode", "actual_ms": 13.0,
            "decision_predicted_ms": None,
            "predicted_ms": 15.0,
            "prediction_source": "borrow_lower_context",
            "prediction_available_history": 1,
        }
        block = p3_analyze._prediction_block(
            [decision_event, forward_event])
        summary = block["summary"]
        self.assertEqual(summary["count"], 2)
        self.assertAlmostEqual(summary["mae_ms"], 2.0)
        self.assertEqual(summary["origins"], {"decision": 1, "forward": 1})
        self.assertEqual(summary["sources"]["exact"], 1)
        self.assertEqual(summary["sources"]["borrow_lower_context"], 1)
        self.assertEqual(summary["low_estimate_gt5_count"], 0)

    def test_prediction_block_low_estimate_and_sources(self):
        events = [{
            "phase": "prefill", "actual_ms": 20.0,
            "decision_predicted_ms": 10.0,
            "decision_prediction_source": "initial",
            "model_updated": False,
        }]
        summary = p3_analyze._prediction_block(events)["summary"]
        self.assertEqual(summary["low_estimate_gt5_count"], 1)
        self.assertEqual(summary["low_estimate_gt5_rate"], 1.0)
        self.assertEqual(summary["model_updated_false"], 1)

    def test_token_hash_is_stable_and_empty_safe(self):
        self.assertIsNone(p3_analyze._token_hash([]))
        self.assertEqual(
            p3_analyze._token_hash([1, 2, 3]),
            p3_analyze._token_hash([1, 2, 3]))
        self.assertNotEqual(
            p3_analyze._token_hash([1, 2, 3]),
            p3_analyze._token_hash([1, 2, 4]))


if __name__ == "__main__":
    unittest.main()
