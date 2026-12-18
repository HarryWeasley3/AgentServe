"""Standard-library tests for the P2/P3 3060 experiment driver."""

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

import p1_3060  # noqa: E402
import p2_3060  # noqa: E402


def _run_doc(
    *, mode: str, budget: int, policy: str, slo_ms: float = 50.0,
    long_tokens: list[int] | None = None, concurrent_long: list[int] | None = None,
    target_tokens: list[int] | None = None, status: str = "done",
    released: bool = True,
) -> dict:
    long_tokens = long_tokens if long_tokens is not None else list(range(8))
    concurrent_long = concurrent_long if concurrent_long is not None else [9]
    target_tokens = target_tokens if target_tokens is not None else list(range(256))
    return {
        "run_name": f"{mode}-{budget}-{policy}",
        "mode": mode,
        "budget": budget,
        "scheduler_policy": policy,
        "slo_ms": slo_ms,
        "status": status,
        "errors": [],
        "cleanup": {"released": released},
        "measurements": {
            "single_long": {
                "long": {"metrics": {"token_ids": long_tokens}},
            },
            "concurrent_stream": {
                "long": {"metrics": {"token_ids": concurrent_long}},
                "target": {"metrics": {"token_ids": target_tokens}},
            },
        },
    }


class TestP2Plan(unittest.TestCase):
    def test_capacity_covers_modes_and_policies(self):
        plan = p2_3060.build_p2_phase_plan(
            "capacity", ("off", "skip_output"),
            (128, 256), ("prefill_first", "round_robin", "slack_stealing"),
            50.0, 3, p1_3060.SCENARIOS)
        self.assertEqual(len(plan), 2 * 3)
        self.assertEqual(
            {(i["mode"], i["scheduler_policy"]) for i in plan},
            {(m, p) for m in ("off", "skip_output")
             for p in ("prefill_first", "round_robin", "slack_stealing")})
        self.assertTrue(all(i["scenarios"] == ["concurrent_stream"] for i in plan))

    def test_performance_plan_contains_every_cell_each_repeat(self):
        modes = ("off", "skip_output")
        budgets = (128, 256)
        policies = ("prefill_first", "round_robin", "slack_stealing")
        plan = p2_3060.build_p2_phase_plan(
            "performance", modes, budgets, policies, 50.0, 2, p1_3060.SCENARIOS)
        self.assertEqual(len(plan), 2 * 2 * 3 * 2)
        expected = {
            (m, b, p) for m in modes for b in budgets for p in policies}
        for repeat in range(2):
            cells = {
                (i["mode"], i["budget"], i["scheduler_policy"])
                for i in plan if i["repeat"] == repeat
            }
            self.assertEqual(cells, expected)
        names = [p1_3060.run_dir_name(i) for i in plan]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(any("_slack_stealing_s50" in name for name in names))

    def test_correctness_plan_covers_policy_p1_budget_cells(self):
        plan = p2_3060.build_p2_phase_plan(
            "correctness", ("off", "skip_output"), (128, 512),
            ("prefill_first", "round_robin", "slack_stealing"),
            50.0, 3, p1_3060.SCENARIOS)
        self.assertEqual(len(plan), 2 * 2 * 3)
        self.assertTrue(all(i["repeat"] == 0 for i in plan))
        self.assertTrue(all(i["slo_ms"] == 50.0 for i in plan))


class TestP2Summaries(unittest.TestCase):
    def test_correctness_requires_cross_policy_token_identity_and_lengths(self):
        with tempfile.TemporaryDirectory() as tmp:
            phase = Path(tmp)
            modes = ("off", "skip_output")
            policies = ("prefill_first", "round_robin", "slack_stealing")
            items = p2_3060.build_p2_phase_plan(
                "correctness", modes, (128,), policies, 50.0, 1,
                p1_3060.SCENARIOS)
            for item in items:
                run_dir = phase / p1_3060.run_dir_name(item)
                run_dir.mkdir()
                (run_dir / "run.json").write_text(json.dumps(_run_doc(
                    mode=item["mode"], budget=item["budget"],
                    policy=item["scheduler_policy"], slo_ms=item["slo_ms"],
                )), encoding="utf-8")
            result = p2_3060.correctness_summary_p2(phase, items)
            self.assertTrue(result["ok"], result["checks"])
            self.assertTrue(
                result["checks"]["128:concurrent_stream:target"]["identical"])

            victim = phase / p1_3060.run_dir_name(items[0])
            payload = json.loads(
                (victim / "run.json").read_text(encoding="utf-8"))
            payload["measurements"]["concurrent_stream"]["target"]["metrics"][
                "token_ids"][0] = 999
            (victim / "run.json").write_text(
                json.dumps(payload), encoding="utf-8")
            result = p2_3060.correctness_summary_p2(phase, items)
            self.assertFalse(result["ok"])
            self.assertFalse(
                result["checks"]["128:concurrent_stream:target"]["identical"])

    def test_capacity_requires_all_runs_done_and_released(self):
        with tempfile.TemporaryDirectory() as tmp:
            phase = Path(tmp)
            for policy in ("prefill_first", "round_robin", "slack_stealing"):
                run = _run_doc(
                    mode="off", budget=512, policy=policy, slo_ms=50.0)
                run_dir = phase / f"{policy}-capacity"
                run_dir.mkdir()
                (run_dir / "run.json").write_text(
                    json.dumps(run), encoding="utf-8")
            self.assertTrue(p2_3060.capacity_summary_p2(phase)["ok"])
            victim = phase / "round_robin-capacity" / "run.json"
            payload = json.loads(victim.read_text(encoding="utf-8"))
            payload["cleanup"]["released"] = False
            victim.write_text(json.dumps(payload), encoding="utf-8")
            self.assertFalse(p2_3060.capacity_summary_p2(phase)["ok"])


class TestP1DynamicValidation(unittest.TestCase):
    def test_slack_dynamic_chunks_skip_fixed_budget_prediction(self):
        row = {"key": "k", "input_len": 1000, "max_tokens": 8}
        stats = {
            "arrive_key": "k", "arrive_input_len": 1000,
            "prefix_matched": 0, "prefix_match_events": 1,
            "token_count": 8, "prefill_batches": 7,
            "skipped_prefill_batches": 5, "skipped_head_batches": 5,
        }
        self.assertEqual(
            p1_3060._validate_measurement_evidence(
                row, stats, "skip_output", 512, "long",
                fixed_chunks=False), [])
        self.assertTrue(p1_3060._validate_measurement_evidence(
            row, dict(stats, skipped_head_batches=4),
            "skip_output", 512, "long", fixed_chunks=False))
        self.assertTrue(p1_3060._validate_measurement_evidence(
            row, dict(stats, skipped_prefill_batches=1, skipped_head_batches=0),
            "off", 512, "long", fixed_chunks=False))


if __name__ == "__main__":
    unittest.main()
