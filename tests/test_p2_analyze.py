"""Standard-library tests for the P2 performance/SLO analyzer."""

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

import p2_analyze  # noqa: E402


def _write_fixture(phase: Path, run_name: str, repeat: int) -> None:
    run_dir = phase / run_name
    run_dir.mkdir(parents=True)
    run = {
        "run_name": run_name,
        "phase": "performance",
        "scheduler_policy": "slack_stealing",
        "mode": "off",
        "budget": 256,
        "slo_ms": 50.0,
        "repeat": repeat,
        "status": "done",
        "errors": [],
        "cleanup": {"released": True},
        "measurements": {
            "single_long": {
                "long": {"metrics": {
                    "client_ttft_ms": 100.0, "server_prefill_ms": 90.0,
                    "prefill_batches": 1, "skipped_prefill_batches": 0,
                    "prefix_matched": 0}},
            },
            "concurrent_stream": {
                "long": {"metrics": {
                    "client_ttft_ms": 50.0, "server_prefill_ms": 40.0,
                    "prefill_batches": 2, "skipped_prefill_batches": 0,
                    "prefix_matched": 0}},
                "target": {"metrics": {
                    "client_ttft_ms": 20.0, "max_output_gap_ms": 60.0,
                    "aggregate_output_tps": 60.0}},
            },
        },
    }
    (run_dir / "run.json").write_text(json.dumps(run), encoding="utf-8")
    rows = [
        {"request_kind": "long", "counted": True, "uid": 1,
         "c0_perf": 90.0, "e2e_ms": 200.0, "chunks": []},
        {"request_kind": "target", "counted": True, "uid": 2,
         "c0_perf": 100.0, "e2e_ms": 1000.0,
         "chunks": [
             {"has_content": True, "t_ms": 0.0},
             {"has_content": True, "t_ms": 30.0},
             {"has_content": True, "t_ms": 90.0},
             {"has_content": True, "t_ms": 100.0},
         ]},
        {"request_kind": "long", "counted": True, "uid": 3,
         "c0_perf": 100.02, "e2e_ms": 50.0, "trigger": {}, "chunks": []},
    ]
    with (run_dir / "rows.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    events = [
        {"e": "schedule", "phase": "prefill", "t": 90.1, "dt": 0.001,
         "reqs": [[1, 512, 0, 512]], "p1_skip": False},
        {"e": "schedule", "phase": "prefill", "t": 100.1, "dt": 0.002,
         "reqs": [[3, 128, 0, 128]], "p1_skip": False,
         "p2": {"batch_seq": 1, "chunk_budget": 128,
                "prefill_context_tokens": 0, "predicted_prefill_ms": 10.0,
                "reason": "slack_fits", "policy_ms": 0.1}},
        {"e": "schedule", "phase": "decode", "t": 100.2, "dt": 0.001,
         "reqs": [[2, 1, 1, 2]], "p2": {"batch_seq": 2,
                "reason": "no_prefill", "decision": "decode",
                "policy_ms": 0.05}},
        {"e": "schedule", "phase": "prefill", "t": 100.3, "dt": 0.002,
         "reqs": [[3, 128, 128, 256]], "p1_skip": False,
         "p2": {"batch_seq": 3, "chunk_budget": 128,
                "prefill_context_tokens": 128, "predicted_prefill_ms": 11.0,
                "reason": "slack_fits", "policy_ms": 0.1}},
        {"e": "schedule", "phase": "decode", "t": 100.4, "dt": 0.001,
         "reqs": [[2, 1, 2, 3]], "p2": {"reason": "no_prefill"}},
        {"e": "token", "uid": 2, "t": 100.0},
        {"e": "token", "uid": 2, "t": 100.03},
        {"e": "token", "uid": 2, "t": 100.09},
        {"e": "token", "uid": 2, "t": 100.10},
        {"e": "p2_timing", "batch_seq": 1, "phase": "prefill", "tokens": 128,
         "batch_size": 0, "p1_skip": False, "context_tokens": 0,
         "predicted_ms": 10.0, "actual_ms": 10.0, "error_ms": 0.0,
         "model_updated": True},
        {"e": "p2_timing", "batch_seq": 3, "phase": "prefill", "tokens": 128,
         "batch_size": 0, "p1_skip": False, "context_tokens": 128,
         "predicted_ms": 11.0, "actual_ms": 12.0, "error_ms": 1.0,
         "model_updated": True},
    ]
    with (run_dir / "scheduler.jsonl").open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event) + "\n")


class TestP2Analyze(unittest.TestCase):
    def test_run_itl_goodput_chunks_fairness_and_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            phase = Path(tmp)
            _write_fixture(phase, "r0", 0)
            summary = p2_analyze.summarize_run(phase / "r0")
        self.assertTrue(summary["valid"])
        concurrent = summary["concurrent_stream"]
        client_all = concurrent["target_client_content_itl_all"]
        client_window = concurrent["target_client_content_itl_long_window"]
        self.assertEqual(client_all["violation_count"], 1)
        self.assertAlmostEqual(client_all["stats"]["max"], 60.0)
        self.assertEqual(client_window["stats"]["count"], 2)
        self.assertEqual(client_window["violation_count"], 1)
        self.assertEqual(concurrent["target_content_goodput_tokens"], 3)
        self.assertAlmostEqual(concurrent["target_content_goodput_tps"], 3.0)
        self.assertEqual(concurrent["long_prefill_chunks"], [128, 128])
        self.assertEqual(
            concurrent["long_prefill_span"]["decode_insertions"], 1)
        self.assertEqual(
            concurrent["long_prefill_span"]["max_consecutive_prefill"], 1)
        self.assertEqual(
            concurrent["long_prefill_prediction"]["decision_mae_ms"], 0.5)
        self.assertEqual(
            summary["scheduler"]["prediction_error"]["updated"]["count"], 2)

    def test_group_aggregation_tracks_expected_and_valid_repeats(self):
        with tempfile.TemporaryDirectory() as tmp:
            phase = Path(tmp) / "performance"
            phase.mkdir()
            _write_fixture(phase, "r0", 0)
            _write_fixture(phase, "r1", 1)
            plan_items = [
                {"phase": "performance", "scheduler_policy": "slack_stealing",
                 "mode": "off", "budget": 256, "slo_ms": 50.0, "repeat": r}
                for r in (0, 1)
            ]
            summary = p2_analyze.summarize_performance(phase, plan_items)
        cells = summary["cells"]
        self.assertEqual(len(cells), 1)
        cell = next(iter(cells.values()))
        self.assertEqual(cell["expected_repeats"], [0, 1])
        self.assertEqual(cell["valid_repeats"], [0, 1])
        self.assertEqual(cell["valid_run_count"], 2)
        self.assertEqual(
            cell["medians"]["concurrent_stream.target_content_goodput_tps"],
            3.0)
        self.assertEqual(
            cell["metrics"]["concurrent_stream.target_content_goodput_tps"]
            ["median"], 3.0)
        self.assertEqual(
            cell["metrics"]["concurrent_stream.target_content_goodput_tps"]
            ["count"], 2)
        self.assertEqual(
            cell["pass_fractions"]["concurrent_stream.client_content_slo_pass_all"],
            0.0)
        self.assertEqual(
            cell["concurrent_long_prefill_chunks"]["count"], 4)


if __name__ == "__main__":
    unittest.main()
