"""纯 CPU/合成日志测试：P3.3 配对、边界、分位数与交付案例。"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
import shutil
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import p3_3_offline as offline  # noqa: E402


@contextmanager
def _temp_dir():
    """Create isolated synthetic input/output; remove it even on failure."""
    path = Path(tempfile.gettempdir()) / f"agentserve-p3_3-test-{os.getpid()}"
    if path.exists():
        shutil.rmtree(path)
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
def _batch(seq: int, phase: str, *, t: float, forward_end: float,
           uid: int = 9, tokens: int = 64, episode: int | None = 1,
           skip: bool | None = None, inflight: int = 0) -> list[dict]:
    if skip is None:
        skip = phase == "prefill"
    device = tokens if phase == "prefill" else 1
    return [
        {"e": "schedule", "t": t, "dt": 0.0002, "phase": phase,
         "p1_skip": skip,
         "reqs": [[uid, tokens if phase == "prefill" else 1,
                   device, device + (tokens if phase == "prefill" else 1)]],
         "p2": {"batch_seq": seq, "episode_id": episode,
                "policy": "slack_stealing", "decision_now_perf": t,
                "inflight_count": inflight, "all_gpu_complete": inflight == 0,
                "prefill_context_tokens": device,
                "decode_context_tokens": device}},
        {"e": "forward", "t": forward_end, "dt": forward_end - t,
         "phase": phase, "p1_skip": skip},
    ]


def _result(seq: int, *, t: float, uid: int = 9, token: bool = False,
            phase: str = "prefill", token_t: float | None = None,
            observed: float | None = None, actual: float = 5.0,
            submit_begin: float | None = None,
            submit_end: float | None = None, tokens: int = 64) -> list[dict]:
    events = [{"e": "process", "t": t, "phase": phase}]
    if token:
        events.append({"e": "token", "t": token_t if token_t is not None else t,
                       "uid": uid, "tok": 17, "finished": 0})
    events.extend([
        {"e": "p2_result", "t": t + 0.0001, "batch_seq": seq,
         "phase": phase, "request_uids": [uid], "token_uids": [uid] if token else [],
         "p1_skip": phase == "prefill", "process_begin_perf": t,
         "process_end_perf": t + 0.0001},
        {"e": "p2_timing", "t": t + 0.0002, "batch_seq": seq,
         "episode_id": 1, "phase": phase, "tokens": 0 if phase == "decode" else tokens,
         "batch_size": 1 if phase == "decode" else 0,
         "p1_skip": phase == "prefill", "context_tokens": 64,
         "actual_ms": actual, "completion_observed_perf": observed,
         "submit_begin_perf": submit_begin if submit_begin is not None else t - 0.001,
         "submit_end_perf": submit_end if submit_end is not None else t},
    ])
    return events


def _write_run(root: Path, events: list[dict], *, name: str = "r0_B",
               malformed: bool = False) -> Path:
    run_dir = root / name
    run_dir.mkdir(parents=True)
    run = {"run_name": name, "group": "B", "policy": "slack_stealing",
           "repeat_id": 0, "slo_ms": 50.0,
           "episodes": [{"episode_id": 1, "target_uid": 8}]}
    (run_dir / "run.json").write_text(json.dumps(run), encoding="utf-8")
    with (run_dir / "scheduler.jsonl").open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event) + "\n")
        if malformed:
            handle.write("\n{broken json\n[]\n")
    return run_dir


def _delivery_events() -> list[dict]:
    events: list[dict] = []
    # token 1 -> token 2 is exactly 50 ms: not a violation.  token 2 -> token 3
    # is 51 ms, current batch 5 was observed at 70 ms, schedule 6 decided at 75
    # ms, and process(batch 5) starts at 110 ms (> deadline 100 ms).
    events += _batch(1, "decode", t=99.990, forward_end=99.995, uid=8)
    events += _result(1, t=99.996, uid=8, token=True, phase="decode",
                      token_t=100.000, observed=99.994)
    events += _batch(2, "prefill", t=100.001, forward_end=100.005)
    events += _result(2, t=100.006)
    events += _batch(3, "decode", t=100.020, forward_end=100.030, uid=8)
    events += _result(3, t=100.049, uid=8, token=True, phase="decode",
                      token_t=100.050, observed=100.040)
    events += _batch(4, "prefill", t=100.055, forward_end=100.060)
    events += _result(4, t=100.061)
    events += _batch(5, "decode", t=100.065, forward_end=100.090, uid=8,
                     inflight=1)
    events += _batch(6, "prefill", t=100.075, forward_end=100.095)
    events += _result(5, t=100.110, uid=8, token=True, phase="decode",
                      token_t=100.101, observed=100.070)
    events += _result(6, t=100.112)
    return events


class TestQuantilesAndCorrelation(unittest.TestCase):
    def test_linear_quantiles_empty_even_and_non_finite(self):
        self.assertEqual(offline.stats([]), {"n": 0, "p50": None, "p90": None,
                                             "p95": None, "max": None})
        self.assertEqual(offline.stats([1, 3])["p50"], 2.0)
        self.assertEqual(offline.stats([1, 3])["p90"], 2.8)
        values = [0.0, 10.0, 20.0, 30.0]
        self.assertEqual(offline.percentile(values, 0.90), 27.0)
        self.assertEqual(offline.stats([1, float("nan"), True, None])["n"], 1)

    def test_spearman_average_ties_and_constant(self):
        rows = [{"x": x, "y": y} for x, y in zip([0, 0, 1, 1], [0, 1, 2, 3])]
        result = offline.spearman(rows, "x", "y")
        self.assertEqual(result["n"], 4)
        self.assertAlmostEqual(result["rho"], math.sqrt(0.8))
        constant = offline.spearman(rows, "x", "nope")
        self.assertIsNone(constant["rho"])
        self.assertEqual(constant["n"], 0)


class TestEventBoundsAndPairing(unittest.TestCase):
    def test_lower_upper_bounds_and_zero_at_completion_boundary(self):
        with _temp_dir() as tmp:
            events = []
            events += _batch(1, "prefill", t=1.000, forward_end=1.002)
            events += _batch(2, "prefill", t=1.005, forward_end=1.006, tokens=128)
            events += _result(1, t=1.020, observed=1.015, actual=10.0,
                              submit_begin=1.000, submit_end=1.002, tokens=64)
            events += _result(2, t=1.030, observed=1.030, actual=5.0,
                              submit_begin=1.005, submit_end=1.006, tokens=128)
            # The third batch submits exactly at the second lower finish.
            events += _batch(3, "prefill", t=1.025, forward_end=1.026, tokens=256)
            events += _result(3, t=1.040, observed=1.040, actual=1.0,
                              submit_begin=1.025, submit_end=1.026, tokens=256)
            run_dir = _write_run(Path(tmp), events)
            result = offline.analyze_run(run_dir)
        by_seq = {row["batch_seq"]: row for row in result["rows"]}
        self.assertAlmostEqual(by_seq[2]["offline_prior_work_lower_ms"], 5.0)
        self.assertAlmostEqual(by_seq[3]["offline_prior_work_lower_ms"], 0.0)
        self.assertAlmostEqual(by_seq[3]["offline_prior_work_upper_ms"], 5.0)
        self.assertAlmostEqual(by_seq[2]["offline_current_finish_lower_perf"], 1.015)
        self.assertAlmostEqual(by_seq[1]["offline_current_finish_upper_perf"], 1.015)
        self.assertEqual(result["event_bound_own_lower_exceeds_observation"], 0)
        self.assertEqual(by_seq[2]["token_bucket"], 128)

    def test_observed_completed_prefix_resets_offline_work(self):
        with _temp_dir() as tmp:
            events = []
            events += _batch(1, "prefill", t=1.000, forward_end=1.002)
            events += _batch(2, "prefill", t=1.005, forward_end=1.006)
            events += _result(1, t=1.020, observed=1.015, actual=10.0,
                              submit_begin=1.000, submit_end=1.002)
            events += _result(2, t=1.040, observed=1.040, actual=20.0,
                              submit_begin=1.020, submit_end=1.021)
            run_dir = _write_run(Path(tmp), events)
            result = offline.analyze_run(run_dir)
        by_seq = {row["batch_seq"]: row for row in result["rows"]}
        self.assertEqual(by_seq[2]["offline_prior_work_lower_ms"], 0.0)
        self.assertEqual(by_seq[2]["offline_prior_work_upper_ms"], 0.0)

    def test_observed_completion_is_not_a_lower_bound_and_missing_is_none(self):
        with _temp_dir() as tmp:
            events = []
            events += _batch(1, "prefill", t=1.0, forward_end=1.002)
            events += _batch(2, "prefill", t=1.020, forward_end=1.022)
            events += _result(1, t=1.030, observed=1.002, actual=10.0,
                              submit_begin=1.0, submit_end=1.001)
            events += _result(2, t=1.050, observed=1.050, actual=1.0,
                              submit_begin=1.020, submit_end=1.021)
            result = offline.analyze_run(_write_run(Path(tmp), events))
        by_seq = {row["batch_seq"]: row for row in result["rows"]}
        # Completion was observed at 1.002; using that as a completion LOWER
        # would make batch2 prior work negative/hidden, while the stream-order
        # lower bound says batch1 may run until 1.010.
        self.assertAlmostEqual(by_seq[2]["offline_prior_work_lower_ms"], 0.0)
        self.assertAlmostEqual(by_seq[2]["offline_prior_work_upper_ms"], 0.0)
        self.assertFalse(by_seq[2]["offline_bounds_inconsistent"])

    def test_round_robin_missing_timing_does_not_become_zero_cost(self):
        with _temp_dir() as tmp:
            root = Path(tmp)
            events = [{"e": "schedule", "t": 0.5, "phase": "prefill",
                       "p2": {"policy": "round_robin"}},
                      {"e": "forward", "t": 0.51, "dt": 0.01,
                       "phase": "prefill"}]
            run_dir = _write_run(root, events, name="r0_C")
            run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            run["policy"] = "round_robin"
            (run_dir / "run.json").write_text(json.dumps(run), encoding="utf-8")
            result = offline.analyze_run(run_dir)
        row = result["rows"][0]
        self.assertIsNone(row["offline_prior_work_lower_ms"])
        self.assertIsNone(row["offline_prior_work_upper_ms"])
        self.assertIsNone(row["actual_ms"])

    def test_bad_lines_orphan_events_and_duplicate_join_are_counted(self):
        with _temp_dir() as tmp:
            events = [
                {"e": "forward", "t": 99.0, "dt": 1.0, "phase": "decode"},
                {"e": "process", "t": 99.1, "phase": "decode"},
                {"e": "token", "t": 99.2, "uid": 8},
            ]
            events += _batch(1, "decode", t=100.0, forward_end=100.001, uid=8)
            # A second timing with the same seq must not win a silent dict update.
            events += _result(1, t=100.002, uid=8, token=True, phase="decode",
                              token_t=100.002, observed=100.001)
            events.append({"e": "p2_timing", "batch_seq": 1, "actual_ms": 999})
            run_dir = _write_run(Path(tmp), events, malformed=True)
            result = offline.analyze_run(run_dir)
        self.assertEqual(result["input"]["bad_lines"], 2)
        self.assertEqual(result["input"]["blank_lines"], 1)
        self.assertEqual(result["pairing"]["orphan_forward"], 1)
        self.assertEqual(result["pairing"]["orphan_process"], 1)
        self.assertEqual(result["pairing"]["target_token_without_process"], 1)
        self.assertEqual(result["pairing"]["duplicate_timing_batch_seq"], 1)
        self.assertFalse(result["rows"][0]["has_unique_timing"])
        self.assertEqual(result["delivery"]["target_tokens"], 0)
        self.assertEqual(result["delivery"]["all_target_tokens"], 1)
        self.assertEqual(result["delivery"]["intervals"], 0)


class TestDeliveryAndArtifacts(unittest.TestCase):
    def test_delivery_deadline_observation_and_next_schedule(self):
        with _temp_dir() as tmp:
            result = offline.analyze_run(_write_run(Path(tmp), _delivery_events()))
        delivery = result["delivery"]
        self.assertEqual(delivery["target_tokens"], 3)
        self.assertEqual(delivery["intervals"], 2)
        self.assertEqual(delivery["over_slo"], 1)
        self.assertEqual(delivery["selected_count"], 1)
        exact, selected = delivery["interval_rows"]
        self.assertAlmostEqual(exact["interval_ms"], 50.0)
        self.assertFalse(exact["over_slo"])
        self.assertAlmostEqual(selected["interval_ms"], 51.0)
        self.assertTrue(selected["observed_before_or_at_deadline"])
        self.assertTrue(selected["next_schedule_after_observation"])
        self.assertTrue(selected["process_probe_after_deadline"])
        self.assertEqual(selected["current_batch_seq"], 5)
        self.assertEqual(selected["next_schedule_batch_seq"], 6)
        self.assertIn("process.t", delivery["definition"]["selected"])
        # The lower bound remains 5 ms for a 10 ms prior event submitted 5 ms ago.
        rows = {row["batch_seq"]: row for row in result["rows"]}
        self.assertIn("forward_dt_ms", result["layers"]["by_phase"]["decode"])

    def test_full_output_manifest_and_input_immutability(self):
        with _temp_dir() as tmp:
            base = Path(tmp)
            root = base / "input"
            _write_run(root, _delivery_events(), malformed=True)
            before = {path: offline.sha256(path) for path in root.rglob("*") if path.is_file()}
            out = base / "out"
            self.assertEqual(offline.main(["--input", str(root), "--out", str(out)]), 0)
            result = json.loads((out / "p3_3_offline.json").read_text(encoding="utf-8"))
            markdown = (out / "p3_3_offline.md").read_text(encoding="utf-8")
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(result["run_count"], 1)
            self.assertEqual(result["delivery"]["selected_count"], 1)
            self.assertEqual(result["read_summary"]["bad_lines"], 2)
            self.assertIn("P3.3 离线分析", markdown)
            self.assertIn("不是真实 driver queue", markdown)
            self.assertEqual(len(manifest["inputs"]), 2)
            self.assertEqual(len(manifest["outputs"]), 2)
            for item in manifest["inputs"] + manifest["outputs"]:
                self.assertEqual(offline.sha256(Path(item["path"])), item["sha256"])
            for line in (out / "SHA256SUMS").read_text(encoding="ascii").splitlines():
                digest, name = line.split("  ", 1)
                self.assertEqual(offline.sha256(out / name), digest)
            after = {path: offline.sha256(path) for path in root.rglob("*") if path.is_file()}
            self.assertEqual(before, after)
            with self.assertRaises(ValueError):
                offline.main(["--input", str(root), "--out", str(root)])

    def test_b_table_uses_exact_formal_intermediate_prefill(self):
        with _temp_dir() as tmp:
            root = Path(tmp)
            _write_run(root, _delivery_events())
            # Add an unmeasured skipped Prefill: it must not enter formal layers.
            events = _batch(1, "prefill", t=1.0, forward_end=1.010, episode=None,
                            tokens=64)
            _write_run(root, events, name="r1_B")
            result = offline.analyze(root)
        self.assertEqual(result["run_count"], 2)
        self.assertTrue(result["b_intermediate_prefill"])
        self.assertEqual(result["b_intermediate_prefill"][0]["tokens"], 64)
        self.assertEqual(result["b_intermediate_prefill"][0]["n"], 3)

    def test_round_robin_forward_and_arrival_scoped_formal_episode(self):
        with _temp_dir() as tmp:
            root = Path(tmp)
            events = [
                {"e": "arrive", "t": 0.4, "uid": 8},
                {"e": "schedule", "t": 0.5, "dt": 0.1, "phase": "prefill",
                 "reqs": [[0, 14, 0, 14]], "p2": {"policy": "round_robin"}},
                {"e": "forward", "t": 0.6, "dt": 0.1, "phase": "prefill"},
                {"e": "arrive", "t": 1.0, "uid": 8},
            ]
            events += [
                {"e": "schedule", "t": 1.1, "dt": 0.0001, "phase": "decode",
                 "reqs": [[8, 1, 15, 16]], "p2": {"policy": "round_robin"}},
                {"e": "forward", "t": 1.111, "dt": 0.011, "phase": "decode"},
                {"e": "process", "t": 1.112, "phase": "decode"},
                {"e": "token", "t": 1.113, "uid": 8},
            ]
            run_dir = _write_run(root, events, name="r0_C")
            run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            run["policy"] = "round_robin"
            (run_dir / "run.json").write_text(json.dumps(run), encoding="utf-8")
            result = offline.analyze(root)
        self.assertEqual(len(result["runs"][0]["rows"]), 2)
        self.assertIsNone(result["runs"][0]["rows"][0]["episode_id"])
        self.assertEqual(result["runs"][0]["rows"][1]["episode_id"], 1)
        self.assertTrue(result["runs"][0]["rows"][1]["batch_seq_is_synthetic"])
        self.assertEqual(result["aggregate"]["layers"]["by_phase"]["decode"]
                         ["forward_dt_ms"]["n"], 1)
        self.assertAlmostEqual(result["aggregate"]["layers"]["by_phase"]["decode"]
                               ["forward_dt_ms"]["p50"], 11.0)
        self.assertEqual(result["delivery"]["target_tokens"], 0)
        self.assertEqual(result["delivery"]["all_target_tokens"], 1)


if __name__ == "__main__":
    unittest.main()
