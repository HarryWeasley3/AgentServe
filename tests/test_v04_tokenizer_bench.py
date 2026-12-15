"""V0.4 real-tokenizer CPU benchmark 的本地单测。

测试分两类：

1. 纯函数与离线逻辑测试（任何 Python 3.10+ 环境都能跑）：计划/摘要确定性、
   shared/split 输入一致性、`analyze_replies` 的负对照与正向指标、`write_results`
   的 JSON/CSV/SHA256SUMS 输出完整性。这里只使用确定性虚拟时钟和构造的
   payload，不伪造任何性能数字，也不把构造数据当作测量结果。
2. 真实依赖测试（服务器 `.venv-v01` 有 torch/transformers/minisgl 且固定快照
   存在时运行）：真实 `TokenizeManager.tokenize` 的 ids 类型/摘要与
   `tokenizer.encode(...)` 一致、重复编码确定。缺失依赖或快照不存在时明确
   skip 并写出原因。
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
import itertools
import shutil
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

DEFAULT_SNAPSHOT = Path(
    os.environ.get("V04_TOKENIZER_PATH")
    or os.path.expanduser(
        "~/.cache/agentserve/hf-verified-c1899de2/hub/models--Qwen--Qwen3-0.6B/"
        "snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
    )
)
HAS_TOKENIZERS = importlib.util.find_spec("tokenizers") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
HAS_MINISGL = importlib.util.find_spec("minisgl") is not None


def import_bench():
    import v04_tokenizer_bench

    return v04_tokenizer_bench


class FakeTensor:
    """Minimal stand-in for the real int32 torch tensor returned by TokenizeManager."""

    def __init__(self, values, dtype="torch.int32"):
        self._values = [int(v) for v in values]
        self.dtype = dtype

    def tolist(self):
        return list(self._values)


def block_timings(strategy: str, config: dict, plan: dict, expected_texts: list[str]):
    """Deterministic virtual-clock simulation of one trial (no real workers).

    Returns (arrivals, frontend_records, backend_records).  The timing model is
    intentionally simple and identical for both strategies when long_inputs=0;
    when long_inputs>0 the shared strategy can be given a different reply delay
    in tests that want to check the metric direction.
    """
    bench = import_bench()
    base_ns = 2_000_000_000
    target_streams = int(config["target_streams"])
    output_tokens = int(config["output_tokens"])
    target_uids, encode_uids = bench.trial_uids(
        strategy, 0, 0, target_streams, int(config["long_inputs"])
    )
    arrivals = {
        "t0_ns": base_ns,
        "encode_uids": encode_uids,
        "target_uids": target_uids,
        "encode": {},
        "detok": {},
    }
    for j in range(target_streams):
        uid = target_uids[j]
        arrivals["detok"][uid] = {
            "stream_index": j,
            "uid": uid,
            "tokens": [],
            "offsets_ms": [],
            "send_ns": [],
        }
    frontend_records = []
    backend_records = []
    for action in plan["actions"]:
        offset_ms = float(action["offset_ms"])
        if action["type"] == "encode":
            i = int(action["long_index"])
            uid = encode_uids[i]
            send_ns = base_ns + int(round(offset_ms * 1e6))
            arrivals["encode"][uid] = {
                "offset_ms": offset_ms,
                "actual_offset_ms": offset_ms,
                "send_ns": send_ns,
                "long_index": i,
            }
        else:
            for item in action["messages"]:
                j = int(item["stream_index"])
                uid = target_uids[j]
                entry = arrivals["detok"][uid]
                send_ns = base_ns + int(round(offset_ms * 1e6))
                entry["tokens"].append(int(item["token_id"]))
                entry["offsets_ms"].append(offset_ms)
                entry["send_ns"].append(send_ns)
                reply_ns = send_ns + 500_000
                frontend_records.append(
                    (
                        reply_ns,
                        uid,
                        {
                            "uid": uid,
                            "incremental_output": expected_texts[j][int(item["token_index"])],
                            "finished": bool(item["finished"]),
                        },
                    )
                )
    return arrivals, frontend_records, backend_records


class PlanAndDeterminismTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bench = import_bench()

    def test_suite_configs_cover_required_ranges(self):
        configs = {c["name"]: c for c in self.bench.default_suite_configs()}
        self.assertEqual(set(configs), {"pilot", "pilot-batch4", "half-encode", "negative"})
        self.assertEqual(configs["pilot"]["long_inputs"], 1)
        self.assertEqual(configs["pilot"]["target_streams"], 1)
        self.assertEqual(configs["pilot"]["output_tokens"], 12)
        self.assertEqual(configs["pilot-batch4"]["target_streams"], 4)
        self.assertEqual(configs["half-encode"]["long_tokens"], 1500)
        self.assertEqual(configs["negative"]["long_inputs"], 0)
        self.assertEqual(self.bench.long_paragraphs_for_tokens(3000), 60)
        self.assertEqual(self.bench.long_paragraphs_for_tokens(1500), 30)

    def test_long_text_is_deterministic_and_variant_distinct(self):
        first = self.bench.build_long_text(60, variant=0)
        second = self.bench.build_long_text(60, variant=0)
        self.assertEqual(first, second)
        self.assertEqual(self.bench.sha256_text(first), self.bench.sha256_text(second))
        self.assertNotEqual(first, self.bench.build_long_text(60, variant=1))
        self.assertEqual(len(first.split("\n")), 60)
        with self.assertRaises(ValueError):
            self.bench.build_long_text(0)
        with self.assertRaises(ValueError):
            self.bench.long_paragraphs_for_tokens(0)

    def test_target_texts_are_fixed_and_distinct(self):
        texts = [self.bench.target_text(i) for i in range(8)]
        self.assertEqual(len(set(texts)), 8)
        self.assertEqual(texts[0], self.bench.target_text(0))
        self.assertEqual(texts[0], self.bench.target_text(8))

    def test_plan_is_strategy_independent(self):
        config = self.bench.normalize_config(
            {
                "name": "pilot-batch4",
                "long_inputs": 1,
                "long_tokens": 3000,
                "target_streams": 4,
                "output_tokens": 12,
            },
            argparse.Namespace(
                long_tokens=3000,
                long_inputs=1,
                target_streams=4,
                output_tokens=12,
                detok_start_ms=2.0,
                detok_interval_ms=4.0,
                long_spacing_ms=1.0,
                config_name="pilot",
            ),
        )
        tokens = [[100 + j * 10 + k for k in range(12)] for j in range(4)]
        plan_shared = self.bench.build_trial_plan(config, tokens)
        plan_split = self.bench.build_trial_plan(config, tokens)
        self.assertEqual(plan_shared, plan_split)
        self.assertEqual(
            self.bench.plan_signature(plan_shared),
            self.bench.plan_signature(plan_split),
        )
        # Encode arrives at 1ms and detok ticks start at 2ms, every 4ms.
        actions = plan_shared["actions"]
        self.assertEqual(actions[0]["type"], "encode")
        self.assertEqual(actions[0]["offset_ms"], 0.0)
        detok_actions = [a for a in actions if a["type"] == "detok"]
        self.assertEqual(len(detok_actions), 12)
        self.assertEqual(detok_actions[0]["offset_ms"], 2.0)
        self.assertEqual(detok_actions[1]["offset_ms"], 6.0)
        self.assertTrue(all(len(a["messages"]) == 4 for a in detok_actions))
        self.assertEqual(
            [m["stream_index"] for m in detok_actions[0]["messages"]], [0, 1, 2, 3]
        )

    def test_plan_rejects_invalid_shapes(self):
        config = {
            "name": "bad",
            "long_inputs": 1,
            "target_streams": 2,
            "output_tokens": 3,
            "detok_start_ms": 2.0,
            "detok_interval_ms": 4.0,
            "long_spacing_ms": 1.0,
        }
        with self.assertRaises(ValueError):
            self.bench.build_trial_plan(config, [[1, 2, 3]])
        with self.assertRaises(ValueError):
            self.bench.build_trial_plan(config, [[1, 2], [1, 2, 3]])

    def test_trial_uids_isolated_across_strategies(self):
        shared_targets, shared_encode = self.bench.trial_uids("shared", 1, 2, 4, 1)
        split_targets, split_encode = self.bench.trial_uids("split", 1, 2, 4, 1)
        self.assertEqual(len(shared_targets), 4)
        self.assertEqual(len(shared_encode), 1)
        self.assertTrue(set(shared_targets + shared_encode).isdisjoint(
            set(split_targets + split_encode)
        ))
        self.assertTrue(set(shared_targets).isdisjoint(set(shared_encode)))

    def test_trial_uids_unique_across_ten_repeats(self):
        seen: set[int] = set()
        for strategy in ("shared", "split"):
            for cfg_idx in range(4):
                for repeat_idx in range(10):
                    targets, encodes = self.bench.trial_uids(
                        strategy, cfg_idx, repeat_idx, 4, 2
                    )
                    self.assertEqual(len(targets), 4)
                    self.assertEqual(len(encodes), 2)
                    self.assertTrue(seen.isdisjoint(targets + encodes))
                    seen.update(targets + encodes)
        self.assertEqual(len(seen), 2 * 4 * 10 * 6)

    def test_order_abba_balanced_positions(self):
        order = self.bench.build_interleaved_order(10, ("shared", "split"))
        self.assertEqual(len(order), 20)
        shared = [x for x in order if x["strategy"] == "shared"]
        split = [x for x in order if x["strategy"] == "split"]
        self.assertEqual(len(shared), 10)
        self.assertEqual(len(split), 10)
        for rep in range(10):
            self.assertEqual(
                sorted(x["strategy"] for x in order if x["repeat"] == rep),
                ["shared", "split"],
            )
        # First/second position within each repeat is 5/5 balanced for each strategy.
        first_shared = sum(1 for i in range(0, 20, 2) if order[i]["strategy"] == "shared")
        first_split = sum(1 for i in range(0, 20, 2) if order[i]["strategy"] == "split")
        self.assertEqual(first_shared, 5)
        self.assertEqual(first_split, 5)
        # The first repeat block is ABBA and the next BAAB.
        self.assertEqual(
            [x["strategy"] for x in order[:4]], ["shared", "split", "split", "shared"]
        )
        self.assertEqual(
            [x["strategy"] for x in order[4:8]], ["split", "shared", "shared", "split"]
        )
        self.assertEqual([x["pattern"] for x in order[:4]], ["ABBA"] * 4)
        self.assertEqual([x["pattern"] for x in order[4:8]], ["BAAB"] * 4)
        with self.assertRaises(ValueError):
            self.bench.build_interleaved_order(5)
        with self.assertRaises(ValueError):
            self.bench.build_interleaved_order(2, ("shared", "shared"))

    def test_execution_schedule_full_interleaved_suite(self):
        configs = self.bench.default_suite_configs()
        schedule = self.bench.build_execution_schedule(configs, 10, None, "interleaved")
        self.assertEqual(len(schedule), 4 * 2 * 10)
        self.assertEqual([x["order_index"] for x in schedule], list(range(80)))
        self.assertEqual(
            [c["name"] for c in configs],
            ["pilot", "pilot-batch4", "half-encode", "negative"],
        )
        for cfg in configs:
            items = [x for x in schedule if x["config"] == cfg["name"]]
            self.assertEqual(len(items), 20)
            self.assertEqual(sum(1 for x in items if x["strategy"] == "shared"), 10)
            self.assertEqual(sum(1 for x in items if x["strategy"] == "split"), 10)
        first = [x for x in schedule if x["config"] == "pilot"][:4]
        self.assertEqual(
            [x["strategy"] for x in first], ["shared", "split", "split", "shared"]
        )
        balance = self.bench.summarize_order_balance(schedule)
        for cfg in configs:
            self.assertEqual(balance[cfg["name"]]["first_in_repeat"], {"shared": 5, "split": 5})
            self.assertEqual(balance[cfg["name"]]["second_in_repeat"], {"shared": 5, "split": 5})
            self.assertEqual(balance[cfg["name"]]["strategies"]["shared"]["trials"], 10)
            self.assertEqual(balance[cfg["name"]]["strategies"]["split"]["trials"], 10)
        with self.assertRaises(ValueError):
            self.bench.build_execution_schedule(configs, 10, "shared", "interleaved")
        with self.assertRaises(ValueError):
            self.bench.build_execution_schedule(configs, 5, None, "interleaved")

    def test_execution_schedule_grouped_legacy_order(self):
        configs = self.bench.default_suite_configs()
        schedule = self.bench.build_execution_schedule(configs, 2, None, "grouped")
        self.assertEqual(len(schedule), 16)
        self.assertEqual(schedule[0]["strategy"], "shared")
        self.assertEqual(schedule[8]["strategy"], "split")
        self.assertTrue(all(x["pattern"] == "grouped" for x in schedule))
        self.assertTrue(all(x["position_in_pattern"] is None for x in schedule))
        self.assertEqual(self.bench.normalize_order_mode("sequential"), "grouped")
        self.assertEqual(self.bench.normalize_order_mode("abba"), "interleaved")

    def test_paired_comparison_counts_directions(self):
        def trial(rep, value):
            return {
                "trial": rep,
                "metrics": {name: value for name in self.bench.COMPARED_METRICS},
            }

        shared = [trial(0, 10.0), trial(1, 20.0), trial(2, 10.0)]
        split = [trial(0, 5.0), trial(1, 25.0), trial(2, 10.0)]
        paired = self.bench.compare_paired_strategies(shared, split)
        first = paired["first_content_ms"]
        self.assertEqual(first["count"], 3)
        self.assertEqual(first["shared_gt_split_count"], 1)
        self.assertEqual(first["shared_lt_split_count"], 1)
        self.assertEqual(first["tied_count"], 1)
        self.assertFalse(first["all_shared_gt_split"])
        self.assertEqual(first["median_delta_shared_minus_split"], 0.0)
        self.assertEqual(first["min_delta_shared_minus_split"], -5.0)
        self.assertEqual(first["max_delta_shared_minus_split"], 5.0)
        self.assertEqual(first["median_ratio_shared_over_split"], 1.0)


class AnalyzeRepliesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bench = import_bench()

    def _config(self, long_inputs: int) -> dict:
        return {
            "name": "negative" if long_inputs == 0 else "pilot",
            "long_inputs": long_inputs,
            "target_streams": 4,
            "output_tokens": 12,
            "detok_start_ms": 2.0,
            "detok_interval_ms": 4.0,
            "long_spacing_ms": 1.0,
        }

    def test_negative_control_shared_and_split_identical(self):
        config = self._config(long_inputs=0)
        tokens = [[10 + j * 20 + k for k in range(12)] for j in range(4)]
        plan = self.bench.build_trial_plan(config, tokens)
        expected = ["abcdefghijkl"] * 4
        out = {}
        for strategy in ("shared", "split"):
            arrivals, frontend, backend = block_timings(strategy, config, plan, expected)
            self.assertEqual(arrivals["encode_uids"], [])
            self.assertEqual(backend, [])
            out[strategy] = self.bench.analyze_replies(
                plan=plan,
                arrivals=arrivals,
                frontend_records=frontend,
                backend_records=backend,
                config=config,
                expected_target_texts=expected,
                reference_long=[],
                detok_baseline_ms=0.02,
            )
        shared = out["shared"]
        split = out["split"]
        self.assertEqual(shared["encode_rows"], [])
        self.assertEqual(split["encode_rows"], [])
        self.assertTrue(shared["validation"]["all_ok"])
        self.assertTrue(split["validation"]["all_ok"])
        self.assertIsNone(shared["validation"]["input_ids_match_reference"])
        self.assertIsNone(shared["validation"]["input_dtype_int32"])
        self.assertTrue(shared["validation"]["frontend_reply_count_ok"])
        self.assertTrue(shared["validation"]["backend_reply_count_ok"])
        self.assertEqual(shared["validation"]["backend_reply_count"], 0)
        self.assertEqual(shared["validation"]["frontend_reply_count"], 48)
        # Without encode traffic both strategies must produce bit-identical metrics.
        self.assertEqual(shared["metrics"], split["metrics"])
        metrics = shared["metrics"]
        self.assertEqual(metrics["first_content_ms"], 2.5)
        self.assertEqual(metrics["first_content_max_ms"], 2.5)
        self.assertEqual(metrics["first_reply_ms"], 2.5)
        self.assertEqual(metrics["max_delivery_gap_ms"], 4.0)
        self.assertEqual(metrics["max_latency_ms"], 0.5)
        self.assertEqual(metrics["mean_latency_ms"], 0.5)
        self.assertEqual(metrics["total_detok_latency_ms"], 24.0)
        self.assertEqual(metrics["total_blocking_ms"], 0.5)
        self.assertEqual(metrics["tail_overrun_vs_scheduled_ms"], 0.5)
        self.assertEqual(metrics["tail_overrun_vs_sent_ms"], 0.5)
        self.assertEqual(metrics["excess_over_baseline_ms"], 23.04)
        self.assertEqual(metrics["max_schedule_lag_ms"], 0.0)
        self.assertIsNone(metrics["encode_reply_ms"])
        self.assertEqual(metrics["encode_total_ms"], 0.0)
        self.assertEqual(metrics["arrivals_during_encode"], 0)
        self.assertEqual(metrics["encode_messages"], 0)
        self.assertEqual(metrics["detok_messages"], 48)
        self.assertEqual(len(shared["detok_rows"]), 48)
        self.assertEqual(len(shared["stream_outputs"]), 4)
        self.assertTrue(all(s["matches_decode"] for s in shared["stream_outputs"]))
        self.assertEqual(shared["stream_outputs"][0]["empty_chunks"], 0)

    def test_positive_encode_metrics_and_validation(self):
        config = self._config(long_inputs=1)
        tokens = [[10 + j * 20 + k for k in range(12)] for j in range(4)]
        plan = self.bench.build_trial_plan(config, tokens)
        expected = ["abcdefghijkl"] * 4
        arrivals, frontend, backend = block_timings("split", config, plan, expected)
        # Simulate a real encode taking 9.5ms and replying after 3 detok ticks.
        encode_uid = arrivals["encode_uids"][0]
        entry = arrivals["encode"][encode_uid]
        ids = list(range(100, 112))
        from_ref = {
            "long_index": 0,
            "chars": 10,
            "token_count": len(ids),
            "token_ids_sha256": self.bench.sha256_bytes(
                b"".join(int(t).to_bytes(4, "little", signed=True) for t in ids)
            ),
            "text_sha256": self.bench.sha256_text("x"),
        }
        reply_ns = entry["send_ns"] + 9_500_000
        backend.append((reply_ns, encode_uid, {"uid": encode_uid, "input_ids": FakeTensor(ids)}))
        result = self.bench.analyze_replies(
            plan=plan,
            arrivals=arrivals,
            frontend_records=frontend,
            backend_records=backend,
            config=config,
            expected_target_texts=expected,
            reference_long=[from_ref],
            detok_baseline_ms=0.02,
        )
        self.assertTrue(result["validation"]["all_ok"])
        self.assertTrue(result["validation"]["input_ids_match_reference"])
        self.assertTrue(result["validation"]["input_dtype_int32"])
        self.assertEqual(len(result["encode_rows"]), 1)
        row = result["encode_rows"][0]
        self.assertEqual(row["input_tokens"], 12)
        self.assertEqual(row["input_dtype"], "torch.int32")
        self.assertAlmostEqual(row["latency_ms"], 9.5, places=3)
        self.assertAlmostEqual(row["recv_ms"], 9.5, places=3)
        metrics = result["metrics"]
        self.assertAlmostEqual(metrics["encode_reply_ms"], 9.5, places=3)
        self.assertAlmostEqual(metrics["encode_total_ms"], 9.5, places=3)
        self.assertEqual(metrics["encode_messages"], 1)
        # detok ticks are sent at 2,6,10,14,...,46ms; 2 and 6 fall inside [0,9.5].
        self.assertEqual(metrics["arrivals_during_encode"], 8)

    def test_validation_detects_wrong_decode_and_wrong_finished(self):
        config = self._config(long_inputs=0)
        tokens = [[1] * 12 for _ in range(4)]
        plan = self.bench.build_trial_plan(config, tokens)
        expected = ["abcdefghijkl"] * 4
        arrivals, frontend, backend = block_timings("shared", config, plan, expected)
        # Break the last chunk of stream 0 and clear finished flag.
        for i, (ts, uid, payload) in enumerate(frontend):
            if uid == arrivals["target_uids"][0] and payload["finished"]:
                payload = dict(payload)
                payload["incremental_output"] = "Z"
                payload["finished"] = False
                frontend[i] = (ts, uid, payload)
        result = self.bench.analyze_replies(
            plan=plan,
            arrivals=arrivals,
            frontend_records=frontend,
            backend_records=backend,
            config=config,
            expected_target_texts=expected,
            reference_long=[],
            detok_baseline_ms=0.02,
        )
        self.assertFalse(result["validation"]["all_ok"])
        self.assertFalse(result["validation"]["reconstructed_outputs_match"])
        self.assertFalse(result["stream_outputs"][0]["matches_decode"])

    def test_summarize_and_compare_handle_empty_encode_metrics(self):
        config = self._config(long_inputs=0)
        tokens = [[1] * 12 for _ in range(4)]
        plan = self.bench.build_trial_plan(config, tokens)
        expected = ["abcdefghijkl"] * 4
        arrivals, frontend, backend = block_timings("shared", config, plan, expected)
        trial_result = self.bench.analyze_replies(
            plan=plan,
            arrivals=arrivals,
            frontend_records=frontend,
            backend_records=backend,
            config=config,
            expected_target_texts=expected,
            reference_long=[],
            detok_baseline_ms=0.02,
        )
        trial = {
            "trial": 0,
            "metrics": trial_result["metrics"],
            "validation": trial_result["validation"],
        }
        summary = self.bench.summarize_trials([trial])
        for name in self.bench.SUMMARY_METRIC_NAMES:
            self.assertIn(name, summary)
        self.assertEqual(summary["encode_reply_ms"]["count"], 0)
        self.assertIsNone(summary["encode_reply_ms"]["median"])
        self.assertEqual(summary["encode_total_ms"]["count"], 1)
        self.assertEqual(summary["detok_messages"]["count"], 1)
        comparison = self.bench.compare_strategies(summary, summary)
        self.assertEqual(comparison["first_content_ms"]["delta_median_ms"], 0.0)
        self.assertEqual(comparison["first_content_ms"]["ratio_shared_over_split"], 1.0)
        self.assertIsNone(comparison["encode_reply_ms"]["delta_median_ms"])


class WriteResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bench = import_bench()

    def setUp(self):
        self._counter = itertools.count()

    def _temp_out_dir(self):
        # Use a plain mkdir under the workspace: Windows sandbox denies writes
        # into directories created by tempfile.mkdtemp / TemporaryDirectory.
        base = ROOT / ".local" if (ROOT / ".local").is_dir() else ROOT
        path = base / f"v04-unit-{os.getpid()}-{next(self._counter)}"
        path.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, path, ignore_errors=True)
        return path

    def _build_result(self):
        config = {
            "name": "pilot",
            "long_inputs": 1,
            "long_paragraphs": 60,
            "long_tokens_target": 3000,
            "target_streams": 4,
            "output_tokens": 12,
            "detok_start_ms": 2.0,
            "detok_interval_ms": 4.0,
            "long_spacing_ms": 1.0,
        }
        tokens = [[10 + j * 20 + k for k in range(12)] for j in range(4)]
        plan = self.bench.build_trial_plan(config, tokens)
        expected = ["abcdefghijkl"] * 4
        trials = []
        summaries = {}
        for strategy in ("shared", "split"):
            arrivals, frontend, backend = block_timings(strategy, config, plan, expected)
            encode_uid = arrivals["encode_uids"][0]
            entry = arrivals["encode"][encode_uid]
            ids = list(range(100, 112))
            ref = {
                "long_index": 0,
                "chars": 10,
                "token_count": 12,
                "token_ids_sha256": self.bench.sha256_bytes(
                    b"".join(int(t).to_bytes(4, "little", signed=True) for t in ids)
                ),
                "text_sha256": self.bench.sha256_text("x"),
            }
            backend.append(
                (
                    entry["send_ns"] + 9_000_000,
                    encode_uid,
                    {"uid": encode_uid, "input_ids": FakeTensor(ids)},
                )
            )
            result = self.bench.analyze_replies(
                plan=plan,
                arrivals=arrivals,
                frontend_records=frontend,
                backend_records=backend,
                config=config,
                expected_target_texts=expected,
                reference_long=[ref],
                detok_baseline_ms=0.02,
            )
            result["metrics"]["schedule_slip_max_ms"] = result["metrics"]["max_schedule_lag_ms"]
            payload_digest = self.bench.sha256_text(
                json.dumps(
                    {
                        "encode_text_sha256": [self.bench.sha256_text("x")],
                        "detok_streams": [
                            {
                                "stream_index": j,
                                "token_ids": tokens[j],
                                "scheduled_offsets_ms": [2.0 + k * 4.0 for k in range(12)],
                            }
                            for j in range(4)
                        ],
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                )
            )
            trial = {
                "trial": 0,
                "strategy": strategy,
                "config": "pilot",
                "plan_signature": self.bench.plan_signature(plan),
                "sent_payload_digest": payload_digest,
                "started_at_utc": "2026-01-01T00:00:00Z",
                "finished_at_utc": "2026-01-01T00:00:01Z",
                "loadavg_before": [1.0, 0.5, 0.2],
                "loadavg_after": [1.0, 0.5, 0.2],
                "t0_perf_ns": 2_000_000_000,
                "duration_ms": 50.0,
                "encode_events": result["encode_rows"],
                "detok_messages": result["detok_rows"],
                "stream_outputs": result["stream_outputs"],
                "metrics": result["metrics"],
                "validation": result["validation"],
            }
            trials.append((strategy, trial))
            summaries[strategy] = self.bench.summarize_trials([trial])
        config_entry = {
            "name": "pilot",
            "params": {k: v for k, v in config.items() if k != "name"},
            "inputs": {
                "long_texts": ["text"],
                "long_reference": [
                    {
                        "long_index": 0,
                        "chars": 10,
                        "token_count": 12,
                        "token_ids_sha256": self.bench.sha256_bytes(b"0" * 48),
                        "text_sha256": self.bench.sha256_text("text"),
                    }
                ],
                "target_texts": ["x"] * 4,
                "target_tokens": tokens,
                "expected_target_texts": expected,
            },
            "plan": plan,
            "plan_signature": self.bench.plan_signature(plan),
            "input_digest": self.bench.sha256_text("inputs"),
            "strategies": {},
        }
        for strategy, trial in trials:
            config_entry["strategies"][strategy] = {
                "input_digest": config_entry["input_digest"],
                "plan_signature": config_entry["plan_signature"],
                "trials": [trial],
                "summary": summaries[strategy],
            }
        config_entry["input_consistency"] = {
            "plan_signature_equal": True,
            "input_digest_equal": True,
            "sent_payload_digests_equal": True,
            "shared_plan_signature": config_entry["plan_signature"],
            "split_plan_signature": config_entry["plan_signature"],
            "shared_input_digest": config_entry["input_digest"],
            "split_input_digest": config_entry["input_digest"],
            "shared_sent_payload_digests": [trials[0][1]["sent_payload_digest"]],
            "split_sent_payload_digests": [trials[1][1]["sent_payload_digest"]],
        }
        config_entry["comparison"] = self.bench.compare_strategies(
            summaries["shared"], summaries["split"]
        )
        return {
            "meta": {
                "experiment": "v04-tokenizer-real",
                "script_version": self.bench.SCRIPT_VERSION,
                "started_at_utc": "2026-01-01T00:00:00Z",
                "finished_at_utc": "2026-01-01T00:00:01Z",
                "strategies_run": ["shared", "split"],
                "strategy_order": ["shared", "split"],
                "trials_interleaved": False,
                "strategy_order_note": "test",
                "repeat": 1,
            },
            "env": {
                "experiment": "v04-tokenizer-real",
                "python_version": "3.x",
                "packages": {"tokenizers": "0.22.2", "torch": "2.9.0"},
                "cpu": {"model_name": "test", "logical_cores": 8, "loadavg_at_start": [1.0, 0.5, 0.2]},
                "tokenizer": {"revision": self.bench.TOKENIZER_REVISION, "fixed_revision_verified": True},
                "minisgl": {"python_path": "x", "source_files": {}},
            },
            "calibration": {
                "tokenizer_class": "Qwen2TokenizerFast",
                "encode": {"key": {"token_count": 12, "raw_ms": [1.0], "count": 1}},
                "detok_batch": {"4": {"batch_size": 4, "raw_ms": [0.02], "count": 1}},
                "roundtrip": {},
            },
            "warmup": {
                "shared": {"strategy": "shared", "rounds": [], "all_ok": True},
                "split": {"strategy": "split", "rounds": [], "all_ok": True},
            },
            "configs": [config_entry],
        }

    def test_json_roundtrip_and_csv_outputs(self):
        result = self._build_result()
        out_dir = self._temp_out_dir()
        self.bench.write_results(result, out_dir)
        loaded = json.loads((out_dir / "bench.json").read_text(encoding="utf-8"))
        self.assertEqual(loaded, result)
        self.assertEqual(
            json.loads((out_dir / "env.json").read_text(encoding="utf-8")),
            result["env"],
        )
        # raw_metrics.csv: one row per (config, strategy, repeat).
        with (out_dir / "raw_metrics.csv").open(encoding="utf-8", newline="") as f:
            raw_rows = list(csv.DictReader(f))
        self.assertEqual(len(raw_rows), 2)
        self.assertEqual({r["strategy"] for r in raw_rows}, {"shared", "split"})
        self.assertTrue(all(r["config"] == "pilot" for r in raw_rows))
        self.assertTrue(all(r["all_validation_ok"] == "True" for r in raw_rows))
        self.assertTrue(all(r["first_content_ms"] != "" for r in raw_rows))
        # delivery_raw.csv: 4 streams * 12 tokens * 2 strategies.
        with (out_dir / "delivery_raw.csv").open(encoding="utf-8", newline="") as f:
            delivery_rows = list(csv.DictReader(f))
        self.assertEqual(len(delivery_rows), 96)
        self.assertEqual(
            [int(r["token_index"]) for r in delivery_rows[:12]],
            list(range(12)),
        )
        self.assertEqual({r["incremental_output_len"] for r in delivery_rows}, {"1"})
        # encode_events.csv: 1 long input * 2 strategies.
        with (out_dir / "encode_events.csv").open(encoding="utf-8", newline="") as f:
            encode_rows = list(csv.DictReader(f))
        self.assertEqual(len(encode_rows), 2)
        self.assertTrue(all(r["input_tokens"] == "12" for r in encode_rows))
        self.assertTrue(all(r["matches_reference"] == "True" for r in encode_rows))
        self.assertTrue(all(r["input_dtype"] == "torch.int32" for r in encode_rows))
        # summary.csv covers every SUMMARY_METRIC_NAMES metric for both strategies.
        with (out_dir / "summary.csv").open(encoding="utf-8", newline="") as f:
            summary_rows = list(csv.DictReader(f))
        metrics = {r["metric"] for r in summary_rows}
        self.assertTrue(set(self.bench.SUMMARY_METRIC_NAMES) <= metrics)
        self.assertEqual(len(summary_rows), len(self.bench.SUMMARY_METRIC_NAMES) * 2)
        # SHA256SUMS matches actual files and excludes itself.
        sums = {}
        for line in (out_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            digest, name = line.split("  ", 1)
            sums[name] = digest
        expected_files = {
            p.name for p in out_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS"
        }
        self.assertEqual(set(sums), expected_files)
        for name, digest in sums.items():
            self.assertEqual(digest, self.bench.sha256_file(out_dir / name))
        self.assertIn("README.md", sums)
        readme = (out_dir / "README.md").read_text(encoding="utf-8")
        self.assertIn("warmup", readme)
        self.assertIn("encode_events.csv", readme)

    def test_summary_has_no_fabricated_encode_values_without_encode(self):
        result = self._build_result()
        # Negative control: remove encode event and ensure CSV writes empty cells.
        config_entry = result["configs"][0]
        for strategy in ("shared", "split"):
            trial = config_entry["strategies"][strategy]["trials"][0]
            trial["encode_events"] = []
            trial["metrics"]["encode_reply_ms"] = None
            trial["metrics"]["encode_total_ms"] = 0.0
            trial["metrics"]["encode_messages"] = 0
            for key in ("input_ids_match_reference", "input_dtype_int32"):
                trial["validation"][key] = None
        out_dir = self._temp_out_dir()
        self.bench.write_results(result, out_dir)
        with (out_dir / "encode_events.csv").open(encoding="utf-8", newline="") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 0)
        with (out_dir / "raw_metrics.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertTrue(all(r["encode_reply_ms"] == "" for r in rows))
        self.assertTrue(all(r["encode_total_ms"] == "0.0" for r in rows))


@unittest.skipUnless(
    HAS_TOKENIZERS and DEFAULT_SNAPSHOT.is_dir(),
    f"需要 tokenizers 且固定快照 {DEFAULT_SNAPSHOT} 存在",
)
class RealTokenizerFileTests(unittest.TestCase):
    """Uses only tokenizers.Tokenizer.from_file; runs on local probe-venv and server."""

    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer

        cls.bench = import_bench()
        cls.tokenizer = Tokenizer.from_file(str(DEFAULT_SNAPSHOT / "tokenizer.json"))
        cls.text = cls.bench.build_long_text(60, variant=0)

    def test_fixed_snapshot_hashes(self):
        self.assertEqual(
            self.bench.sha256_file(DEFAULT_SNAPSHOT / "tokenizer.json"),
            self.bench.EXPECTED_TOKENIZER_SHA256["tokenizer.json"],
        )
        self.assertEqual(
            self.bench.sha256_file(DEFAULT_SNAPSHOT / "tokenizer_config.json"),
            self.bench.EXPECTED_TOKENIZER_SHA256["tokenizer_config.json"],
        )

    def test_encode_is_deterministic_and_matches_fixed_input(self):
        first = self.tokenizer.encode(self.text, add_special_tokens=False).ids
        second = self.tokenizer.encode(self.text, add_special_tokens=False).ids
        self.assertEqual(first, second)
        self.assertEqual(len(first), 3009)
        digest_first = self.bench.sha256_bytes(
            b"".join(int(t).to_bytes(4, "little", signed=True) for t in first)
        )
        digest_second = self.bench.sha256_bytes(
            b"".join(int(t).to_bytes(4, "little", signed=True) for t in second)
        )
        self.assertEqual(digest_first, digest_second)
        self.assertEqual(len(first[:12]), 12)

    def test_target_tokens_fixed(self):
        ids = self.tokenizer.encode(self.bench.target_text(0), add_special_tokens=False).ids
        self.assertGreaterEqual(len(ids), 12)
        again = self.tokenizer.encode(self.bench.target_text(0), add_special_tokens=False).ids
        self.assertEqual(ids, again)


@unittest.skipUnless(
    HAS_TORCH and HAS_TRANSFORMERS and HAS_MINISGL and DEFAULT_SNAPSHOT.is_dir(),
    "需要 torch/transformers/minisgl 与固定快照（服务器 .venv-v01 环境）",
)
class RealMinisglTokenizerTests(unittest.TestCase):
    """Real mini-sglang TokenizeManager path; server-only."""

    @classmethod
    def setUpClass(cls):
        cls.bench = import_bench()
        minisgl_python = Path(
            os.environ.get("V04_MINISGL_PYTHON")
            or os.path.expanduser("~/projects/AgentServe/third_party/mini-sglang/python")
        )
        if not (minisgl_python / "minisgl").is_dir():
            raise unittest.SkipTest(f"mini-sglang python 路径不存在: {minisgl_python}")
        if str(minisgl_python) not in sys.path:
            sys.path.insert(0, str(minisgl_python))
        from minisgl.utils import load_tokenizer

        cls.tokenizer = load_tokenizer(str(DEFAULT_SNAPSHOT))
        cls.text = cls.bench.build_long_text(60, variant=0)

    def test_tokenize_manager_matches_tokenizer_encode(self):
        from minisgl.core import SamplingParams
        from minisgl.message import TokenizeMsg
        from minisgl.tokenizer.tokenize import TokenizeManager

        tm = TokenizeManager(self.tokenizer)
        sampling = SamplingParams(
            temperature=0.0, top_k=1, top_p=1.0, ignore_eos=True, max_tokens=12
        )
        msg = TokenizeMsg(uid=7, text=self.text, sampling_params=sampling)
        ids = tm.tokenize([msg])[0]
        self.assertEqual(str(ids.dtype), "torch.int32")
        self.assertEqual(ids.dim(), 1)
        reference = self.tokenizer.encode(self.text, return_tensors="pt")[0].tolist()
        self.assertEqual(ids.tolist(), reference)
        ids_sha = self.bench.sha256_bytes(
            b"".join(int(t).to_bytes(4, "little", signed=True) for t in reference)
        )
        tm_sha = self.bench.sha256_bytes(ids.numpy().tobytes())
        self.assertEqual(tm_sha, ids_sha)
        # Repeated tokenize on the same manager is deterministic.
        ids_again = tm.tokenize([msg])[0]
        self.assertEqual(ids_again.tolist(), reference)
        self.assertEqual(str(ids_again.dtype), "torch.int32")


if __name__ == "__main__":
    unittest.main()
