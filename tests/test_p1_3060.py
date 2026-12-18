"""Standard-library tests for the independent RTX 3060 P1 profile.

The tests deliberately mock torch/subprocess.  They verify that the 3060
profile is explicit and separate from the still-unchanged V0.4 4090 config.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import p1_3060  # noqa: E402


GPU = "GPU-04706616-3035-ff39-f6af-bb619e2a078e"


class TestProfileIsolation(unittest.TestCase):
    def test_3060_profile_is_explicit_and_does_not_mutate_4090_config(self):
        self.assertEqual(p1_3060.SERVER_CONFIG_3060["num_pages"], 12288)
        self.assertEqual(p1_3060.SERVER_CONFIG_3060["max_seq_len_override"], 4096)
        self.assertGreaterEqual(p1_3060.SERVER_CONFIG_3060["max_running_requests"], 2)
        self.assertEqual(p1_3060.v04.SERVER_CONFIG["num_pages"], 16384)
        self.assertEqual(p1_3060.v04.SERVER_CONFIG["max_running_requests"], 8)
        self.assertEqual(p1_3060.v04.SERVER_CONFIG["max_prefill_length"], 2048)

    def test_server_command_uses_only_3060_values(self):
        config = dict(p1_3060.SERVER_CONFIG_3060, max_prefill_length=128)
        cmd = p1_3060.build_server_command(
            "py", Path("scripts/v04_server.py"), "model", config)
        self.assertEqual(cmd[cmd.index("--num-pages") + 1], "12288")
        self.assertEqual(cmd[cmd.index("--max-seq-len-override") + 1], "4096")
        self.assertEqual(cmd[cmd.index("--max-prefill-length") + 1], "128")
        self.assertEqual(cmd[cmd.index("--max-running-requests") + 1], "2")
        self.assertEqual(cmd[cmd.index("--cuda-graph-max-bs") + 1], "0")

    def test_profile_requires_two_concurrent_requests(self):
        config = dict(p1_3060.SERVER_CONFIG_3060, max_running_requests=1)
        with self.assertRaises(ValueError):
            p1_3060.build_server_command("py", Path("s.py"), "model", config)


class TestGpuGate(unittest.TestCase):
    def _torch(self):
        torch = mock.Mock()
        torch.cuda.is_available.return_value = True
        torch.cuda.device_count.return_value = 1
        torch.cuda.is_bf16_supported.return_value = True
        props = mock.Mock()
        props.uuid = GPU[4:]
        props.name = "NVIDIA GeForce RTX 3060 Laptop GPU"
        props.total_memory = 6144 * 1024 * 1024
        torch.cuda.get_device_properties.return_value = props
        return torch, props

    def test_accepts_explicit_rtx3060_laptop(self):
        torch, props = self._torch()
        with mock.patch.dict(sys.modules, {"torch": torch}), \
                mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": GPU}):
            self.assertIs(p1_3060.visible_device_3060(GPU), props)

    def test_rejects_wrong_device_name(self):
        torch, props = self._torch()
        props.name = "NVIDIA GeForce RTX 4090"
        with mock.patch.dict(sys.modules, {"torch": torch}), \
                mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": GPU}):
            with self.assertRaisesRegex(RuntimeError, "RTX 3060 Laptop"):
                p1_3060.visible_device_3060(GPU)

    def test_rejects_wrong_uuid_or_visible_count(self):
        torch, props = self._torch()
        props.uuid = "00000000-0000-0000-0000-000000000000"
        with mock.patch.dict(sys.modules, {"torch": torch}), \
                mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": GPU}):
            with self.assertRaisesRegex(RuntimeError, "UUID"):
                p1_3060.visible_device_3060(GPU)
        torch2, _ = self._torch()
        torch2.cuda.device_count.return_value = 2
        with mock.patch.dict(sys.modules, {"torch": torch2}), \
                mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": GPU}):
            with self.assertRaisesRegex(RuntimeError, "一张"):
                p1_3060.visible_device_3060(GPU)

    def test_check_gpu_visibility_rejects_env_mismatch_without_subprocess(self):
        env = {"CUDA_VISIBLE_DEVICES": "GPU-00000000-0000-0000-0000-000000000000",
               "NVIDIA_VISIBLE_DEVICES": GPU}
        with mock.patch.object(p1_3060.subprocess, "run") as run:
            result = p1_3060.check_gpu_visibility(GPU, env, sys.executable, ".")
        self.assertFalse(result["ok"])
        run.assert_not_called()


class TestSchedulerEvidence(unittest.TestCase):
    def test_extracts_token_ids_prefix_and_skipped_chunks(self):
        events = [
            {"e": "arrive", "t": 100.0, "uid": 7, "key": "k", "input_len": 1000},
            {"e": "match", "t": 100.01, "uid": 7, "input_len": 1000, "matched": 0},
            {"e": "schedule", "t": 100.10, "phase": "prefill", "n": 1,
             "reqs": [[7, 128, 0, 128]], "p1_skip": True,
             "p1_skip_head": False},
            {"e": "forward", "t": 100.20, "phase": "prefill", "n": 1,
             "dt": 0.1, "p1_skip": True},
            {"e": "schedule", "t": 101.00, "phase": "prefill", "n": 1,
             "reqs": [[7, 128, 896, 1024]], "p1_skip": False,
             "p1_skip_head": False},
            {"e": "forward", "t": 101.10, "phase": "prefill", "n": 1,
             "dt": 0.05, "p1_skip": False},
            {"e": "token", "t": 101.20, "uid": 7, "tok": 5},
            {"e": "token", "t": 101.30, "uid": 7, "tok": 6},
        ]
        stats = p1_3060.parse_scheduler_events(events, 7)
        self.assertEqual(stats["token_ids"], [5, 6])
        self.assertEqual(stats["prefix_matched"], 0)
        self.assertEqual(stats["prefill_batches"], 2)
        self.assertEqual(stats["intermediate_prefill_batches"], 1)
        self.assertEqual(stats["skipped_prefill_batches"], 1)
        self.assertEqual(stats["skipped_tokens"], 128)
        self.assertAlmostEqual(stats["arrive_to_first_token_ms"], 1200.0)
        self.assertAlmostEqual(stats["prefill_forward_sum_ms"], 150.0)

    def test_expected_intermediate_chunks(self):
        self.assertEqual(p1_3060._expected_intermediate(1000, 128, 0), 7)
        self.assertEqual(p1_3060._expected_intermediate(3000, 4096, 0), 0)
        self.assertEqual(p1_3060._expected_intermediate(1024, 512, 0), 1)
        self.assertEqual(p1_3060._expected_intermediate(3000, 128, 64), 22)

    def test_content_gap_metrics_ignore_non_content_chunks(self):
        row = {"chunks": [
            {"kind": "chunk", "has_content": False, "finish_reason": None,
             "t_ms": 0.0},
            {"kind": "chunk", "has_content": True, "finish_reason": None,
             "t_ms": 10.0},
            {"kind": "chunk", "has_content": True, "finish_reason": None,
             "t_ms": 30.0},
            {"kind": "chunk", "has_content": True, "finish_reason": "stop",
             "t_ms": 1000.0},
        ]}
        metrics = p1_3060.content_metrics(row)
        self.assertEqual(metrics["content_chunks"], 2)
        self.assertEqual(metrics["max_gap_ms"], 20.0)

    def test_validation_enforces_prefix_skip_and_token_invariants(self):
        row = {"key": "k", "input_len": 1000, "max_tokens": 8}
        stats = {
            "arrive_key": "k", "arrive_input_len": 1000,
            "prefix_matched": 0, "prefix_match_events": 1,
            "token_count": 8, "prefill_batches": 2,
            "skipped_prefill_batches": 1, "skipped_head_batches": 0,
        }
        self.assertEqual(
            p1_3060._validate_measurement_evidence(
                row, stats, "skip_sampling", 600, "long"),
            [],
        )
        self.assertTrue(p1_3060._validate_measurement_evidence(
            row, dict(stats, prefix_matched=3), "skip_sampling", 600, "long"))
        self.assertTrue(p1_3060._validate_measurement_evidence(
            row, stats, "skip_output", 600, "long"))
        self.assertTrue(p1_3060._validate_measurement_evidence(
            row, dict(stats, token_count=7), "skip_sampling", 600, "long"))


class FakeTokenizer:
    """Character-level tokenizer for deterministic prompt-length tests."""

    def encode(self, text: str) -> list[int]:
        return [ord(ch) for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(int(token)) for token in ids)


class TestPromptConstruction(unittest.TestCase):
    def test_prompts_have_unique_first_tokens_and_near_target_length(self):
        prompts = p1_3060.make_prompts(FakeTokenizer(), 200)
        names = ("single_long", "concurrent_long", "target",
                 "warmup_short", "warmup_long")
        first = [prompts[name]["first_token_id"] for name in names]
        self.assertEqual(len(first), len(set(first)))
        for name in ("single_long", "concurrent_long", "warmup_long"):
            self.assertGreaterEqual(prompts[name]["input_len"], 200 - 150)
            self.assertLessEqual(prompts[name]["input_len"], 200 + 150)
        self.assertEqual(prompts["long_min_tokens"], 50)
        self.assertEqual(prompts["long_max_tokens"], 350)

    def test_prompt_seeds_are_reproducible(self):
        first = p1_3060.make_prompts(FakeTokenizer(), 120)
        second = p1_3060.make_prompts(FakeTokenizer(), 120)
        for name in ("single_long", "concurrent_long", "target",
                     "warmup_short", "warmup_long"):
            self.assertEqual(first[name]["key"], second[name]["key"])
            self.assertEqual(first[name]["first_token_id"],
                             second[name]["first_token_id"])


class TestPlansAndCorrectness(unittest.TestCase):
    def test_performance_plan_interleaves_all_cells_per_round(self):
        plan = p1_3060.build_phase_plan(
            "performance", p1_3060.MODES, (128, 256), 2, p1_3060.SCENARIOS)
        self.assertEqual(len(plan), 2 * 3 * 2)
        for repeat in range(2):
            cells = [
                (item["mode"], item["budget"]) for item in plan
                if item["repeat"] == repeat
            ]
            self.assertEqual(len(cells), 6)
            self.assertEqual(set(cells), {
                (mode, budget) for mode in p1_3060.MODES for budget in (128, 256)})
        self.assertTrue(any(item["scenarios"] != plan[0]["scenarios"] for item in plan))

    def test_correctness_summary_requires_all_modes_and_reports_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            phase = Path(tmp)
            for mode in p1_3060.MODES:
                for budget in (128, 256):
                    run_dir = phase / f"{mode}-{budget}"
                    run_dir.mkdir()
                    (run_dir / "run.json").write_text(json.dumps({
                        "mode": mode, "budget": budget,
                        "measurements": {
                            "single_long": {
                                "long": {"metrics": {"token_ids": [1, 2, 3]}},
                            },
                            "concurrent_stream": {
                                "long": {"metrics": {"token_ids": [9]}},
                                "target": {"metrics": {"token_ids": [4, 5]}},
                            },
                        },
                    }), encoding="utf-8")
            result = p1_3060.correctness_summary(
                phase, (128, 256), p1_3060.MODES)
            self.assertTrue(result["ok"])
            self.assertTrue(result["checks"]["128:single_long:long"]["identical"])
            # Mutate one mode's target sequence.
            run_dir = phase / "skip_output-128"
            payload = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            payload["measurements"]["concurrent_stream"]["target"]["metrics"]["token_ids"] = [4, 6]
            (run_dir / "run.json").write_text(json.dumps(payload), encoding="utf-8")
            result = p1_3060.correctness_summary(
                phase, (128, 256), p1_3060.MODES)
            self.assertFalse(result["ok"])
            self.assertFalse(result["checks"]["128:concurrent_stream:target"]["identical"])


class TestMonitorRobustness(unittest.TestCase):
    def test_compute_apps_keeps_pid_and_name_when_memory_is_na(self):
        apps = p1_3060._parse_compute_apps_text(
            "1234, python3, [N/A]\n5678, worker, 64\n")
        self.assertEqual(len(apps), 2)
        self.assertEqual(apps[0]["pid"], 1234)
        self.assertEqual(apps[0]["name"], "python3")
        self.assertIsNone(apps[0]["used_mib"])
        self.assertEqual(apps[0]["used_raw"], "[N/A]")
        self.assertEqual(apps[1]["used_mib"], 64)

    def test_keep_going_never_continues_without_confirmed_release(self):
        self.assertFalse(p1_3060.should_continue_after_failure({
            "_ok": False, "server_started": True,
            "cleanup": {"released": False},
        }, keep_going=True))
        self.assertTrue(p1_3060.should_continue_after_failure({
            "_ok": False, "server_started": True,
            "cleanup": {"released": True},
        }, keep_going=True))
        self.assertFalse(p1_3060.should_continue_after_failure({
            "_ok": False, "server_started": True,
            "cleanup": {"released": True},
        }, keep_going=False))
        self.assertTrue(p1_3060.should_continue_after_failure({
            "_ok": False, "server_started": False,
        }, keep_going=True))

    def test_gpu_summary_records_error_rows_and_keeps_telemetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "gpu.csv").write_text(
                "t_ms,t_unix,used_mib,free_mib,util_pct,temp_c,clock_sm_mhz,"
                "power_w,app_count,app_pids,own_pids,app_names,monitor_error\n"
                "100,1.0,1000,5000,0,45,210,15,1,123,123,python,"
                "apps: RuntimeError: query failed\n"
                "200,2.0,1000,5000,0,46,220,16,0,,,,,\n"
                "error,3.0,,,,,,ValueError: nvidia-smi unavailable\n",
                encoding="utf-8",
            )
            summary = p1_3060._gpu_summary(run_dir)
            self.assertEqual(summary["samples"], 2)
            self.assertEqual(summary["error_rows"], 1)
            self.assertEqual(summary["monitor_error_rows"], 1)
            self.assertEqual(summary["peak_memory_used_mib"], 1000.0)


if __name__ == "__main__":
    unittest.main()
