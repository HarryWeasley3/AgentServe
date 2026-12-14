"""V0.3 结果聚合与传输校验的本地单测（不需要 torch/GPU）。"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import v03_aggregate  # noqa: E402

SCRATCH = ROOT / ".v03-test-tmp"


class scratch_dir:
    def __init__(self) -> None:
        SCRATCH.mkdir(exist_ok=True)
        self.path = Path(tempfile.mkdtemp(dir=str(SCRATCH), prefix="t-"))

    def __enter__(self) -> Path:
        return self.path

    def __exit__(self, *exc) -> None:
        shutil.rmtree(self.path, ignore_errors=True)


def write_run(root: Path, profile: str, scenario: str, *, ttft: float,
              tpot: float, otps: float, wall: float, evictions: int,
              evict_mean: float) -> None:
    run = root
    run.mkdir(parents=True, exist_ok=True)
    summary = {
        "commit": "abc123",
        "profiles": {
            profile: {"engine": {"evictions": evictions,
                                  "evict_ms": {"mean": evict_mean, "p99": evict_mean * 2,
                                               "count": evictions},
                                  "decode_gap_ms": {"p50": 8.0}}}
        },
        "scenarios": {
            profile: {
                scenario: {
                    "client": {
                        "ttft_ms": {"p50": ttft}, "tpot_ms": {"p50": tpot},
                        "e2e_ms": {"p50": 100.0}, "output_token_rate": otps,
                        "measure_wall_s": wall,
                        "throughput_basis": "measure_window_excludes_warmup",
                    },
                    "engine": {"cache_hit_ratio": 0.5},
                }
            }
        },
    }
    existing_path = run / "summary.json"
    if existing_path.exists():
        existing = json.loads(existing_path.read_text(encoding="utf-8"))
        existing["scenarios"].setdefault(profile, {}).update(summary["scenarios"][profile])
        existing["profiles"][profile] = summary["profiles"][profile]
        summary = existing
    existing_path.write_text(json.dumps(summary), encoding="utf-8")
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    pdir = run / "profiles" / profile
    pdir.mkdir(parents=True, exist_ok=True)
    events = [
        {"e": "boot", "t": 0.0},
        {"e": "evict", "t": 1.0, "needed": 10, "free_before": 1, "free_after": 5,
         "dt": 0.001, "evicted_tokens": 10, "candidates": 3, "heap_len": 4,
         "heap_pushes": 7, "heap_refreshes": 2, "heap_stale_pops": 1,
         "heap_compactions": 0},
    ]
    (pdir / "scheduler.jsonl").write_text(
        "\n".join(json.dumps(event) for event in events) + "\n", encoding="utf-8")


class AggregateTests(unittest.TestCase):
    def test_ratios_use_matching_baseline_and_medians(self):
        with scratch_dir() as tmp:
            run_a = tmp / "run-a"
            run_b = tmp / "run-b"
            write_run(run_a, "radix", "S2-c8", ttft=60.0, tpot=8.0, otps=500.0,
                      wall=20.0, evictions=80, evict_mean=0.15)
            write_run(run_a, "radix-heap", "S2-c8", ttft=58.0, tpot=7.9, otps=505.0,
                      wall=20.0, evictions=80, evict_mean=0.05)
            write_run(run_b, "radix", "S2-c8", ttft=62.0, tpot=8.2, otps=490.0,
                      wall=22.0, evictions=82, evict_mean=0.17)
            write_run(run_b, "radix-heap", "S2-c8", ttft=63.0, tpot=8.3, otps=480.0,
                      wall=22.0, evictions=82, evict_mean=0.05)
            result = v03_aggregate.collect([run_a, run_b])
            entry = next(item for item in result["comparisons"]
                         if item["profile"] == "radix-heap")
            self.assertEqual(entry["baseline"], "radix")
            # 中位数：候选 TTFT 中位数 60.5，基线 61.0。
            metric = entry["metrics"]["ttft_p50_ms"]
            self.assertAlmostEqual(metric["candidate_median"], 60.5)
            self.assertAlmostEqual(metric["baseline_median"], 61.0)
            self.assertAlmostEqual(metric["ratio"], round(60.5 / 61.0, 4))
            self.assertEqual(len(result["series"]["radix"]["S2-c8"]["per_run"]), 2)

    def test_pressure_profiles_use_pressure_baseline(self):
        with scratch_dir() as tmp:
            run = tmp / "run-a"
            write_run(run, "pressure", "S3-reuse", ttft=200.0, tpot=9.0, otps=80.0,
                      wall=40.0, evictions=20, evict_mean=1.8)
            write_run(run, "pressure-heap", "S3-reuse", ttft=200.0, tpot=9.0, otps=80.0,
                      wall=40.0, evictions=20, evict_mean=0.5)
            result = v03_aggregate.collect([run])
            entry = next(item for item in result["comparisons"]
                         if item["profile"] == "pressure-heap")
            self.assertEqual(entry["baseline"], "pressure")
            # 淘汰耗时是档位级指标，属于 profile_comparisons。
            profile_entry = next(item for item in result["profile_comparisons"]
                                 if item["profile"] == "pressure-heap")
            self.assertEqual(profile_entry["baseline"], "pressure")
            self.assertEqual(profile_entry["metrics"]["evict_mean_ms"]["ratio"],
                             round(0.5 / 1.8, 4))

    def test_evict_event_stats(self):
        with scratch_dir() as tmp:
            run = tmp / "run-a"
            write_run(run, "radix-heap", "S2-c8", ttft=1.0, tpot=1.0, otps=1.0,
                      wall=1.0, evictions=1, evict_mean=0.001)
            events = v03_aggregate.evict_events(run / "profiles" / "radix-heap" / "scheduler.jsonl")
            self.assertEqual(events["evict_events"], 1)
            self.assertEqual(events["evicted_tokens_sum"], 10)
            self.assertEqual(events["candidates_max"], 3)


class WorkflowV03Tests(unittest.TestCase):
    @staticmethod
    def _write(out: Path, *, verify: dict, cpu: dict, commit: str) -> None:
        import workflow

        out.mkdir(parents=True, exist_ok=True)
        (out / "verify.json").write_text(json.dumps(verify), encoding="utf-8")
        (out / "cpu.json").write_text(json.dumps(cpu), encoding="utf-8")
        (out / "cpu.md").write_text("# cpu\n", encoding="utf-8")
        (out / "commit.txt").write_text(commit + "\n", encoding="utf-8")
        (out / "exit.txt").write_text("0\n", encoding="utf-8")
        lines = [f"{workflow.v01.file_sha256(path)}  {path.name}"
                 for path in sorted(out.iterdir())]
        lines.append(f"{hashlib.sha256(b'').hexdigest()}  SHA256SUMS")
        (out / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_verify_v03_cpu_accepts_complete_manifest(self):
        import workflow

        with scratch_dir() as tmp:
            out = Path(tmp) / "res"
            self._write(out, verify={"passed": True, "differential": {"passed": True}},
                        cpu={"meta": {"page_size": 1, "device": "cpu"},
                             "scale": [{"impls": {"orig": {"evict_ms": {"count": 5}}}}]},
                        commit="abc123")
            workflow.verify_v03_cpu(out, "abc123", 0)

    def test_verify_v03_cpu_rejects_failed_correctness(self):
        import workflow

        with scratch_dir() as tmp:
            out = Path(tmp) / "res"
            self._write(out, verify={"passed": False, "differential": {"passed": False}},
                        cpu={"meta": {"page_size": 1, "device": "cpu"},
                             "scale": [{"impls": {"orig": {"evict_ms": {"count": 5}}}}]},
                        commit="abc123")
            with self.assertRaises(ValueError):
                workflow.verify_v03_cpu(out, "abc123", 0)


if __name__ == "__main__":
    unittest.main()
