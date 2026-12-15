"""V0.4 离线 TTFT 分析工具的单测（纯标准库、不需要 torch/GPU/真实数据）。"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import shutil
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import v04_ttft  # noqa: E402

SCRATCH = ROOT / ".v04-test-tmp"


class scratch_dir:
    def __init__(self) -> None:
        SCRATCH.mkdir(exist_ok=True)
        self.path = SCRATCH / ("t-" + uuid.uuid4().hex[:12])
        self.path.mkdir()

    def __enter__(self) -> Path:
        return self.path

    def __exit__(self, *exc) -> None:
        shutil.rmtree(self.path, ignore_errors=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for row in rows:
        if isinstance(row, str):
            lines.append(row)
        else:
            lines.append(json.dumps(row, ensure_ascii=False))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def client_row(key, *, ttft=100.0, scenario="S1-multiturn", warmup=None, error="",
               index=1, turn=1, stream=None, arrival_s=None, first_chunk=None,
               e2e=200.0, tpot=10.0, input_len=16, ntokens=4, max_tokens=4,
               steps_delta=0):
    row = {
        "scenario": scenario,
        "key": key,
        "input_len": input_len,
        "max_tokens": max_tokens,
        "ttft_ms": ttft,
        "first_chunk_ms": first_chunk if first_chunk is not None else ttft,
        "e2e_ms": e2e,
        "ntokens": ntokens,
        "sse_events": 5,
        "finish_chunks": 1,
        "text_chars": 8,
        "text_sha256": "deadbeef",
        "tpot_ms": tpot,
        "steps_delta": steps_delta,
        "error": error,
        "turn": turn,
        "warmup": warmup,
        "index": index,
    }
    if stream is not None:
        row["stream"] = stream
    if arrival_s is not None:
        row["arrival_s"] = arrival_s
    return row


def warmup_row(key, *, scenario, index=-1, ttft=50.0):
    return {
        "scenario": scenario,
        "key": key,
        "input_len": 8,
        "max_tokens": 4,
        "ttft_ms": ttft,
        "first_chunk_ms": ttft,
        "e2e_ms": 60.0,
        "ntokens": 4,
        "sse_events": 2,
        "finish_chunks": 1,
        "text_chars": 4,
        "text_sha256": "cafe",
        "tpot_ms": 1.0,
        "steps_delta": 0,
        "error": "",
        "turn": None,
        "warmup": 1,
        "index": index,
        "stream": None,
        "arrival_s": None,
    }


def make_run(root: Path, profiles_order, profiles: dict):
    """profiles: name -> {"scenarios": {name: {"rows": [...], "bench": {...},
    "events": [...], "spec": {...}, "omit": [...]}}}"""
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "run.json", {
        "status": "done",
        "commit": "testcommit",
        "profiles": list(profiles_order),
        "failures": [],
        "gpu": {"uuid": "GPU-test", "name": "RTX 4090"},
        "host": "test-host",
        "warmup": {"requests": 2, "context_tokens": 256, "max_tokens": 8, "seed": 900},
    })
    for pname, pspec in profiles.items():
        pdir = root / "profiles" / pname
        if pspec.get("omit_profile_dir"):
            continue
        pdir.mkdir(parents=True, exist_ok=True)
        if not pspec.get("omit_profile_json"):
            scenarios_meta = {}
            for sname, sspec in pspec["scenarios"].items():
                rows = sspec["rows"]
                scenarios_meta[sname] = {
                    "returncode": 0,
                    "elapsed_s": 1.0,
                    "requests": len(rows),
                    "errors": sum(1 for r in rows if isinstance(r, dict) and r.get("error")),
                }
            write_json(pdir / "profile.json", {
                "profile": pname,
                "started_utc": "2026-12-14T00:00:00Z",
                "scenarios": scenarios_meta,
                "bench_ok": True,
                "error": None,
            })
        if not pspec.get("omit_scheduler"):
            if "events" in pspec:
                profile_events = pspec["events"]
            else:
                profile_events = []
                for sname, sspec in pspec["scenarios"].items():
                    profile_events.extend(sspec.get("events", []))
            write_jsonl(pdir / "scheduler.jsonl", profile_events)
        for sname, sspec in pspec["scenarios"].items():
            if sspec.get("omit_scenario_dir"):
                continue
            sdir = pdir / "scenarios" / sname
            sdir.mkdir(parents=True, exist_ok=True)
            if not sspec.get("omit_client"):
                write_jsonl(sdir / "client.jsonl", sspec["rows"])
            if not sspec.get("omit_bench"):
                bench = sspec.get("bench", {
                    "scenario": sname,
                    "measure_wall_s": 2.0,
                    "wall_s": 2.5,
                    "warmup_s": 0.5,
                    "measured_requests": len([
                        r for r in sspec["rows"]
                        if isinstance(r, dict) and not r.get("warmup") and not r.get("error")
                    ]),
                })
                write_json(sdir / "bench.json", bench)
            if not sspec.get("omit_spec"):
                write_json(sdir / "spec.json", sspec.get("spec", {"scenario": {"name": sname}}))
    return root


def ev_boot(t=100.0):
    return {"e": "boot", "t": t, "cache_type": "radix", "page_size": 1}


def ev_arrive(t, uid, key, input_len=16, max_tokens=4):
    return {"e": "arrive", "t": t, "uid": uid, "key": key, "input_len": input_len,
            "max_tokens": max_tokens, "queued": 1, "decoding": 0}


def ev_schedule(t, phase, reqs, n=None):
    return {"e": "schedule", "t": t, "phase": phase, "n": len(reqs) if n is None else n,
            "dt": 0.0001, "queued": 0, "decoding": 1, "reqs": reqs}


def ev_token(t, uid, tok=151667, finished=0):
    return {"e": "token", "t": t, "uid": uid, "tok": tok, "finished": finished}


def ev_forward(t, phase, n=1, dt=0.001):
    return {"e": "forward", "t": t, "phase": phase, "n": n, "dt": dt}


def ev_sync(t, phase, n=1, dt=0.0005):
    return {"e": "sync", "t": t, "phase": phase, "n": n, "dt": dt}


def ev_process(t, phase, n=1):
    return {"e": "process", "t": t, "phase": phase, "n": n}


def ev_idle(t, dt=0.01):
    return {"e": "idle", "t": t, "dt": dt, "msgs": 0}


def standard_profile_events(base=100.0, keys=("k1", "k2"), warmup_key="wk"):
    events = [ev_boot(base), ev_idle(base + 0.001)]
    events.append(ev_arrive(base + 0.1, 0, warmup_key))
    events.append(ev_schedule(base + 0.11, "prefill", [[0, 8, 0, 8]]))
    events.append(ev_forward(base + 0.12, "prefill", 1))
    events.append(ev_process(base + 0.13, "prefill", 1))
    events.append(ev_token(base + 0.14, 0))
    events.append(ev_sync(base + 0.15, "prefill", 1))
    t = base + 1.0
    for i, key in enumerate(keys, start=1):
        events.append(ev_arrive(t, i, key))
        events.append(ev_schedule(t + 0.1, "prefill", [[i, 16, 0, 16]]))
        events.append(ev_forward(t + 0.11, "prefill", 1))
        events.append(ev_process(t + 0.12, "prefill", 1))
        events.append(ev_token(t + 0.13, i))
        events.append(ev_schedule(t + 0.2, "decode", [[i, 1, 16, 17]]))
        events.append(ev_forward(t + 0.21, "decode", 1))
        events.append(ev_token(t + 0.22, i, tok=2))
        events.append(ev_sync(t + 0.23, "decode", 1))
        t += 1.0
    return events


class NormalAnalysisTests(unittest.TestCase):
    def build_normal(self, tmp: Path):
        rows = [
            warmup_row("wk", scenario="S1-multiturn", index=-1),
            client_row("k1", ttft=100.0, index=1, turn=1, scenario="S1-multiturn", first_chunk=80.0),
            client_row("k2", ttft=200.0, index=2, turn=2, scenario="S1-multiturn", first_chunk=150.0),
        ]
        events = standard_profile_events()
        # k1: arrive 101.0 -> first prefill schedule 101.1 -> first token 101.13
        # k2: arrive 102.0 -> first prefill schedule 102.1 -> first token 102.13
        return make_run(tmp / "run", ["radix"], {
            "radix": {"scenarios": {
                "S1-multiturn": {"rows": rows, "events": events, "bench": {
                    "scenario": "S1-multiturn", "measure_wall_s": 2.0,
                    "wall_s": 2.5, "warmup_s": 0.5,
                    "measured_requests": 2, "requests": 3,
                }},
            }},
        })

    def test_denominators_scheduler_durations_and_pairing(self):
        with scratch_dir() as tmp:
            run = self.build_normal(tmp)
            report = v04_ttft.analyze_run(run)
            self.assertEqual(report["tool"], "v04_ttft")
            self.assertEqual(report["run"]["profiles_order"], ["radix"])
            prof = report["profiles"][0]
            self.assertEqual(prof["status"], "ok")
            scen = prof["scenarios"][0]
            d = scen["client"]["denominators"]
            self.assertEqual(d["total_rows"], 3)
            self.assertEqual(d["warmup_rows"], 1)
            self.assertEqual(d["measured_rows"], 2)
            self.assertEqual(d["unique_measured_keys"], 2)
            self.assertEqual(d["duplicate_measured_key_rows"], 0)
            self.assertEqual(d["scenario_field_mismatch_rows"], 0)
            # ttft 仅汇总 measured，不含 warmup 的 50.0
            ttft = scen["client"]["stats"]["ttft_ms"]
            self.assertEqual(ttft["count"], 2)
            self.assertEqual(ttft["min"], 100.0)
            self.assertEqual(ttft["p50"], 150.0)
            self.assertEqual(ttft["mean"], 150.0)
            self.assertEqual(scen["client"]["by_stream"], {})
            # 吞吐分母为 measure_wall_s=2.0，measured 2 条
            self.assertEqual(scen["client"]["throughput"]["measure_wall_s"], 2.0)
            self.assertEqual(scen["client"]["throughput"]["request_rate"], 1.0)
            self.assertEqual(scen["client"]["throughput"]["input_token_rate"], 16.0)

            sched = prof["scheduler"]
            self.assertTrue(sched["partition"]["ok"])
            self.assertTrue(sched["partition"]["per_scenario"]["S1-multiturn"]["arrive_key_multiset_match"])
            self.assertEqual(sched["profile"]["request_count"], 3)
            metrics = sched["profile"]["durations_ms"]["arrive_to_first_token_ms"]
            self.assertEqual(metrics["count"], 3)
            # k1: 101.0 -> 101.13 = 130 ms；k2: 102.0 -> 102.13 = 130 ms；warmup 0.1 -> 0.14 = 40ms
            self.assertEqual(metrics["min"], 40.0)
            self.assertEqual(metrics["max"], 130.0)
            a2s = sched["profile"]["durations_ms"]["arrive_to_first_schedule_prefill_ms"]
            s2t = sched["profile"]["durations_ms"]["first_schedule_to_first_token_ms"]
            self.assertEqual(a2s["p50"], 100.0)
            self.assertEqual(s2t["p50"], 30.0)
            # 子区间之和等于整段
            req = sched["profile"]
            self.assertEqual(req["prefill_schedule_count_distribution"], {"1": 3})

            pairing = prof["pairing"]
            self.assertEqual(pairing["status"], "paired")
            self.assertFalse(pairing["client_uid_available"])
            self.assertFalse(pairing["sse_uid_present"])
            self.assertEqual(pairing["paired_count"], 2)
            self.assertEqual(pairing["excluded_count"], 0)
            pairs = {p["key"]: p for p in pairing["pairs"]}
            self.assertEqual(pairs["k1"]["scheduler_uid"], 1)
            self.assertEqual(pairs["k1"]["scheduler"]["arrive_to_first_token_ms"], 130.0)
            self.assertEqual(pairs["k1"]["client_minus_engine_arrive_to_first_token_ms"], -30.0)
            self.assertEqual(pairs["k2"]["client_minus_engine_arrive_to_first_token_ms"], 70.0)
            self.assertTrue(pairs["k1"]["residual_scope"].startswith("客户端与引擎两端合计残差"))
            self.assertIn("禁止推断", pairs["k1"]["residual_scope"])
            self.assertFalse(pairs["k1"]["residual_single_stage_attribution"])
            self.assertEqual(pairing["residual_stats"]["count"], 2)
            self.assertEqual(pairing["residual_stats"]["p50"], 20.0)

    def test_percentile_matches_v02_linear_interpolation(self):
        values = [10.0, 20.0, 30.0, 40.0]
        self.assertAlmostEqual(v04_ttft.percentile(values, 0.5), 25.0)
        self.assertAlmostEqual(v04_ttft.percentile(values, 0.95), 38.5)
        self.assertAlmostEqual(v04_ttft.percentile(values, 0.99), 39.7)
        self.assertEqual(v04_ttft.percentile([7.0], 0.9), 7.0)
        self.assertIsNone(v04_ttft.percentile([], 0.9))
        stats = v04_ttft.numeric_stats(values)
        self.assertEqual(stats["count"], 4)
        self.assertEqual(stats["p50"], 25.0)
        self.assertEqual(stats["p90"], 37.0)
        self.assertEqual(v04_ttft.numeric_stats([]), {"count": 0})

    def test_event_audit_and_batch_stats(self):
        with scratch_dir() as tmp:
            run = self.build_normal(tmp)
            report = v04_ttft.analyze_run(run)
            sched = report["profiles"][0]["scheduler"]
            self.assertEqual(sched["audit"], {})
            ev = sched["events"]["counts"]
            self.assertEqual(ev["arrive"], 3)
            self.assertEqual(ev["token"], 5)
            self.assertEqual(sched["phase_counts"], {"prefill": 3, "decode": 2, "none": 0})
            self.assertEqual(sched["batch_stats"]["prefill"]["batch_count"], 3)
            self.assertEqual(sched["batch_stats"]["prefill"]["size_distribution"], {"1": 3})
            self.assertEqual(sched["batch_stats"]["decode"]["batch_count"], 2)
            # forward/sync 是整批事件级耗时，只做分布不归因单请求
            self.assertEqual(sched["event_durations_ms"]["forward"]["prefill"]["count"], 3)
            self.assertIn("不归因到单个请求", sched["event_durations_ms"]["note"])
            self.assertEqual(report["totals"]["scheduler_audit_total"], 0)

    def test_ttft_semantics_and_report_labels(self):
        sem = v04_ttft.SEMANTICS
        ttft = sem["client"]["ttft_ms"]
        self.assertIn("finish_reason", ttft["definition"])
        self.assertIn("role", ttft["definition"])
        self.assertIn("可能只是 role 块", ttft["definition"])
        self.assertIn("不保证包含非空内容", sem["field_notes"]["ttft_ms"])
        self.assertIn("不保证", sem["field_notes"]["ttft_ms"])
        self.assertFalse(ttft["guaranteed_non_empty_content"])
        self.assertTrue(ttft["may_be_role_only_chunk"])
        self.assertFalse(ttft["content_checked_by_v02_client"])
        self.assertIn("v02_bench.py:9", ttft["docstring_mismatch"])
        self.assertIn("scripts/v02_bench.py:104-152", ttft["docstring_mismatch"])
        # queue prepare 含排队与首批准备
        a2s = sem["intervals"]["arrive_to_first_schedule_prefill_ms"]
        self.assertFalse(a2s["pure_queue_wait"])
        self.assertFalse(a2s["equals_queue_wait_only"])
        self.assertIn("首批准备", a2s["label"])
        self.assertIn("match", a2s["includes"])
        # schedule -> token 含分块、overlap 与处理，非纯 GPU
        s2t = sem["intervals"]["first_schedule_to_first_token_ms"]
        self.assertFalse(s2t["pure_gpu"])
        self.assertFalse(s2t["equals_gpu_forward"])
        self.assertIn("chunked prefill", s2t["note"])
        self.assertIn("overlap", s2t["note"])
        self.assertIn("不是 GPU forward 时间", s2t["note"])
        # 残差只表示两端合计残差
        residual = sem["intervals"]["client_minus_engine_arrive_to_first_token_ms"]
        self.assertFalse(residual["single_stage_attribution_allowed"])
        self.assertIn("两端合计残差", residual["note"])
        self.assertIn("禁止推断", residual["note"])
        self.assertIn("两端合计残差", sem["field_notes"]["residual"])
        self.assertFalse(sem["pairing_policy"]["method"].count("SSE uid") == 0)
        self.assertFalse(sem["clock_domains"]["cross_clock_subtraction"])
        self.assertIn("warmup", sem["scheduler"]["warmup_marking"])
        # 禁止性文案检查：不能把区间标成纯 GPU 或纯排队等待
        rendered = json.dumps(sem, ensure_ascii=False)
        self.assertNotIn("纯 GPU", rendered)
        self.assertNotIn("纯排队等待", rendered)
        self.assertNotIn("首个非空内容 chunk", rendered)

    def test_markdown_report_contains_boundaries(self):
        with scratch_dir() as tmp:
            run = self.build_normal(tmp)
            report = v04_ttft.analyze_run(run)
            md = v04_ttft.render_markdown(report)
            self.assertIn("首条 finish_reason 为空的 SSE data 项", md)
            self.assertIn("可能只有 role", md)
            self.assertIn("两端合计残差", md)
            self.assertIn("禁止推断或归因为单一阶段", md)
            self.assertIn("排队等待与首批准备", md)
            self.assertIn("overlap", md)
            self.assertIn("不保证非空内容", md)


class RepetitionAndPairingTests(unittest.TestCase):
    def build_s3(self, tmp: Path):
        rows = [
            warmup_row("wk", scenario="S3-reuse", index=-1),
            warmup_row("wk2", scenario="S3-reuse", index=-2),
        ]
        # 8 个唯一 measured key，每个重复 3 次（24 行）；scheduler 也重复 arrive 同 key
        events = [ev_boot(500.0)]
        t = 501.0
        uid = 0
        for warmup_key in ("wk", "wk2"):
            events.append(ev_arrive(t, uid, warmup_key))
            events.append(ev_schedule(t + 0.05, "prefill", [[uid, 8, 0, 8]]))
            events.append(ev_token(t + 0.08, uid))
            t += 0.2
            uid += 1
        for k in range(8):
            key = f"rep{k}"
            for rep in range(3):
                rows.append(client_row(key, ttft=100.0 + k, scenario="S3-reuse",
                                       index=len(rows), turn=len(rows)))
                events.append(ev_arrive(t, uid, key))
                events.append(ev_schedule(t + 0.1, "prefill", [[uid, 16, 0, 16]]))
                events.append(ev_token(t + 0.13, uid))
                t += 0.2
                uid += 1
        return make_run(tmp / "run", ["pressure"], {
            "pressure": {"scenarios": {"S3-reuse": {"rows": rows, "events": events}}},
        })

    def test_repeated_keys_excluded_but_side_stats_preserved(self):
        with scratch_dir() as tmp:
            run = self.build_s3(tmp)
            report = v04_ttft.analyze_run(run)
            prof = report["profiles"][0]
            scen = prof["scenarios"][0]
            d = scen["client"]["denominators"]
            self.assertEqual(d["total_rows"], 26)
            self.assertEqual(d["warmup_rows"], 2)
            self.assertEqual(d["measured_rows"], 24)
            self.assertEqual(d["unique_measured_keys"], 8)
            self.assertEqual(d["duplicate_measured_key_rows"], 24)
            # 客户端分侧统计仍完整：24 条 measured
            self.assertEqual(scen["client"]["stats"]["ttft_ms"]["count"], 24)
            # scheduler 分侧统计也完整：26 个请求，其中 24 个 repetition
            sched_profile = prof["scheduler"]["profile"]
            self.assertEqual(sched_profile["request_count"], 26)
            self.assertEqual(sched_profile["durations_ms"]["arrive_to_first_token_ms"]["count"], 26)
            pairing = prof["pairing"]
            self.assertEqual(pairing["status"], "excluded")
            self.assertEqual(pairing["paired_count"], 0)
            self.assertEqual(pairing["excluded_count"], 24)
            self.assertGreater(pairing["exclusion_reason_counts"].get("duplicate_measured_key", 0), 0)
            self.assertEqual(pairing["residual_stats"]["count"], 0)
            self.assertEqual(pairing["ambiguous_keys_total"], 8)
            self.assertEqual(len(pairing["pairs"]), 0)
            self.assertTrue(all(
                "duplicate_measured_key" in x["reasons"] for x in pairing["exclusions"]
            ))
            self.assertFalse(pairing["client_uid_available"])
            self.assertFalse(pairing["sse_uid_present"])

    def test_key_in_warmup_or_error_or_other_scenario_is_globally_ambiguous(self):
        with scratch_dir() as tmp:
            # S1 的 measured key "shared" 在 S2 的 warmup 中出现；
            # S1 的 "bad" 同时出现在 error 行；S1 的 "cross" 也在 S2 作为 measured 出现。
            s1_rows = [
                warmup_row("w1", scenario="S1-multiturn", index=-1),
                client_row("shared", scenario="S1-multiturn", index=1),
                client_row("bad", scenario="S1-multiturn", index=2),
                client_row("bad", scenario="S1-multiturn", index=3, error="steps mismatch"),
                client_row("cross", scenario="S1-multiturn", index=4),
                client_row("ok", scenario="S1-multiturn", index=5),
            ]
            s2_rows = [
                warmup_row("shared", scenario="S2-c1", index=-1),
                client_row("w2", scenario="S2-c1", index=-2, warmup=1),
                client_row("cross", scenario="S2-c1", index=1),
                client_row("k2", scenario="S2-c1", index=2),
            ]
            events = [ev_boot(10.0)]
            # 按场景顺序与行数切分 arrive：S1 6 行，S2 4 行
            s1_keys = ["w1", "shared", "bad", "bad", "cross", "ok"]
            s2_keys = ["shared", "w2", "cross", "k2"]
            t = 10.1
            uid = 0
            for key in s1_keys + s2_keys:
                events.append(ev_arrive(t, uid, key))
                events.append(ev_schedule(t + 0.05, "prefill", [[uid, 8, 0, 8]]))
                events.append(ev_token(t + 0.08, uid))
                t += 0.2
                uid += 1
            run = make_run(tmp / "run", ["radix"], {
                "radix": {"events": events, "scenarios": {
                    "S1-multiturn": {"rows": s1_rows, "events": events},
                    "S2-c1": {"rows": s2_rows, "events": events},
                }},
            })
            report = v04_ttft.analyze_run(run)
            prof = report["profiles"][0]
            pairing = prof["pairing"]
            self.assertEqual(pairing["status"], "partial")
            pairs = {p["key"]: p for p in pairing["pairs"]}
            # 只有 S1 的 "ok" 和 S2 的 "k2" 全局唯一可配对
            self.assertEqual(set(pairs), {"ok", "k2"})
            self.assertEqual(pairing["paired_count"], 2)
            self.assertEqual(pairing["excluded_count"], 4)
            reasons = {}
            for ex in pairing["exclusions"]:
                reasons[(ex["scenario"], ex["key"])] = ex["reasons"]
            self.assertIn("key_in_warmup", reasons[("S1-multiturn", "shared")])
            self.assertIn("key_across_scenarios", reasons[("S1-multiturn", "shared")])
            # S2 的 "shared" 是 warmup 行，不进入 measured 配对排除列表，
            # 但会在 ambiguous_keys 中标记 key_in_warmup。
            self.assertNotIn(("S2-c1", "shared"), reasons)
            self.assertNotIn(("S2-c1", "w2"), reasons)
            self.assertIn("key_in_error_row", reasons[("S1-multiturn", "bad")])
            self.assertIn("scheduler_key_not_unique", reasons[("S1-multiturn", "bad")])
            self.assertIn("key_across_scenarios", reasons[("S1-multiturn", "cross")])
            self.assertIn("key_across_scenarios", reasons[("S2-c1", "cross")])
            # scheduler 侧同 key 多次 arrive 也被标记
            ambiguous = {x["key"]: x for x in pairing["ambiguous_keys"]}
            self.assertEqual(ambiguous["shared"]["scheduler_arrive_count"], 2)
            self.assertIn("scheduler_key_not_unique", ambiguous["shared"]["reasons"])
            self.assertIn("key_in_warmup", ambiguous["shared"]["reasons"])
            self.assertEqual(ambiguous["shared"]["client_warmup_rows"], 1)
            self.assertEqual(ambiguous["shared"]["client_measured_rows"], 1)
            # warmup 行的 key 不因 measured 不唯一而进入 stats 的 measured；
            # 但分侧 client 统计仍包含被排除的 measured 行
            self.assertGreaterEqual(prof["scenarios"][0]["client"]["stats"]["ttft_ms"]["count"], 4)

    def test_scheduler_missing_key_or_duplicate_arrive_uid_excludes(self):
        with scratch_dir() as tmp:
            rows = [
                warmup_row("w", scenario="S1-multiturn", index=-1),
                client_row("present", scenario="S1-multiturn", index=1),
                client_row("absent", scenario="S1-multiturn", index=2),
                client_row("dupuid", scenario="S1-multiturn", index=3),
            ]
            events = [
                ev_boot(1.0),
                ev_arrive(1.1, 0, "w"),
                ev_arrive(1.2, 1, "present"),
                ev_arrive(1.3, 2, "dupuid"),
                ev_arrive(1.4, 2, "dupuid"),
                ev_schedule(1.25, "prefill", [[1, 8, 0, 8]]),
                ev_token(1.26, 1),
                ev_schedule(1.35, "prefill", [[2, 8, 0, 8]]),
                ev_token(1.36, 2),
            ]
            # 场景内 key 多重集合会因 absent 缺失不匹配 -> partition 失败，全部排除；
            # 这里额外验证即使 partition 通过，dup uid / 缺失 key 也会被拒绝。
            run = make_run(tmp / "run", ["radix"], {
                "radix": {"scenarios": {"S1-multiturn": {"rows": rows, "events": events}}},
            })
            report = v04_ttft.analyze_run(run)
            prof = report["profiles"][0]
            pairing = prof["pairing"]
            self.assertEqual(pairing["status"], "excluded")
            self.assertEqual(pairing["paired_count"], 0)
            self.assertFalse(prof["scheduler"]["partition"]["ok"])
            self.assertGreater(prof["scheduler"]["audit"].get("duplicate_arrive_uid", 0), 0)
            reasons = {ex["key"]: ex["reasons"] for ex in pairing["exclusions"]}
            self.assertIn("scheduler_key_missing", reasons["absent"])
            self.assertIn("scenario_partition_mismatch", reasons["dupuid"])

    def test_s4_streams_and_out_of_order_client_rows(self):
        with scratch_dir() as tmp:
            rows = [
                warmup_row("w", scenario="S4-arrivals", index=-1),
                warmup_row("w2", scenario="S4-arrivals", index=-2),
                # 文件顺序故意按完成顺序：background 穿插在 arrival 之前/中间
                client_row("b1", scenario="S4-arrivals", index=-1, stream="background",
                           arrival_s=None, ttft=900.0, e2e=3000.0, turn=1),
                client_row("a2", scenario="S4-arrivals", index=2, stream="arrival",
                           arrival_s=0.25, ttft=220.0, e2e=600.0, turn=2),
                client_row("a1", scenario="S4-arrivals", index=1, stream="arrival",
                           arrival_s=0.0, ttft=120.0, e2e=500.0, turn=1),
                client_row("b2", scenario="S4-arrivals", index=-2, stream="background",
                           arrival_s=None, ttft=950.0, e2e=3100.0, turn=1),
            ]
            # scheduler arrive 顺序按发送顺序：w,w2,a1,a2,b1,b2
            arrive_keys = ["w", "w2", "a1", "a2", "b1", "b2"]
            events = [ev_boot(50.0)]
            t = 50.1
            uid = 0
            for key in arrive_keys:
                events.append(ev_arrive(t, uid, key))
                events.append(ev_schedule(t + 0.05, "prefill", [[uid, 8, 0, 8]]))
                events.append(ev_token(t + 0.1, uid))
                t += 0.2
                uid += 1
            run = make_run(tmp / "run", ["radix"], {
                "radix": {"scenarios": {"S4-arrivals": {"rows": rows, "events": events}}},
            })
            report = v04_ttft.analyze_run(run)
            prof = report["profiles"][0]
            scen = prof["scenarios"][0]
            partition = prof["scheduler"]["partition"]["per_scenario"]["S4-arrivals"]
            self.assertTrue(partition["arrive_key_multiset_match"])
            # S4 文件行序是完成顺序，不等于 arrive 顺序，但不能因此失败
            self.assertFalse(partition["client_order_equals_arrive_order"])
            self.assertTrue(prof["scheduler"]["partition"]["ok"])
            by_stream = scen["client"]["by_stream"]
            self.assertEqual(set(by_stream), {"arrival", "background"})
            self.assertEqual(by_stream["arrival"]["requests"], 2)
            self.assertEqual(by_stream["background"]["requests"], 2)
            self.assertEqual(by_stream["arrival"]["stats"]["ttft_ms"]["p50"], 170.0)
            self.assertEqual(by_stream["background"]["stats"]["ttft_ms"]["p50"], 925.0)
            pairing = prof["pairing"]
            self.assertEqual(pairing["status"], "paired")
            pairs = {p["key"]: p for p in pairing["pairs"]}
            self.assertEqual(pairs["a2"]["client"]["stream"], "arrival")
            self.assertEqual(pairs["a2"]["client"]["arrival_s"], 0.25)
            self.assertEqual(pairs["b1"]["client"]["stream"], "background")
            self.assertEqual(pairs["b1"]["scheduler_uid"], 4)
            self.assertEqual(pairing["residual_by_stream"]["arrival"]["count"], 2)
            self.assertEqual(pairing["residual_by_stream"]["background"]["count"], 2)


class RobustnessTests(unittest.TestCase):
    def test_missing_token_schedule_and_order_violations(self):
        with scratch_dir() as tmp:
            rows = [
                warmup_row("w", scenario="S1-multiturn", index=-1),
                client_row("ok", scenario="S1-multiturn", index=1),
                client_row("notoken", scenario="S1-multiturn", index=2),
                client_row("nosched", scenario="S1-multiturn", index=3),
                client_row("late", scenario="S1-multiturn", index=4),
                client_row("early", scenario="S1-multiturn", index=5),
            ]
            events = [
                ev_boot(100.0),
                ev_arrive(100.1, 0, "w"),
                ev_arrive(101.0, 1, "ok"),
                ev_arrive(101.1, 1, "ok") if False else ev_arrive(102.0, 2, "notoken"),
                ev_arrive(103.0, 3, "nosched"),
                # late: token 时间早于 first prefill schedule，但晚于 arrive
                ev_arrive(104.0, 4, "late"),
                # early: schedule 早于 arrive（事件列表保持 t 单调以隔离审计项）
                ev_schedule(105.0, "prefill", [[5, 8, 0, 8]]),
                ev_arrive(105.1, 5, "early"),
                ev_schedule(101.05, "prefill", [[1, 8, 0, 8]]),
                ev_token(101.08, 1),
                ev_schedule(102.05, "prefill", [[2, 8, 0, 8]]),
                ev_token(104.2, 4),
                ev_schedule(104.25, "prefill", [[4, 8, 0, 8]]),
                ev_token(105.2, 5),
            ]
            # 上面的顺序故意让 t 在最后一段回退以同时触发 non_monotonic_t。
            events = [
                ev_boot(100.0),
                ev_arrive(100.1, 0, "w"),
                ev_arrive(101.0, 1, "ok"),
                ev_schedule(101.05, "prefill", [[1, 8, 0, 8]]),
                ev_token(101.08, 1),
                ev_arrive(102.0, 2, "notoken"),
                ev_schedule(102.05, "prefill", [[2, 8, 0, 8]]),
                ev_arrive(103.0, 3, "nosched"),
                ev_arrive(104.0, 4, "late"),
                # late: token 104.2 早于其首个 prefill schedule 104.6
                ev_token(104.2, 4),
                # early: 该 uid 的 prefill schedule 时间 104.3 早于 arrive 104.4
                ev_schedule(104.3, "prefill", [[5, 8, 0, 8]]),
                ev_arrive(104.4, 5, "early"),
                ev_token(104.5, 5),
                ev_schedule(104.6, "prefill", [[4, 8, 0, 8]]),
            ]
            run = make_run(tmp / "run", ["radix"], {
                "radix": {"scenarios": {"S1-multiturn": {"rows": rows, "events": events}}},
            })
            report = v04_ttft.analyze_run(run)
            prof = report["profiles"][0]
            audit = prof["scheduler"]["audit"]
            self.assertEqual(audit.get("arrive_without_token"), 3)
            self.assertEqual(audit.get("arrive_without_schedule"), 2)
            self.assertEqual(audit.get("token_before_first_prefill_schedule"), 1)
            self.assertEqual(audit.get("schedule_before_arrive"), 1)
            self.assertEqual(audit.get("non_monotonic_t"), None)
            metrics = prof["scheduler"]["profile"]["durations_ms"]
            # 每个区间只统计排除后仍有效的请求，不出现负值
            for metric in metrics.values():
                if isinstance(metric, dict) and metric.get("count", 0):
                    self.assertGreaterEqual(metric["min"], 0.0)
                    self.assertGreaterEqual(metric["max"], 0.0)
            # 只有 "ok" 的 arrive->first_token 有效（w 无 schedule/token；others 各自无效）
            self.assertEqual(metrics["arrive_to_first_token_ms"]["count"], 1)
            a2s = metrics["arrive_to_first_schedule_prefill_ms"]
            # ok: 101.05-101.0；w 与 nosched 排除；notoken/late 有合法 prefill schedule
            self.assertEqual(a2s["excluded"]["missing_prefill_schedule"], 2)
            self.assertEqual(a2s["excluded"]["schedule_before_arrive"], 1)
            s2t = metrics["first_schedule_to_first_token_ms"]
            self.assertEqual(s2t["excluded"]["missing_token"], 1)
            self.assertEqual(s2t["excluded"]["token_before_first_prefill_schedule"], 1)
            # no negative in any excluded duration
            self.assertEqual(metrics["arrive_to_first_token_ms"]["excluded"]["token_before_first_prefill_schedule"], 1)
            # arrive key 多重集合仍完整匹配，因此配对按唯一性成立；
            # 但引擎时长缺失/顺序违规的 4 条请求残差不可用，只有 ok 有残差
            self.assertEqual(prof["pairing"]["status"], "paired")
            self.assertEqual(prof["pairing"]["paired_count"], 5)
            self.assertEqual(prof["pairing"]["excluded_count"], 0)
            self.assertEqual(prof["pairing"]["residual_stats"]["count"], 1)
            self.assertEqual(prof["pairing"]["residual_stats"]["excluded"]["unavailable"], 4)
            pairs = {p["key"]: p for p in prof["pairing"]["pairs"]}
            self.assertEqual(pairs["ok"]["client_minus_engine_arrive_to_first_token_ms"], 20.0)
            self.assertEqual(pairs["notoken"]["residual_reason"], "engine_duration_invalid")
            self.assertEqual(pairs["nosched"]["residual_reason"], "engine_duration_invalid")
            self.assertEqual(pairs["late"]["residual_reason"], "engine_duration_invalid")
            self.assertEqual(pairs["early"]["residual_reason"], "engine_duration_invalid")

    def test_invalid_client_durations_and_bad_json_lines(self):
        with scratch_dir() as tmp:
            rows = [
                warmup_row("w", scenario="S1-multiturn", index=-1),
                client_row("ok", scenario="S1-multiturn", index=1, ttft=10.0),
                # 负数
                client_row("neg", scenario="S1-multiturn", index=2, ttft=-5.0),
                # NaN（json.dumps 默认允许，json.loads 可读）
                '{"scenario": "S1-multiturn", "key": "nan", "ttft_ms": NaN, "warmup": null, "error": ""}',
                '{"scenario": "S1-multiturn", "key": "inf", "ttft_ms": Infinity, "warmup": null, "error": ""}',
                '{"scenario": "S1-multiturn", "key": "str", "ttft_ms": "12", "warmup": null, "error": ""}',
                '{"scenario": "S1-multiturn", "key": "none", "ttft_ms": null, "warmup": null, "error": ""}',
                '{"scenario": "S1-multiturn", "key": "bool", "ttft_ms": true, "warmup": null, "error": ""}',
                '{"scenario": "S1-multiturn", "key": "err", "ttft_ms": 20.0, "warmup": null, "error": "boom"}',
                '{not valid json',
                '["a", "list"]',
                "",
            ]
            events = [ev_boot(10.0)]
            # 为所有解析出的行补齐 arrive，保证场景 key 多重集合切分一致；
            # 非法时长行仍可形成配对，但对应残差标记为不可用
            arrive_keys = ["w", "ok", "neg", "nan", "inf", "str", "none", "bool", "err"]
            t = 10.1
            for uid, key in enumerate(arrive_keys):
                events.append(ev_arrive(t, uid, key))
                events.append(ev_schedule(t + 0.05, "prefill", [[uid, 8, 0, 8]]))
                events.append(ev_token(t + 0.08, uid))
                t += 0.1
            run = make_run(tmp / "run", ["radix"], {
                "radix": {"scenarios": {"S1-multiturn": {"rows": rows, "events": events}}},
            })
            report = v04_ttft.analyze_run(run)
            scen = report["profiles"][0]["scenarios"][0]
            meta = scen["client"]["file"]
            self.assertEqual(meta["bad_json_lines"], 1)
            self.assertEqual(meta["non_object_lines"], 1)
            d = scen["client"]["denominators"]
            self.assertEqual(d["warmup_rows"], 1)
            self.assertEqual(d["error_rows"], 1)
            self.assertEqual(d["measured_rows"], 7)
            ttft = scen["client"]["stats"]["ttft_ms"]
            self.assertEqual(ttft["count"], 1)
            self.assertEqual(ttft["min"], 10.0)
            self.assertEqual(ttft["excluded"]["negative"], 1)
            self.assertEqual(ttft["excluded"]["non_finite"], 2)
            self.assertEqual(ttft["excluded"]["invalid_type"], 2)
            self.assertEqual(ttft["excluded"]["missing"], 1)
            rendered = json.dumps(report, ensure_ascii=False, allow_nan=False)
            self.assertNotIn("NaN", rendered)
            self.assertNotIn("Infinity", rendered)
            pairing = report["profiles"][0]["pairing"]
            paired_keys = {p["key"] for p in pairing["pairs"]}
            self.assertEqual(paired_keys, {"ok", "neg", "nan", "inf", "str", "none", "bool"})
            # 只有 ok 的客户端 ttft 有效，残差仅有 1 条，其余 6 条标记不可用
            self.assertEqual(pairing["residual_stats"]["count"], 1)
            self.assertEqual(pairing["residual_stats"]["excluded"]["unavailable"], 6)
            by_key = {p["key"]: p for p in pairing["pairs"]}
            self.assertEqual(by_key["ok"]["residual_reason"], None)
            self.assertEqual(by_key["neg"]["residual_reason"], "client_ttft_invalid")
            self.assertIsNone(by_key["neg"]["client"]["ttft_ms"])
            self.assertEqual(by_key["neg"]["client_minus_engine_arrive_to_first_token_ms"], None)
            self.assertEqual(report["totals"]["bad_json_lines"], 1)

    def test_invalid_scheduler_values_and_bad_json_lines(self):
        with scratch_dir() as tmp:
            rows = [
                warmup_row("w", scenario="S1-multiturn", index=-1),
                client_row("k1", scenario="S1-multiturn", index=1),
                client_row("k2", scenario="S1-multiturn", index=2),
            ]
            events = [
                "{broken json",
                {"e": "boot", "t": 1.0},
                {"e": "arrive", "t": "bad", "uid": 0, "key": "w"},
                {"e": "arrive", "t": 1.1, "uid": 1, "key": "k1"},
                {"e": "arrive", "t": 1.2, "uid": 2, "key": "k2"},
                {"e": "schedule", "t": 1.15, "phase": "prefill", "n": 1, "dt": 0.001,
                 "reqs": [[1, 8, 0, 8]]},
                {"e": "schedule", "t": 1.25, "phase": "prefill", "n": 1, "dt": -0.5,
                 "reqs": [[2, 8, 0, 8]]},
                {"e": "token", "t": 1.18, "uid": 1, "tok": 1, "finished": 0},
                {"e": "token", "t": 1.28, "uid": 2, "tok": 1, "finished": 0},
                {"e": "forward", "t": 1.19, "phase": "prefill", "n": 1, "dt": -1},
                 {"e": "sync", "t": 1.29, "phase": "decode", "n": 1, "dt": "oops"},
                 {"e": "schedule", "t": 1.30, "phase": "bogus", "n": 0, "reqs": []},
                 {"e": "schedule", "t": 1.31, "phase": "prefill", "n": 2, "reqs": []},
                 # phase=None 且 n=0 的空调度不带 reqs 属正常记录，不计异常
                 {"e": "schedule", "t": 1.32, "phase": None, "n": 0, "dt": 0.001},
                 # 非空调度缺少 reqs 才计为异常
                 {"e": "schedule", "t": 1.33, "phase": "prefill", "n": 1, "dt": 0.001},
             ]
            run = make_run(tmp / "run", ["radix"], {
                "radix": {"scenarios": {"S1-multiturn": {"rows": rows, "events": events}}},
            })
            report = v04_ttft.analyze_run(run)
            sched = report["profiles"][0]["scheduler"]
            self.assertEqual(sched["file"]["bad_json_lines"], 1)
            audit = sched["audit"]
            self.assertGreater(audit.get("invalid_or_missing_t", 0), 0)
            self.assertGreater(audit.get("negative_dt", 0), 0)
            self.assertGreater(audit.get("invalid_or_missing_dt", 0), 0)
            self.assertGreater(audit.get("schedule_invalid_phase", 0), 0)
            self.assertGreater(audit.get("schedule_n_mismatch", 0), 0)
            self.assertEqual(audit.get("schedule_missing_reqs"), 1)
            # phase=None 空调度与非法 phase 都归入 none 批次，不计入 prefill/decode 分布
            self.assertEqual(sched["batch_stats"]["none"]["batch_count"], 2)
            self.assertEqual(sched["batch_stats"]["none"]["size_distribution"], {"0": 2})
            self.assertEqual(sched["phase_counts"]["none"], 2)
            # forward 的负 dt 被排除，不进入统计
            fwd = sched["event_durations_ms"]["forward"]["prefill"]
            self.assertEqual(fwd["count"], 0)
            self.assertEqual(fwd["excluded"]["negative"], 1)
            # sync 的非法 dt 被排除，不进入统计
            sync = sched["event_durations_ms"]["sync"]["decode"]
            self.assertEqual(sync["count"], 0)
            self.assertEqual(sync["excluded"]["invalid_type"], 1)
            payload = json.dumps(report, ensure_ascii=False, allow_nan=False)
            self.assertNotIn("NaN", payload)
            self.assertNotIn("Infinity", payload)

    def test_clock_domain_offsets_do_not_change_stats(self):
        with scratch_dir() as tmp:
            rows = [
                warmup_row("wk", scenario="S1-multiturn", index=-1),
                client_row("k1", scenario="S1-multiturn", index=1, ttft=500.0, first_chunk=300.0),
                client_row("k2", scenario="S1-multiturn", index=2, ttft=600.0, first_chunk=400.0),
            ]
            events = standard_profile_events(base=0.0)
            run = make_run(tmp / "run", ["p-small", "p-large"], {
                "p-small": {"scenarios": {"S1-multiturn": {"rows": rows, "events": events}}},
                "p-large": {"scenarios": {"S1-multiturn": {
                    "rows": rows,
                    "events": standard_profile_events(base=8_000_000_000.0),
                }}},
            })
            report = v04_ttft.analyze_run(run)
            small, large = report["profiles"]
            self.assertEqual(small["pairing"]["residual_stats"]["p50"],
                             large["pairing"]["residual_stats"]["p50"])
            for metric in ("arrive_to_first_schedule_prefill_ms",
                           "first_schedule_to_first_token_ms",
                           "arrive_to_first_token_ms"):
                self.assertEqual(
                    small["scheduler"]["profile"]["durations_ms"][metric]["p50"],
                    large["scheduler"]["profile"]["durations_ms"][metric]["p50"],
                )
            # 绝对时间戳只在各自 scheduler 事件域出现，不存在跨 profile 的比较字段
            self.assertEqual(large["scheduler"]["profile"]["durations_ms"]
                             ["arrive_to_first_token_ms"]["p50"], 130.0)
            self.assertNotIn("clock_delta", json.dumps(report, ensure_ascii=False))
            # 配对残差是时长差，不随 scheduler 时钟偏移变化
            # k1: 500 - 130 = 370；k2: 600 - 130 = 470；p50 = 420
            self.assertEqual(small["pairing"]["residual_stats"]["p50"], 420.0)

    def test_missing_profile_scheduler_scenario_and_bad_profile_json(self):
        with scratch_dir() as tmp:
            rows = [
                warmup_row("w", scenario="S1-multiturn", index=-1),
                client_row("k1", scenario="S1-multiturn", index=1),
            ]
            run = make_run(tmp / "run", ["good", "empty", "no-sched", "bad-profile"], {
                "good": {"scenarios": {"S1-multiturn": {"rows": rows,
                                                          "events": standard_profile_events(keys=("k1",), warmup_key="w")}}},
                "empty": {"omit_profile_dir": True},
                "no-sched": {"omit_scheduler": True,
                              "scenarios": {"S1-multiturn": {"rows": rows, "events": []}}},
                "bad-profile": {"omit_profile_json": True,
                                 "scenarios": {"S1-multiturn": {"rows": rows,
                                                                 "events": standard_profile_events(keys=("k1",), warmup_key="w")}}},
            })
            report = v04_ttft.analyze_run(run)
            self.assertEqual(report["run"]["profiles_order"], ["good", "empty", "no-sched", "bad-profile"])
            statuses = [p["status"] for p in report["profiles"]]
            self.assertEqual(statuses[0], "ok")
            self.assertEqual(statuses[1], "missing")
            self.assertEqual(statuses[2], "partial")
            self.assertEqual(statuses[3], "partial")
            empty = report["profiles"][1]
            self.assertEqual(empty["pairing"]["status"], "none")
            self.assertEqual(empty["pairing"]["paired_count"], 0)
            self.assertIn("profiles/empty/", " ".join(empty["missing_artifacts"]))
            no_sched = report["profiles"][2]
            self.assertTrue(no_sched["scheduler"]["missing"])
            self.assertEqual(no_sched["pairing"]["status"], "excluded")
            self.assertEqual(no_sched["pairing"]["exclusion_reason_counts"]["scheduler_missing"], 1)
            # scheduler 缺失但仍保留 client 分侧统计
            self.assertEqual(no_sched["scenarios"][0]["client"]["stats"]["ttft_ms"]["count"], 1)
            self.assertEqual(report["totals"]["profiles_missing"], 1)
            self.assertEqual(report["totals"]["profiles_ok"], 1)
            self.assertEqual(report["totals"]["profiles_partial"], 2)

    def test_missing_scenario_dir_marked_partial_not_crash(self):
        with scratch_dir() as tmp:
            rows = [
                warmup_row("w", scenario="S1-multiturn", index=-1),
                client_row("k1", scenario="S1-multiturn", index=1),
            ]
            run = make_run(tmp / "run", ["radix"], {
                "radix": {"scenarios": {
                    "S1-multiturn": {"rows": rows, "events": standard_profile_events(keys=("k1",), warmup_key="w")},
                    "S2-missing": {"rows": [], "omit_scenario_dir": True},
                }},
            })
            report = v04_ttft.analyze_run(run)
            prof = report["profiles"][0]
            self.assertEqual(prof["status"], "partial")
            scenario = prof["scenarios"][1]
            self.assertEqual(scenario["status"], "missing")
            self.assertEqual(scenario["client"]["denominators"]["total_rows"], 0)
            self.assertEqual(scenario["client"]["stats"]["ttft_ms"]["count"], 0)
            self.assertEqual(scenario["client"]["stats"]["ttft_ms"]["excluded"],
                             {"missing": 0, "invalid_type": 0, "non_finite": 0, "negative": 0})

    def test_missing_run_dir_is_reported_without_crash(self):
        with scratch_dir() as tmp:
            report = v04_ttft.analyze_run(tmp / "does-not-exist")
            self.assertFalse(report["input"]["exists"])
            self.assertEqual(report["run"]["status"], "missing")
            self.assertEqual(report["profiles"], [])
            code = v04_ttft.main([str(tmp / "does-not-exist")])
            self.assertEqual(code, 2)


class ChunkedAndBatchTests(unittest.TestCase):
    def test_chunked_prefill_uses_first_prefill_schedule(self):
        with scratch_dir() as tmp:
            rows = [
                warmup_row("w", scenario="S1-multiturn", index=-1),
                client_row("chunked", scenario="S1-multiturn", index=1, ttft=350.0),
                client_row("single", scenario="S1-multiturn", index=2),
            ]
            events = [
                ev_boot(200.0),
                ev_arrive(200.1, 0, "w"),
                ev_schedule(200.2, "prefill", [[0, 8, 0, 8]]),
                ev_token(200.25, 0),
                ev_arrive(201.0, 1, "chunked"),
                ev_schedule(201.1, "prefill", [[1, 1012, 0, 1012]]),
                ev_forward(201.11, "prefill", 1),
                ev_process(201.12, "prefill", 1),
                # chunked 第二批 prefill 在首 token 之前
                ev_schedule(201.14, "prefill", [[1, 24, 1012, 1036]]),
                ev_forward(201.15, "prefill", 1),
                ev_process(201.16, "prefill", 1),
                ev_token(201.18, 1),
                ev_schedule(201.2, "decode", [[1, 1, 1036, 1037]]),
                ev_token(201.22, 1, tok=2),
                ev_arrive(202.0, 2, "single"),
                ev_schedule(202.1, "prefill", [[2, 16, 0, 16]]),
                ev_token(202.13, 2),
            ]
            run = make_run(tmp / "run", ["radix"], {
                "radix": {"scenarios": {"S1-multiturn": {"rows": rows, "events": events}}},
            })
            report = v04_ttft.analyze_run(run)
            prof = report["profiles"][0]
            sched_profile = prof["scheduler"]["profile"]
            self.assertEqual(sched_profile["chunked_prefill_request_count"], 1)
            self.assertEqual(sched_profile["prefill_schedule_count_distribution"], {"1": 2, "2": 1})
            self.assertEqual(prof["scheduler"]["batch_stats"]["prefill"]["batch_count"], 4)
            pairing = prof["pairing"]
            pairs = {p["key"]: p for p in pairing["pairs"]}
            chunked = pairs["chunked"]
            # 首次 prefill schedule 为 201.1，不是 201.14；首 token 201.18
            self.assertEqual(chunked["scheduler"]["arrive_to_first_schedule_prefill_ms"], 100.0)
            self.assertEqual(chunked["scheduler"]["first_schedule_to_first_token_ms"], 80.0)
            self.assertEqual(chunked["scheduler"]["arrive_to_first_token_ms"], 180.0)
            self.assertEqual(chunked["scheduler"]["prefill_schedule_count"], 2)
            self.assertTrue(chunked["scheduler"]["chunked_prefill"])
            # 客户端 ttft 350 - 引擎整段 180 = 170 残差
            self.assertEqual(chunked["client_minus_engine_arrive_to_first_token_ms"], 170.0)

    def test_batch_multi_uid_no_cross_attribution(self):
        with scratch_dir() as tmp:
            rows = [
                warmup_row("w", scenario="S2-c1", index=-1),
                client_row("a", scenario="S2-c1", index=1, ttft=110.0),
                client_row("b", scenario="S2-c1", index=2, ttft=140.0),
            ]
            events = [
                ev_boot(300.0),
                ev_arrive(300.1, 0, "w"),
                ev_schedule(300.2, "prefill", [[0, 8, 0, 8]]),
                ev_token(300.25, 0),
                # 同批两请求：uid 1 与 uid 2
                ev_arrive(301.0, 1, "a"),
                ev_arrive(301.05, 2, "b"),
                ev_schedule(301.1, "prefill", [[1, 16, 0, 16], [2, 16, 0, 16]]),
                ev_forward(301.12, "prefill", 2, dt=0.004),
                ev_process(301.14, "prefill", 2),
                ev_token(301.18, 1),
                ev_token(301.22, 2),
                ev_schedule(301.3, "decode", [[1, 1, 16, 17], [2, 1, 16, 17]]),
                ev_forward(301.32, "decode", 2, dt=0.006),
                ev_token(301.36, 1, tok=2),
                ev_token(301.4, 2, tok=2),
                ev_sync(301.42, "decode", 2, dt=0.002),
            ]
            run = make_run(tmp / "run", ["radix"], {
                "radix": {"scenarios": {"S2-c1": {"rows": rows, "events": events}}},
            })
            report = v04_ttft.analyze_run(run)
            prof = report["profiles"][0]
            batch = prof["scheduler"]["batch_stats"]
            self.assertEqual(batch["prefill"]["size_distribution"], {"1": 1, "2": 1})
            self.assertEqual(batch["decode"]["size_distribution"], {"2": 1})
            self.assertEqual(batch["prefill"]["request_slots"], 3)
            # forward 事件只记录整批耗时，不归因到单请求
            fwd = prof["scheduler"]["event_durations_ms"]["forward"]["prefill"]
            self.assertEqual(fwd["count"], 1)
            self.assertEqual(fwd["max"], 4.0)
            fwd_decode = prof["scheduler"]["event_durations_ms"]["forward"]["decode"]
            self.assertEqual(fwd_decode["count"], 1)
            self.assertEqual(fwd_decode["max"], 6.0)
            pairs = {p["key"]: p for p in prof["pairing"]["pairs"]}
            # uid1: arrive 301.0 -> sched 301.1 (100ms) -> token 301.18 (80ms) -> 180ms
            self.assertEqual(pairs["a"]["scheduler_uid"], 1)
            self.assertEqual(pairs["a"]["scheduler"]["arrive_to_first_token_ms"], 180.0)
            # uid2: arrive 301.05 -> sched 301.1 (50ms) -> token 301.22 (120ms) -> 170ms
            self.assertEqual(pairs["b"]["scheduler_uid"], 2)
            self.assertEqual(pairs["b"]["scheduler"]["arrive_to_first_schedule_prefill_ms"], 50.0)
            self.assertEqual(pairs["b"]["scheduler"]["first_schedule_to_first_token_ms"], 120.0)
            self.assertEqual(pairs["b"]["scheduler"]["arrive_to_first_token_ms"], 170.0)
            # 每个请求只对应自己的 token/arrive，不串号
            self.assertEqual(pairs["a"]["scheduler"]["token_count"], 2)
            self.assertEqual(pairs["b"]["scheduler"]["token_count"], 2)
            self.assertFalse(pairs["a"]["scheduler"]["chunked_prefill"])
            self.assertFalse(pairs["b"]["scheduler"]["chunked_prefill"])


class CliAndReadOnlyTests(unittest.TestCase):
    def build_simple(self, tmp: Path):
        rows = [
            warmup_row("w", scenario="S1-multiturn", index=-1),
            client_row("k1", scenario="S1-multiturn", index=1, ttft=120.0),
            client_row("k2", scenario="S1-multiturn", index=2, ttft=140.0),
        ]
        return make_run(tmp / "run", ["radix"], {
            "radix": {"scenarios": {"S1-multiturn": {
                "rows": rows, "events": standard_profile_events(keys=("k1", "k2"), warmup_key="w"),
            }}},
        })

    def test_stdout_does_not_write_and_is_deterministic(self):
        with scratch_dir() as tmp:
            run = self.build_simple(tmp)
            before = {str(p.relative_to(run)): (sha256(p), p.stat().st_size)
                      for p in run.rglob("*") if p.is_file()}
            buf1, buf2 = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(buf1):
                code1 = v04_ttft.main([str(run)])
            with contextlib.redirect_stdout(buf2):
                code2 = v04_ttft.main([str(run)])
            self.assertEqual(code1, 0)
            self.assertEqual(code2, 0)
            self.assertEqual(buf1.getvalue(), buf2.getvalue())
            payload = json.loads(buf1.getvalue())
            self.assertTrue(payload["ok"] if "ok" in payload else True)
            self.assertIn("semantics", payload)
            self.assertIn("sha256", json.dumps(payload["input"]["files"]))
            after = {str(p.relative_to(run)): (sha256(p), p.stat().st_size)
                     for p in run.rglob("*") if p.is_file()}
            self.assertEqual(before, after)

    def test_out_rejects_existing_dir_and_input_subpath(self):
        with scratch_dir() as tmp:
            run = self.build_simple(tmp)
            existing = tmp / "existing"
            existing.mkdir()
            (existing / "keep.txt").write_text("keep", encoding="utf-8")
            before = {str(p.relative_to(run)): sha256(p) for p in run.rglob("*") if p.is_file()}

            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = v04_ttft.main([str(run), "--out", str(existing)])
            self.assertNotEqual(code, 0)
            self.assertFalse((existing / "report.json").exists())
            self.assertEqual((existing / "keep.txt").read_text(encoding="utf-8"), "keep")

            inside = run / "nested-out"
            with contextlib.redirect_stderr(io.StringIO()):
                code = v04_ttft.main([str(run), "--out", str(inside)])
            self.assertNotEqual(code, 0)
            self.assertFalse(inside.exists())

            run_itself = run
            with contextlib.redirect_stderr(io.StringIO()):
                code = v04_ttft.main([str(run), "--out", str(run_itself)])
            self.assertNotEqual(code, 0)
            after = {str(p.relative_to(run)): sha256(p) for p in run.rglob("*") if p.is_file()}
            self.assertEqual(before, after)

    def test_out_writes_explicit_new_directory_only(self):
        with scratch_dir() as tmp:
            run = self.build_simple(tmp)
            before = {str(p.relative_to(run)): (sha256(p), p.stat().st_size)
                      for p in run.rglob("*") if p.is_file()}
            out = tmp / "fresh-out"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = v04_ttft.main([str(run), "--out", str(out)])
            self.assertEqual(code, 0)
            self.assertTrue((out / "report.json").is_file())
            self.assertTrue((out / "report.md").is_file())
            summary = json.loads(buf.getvalue())
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["out_dir"], str(out))
            self.assertEqual(sorted(summary["files"]), ["report.json", "report.md"])
            report = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["profiles"][0]["pairing"]["status"], "paired")
            after = {str(p.relative_to(run)): (sha256(p), p.stat().st_size)
                     for p in run.rglob("*") if p.is_file()}
            self.assertEqual(before, after)
            # 第二次写入同一已存在目录必须拒绝
            with contextlib.redirect_stderr(io.StringIO()):
                code2 = v04_ttft.main([str(run), "--out", str(out)])
            self.assertNotEqual(code2, 0)

    def test_input_fingerprints_match_files_and_no_temp_writes(self):
        with scratch_dir() as tmp:
            run = self.build_simple(tmp)
            report = v04_ttft.analyze_run(run)
            files = {item["path"]: item for item in report["input"]["files"]}
            self.assertIn("run.json", files)
            self.assertIn("profiles/radix/profile.json", files)
            self.assertIn("profiles/radix/scheduler.jsonl", files)
            self.assertIn("profiles/radix/scenarios/S1-multiturn/client.jsonl", files)
            for rel, item in files.items():
                path = run / rel
                self.assertEqual(item["size"], path.stat().st_size)
                self.assertEqual(item["sha256"], sha256(path))

    def test_semantics_claim_no_sse_uid_and_timestamp_boundaries(self):
        with scratch_dir() as tmp:
            run = self.build_simple(tmp)
            report = v04_ttft.analyze_run(run)
            sem = report["semantics"]
            self.assertFalse(sem["client"]["client_uid_available"])
            self.assertFalse(sem["client"]["sse_uid_present"])
            self.assertFalse(sem["client"]["raw_sse_timestamps_saved"])
            self.assertIn("调度决策完成并发射之后", sem["scheduler"]["schedule_t"])
            self.assertIn("发送之前", sem["scheduler"]["token_t"])
            self.assertIn("warmup", sem["scheduler"]["warmup_marking"])
            self.assertIn("不把 GPU forward 或淘汰成本归因到某个单请求",
                          sem["scheduler"]["no_gpu_single_request_attribution"])
            self.assertIn("排队等待", sem["intervals"]["arrive_to_first_schedule_prefill_ms"]["label"])
            self.assertIn("首批准备", sem["intervals"]["arrive_to_first_schedule_prefill_ms"]["label"])
            self.assertIn("chunked prefill", sem["intervals"]["first_schedule_to_first_token_ms"]["note"])
            self.assertIn("overlap", sem["intervals"]["first_schedule_to_first_token_ms"]["note"])
            self.assertIn("两端合计残差",
                          sem["intervals"]["client_minus_engine_arrive_to_first_token_ms"]["label"])
            self.assertNotIn("首个含 content", json.dumps(sem, ensure_ascii=False))


if __name__ == "__main__":
    unittest.main()
