"""CPU tests for P3.6. No torch, model, GPU or raw trace is needed."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import p3_3060 as p3
import p3_4_scheduler as p34
import p3_6_3060 as driver
import p3_6_trace as trace
from v02_probe import request_key


class Clock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def time(self):
        return self.now

    def sleep(self, duration):
        self.sleeps.append(duration)
        self.now += duration


def source_session(requests, *, session="anonymous", harness="test"):
    for i, r in enumerate(requests):
        r.setdefault("step", i)
        r.setdefault("turn_index", 0)
        r.setdefault("ttft_ms", 1)
        r.setdefault("step_trigger", "tool" if i else "user")
        r.setdefault("link_reason", None)
        r.setdefault("mutation", {"transition": "append"} if i else None)
        r.setdefault("tool_calls", [])
        r.setdefault("model", "test-model")
    return dict(session_id=session, harness=harness, requests=requests,
                day="2026-05-21")


def source_request(start, end, blocks, output, tools=()):
    return dict(start_ms=start, end_ms=end, block_ids=blocks,
                provider_tokens={"completion": output}, tool_calls=list(tools))


def client_row(r, clock, *, content=True):
    c0 = clock.now
    tokens = r["max_tokens"]
    clock.now += 0.005
    text = "x" if content else ""
    chunks = [{"t_ms": 3.0, "has_content": content, "text": text}]
    for i in range(1, tokens):
        clock.now += 0.01
        chunks.append({"t_ms": (clock.now - c0) * 1000,
                       "has_content": content, "text": text})
    return dict(uid=r["index"] + 10, done=True, error=None, parse_errors=0,
                ntokens=tokens, c0_perf=c0, e2e_ms=(clock.now - c0) * 1000,
                steps_delta=0, first_content_ms=3.0 if content else None, text_sha256="text",
                chunks=chunks)


class TraceTest(unittest.TestCase):
    def test_injective_safe_tokens_and_endpoint_prefix(self):
        a = trace.sample_endpoints([1, 2, 3, 10001, 10002], 2)
        b = trace.sample_endpoints([1, 2, 3, 99, 10002, 4], 2)
        self.assertEqual(a, [2, 10001, 10002])
        self.assertEqual(trace.common_prefix(a, b), 1)
        self.assertEqual(len(trace.tokens([1, 2, 3, 10001, 10002])), 24)
        self.assertLess(max(trace.tokens(a)), 30000)
        self.assertEqual(trace.tokens([10001]), trace.tokens([10001]))

    def test_equal_length_scaling_is_explicit(self):
        self.assertEqual(len(trace.tokens(list(range(8)), 2)), 32)
        self.assertEqual(len(trace.tokens(list(range(8)), 4)), 16)
        self.assertEqual(math.ceil(20 / 4) / 20, 1 / 4)
        self.assertEqual(math.ceil(16 / 8) / 16, 1 / 8)

    def test_closed_session_preserves_dependencies_and_scales_lengths(self):
        source = source_session([
            source_request(1000, 2000, [1, 2, 3, 4], 9,
                           [dict(subagent=None, result_tokens=4)]),
            source_request(7000, 8000, [1, 2, 5, 6, 7], 13),
        ])
        session = trace.prepare_session(source, time_scale=.1, wait_cap_s=60)
        self.assertEqual([r["max_tokens"] for r in session["requests"]], [3, 4])
        self.assertEqual([len(r["input_ids"]) for r in session["requests"]], [16, 24])
        self.assertEqual(session["requests"][1]["dependency_wait_ms"], 5000)
        self.assertEqual(session["requests"][1]["replay_wait_ms"], 500)
        self.assertEqual(session["requests"][1]["source_prefix_to_previous"], 8)
        self.assertEqual(session["requests"][1]["source_increment"], 16)

    def test_exclusions_are_whole_sessions(self):
        self.assertIsNone(trace.prepare_session(source_session([])))
        sub = source_session([source_request(0, 1, [1], 2,
                                            [dict(subagent={"requests": []}, result_tokens=0)])])
        self.assertIsNone(trace.prepare_session(sub))
        zero = source_session([source_request(0, 1, [1], 0)])
        self.assertIsNone(trace.prepare_session(zero))
        long = source_session([source_request(0, 1, [1], 90000)])
        self.assertIsNone(trace.prepare_session(long))

    def test_plan_roundtrip_and_digest(self):
        start = int(datetime(2026, 5, 21, tzinfo=timezone.utc).timestamp() * 1000)
        source = source_session([source_request(start, start + 1000, [1, 2], 4)])
        source.update(start_ms=source["requests"][0]["start_ms"],
                      end_ms=source["requests"][0]["end_ms"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch.object(trace, "sessions", return_value=iter([source])):
                summary = trace.build(root, root / "plan", day="2026-05-21")
            self.assertEqual(summary["requests"], 1)
            self.assertEqual(summary["input"]["max"], 8)
            loaded, sessions = trace.load_plan(root / "plan")
            self.assertEqual(loaded["sha256"], summary["sha256"])
            self.assertEqual(len(sessions), 1)
            with (root / "plan" / "sessions.jsonl").open("ab") as stream:
                stream.write(b" ")
            with self.assertRaisesRegex(ValueError, "digest"):
                trace.load_plan(root / "plan")

    def test_real_zstd_integrity_and_truncation(self):
        import zstandard
        original = trace.MANIFEST
        sessions = [dict(day="2026-05-21", marker=1)]
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            manifest = {"files": {"traces/2026-05-21.jsonl": dict(
                lines=1, sha256=trace.digest(b'{"day":"2026-05-21","marker":1}\n'))}}
            manifest_bytes = json.dumps(manifest, separators=(",", ":")).encode()
            (cache / "manifest.json").write_bytes(manifest_bytes)
            compressed = zstandard.ZstdCompressor().compress(b'{"day":"2026-05-21","marker":1}\n')
            (cache / "2026-05-21.jsonl.zst").write_bytes(compressed)
            with mock.patch.object(trace, "MANIFEST", trace.digest(manifest_bytes)):
                self.assertEqual(list(trace.sessions(cache)), sessions)
                (cache / "2026-05-21.jsonl.zst").write_bytes(compressed[:-2])
                with self.assertRaises(Exception):
                    list(trace.sessions(cache))
            trace.MANIFEST = original


class ReplayTest(unittest.TestCase):
    def test_serial_sessions_and_tool_wait(self):
        clock = Clock()
        rows = [
            dict(index=0, session=0, step=0, max_tokens=2, input_ids=[1000],
                 dependency_wait_ms=0, replay_wait_ms=0, nominal_at_ms=0),
            dict(index=1, session=0, step=1, max_tokens=1, input_ids=[1000, 1001],
                 dependency_wait_ms=100, replay_wait_ms=10, nominal_at_ms=125),
        ]
        sessions = [dict(session=0, at_ms=0, requests=rows)]
        logged = []
        result = driver.replay(sessions, lambda r: client_row(r, clock), logged.append,
                               clock=clock.time, sleep=clock.sleep)
        self.assertEqual(len(logged), 2)
        self.assertGreaterEqual(logged[1]["c0_perf"], logged[0]["response_end_perf"] + .009999)
        self.assertEqual(result["peak_submitted_sessions"], 1)
        self.assertTrue(any(abs(value - .01) < 1e-9 for value in clock.sleeps))

    def test_tool_wait_does_not_emit_an_engine_request(self):
        clock = Clock()
        import concurrent.futures
        clock_lock = threading.Lock()
        first = concurrent.futures.Future()
        second = concurrent.futures.Future()
        entered = []
        sessions = []
        for sid in range(2):
            rows = [dict(index=sid * 2 + step, session=sid, step=step, max_tokens=1,
                         input_ids=[1000 + sid * 2 + step], dependency_wait_ms=100,
                         replay_wait_ms=100, nominal_at_ms=step * 115) for step in range(2)]
            sessions.append(dict(session=sid, at_ms=0, requests=rows))
        logged = []

        def send(r):
            entered.append((r["index"], time.perf_counter()))
            if r["index"] == 0:
                first.set_result(True)
                second.result(timeout=2)
            elif r["index"] == 2:
                first.result(timeout=2)
                second.set_result(True)
            with clock_lock:
                return client_row(r, clock)

        driver.replay(sessions, send, logged.append, clock=clock.time, sleep=clock.sleep)
        self.assertEqual(len(logged), 4)
        self.assertEqual({row["session"] for row in logged}, {0, 1})
        first_starts = [t for i, t in entered if i in (0, 2)]
        self.assertLess(abs(first_starts[0] - first_starts[1]), .2)
        for session in sessions:
            a, b = [row for row in logged if row["session"] == session["session"]]
            self.assertGreaterEqual(b["c0_perf"], a["response_end_perf"] + .09)

    def test_response_shortfall_is_not_accepted(self):
        clock = Clock()
        rows = [dict(index=0, session=0, step=0, max_tokens=2, input_ids=[1000],
                     dependency_wait_ms=0, replay_wait_ms=0, nominal_at_ms=0)]
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            driver.replay([dict(session=0, at_ms=0, requests=rows)],
                          lambda r: dict(client_row(r, clock), ntokens=1, steps_delta=-2),
                          lambda row: None, clock=clock.time, sleep=clock.sleep)

    def test_global_deadline_and_dependency_wait_are_enforced(self):
        clock = Clock()
        rows = [dict(index=0, session=0, step=0, max_tokens=1, input_ids=[1000],
                     dependency_wait_ms=0, replay_wait_ms=0, nominal_at_ms=0)]
        with self.assertRaisesRegex((RuntimeError, TimeoutError), "deadline"):
            driver.replay([dict(session=0, at_ms=500, requests=rows)],
                          lambda r: client_row(r, clock), lambda row: None,
                          clock=clock.time, sleep=clock.sleep, deadline_s=.01)
        with self.assertRaisesRegex((RuntimeError, TimeoutError), "deadline"):
            driver.replay([dict(session=0, at_ms=0, requests=rows)],
                          lambda r: client_row(r, clock), lambda row: None,
                          clock=clock.time, sleep=clock.sleep, deadline_s=.001)

    def test_duplicate_request_indices_fail_before_sending(self):
        rows = [dict(index=0, session=0, step=0, max_tokens=1, input_ids=[1000],
                     dependency_wait_ms=0, replay_wait_ms=0, nominal_at_ms=0)] * 2
        with self.assertRaisesRegex(ValueError, "duplicate"):
            driver.replay([dict(session=0, at_ms=0, requests=rows)],
                          lambda r: self.fail("must not send"), lambda row: None)

    def test_original_overlap_final_ack_shortfall_is_deferred_to_scheduler(self):
        clock = Clock()
        rows = [dict(index=0, session=0, step=0, max_tokens=2, input_ids=[1000],
                     dependency_wait_ms=0, replay_wait_ms=0, nominal_at_ms=0)]
        logged = []
        driver.replay([dict(session=0, at_ms=0, requests=rows)],
                      lambda r: dict(client_row(r, clock), ntokens=1, steps_delta=-1),
                      logged.append, clock=clock.time, sleep=clock.sleep)
        self.assertEqual(logged[0]["steps_delta"], -1)

    def test_arr_observations_include_pending_schema(self):
        report = driver.error_summary([dict(error_ms=2, actual_ms=12, pending_uids=[4, 5])])
        self.assertEqual(report["count"], 1)
        self.assertEqual(report["by_decode_batch"]["2"]["p50"], 2)


class DriverTest(unittest.TestCase):
    def test_repeat_output_comparison_is_real_and_reference_is_rr512(self):
        indices = [0, 1]
        result = {i: dict(scheduler_tokens=str(i), client_text=str(i)) for i in indices}
        analyses = {
            "00_r00_R128": dict(results=result, report={}),
            "01_r00_R512": dict(results=result, report={}),
            "02_r00_ARR": dict(results=result, report={}),
        }
        summary = driver.summarize(analyses)
        self.assertTrue(summary["strict_output_pass"])
        self.assertEqual(len(summary["comparisons"]), 3)
        changed = dict(result)
        changed[1] = dict(scheduler_tokens="different", client_text=str(1))
        analyses["02_r00_ARR"] = dict(results=changed, report={})
        self.assertFalse(driver.summarize(analyses)["strict_output_pass"])
        analyses["02_r00_ARR"] = dict(results={0: result[0]}, report={})
        self.assertFalse(driver.summarize(analyses)["strict_output_pass"])
        self.assertFalse(driver.summarize({"00_r00_R128": dict(results=result, report={})})["strict_output_pass"])
        pilot = driver.summarize({"00_r00_R128": dict(results=result, report={})},
                                 allow_unpaired=True)
        self.assertIsNone(pilot["strict_output_pass"])

    def test_arr_offline_state_uses_explicit_schedule_mapping(self):
        events = [
            dict(e="arrive", uid=1, t=1),
            dict(e="schedule", t=2, phase="prefill", reqs=[[1, 128, 0, 0]],
                 p2=dict(evaluated=True, active_decode=1, pending_decode_uids=[2],
                         prefill_context_tokens=0, batch_seq=1,
                         pending_decode_batch_seq=1)),
        ]
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "scheduler.jsonl").write_text(
                "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
            result = driver.competitive_opportunities(
                folder, [], {1: dict(index=0)},
                {1: dict(reqs=[[2, 1, 20, 20]])})
        self.assertEqual(result["arr_evaluated"], 1)
        self.assertEqual(result["arr_decode_context"]["p50"], 20)

    def test_pending_decode_uses_previous_batch_not_prefill(self):
        events = [dict(e="schedule", t=1, phase="prefill", reqs=[[1, 128, 0, 0]],
                       p2=dict(evaluated=True, active_decode=1, pending_decode_uids=[2],
                               prefill_context_tokens=0, batch_seq=10,
                               pending_decode_batch_seq=9))]
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "scheduler.jsonl").write_text(json.dumps(events[0]) + "\n", encoding="utf-8")
            result = driver.competitive_opportunities(
                folder, [], {1: dict(index=0)},
                {9: dict(reqs=[[2, 1, 4096, 4096]]),
                 10: dict(reqs=[[1, 128, 0, 0]])})
        self.assertEqual(result["arr_decode_context"]["p50"], 4096)

    def test_failed_replay_does_not_wait_for_running_worker(self):
        clock = Clock()
        rows = [dict(index=0, session=0, step=0, max_tokens=1, input_ids=[1000],
                     dependency_wait_ms=0, replay_wait_ms=0, nominal_at_ms=0)]
        waits = []

        class Pool:
            def __init__(self, **kwargs):
                self.futures = []

            def submit(self, fn, session):
                future = mock.Mock()
                future.done.return_value = False
                future.cancel.return_value = True
                self.futures.append(future)
                return future

            def shutdown(self, **kwargs):
                waits.append(kwargs)

        with mock.patch.object(driver, "ThreadPoolExecutor", Pool):
            with mock.patch.object(driver, "wait", return_value=(set(), set())):
                with self.assertRaisesRegex(TimeoutError, "deadline"):
                    driver.replay([dict(session=0, at_ms=0, requests=rows)],
                                  lambda r: client_row(r, clock), lambda row: None,
                                  clock=clock.time, sleep=clock.sleep, deadline_s=.001)
        self.assertEqual(waits, [dict(wait=False, cancel_futures=True)])

    def test_groups_keep_arr_unchanged_and_fixed_budgets(self):
        items = driver.make_items(3)
        self.assertEqual([item["group"] for item in items[:5]], list(driver.GROUPS))
        self.assertEqual([item["group"] for item in items[5:10]],
                         list(driver.GROUPS[1:]) + ["R128"])
        for item in items:
            env = p3.apply_profile_env({}, item, "p3.6")
            self.assertEqual(env[p34.DECODE_PRIORITY_ENV], "false")
            self.assertEqual(env[p34.P35_ENV] if item["group"] == "ARR" else None,
                             "1" if item["group"] == "ARR" else None)
            if item["group"] == "ARR":
                self.assertEqual(item["budget"], 2048)
                self.assertEqual(env[p34.ARR_CANDIDATES_ENV], p3.ARR_CANDIDATES)
                self.assertEqual(env[p34.ARR_INIT_CYCLE_ENV], "44")
            else:
                self.assertNotIn(p34.ARR_CANDIDATES_ENV, env)
                self.assertEqual(item["budget"], int(item["group"][1:]))
        self.assertEqual(driver.group_config()["ARR"],
                         p3.profile_group_config("p3.5")["D"])

    def test_content_gap_definition_uses_chunks_not_tokens(self):
        row = dict(chunks=[dict(t_ms=1, has_content=True),
                           dict(t_ms=51, has_content=True)])
        count, gaps = driver.p2_analyze._content_gaps(row)
        self.assertEqual(count, 2)
        self.assertEqual(gaps[0]["gap_ms"], 50)


if __name__ == "__main__":
    unittest.main()
