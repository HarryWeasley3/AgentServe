"""Offline integration tests for P3.6's real scheduler/stream analyzer.

The JSONL records have the production probe schema, including warmup batches,
but no model, tokenizer, CUDA runtime, GPU, HTTP service or ARR run is used.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import p3_6_3060 as driver
from v02_probe import request_key


# Fields emitted by P34ObservationMixin after a successful CUDA Event query.
# In particular, identity and ordered request_uids are needed for every batch,
# including warmups that are absent from stream.jsonl.
GPU_FIELDS = {
    "e", "t", "batch_seq", "phase", "is_prefill", "p1_skip",
    "request_uids", "token_uids", "tokens", "batch_size", "context_tokens",
    "cpu_start_perf", "cpu_end_perf", "cpu_ms", "forward_returned_perf",
    "poll_attempts", "query_status", "cuda_error", "gpu_ms",
    "poll_observed_perf", "repeat_id",
}


def _request(index, session, step, input_len, output_len, wait_ms=0.0):
    # Session-local chains make the specified second-turn prefix hits real in
    # the input data rather than just unmatched claims in match events.
    first_token = 1000 if session == 0 else 2000
    previous_len = 0 if step == 0 else 100 if session == 0 else 128
    token_ids = list(range(first_token, first_token + previous_len))
    token_ids.extend(range(first_token + 500, first_token + 500 + input_len - previous_len))
    return dict(
        index=index, session=session, step=step, input_ids=token_ids,
        max_tokens=output_len, replay_wait_ms=wait_ms,
        nominal_at_ms=0.0,
    )


def _sessions():
    return [
        dict(session=0, at_ms=0.0, requests=[
            _request(0, 0, 0, 100, 4),
            _request(1, 0, 1, 140, 3, 390.0),
        ]),
        dict(session=1, at_ms=40.0, requests=[
            _request(2, 1, 0, 136, 4),
            _request(3, 1, 1, 136, 3, 480.0),
        ]),
    ]


def _stream_rows():
    specs = [
        # uid, c0, e2e ms, content chunk times (ms), text hash
        (0, 100.000, 360.0, [13.0, 220.0, 250.0, 340.0], "text-0"),
        (2, 100.040, 380.0, [213.0, 250.0, 300.0, 360.0], "text-2"),
        (1, 100.750, 200.0, [23.0, 110.0, 140.0, 170.0], "text-1"),
        (3, 100.900, 130.0, [13.0, 50.0, 80.0], "text-3"),
    ]
    rows = []
    for uid, c0, e2e_ms, chunk_times, text_hash in specs:
        step = uid % 2
        wait_ms = 390.0 if uid == 1 else 480.0 if uid == 3 else 0.0
        row = dict(
            uid=uid, index=uid, session=0 if uid < 2 else 1,
            step=step, done=True, error=None, parse_errors=0,
            steps_delta=0, c0_perf=c0, e2e_ms=e2e_ms,
            response_end_perf=c0 + e2e_ms / 1000.0,
            first_content_ms=chunk_times[0], text_sha256=text_hash,
            nominal_at_perf=c0, ready_at_perf=c0,
            session_admitted_perf=c0, client_admission_ms=0.0,
            dependency_wait_ms=wait_ms, replay_wait_ms=wait_ms,
            chunks=[dict(t_ms=t, has_content=True, text="x")
                    for t in chunk_times],
        )
        rows.append(row)
    return rows


def _events(sessions):
    events = []
    prefer_decode = False
    source = {r["index"]: r for s in sessions for r in s["requests"]}
    source.update({
        900: dict(input_ids=[9000, 9001]),
        901: dict(input_ids=list(range(9100, 9116))),
    })

    def emit(kind, t, **fields):
        events.append(dict(e=kind, t=t, **fields))

    def arrive(uid, t, ids, output_len):
        emit("arrive", t, uid=uid, key=request_key(ids), input_len=len(ids),
             max_tokens=output_len, queued=0, decoding=0)
        emit("match", t + 0.001, uid=uid, input_len=len(ids),
             matched=100 if uid == 1 else 128 if uid == 3 else 0, dt=0.0001)

    def batch(seq, phase, t, reqs, generated=(), decoding=0):
        nonlocal prefer_decode
        # A Prefill is chunked only when another input chunk remains. An exact
        # budget-length Prefill still produces the first token; see PrefillAdder.
        skipped = phase == "prefill" and all(
            r[2] + r[1] < len(source[r[0]]["input_ids"]) for r in reqs)
        emit("schedule", t, phase=phase, n=len(reqs), dt=0.0002,
             queued=0, decoding=decoding, p1_skip=skipped,
             p1_skip_head=skipped, reqs=reqs,
             p2=dict(policy="round_robin", prefer_decode_before=prefer_decode,
                     prefer_decode_after=phase == "prefill", decision=phase,
                     policy_ms=0.1, batch_seq=seq,
                     decision_start_perf=t - 0.0002, decision_end_perf=t,
                     decision_schedule_ms=0.2))
        prefer_decode = phase == "prefill"
        emit("forward", t + 0.0001, phase=phase, n=len(reqs), dt=0.001,
             p1_skip=skipped)
        is_prefill = phase == "prefill"
        emit(
            "p34_gpu", t + 0.002, batch_seq=seq, phase=phase,
            is_prefill=is_prefill, p1_skip=skipped,
            request_uids=[r[0] for r in reqs],
            token_uids=[r[0] for r in reqs] if not skipped else [],
            tokens=sum(r[1] for r in reqs) if is_prefill else 0,
            batch_size=len(reqs),
            context_tokens=max((r[2] if is_prefill else r[3] for r in reqs), default=0),
            cpu_start_perf=t + 0.0001, cpu_end_perf=t + 0.0011, cpu_ms=1.0,
            forward_returned_perf=t + 0.0012, poll_attempts=1,
            query_status="ready", cuda_error=None, gpu_ms=0.8,
            poll_observed_perf=t + 0.002, repeat_id="0",
        )
        emit("process", t + 0.0021, phase=phase, n=len(reqs),
             p1_skip=skipped)
        for uid, token, finished in generated:
            emit("token", t + 0.003, uid=uid, tok=token, finished=finished)

    def cache(uid, t, matched, device_len, finished, evictable, protected, free):
        emit("cache", t, uid=uid, matched=matched, device_len=device_len,
             finished=finished, evictable=evictable, protected=protected,
             total=evictable + protected, free_pages=free)

    # Two base warmup requests each have a Prefill and Decode batch. Their UIDs
    # are deliberately outside stream.jsonl, but their batch IDs are not exempt.
    for uid, ids, t, seq in ((900, [9000, 9001], 1.0, 1),
                             (901, list(range(9100, 9116)), 1.1, 3)):
        arrive(uid, t, ids, 2)
        batch(seq, "prefill", t + 0.01, [[uid, len(ids), 0, 0]],
              [(uid, 9800 + uid, 0)])
        batch(seq + 1, "decode", t + 0.02, [[uid, 1, len(ids), len(ids)]],
              [(uid, 9900 + uid, 1)])
        cache(uid, t + 0.03, 0, len(ids), 1,
              2 if uid == 900 else 18, 0,
              4094 if uid == 900 else 4078)

    for uid, t in ((0, 100.001), (2, 100.041), (1, 100.751), (3, 100.901)):
        r = source[uid]
        arrive(uid, t, r["input_ids"], r["max_tokens"])

    # R128 is the real configured limit. UID 2's 136-token cold input needs
    # 128 + 8; UID 3's 136-token input has a genuine 128-token prefix hit.
    batch(5, "prefill", 100.010, [[0, 100, 0, 0]], [(0, 3000, 0)])
    cache(0, 100.014, 0, 100, 0, 18, 100, 3978)
    batch(6, "decode", 100.107, [[0, 1, 101, 101]], [(0, 3001, 0)])
    batch(7, "prefill", 100.150, [[2, 128, 0, 0]], decoding=1)
    cache(2, 100.154, 0, 128, 0, 18, 228, 3850)
    batch(8, "decode", 100.157, [[0, 1, 102, 102]], [(0, 3002, 0)], decoding=1)
    batch(9, "prefill", 100.210, [[2, 8, 128, 128]], [(2, 4000, 0)], decoding=1)
    cache(2, 100.214, 0, 136, 0, 18, 238, 3840)
    batch(10, "decode", 100.247, [[2, 1, 137, 137]], [(2, 4001, 0)], decoding=2)
    batch(11, "decode", 100.297, [[2, 1, 138, 138]], [(2, 4002, 0)], decoding=2)
    batch(12, "decode", 100.357, [[0, 1, 103, 103], [2, 1, 139, 139]],
          [(0, 3004, 1), (2, 4003, 1)], decoding=2)
    cache(0, 100.361, 0, 104, 1, 123, 140, 3833)
    cache(2, 100.362, 0, 140, 1, 263, 0, 3833)

    batch(13, "prefill", 100.760, [[1, 40, 100, 100]], [(1, 3006, 0)])
    cache(1, 100.764, 100, 140, 0, 263, 140, 3693)
    batch(14, "decode", 100.857, [[1, 1, 141, 141]], [(1, 3007, 0)])
    batch(15, "prefill", 100.910, [[3, 8, 128, 128]], [(3, 4004, 0)], decoding=1)
    cache(3, 100.914, 128, 136, 0, 399, 136, 3561)
    batch(16, "decode", 100.947, [[1, 1, 142, 142], [3, 1, 137, 137]],
          [(1, 3008, 1), (3, 4005, 0)], decoding=2)
    cache(1, 100.951, 100, 143, 1, 542, 137, 3417)
    batch(17, "decode", 100.977, [[3, 1, 138, 138]], [(3, 4006, 1)])
    cache(3, 101.031, 128, 138, 1, 679, 0, 3417)
    return sorted(events, key=lambda event: event["t"])


def _write_fixture(root):
    folder = root / "run"
    folder.mkdir()
    sessions = _sessions()
    run = dict(
        _ok=True, cleanup=dict(released=True),
        item=dict(group="R128", policy="round_robin", budget=128, slo_ms=50.0,
                  trace=dict(config=dict(max_active=2, num_pages=4096, max_seq_len=512))),
        boot=dict(scheduler_policy="round_robin", p1_mode="skip_output", p35=None,
                  decode_priority="false", max_running_req=2,
                  max_extend_tokens=128, num_pages=4096, page_size=1, max_seq_len=512),
        server_config=dict(max_running_requests=2, num_pages=4096,
                           max_seq_len_override=512),
        log_facts=dict(cuda_errors=[]),
        gpu_summary=dict(samples=1, error_rows=0, monitor_error_rows=0),
        trace_window=dict(wall_s=4.0),
    )
    (folder / "run.json").write_text(json.dumps(run), encoding="utf-8")
    with (folder / "stream.jsonl").open("w", encoding="utf-8") as stream:
        for row in _stream_rows():
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    events = _events(sessions)
    planned = {r["index"]: r for s in sessions for r in s["requests"]}
    for uid, r in planned.items():
        arrived = [e for e in events if e["e"] == "arrive" and e["uid"] == uid]
        matched = [e for e in events if e["e"] == "match" and e["uid"] == uid]
        output = [e for e in events if e["e"] == "token" and e["uid"] == uid]
        prefill = [e["reqs"][0] for e in events if e["e"] == "schedule"
                   and e.get("reqs") and e["phase"] == "prefill" and e["reqs"][0][0] == uid]
        if not (len(arrived) == len(matched) == 1 and len(output) == r["max_tokens"]
                and sum(item[1] for item in prefill) + matched[0]["matched"] == len(r["input_ids"])
                and all(b[2] == a[2] + a[1] for a, b in zip(prefill, prefill[1:]))):
            raise AssertionError(f"inconsistent synthetic request uid={uid}")
    with (folder / "scheduler.jsonl").open("w", encoding="utf-8") as stream:
        for event in events:
            stream.write(json.dumps(event, separators=(",", ":")) + "\n")
    return folder, sessions, events


class AnalyzeIntegrationTest(unittest.TestCase):
    def test_complete_run_conservation_waiting_counts_cache_and_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, sessions, events = _write_fixture(Path(tmp))
            gpu = {e["batch_seq"]: e for e in events if e["e"] == "p34_gpu"}
            schedules = {e["p2"]["batch_seq"]: e for e in events
                         if e["e"] == "schedule" and e.get("reqs")}
            self.assertEqual(set(gpu), set(range(1, 18)))
            gpu_events = [e for e in events if e["e"] == "p34_gpu"]
            self.assertEqual([e["t"] for e in gpu_events],
                             sorted(e["t"] for e in gpu_events))
            for seq, event in gpu.items():
                self.assertEqual(GPU_FIELDS - event.keys(), set())
                self.assertEqual(event["request_uids"],
                                 [r[0] for r in schedules[seq]["reqs"]])
            for uid in {r[0] for event in schedules.values() for r in event["reqs"]}:
                emitted = sorted(e["t"] for e in events if e["e"] == "token"
                                 and e["uid"] == uid)
                observed = sorted(e["poll_observed_perf"] for e in gpu_events
                                  if uid in e["token_uids"])
                self.assertEqual(len(emitted), len(observed))
                self.assertTrue(all(t >= ready for t, ready in zip(emitted, observed)))
            rr_schedule = [schedules[seq] for seq in sorted(schedules)]
            for previous, current in zip(rr_schedule, rr_schedule[1:]):
                self.assertEqual(current["p2"]["prefer_decode_before"],
                                 previous["p2"]["prefer_decode_after"])
                self.assertEqual(current["p2"]["prefer_decode_after"],
                                 current["phase"] == "prefill")
            # A real Prefill exceeds 128, and seq=7 runs while Decode is active.
            self.assertEqual(schedules[7]["reqs"][0][1], 128)
            self.assertEqual(schedules[7]["decoding"], 1)
            self.assertTrue(gpu[7]["p1_skip"])
            self.assertEqual(gpu[7]["token_uids"], [])
            self.assertEqual(schedules[9]["reqs"][0][2:], [128, 128])
            self.assertEqual(schedules[10]["decoding"], 2)
            self.assertEqual(schedules[12]["decoding"], 2)
            self.assertEqual(schedules[9]["reqs"][0][1], 8)
            self.assertEqual(schedules[9]["decoding"], 1)
            self.assertTrue(all(gpu[seq]["request_uids"] == [900 + (seq - 1) // 2]
                                for seq in range(1, 5)))

            result = driver.analyze(folder, sessions)
            report = result["report"]
            requests = {r["uid"]: r for r in result["requests"]}
            self.assertEqual((report["requests"], report["sessions"]), (4, 2))
            self.assertEqual([requests[u]["new_tokens"] for u in range(4)],
                             [100, 40, 136, 8])
            self.assertEqual([requests[u]["matched"] for u in range(4)],
                             [0, 100, 0, 128])
            self.assertEqual([requests[u]["chunks"] for u in range(4)], [1, 1, 2, 1])
            self.assertEqual([r["tokens"] for r in requests[2]["prefill_chunks"]], [128, 8])
            self.assertAlmostEqual(report["matched_fraction"], 228 / 508)
            # Warmup Decode batches do not enter the formal distribution.
            self.assertEqual(dict(report["decode_batches"]), {1: 6, 2: 2})
            self.assertEqual(report["aggregate_output_tps"], 14 / 4.0)
            self.assertEqual(report["slo_eligible"], 4)
            self.assertEqual(report["passed"], 1)
            self.assertEqual(report["request_pass_rate"], 0.25)
            self.assertEqual(report["request_goodput"], 3 / 4.0)
            self.assertEqual(report["token_goodput"], 9 / 4.0)
            self.assertEqual(report["violations"], 5)
            self.assertEqual(report["content_eligible"], 4)
            self.assertEqual(report["content_passed"], 1)
            self.assertEqual(report["no_content"], 0)
            self.assertAlmostEqual(report["cache_occupancy"]["max"], 679 / 4096)
            self.assertEqual(report["cache_occupancy"]["min"], 2 / 4096)
            self.assertEqual(report["evictions"], 0)
            self.assertEqual((events[-1]["protected"], events[-1]["evictable"],
                              events[-1]["total"]), (0, 679, 679))
            self.assertEqual(report["competitive_prefill_opportunities"]["observed_chunks"],
                             {"128": 1, "256": 0, "512": 0, "1024": 0})
            self.assertEqual(report["competitive_prefill_opportunities"]
                             ["chunks_with_other_unfinished"],
                             {"128": 1, "256": 0, "512": 0, "1024": 0})
            self.assertAlmostEqual(report["service_busy_s"], 0.70)
            self.assertAlmostEqual(report["sum_request_e2e_s"], 1.07)
            self.assertEqual((folder / "metrics.json").is_file(), True)
            self.assertEqual((folder / "hashes.json").is_file(), True)
            self.assertEqual(len((folder / "requests.jsonl").read_text(
                encoding="utf-8").splitlines()), 4)

    def test_bad_jsonl_fails_for_scheduler_and_stream(self):
        for name in ("scheduler.jsonl", "stream.jsonl"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                folder, sessions, _ = _write_fixture(Path(tmp))
                with (folder / name).open("a", encoding="utf-8") as stream:
                    stream.write("{broken-json\n")
                with self.assertRaises(ValueError):
                    driver.analyze(folder, sessions)

    def test_serial_tool_wait_is_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, sessions, _ = _write_fixture(Path(tmp))
            rows = [json.loads(line) for line in
                    (folder / "stream.jsonl").read_text(encoding="utf-8").splitlines()]
            row = next(row for row in rows if row["uid"] == 1)
            previous = next(row for row in rows if row["uid"] == 0)
            row["c0_perf"] = previous["response_end_perf"] + 0.020
            (folder / "stream.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not serial"):
                driver.analyze(folder, sessions)

    def test_gpu_and_schedule_uid_order_must_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, sessions, _ = _write_fixture(Path(tmp))
            events = [json.loads(line) for line in
                      (folder / "scheduler.jsonl").read_text(encoding="utf-8").splitlines()]
            event = next(e for e in events if e["e"] == "p34_gpu" and e["batch_seq"] == 12)
            event["request_uids"].reverse()
            (folder / "scheduler.jsonl").write_text(
                "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "GPU and scheduled batch differ"):
                driver.analyze(folder, sessions)

    def test_uid_chunk_conservation_is_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, sessions, _ = _write_fixture(Path(tmp))
            events = [json.loads(line) for line in
                      (folder / "scheduler.jsonl").read_text(encoding="utf-8").splitlines()]
            event = next(e for e in events if e["e"] == "schedule"
                         and e["p2"]["batch_seq"] == 9)
            event["reqs"][0][1] = 7
            gpu_event = next(e for e in events if e["e"] == "p34_gpu"
                             and e["batch_seq"] == 9)
            gpu_event.update(tokens=7)
            # Keep GPU identity and cache accounting intact; only the request's
            # claimed input coverage becomes invalid.
            (folder / "scheduler.jsonl").write_text(
                "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "prefix mismatch uid=2"):
                driver.analyze(folder, sessions)

    def test_final_cache_state_is_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, sessions, _ = _write_fixture(Path(tmp))
            lines = [line for line in
                     (folder / "scheduler.jsonl").read_text(encoding="utf-8").splitlines()
                     if json.loads(line)["e"] != "cache"]
            (folder / "scheduler.jsonl").write_text(
                "\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cache"):
                driver.analyze(folder, sessions)

    def test_plan_and_service_resource_config_must_match(self):
        for plan_key in ("max_active", "num_pages", "max_seq_len"):
            with self.subTest(plan_key=plan_key), tempfile.TemporaryDirectory() as tmp:
                folder, sessions, _ = _write_fixture(Path(tmp))
                run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
                run["item"]["trace"]["config"][plan_key] += 1
                (folder / "run.json").write_text(json.dumps(run), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "configuration"):
                    driver.analyze(folder, sessions)


if __name__ == "__main__":
    unittest.main()
