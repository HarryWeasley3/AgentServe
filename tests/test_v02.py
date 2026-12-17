"""V0.2 CPU 单元测试：Windows 开发机无 torch/CUDA 也能完整运行。

覆盖探针包装的语义保持、JSONL 记录、SSE 客户端解析与计时（本地 stub 服务）、
分析脚本的指标合并，以及实验配置与命令行的一致性。真正的引擎侧探针需要
GPU 环境，由服务器上的冒烟结果验证，不在这里伪造。
"""

from __future__ import annotations

import hashlib
import http.server
import json
import math
import shutil
import socket
import sys
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

# 沙箱下向已存在的目录写文件会被拒绝，但工作区根目录下新建的目录可写，
# 因此测试数据统一放到根目录的临时目录里。
SCRATCH = ROOT / ".v02-test-tmp"


@contextmanager
def scratch_dir():
    SCRATCH.mkdir(exist_ok=True)
    path = Path(tempfile.mkdtemp(dir=str(SCRATCH), prefix="t-"))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


import v02_analyze  # noqa: E402
import v02_bench  # noqa: E402
import v02_probe  # noqa: E402


class FakeSamplingParams:
    def __init__(self, max_tokens: int) -> None:
        self.max_tokens = max_tokens


class FakeMessage:
    def __init__(self, uid: int, length: int) -> None:
        self.uid = uid
        self.input_ids = list(range(length))
        self.sampling_params = FakeSamplingParams(max_tokens=8)


class FakeReq:
    def __init__(self, uid: int, cached_len: int = 0, device_len: int = 4) -> None:
        self.uid = uid
        self.cached_len = cached_len
        self.device_len = device_len

    @property
    def input_len(self) -> int:
        return self.device_len

    @property
    def extend_len(self) -> int:
        return self.device_len - self.cached_len


class FakeBatch:
    def __init__(self, reqs: list, phase: str) -> None:
        self.reqs = reqs
        self.phase = phase


class FakeForwardInput:
    def __init__(self, batch: FakeBatch) -> None:
        self.batch = batch


class FakePrefillManager:
    def __init__(self) -> None:
        self.pending_list: list = []

    def add_one_req(self, msg) -> str:
        self.pending_list.append(msg)
        return "added"

    def schedule_next_batch(self, budget):
        return None


class FakeDecodeManager:
    def __init__(self) -> None:
        self.running_reqs = set()


class FakePrefixCache:
    class Info:
        evictable_size = 10
        protected_size = 20
        total_size = 30

    size_info = Info()


class FakeCacheManager:
    def __init__(self) -> None:
        self.free_slots = list(range(16))
        self.prefix_cache = FakePrefixCache()
        self.calls: list[str] = []

    def cache_req(self, req, *, finished):
        self.calls.append(f"cache:{req.uid}:{finished}")
        return None

    def match_req(self, req):
        self.calls.append(f"match:{req.uid}")
        result = type("Match", (), {})()
        result.cuda_handle = type("Handle", (), {"cached_len": 3})()
        return result

    def allocate_paged(self, reqs):
        self.calls.append(f"alloc:{len(reqs)}")
        return None

    def _allocate(self, needed_pages):
        self.calls.append(f"internal_alloc:{needed_pages}")
        return None


class FakeScheduler:
    def __init__(self) -> None:
        self.prefill_manager = FakePrefillManager()
        self.decode_manager = FakeDecodeManager()
        self.cache_manager = FakeCacheManager()
        self.events: list[dict] = []
        self.forward_calls = 0
        self.schedule_calls = 0
        self.process_calls = 0
        self.reply_calls = 0
        self.receive_calls = 0

    def receive_msg(self, blocking: bool = False):
        self.receive_calls += 1
        return []

    def _schedule_next_batch(self, *args, **kwargs):
        self.schedule_calls += 1
        if self.schedule_calls == 1:
            return FakeForwardInput(FakeBatch([FakeReq(7)], phase="prefill"))
        return None

    def _forward(self, forward_input):
        self.forward_calls += 1
        return {"ok": True}

    def _process_last_data(self, last_data):
        self.process_calls += 1
        if last_data is None:
            return None
        self.send_result([type("Reply", (), {"uid": 7, "next_token": 5, "finished": False})()])
        return None

    def send_result(self, reply):
        self.reply_calls += 1
        return None


class RecorderTests(unittest.TestCase):
    def test_request_key_is_stable_and_order_sensitive(self):
        first = v02_probe.request_key([1, 2, 3])
        self.assertEqual(first, v02_probe.request_key([1, 2, 3]))
        self.assertNotEqual(first, v02_probe.request_key([3, 2, 1]))
        self.assertEqual(len(first), 16)

    def test_request_key_accepts_objects_with_tolist(self):
        class Tensorish:
            def tolist(self):
                return [11, 12]

        self.assertEqual(v02_probe.request_key(Tensorish()), v02_probe.request_key([11, 12]))

    def test_recorder_writes_jsonl(self):
        with scratch_dir() as tmp:
            path = Path(tmp) / "events.jsonl"
            recorder = v02_probe.Recorder(str(path))
            recorder.emit("boot", num_pages=7)
            recorder.emit("token", uid=1, tok=2)
            recorder.close()
            lines = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([line["e"] for line in lines], ["boot", "token"])
            self.assertTrue(all("t" in line for line in lines))
            self.assertEqual(lines[0]["num_pages"], 7)

    def test_write_ready_is_atomic(self):
        with scratch_dir() as tmp:
            path = Path(tmp) / "ready"
            v02_probe.write_ready(str(path), pid=1)
            data = json.loads(path.read_text())
            self.assertEqual(data["pid"], 1)
            self.assertFalse((Path(tmp) / "ready.tmp").exists())


class ProbeInstallTests(unittest.TestCase):
    def test_wrappers_preserve_calls_and_emit_events(self):
        scheduler = FakeScheduler()
        events: list[dict] = []
        v02_probe.install(scheduler, lambda event, **fields: events.append({"e": event, **fields}))
        msg = FakeMessage(uid=7, length=4)
        self.assertEqual(scheduler.prefill_manager.add_one_req(msg), "added")
        self.assertEqual(len(scheduler.prefill_manager.pending_list), 1)

        scheduler.receive_msg(blocking=True)
        forward_input = scheduler._schedule_next_batch()
        self.assertIsNotNone(forward_input)
        self.assertEqual(forward_input.batch.phase, "prefill")
        scheduler._forward(forward_input)
        scheduler._process_last_data((forward_input, "data"))
        scheduler.cache_manager.match_req(FakeReq(7))
        scheduler.cache_manager.allocate_paged([FakeReq(7)])
        scheduler.cache_manager.cache_req(FakeReq(7), finished=False)
        scheduler.cache_manager._allocate(8)
        scheduler.cache_manager._allocate(99)

        kinds = [event["e"] for event in events]
        for kind in ("arrive", "idle", "schedule", "forward", "process", "token", "sync",
                     "match", "alloc", "cache", "evict"):
            self.assertIn(kind, kinds, kind)
        arrive = next(event for event in events if event["e"] == "arrive")
        self.assertEqual(arrive["uid"], 7)
        self.assertEqual(arrive["key"], v02_probe.request_key(list(range(4))))
        schedule = next(event for event in events if event["e"] == "schedule")
        self.assertEqual(schedule["reqs"][0][0], 7)
        self.assertEqual(scheduler.forward_calls, 1)
        self.assertEqual(scheduler.process_calls, 1)
        self.assertEqual(scheduler.reply_calls, 1)
        self.assertIn("cache:7:False", scheduler.cache_manager.calls)

    def test_evict_only_recorded_when_needed_exceeds_free(self):
        scheduler = FakeScheduler()
        events: list[dict] = []
        v02_probe.install(scheduler, lambda event, **fields: events.append({"e": event, **fields}))
        scheduler.cache_manager._allocate(3)
        self.assertNotIn("evict", [event["e"] for event in events])
        scheduler.cache_manager._allocate(99)
        self.assertIn("evict", [event["e"] for event in events])


class StubChatServer(http.server.ThreadingHTTPServer):
    daemon_threads = True


class StubChatHandler(http.server.BaseHTTPRequestHandler):
    tokens = 4
    fail_at = None
    calls: list[float] = []

    def log_message(self, *args):  # 关闭测试输出噪声
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        StubChatHandler.calls.append(time.time())
        index = len(StubChatHandler.calls)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if StubChatHandler.fail_at is not None and index == StubChatHandler.fail_at:
            body = b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
            self.wfile.write(("%x\r\n" % len(body)).encode() + body + b"\r\n")
            body = b"data: [DONE]\n\n"
            self.wfile.write(("%x\r\n" % len(body)).encode() + body + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            return
        # 真实服务把 role 与第一个 token 合并在同一个 chunk 里；这里照此构造。
        first = {"choices": [{"delta": {"role": "assistant", "content": "t0 "}}]}
        self._chunk(("data: " + json.dumps(first) + "\n\n").encode())
        for token in range(1, StubChatHandler.tokens):
            chunk = {"choices": [{"delta": {"content": f"t{token} "}}]}
            self._chunk(("data: " + json.dumps(chunk) + "\n\n").encode())
            time.sleep(0.01)
        end = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
        self._chunk(("data: " + json.dumps(end) + "\n\n").encode())
        self._chunk(b"data: [DONE]\n\n")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _chunk(self, body: bytes) -> None:
        self.wfile.write(("%x\r\n" % len(body)).encode() + body + b"\r\n")
        self.wfile.flush()


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "|".join(message["content"] for message in messages)

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(int(value)) for value in ids)

    def encode(self, text, return_tensors=None):
        ids = [ord(char) for char in text] or [0]
        if return_tensors == "pt":
            class Tensor:
                def view(self, *shape):
                    return self

                def tolist(self):
                    return ids

            return Tensor()
        return ids


class ClientParsingTests(unittest.TestCase):
    def setUp(self):
        StubChatHandler.calls.clear()
        StubChatHandler.tokens = 4
        StubChatHandler.fail_at = None
        self.server = StubChatServer(("127.0.0.1", 0), StubChatHandler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_chat_counts_tokens_and_measures(self):
        client = v02_bench.ChatClient("127.0.0.1", self.port, "m", FakeTokenizer(), 30)
        row = client.chat([{"role": "user", "content": "abc"}], max_tokens=4)
        self.assertEqual(row["ntokens"], 4)
        self.assertIsNone(row.get("error"))
        self.assertGreaterEqual(row["ttft_ms"], 0)
        self.assertGreaterEqual(row["e2e_ms"], row["ttft_ms"])
        self.assertEqual(row["input_len"], len(client.ids([{"role": "user", "content": "abc"}])))

    def test_chat_reports_token_count_mismatch(self):
        StubChatHandler.tokens = 2
        client = v02_bench.ChatClient("127.0.0.1", self.port, "m", FakeTokenizer(), 30)
        row = client.chat([{"role": "user", "content": "abc"}], max_tokens=4)
        self.assertIn("token 步数不符", row["error"])

    def test_pool_runs_requests_concurrently(self):
        StubChatHandler.tokens = 2
        client = v02_bench.ChatClient("127.0.0.1", self.port, "m", FakeTokenizer(), 30)
        items = [(index, [{"role": "user", "content": f"q{index}"}]) for index in range(4)]
        rows = v02_bench._run_pool(lambda item: client.chat(item[1], max_tokens=2), items, 2)
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(row["ntokens"] == 2 for row in rows))
        self.assertEqual(len(StubChatHandler.calls), 4)


class ScenarioTests(unittest.TestCase):
    def test_multiturn_builds_history_and_stops_on_error(self):
        class Client:
            def __init__(self) -> None:
                self.tokenizer = FakeTokenizer()
                self.calls: list[list[dict]] = []
                self.fail = False

            def chat(self, messages, max_tokens):
                self.calls.append([dict(item) for item in messages])
                if self.fail:
                    return {"error": "boom", "index": len(self.calls)}
                return {"key": "k", "input_len": 1, "max_tokens": max_tokens,
                        "ntokens": 1, "ttft_ms": 1.0, "text": "reply"}

        client = Client()
        spec = {"seed": 1, "turns": 3, "context_tokens": 4, "turn_tokens": 2,
                "max_tokens": 8}
        rows: list[dict] = []
        v02_bench.scenario_multiturn(client, spec, rows.append)
        self.assertEqual(len(rows), 3)
        self.assertEqual(len(client.calls[1]), 3)  # user1, assistant1, user2
        self.assertEqual(client.calls[1][1]["content"], "reply")

        client.fail = True
        rows.clear()
        client.calls.clear()
        v02_bench.scenario_multiturn(client, spec, rows.append)
        self.assertEqual(len(rows), 1)

    def test_concurrent_preserves_request_order(self):
        class Client:
            tokenizer = FakeTokenizer()

            def chat(self, messages, max_tokens):
                return {"key": "k", "input_len": 1, "max_tokens": max_tokens,
                        "ntokens": max_tokens, "ttft_ms": 1.0}

        rows: list[dict] = []
        spec = {"seed": 1, "requests": 5, "concurrency": 2, "context_tokens": 3,
                "max_tokens": 2}
        v02_bench.scenario_concurrent(Client(), spec, rows.append)
        self.assertEqual([row["index"] for row in rows], list(range(5)))

    def test_openloop_starts_background_and_staggered_arrivals(self):
        class Client:
            tokenizer = FakeTokenizer()

            def chat(self, messages, max_tokens):
                return {"key": "k", "input_len": len(messages), "max_tokens": max_tokens,
                        "ntokens": max_tokens, "ttft_ms": 1.0, "tpot_ms": 2.0}

        rows: list[dict] = []
        spec = {"seed": 2, "arrivals": 3, "interval_s": 0.0, "short_input": 3,
                "short_output": 2, "background": 2, "background_input": 4,
                "background_output": 5}
        v02_bench.scenario_openloop(Client(), spec, rows.append)
        self.assertEqual(len(rows), 5)
        streams = sorted({row["stream"] for row in rows})
        self.assertEqual(streams, ["arrival", "background"])
        arrival_indexes = sorted(row["index"] for row in rows if row["stream"] == "arrival")
        self.assertEqual(arrival_indexes, [1, 2, 3])
        background = [row for row in rows if row["stream"] == "background"]
        self.assertEqual(len(background), 2)
        self.assertTrue(all(row["index"] < 0 for row in background))


class AnalyzeTests(unittest.TestCase):
    def _write_jsonl(self, path: Path, records: list[dict]) -> None:
        path.write_text("".join(json.dumps(record) + "\n" for record in records),
                        encoding="utf-8")

    def _build_profile(self, out: Path, profile: str, matched: int, ttft: float,
                       post_idle: tuple[float, float] | None = None,
                       extra_tokens: int = 0,
                       with_warmup: bool = False,
                       measure_wall_s: float | None = None) -> None:
        pdir = out / "profiles" / profile
        sdir = pdir / "scenarios" / "S1"
        sdir.mkdir(parents=True)
        ids = [1, 2, 3, 4]
        key = v02_probe.request_key(ids)
        events = [
            {"e": "boot", "t": 0.0, "num_pages": 8, "page_size": 1, "max_seq_len": 256,
             "max_running_req": 1, "cache_type": "radix", "kv_pool_mib": 1.0,
             "kv_bytes_per_token": 112},
            {"e": "arrive", "t": 1.0, "uid": 0, "key": key, "input_len": len(ids),
             "max_tokens": 4},
            {"e": "idle", "t": 0.5, "dt": 0.5, "msgs": 1},
            {"e": "schedule", "t": 1.1, "phase": "prefill", "n": 1, "dt": 0.001,
             "reqs": [[0, 4, 0, 4]], "queued": 0, "decoding": 0},
            {"e": "forward", "t": 1.2, "phase": "prefill", "n": 1, "dt": 0.05},
            {"e": "match", "t": 1.05, "uid": 0, "matched": matched, "dt": 0.0005},
            {"e": "cache", "t": 1.3, "uid": 0, "matched": matched, "device_len": 4,
             "finished": 0, "evictable": 4, "protected": 0, "total": 4, "free_pages": 4},
            {"e": "process", "t": 1.3, "phase": "prefill", "n": 1},
            {"e": "token", "t": 1.4, "uid": 0, "tok": 9, "finished": 0},
            {"e": "token", "t": 1.5, "uid": 0, "tok": 10, "finished": 0},
            {"e": "token", "t": 1.6, "uid": 0, "tok": 11, "finished": 1},
            {"e": "sync", "t": 1.7, "phase": "prefill", "n": 1, "dt": 0.4},
        ]
        for extra in range(extra_tokens):
            events.append({"e": "token", "t": 1.62 + extra * 0.01, "uid": 0,
                           "tok": 12 + extra, "finished": 1})
        if post_idle is not None:
            events.append({"e": "idle", "t": post_idle[0], "dt": post_idle[1], "msgs": 1})
        self._write_jsonl(pdir / "scheduler.jsonl", events)
        (pdir / "gpu.csv").write_text(
            "2026/12/14 05:00:00.000, 24564, 1500, 23064, 10\n"
            "2026/12/14 05:00:00.250, 24564, 1600, 22964, 30\n", encoding="utf-8")
        engine_tokens = 3 + extra_tokens
        rows = [{
            "scenario": "S1", "index": 1, "turn": 1, "key": key, "input_len": len(ids),
            "max_tokens": 4, "ntokens": 3, "ttft_ms": ttft, "tpot_ms": 10.0,
            "e2e_ms": 50.0, "error": None, "text": "abc",
            "steps_delta": 3 - engine_tokens,
        }]
        bench = {"scenario": "S1", "wall_s": 2.0, "requests": 1, "errors": 0}
        if with_warmup:
            # 预热请求混进 client.jsonl，但它有自己的 key 与引擎 uid；
            # 命中率等逐请求指标必须只统计后面的正式请求。
            warm_ids = [9, 9, 9]
            warm_key = v02_probe.request_key(warm_ids)
            rows.insert(0, {
                "scenario": "S1", "index": -1, "warmup": 1, "key": warm_key,
                "input_len": len(warm_ids), "max_tokens": 2, "ntokens": 1,
                "ttft_ms": 900.0, "tpot_ms": 800.0, "e2e_ms": 1500.0, "error": None,
            })
            warm_events = [
                {"e": "arrive", "t": 0.6, "uid": 1, "key": warm_key,
                 "input_len": len(warm_ids), "max_tokens": 2},
                {"e": "schedule", "t": 0.7, "phase": "prefill", "n": 1, "dt": 0.001,
                 "reqs": [[1, 3, 0, 3]], "queued": 0, "decoding": 0},
                {"e": "match", "t": 0.65, "uid": 1, "matched": 0, "dt": 0.0005},
                {"e": "token", "t": 0.9, "uid": 1, "tok": 7, "finished": 1},
            ]
            self._write_jsonl(pdir / "scheduler.jsonl", warm_events + events)
            bench.update(measure_wall_s=measure_wall_s if measure_wall_s is not None
                         else 1.0, warmup_s=1.0, measured_requests=1, warmup_requests=1)
        elif measure_wall_s is not None:
            bench["measure_wall_s"] = measure_wall_s
        self._write_jsonl(sdir / "client.jsonl", rows)
        (sdir / "bench.json").write_text(json.dumps(bench), encoding="utf-8")
        (pdir / "profile.json").write_text(json.dumps(
            {"config": {"cache_type": profile}, "ready_s": 3.0}), encoding="utf-8")

    def test_analyze_merges_client_and_engine(self):
        with scratch_dir() as tmp:
            out = Path(tmp)
            (out / "run.json").write_text(json.dumps(
                {"commit": "abc", "gpu_uuid": "GPU-1", "gpu": {"name": "4090",
                 "driver": "550", "used_mib": 1, "total_mib": 24564}}), encoding="utf-8")
            self._build_profile(out, "radix", matched=2, ttft=100.0)
            self._build_profile(out, "naive", matched=0, ttft=120.0)
            summary = v02_analyze.analyze(out)
            scenario = summary["scenarios"]["radix"]["S1"]
            self.assertEqual(scenario["engine"]["matched_to_engine"], 1)
            self.assertAlmostEqual(scenario["engine"]["cache_hit_ratio"], 0.5)
            self.assertAlmostEqual(scenario["client"]["ttft_ms"]["p50"], 100.0)
            self.assertEqual(summary["profiles"]["radix"]["gpu"]["samples"], 2)
            self.assertAlmostEqual(summary["comparisons"]["S1"]["client"]["ttft_ms"]["ratio"],
                                   100.0 / 120.0, places=3)
            self.assertIn("radix 与 naive 对照", v02_analyze.render_markdown(summary))

    def test_analyze_idle_ratio_excludes_boot(self):
        with scratch_dir() as tmp:
            out = Path(tmp)
            (out / "run.json").write_text(json.dumps({"commit": "abc"}), encoding="utf-8")
            self._build_profile(out, "radix", matched=2, ttft=100.0, post_idle=(1.2, 0.4))
            summary = v02_analyze.analyze(out)
            engine = summary["profiles"]["radix"]["engine"]
            # 窗口从第一个请求到达（1.0s）算到最后一个事件（1.7s），启动期的 0.5s 空闲不计入。
            self.assertAlmostEqual(engine["idle_window_s"], 0.4)
            self.assertAlmostEqual(engine["idle_s"], 0.9)
            self.assertAlmostEqual(engine["idle_ratio"], 0.5714, places=3)

    def test_analyze_engine_token_delta(self):
        with scratch_dir() as tmp:
            out = Path(tmp)
            (out / "run.json").write_text(json.dumps({"commit": "abc"}), encoding="utf-8")
            self._build_profile(out, "radix", matched=2, ttft=100.0, extra_tokens=2)
            summary = v02_analyze.analyze(out)
            scenario = summary["scenarios"]["radix"]["S1"]
            self.assertEqual(scenario["engine"]["engine_tokens"], 5)
            self.assertAlmostEqual(scenario["engine"]["token_step_delta"]["mean"], 2.0)
            self.assertEqual(scenario["engine"]["token_count_mismatch_count"], 1)
            self.assertEqual(scenario["client"]["steps_delta"]["mean"], -2.0)

    def test_warmup_excluded_from_engine_metrics_and_hit_ratio(self):
        """预热请求只参与 uid 配对，不进入命中率、引擎 token 数与排队统计。

        回归背景：早期 `request_metrics()` 遍历全部 client 行（含 warmup），
        导致预热请求的 input_len 进入命中率分母、引擎 token 数被抬高、排队与
        调度到首 token 的分位数被首次编译的长尾污染。
        """
        with scratch_dir() as tmp:
            out = Path(tmp)
            (out / "run.json").write_text(json.dumps({"commit": "abc"}), encoding="utf-8")
            self._build_profile(out, "radix", matched=2, ttft=100.0, with_warmup=True)
            summary = v02_analyze.analyze(out)
            engine = summary["scenarios"]["radix"]["S1"]["engine"]
            # 只有正式请求被统计：3 个引擎 token、2 个命中、input_len 4。
            self.assertEqual(engine["requests"], 1)
            self.assertEqual(engine["warmup_rows"], 1)
            self.assertEqual(engine["engine_tokens"], 3)
            self.assertEqual(engine["matched_tokens"], 2)
            self.assertEqual(engine["input_tokens"], 4)
            self.assertAlmostEqual(engine["cache_hit_ratio"], 0.5)
            # 排队等待只来自正式请求：1.1 - 1.0 = 0.1s = 100ms，
            # 若混入预热会变成 0.7 - 0.6 = 100ms 与 1.1 - 1.0 = 100ms 两点。
            self.assertEqual(engine["queue_ms"]["count"], 1)
            self.assertAlmostEqual(engine["queue_ms"]["p50"], 100.0, places=1)

    def test_client_summary_uses_measure_window_and_excludes_warmup(self):
        """吞吐分母用正式窗口，分子只含正式请求。

        回归背景：早期 `client_summary()` 的分子已排除预热，但分母仍取含预热的
        整段 `bench.wall_s`，于是正式吞吐被系统性低估；旧结果目录没有
        `measure_wall_s`，必须回落到旧口径并在输出里标记出来。
        """
        with scratch_dir() as tmp:
            out = Path(tmp)
            (out / "run.json").write_text(json.dumps({"commit": "abc"}), encoding="utf-8")
            self._build_profile(out, "radix", matched=2, ttft=100.0, with_warmup=True,
                                measure_wall_s=1.0)
            summary = v02_analyze.analyze(out)
            client = summary["scenarios"]["radix"]["S1"]["client"]
            self.assertEqual(client["requests"], 2)      # 两行都记录在案
            self.assertEqual(client["usable"], 1)        # 只有正式请求可用
            self.assertEqual(client["warmup"], 1)
            self.assertEqual(client["measure_wall_s"], 1.0)
            # 3 个输出 token / 1.0s = 3.0 tok/s；若用含预热的 wall_s=2.0 则为 1.5。
            self.assertAlmostEqual(client["output_token_rate"], 3.0, places=2)
            self.assertEqual(client["throughput_basis"], "measure_window_excludes_warmup")
            self.assertAlmostEqual(client["ttft_ms"]["p50"], 100.0, places=1)

    def test_client_summary_marks_legacy_wall_when_measure_missing(self):
        with scratch_dir() as tmp:
            out = Path(tmp)
            (out / "run.json").write_text(json.dumps({"commit": "abc"}), encoding="utf-8")
            self._build_profile(out, "radix", matched=2, ttft=100.0)
            summary = v02_analyze.analyze(out)
            client = summary["scenarios"]["radix"]["S1"]["client"]
            self.assertEqual(client["throughput_basis"], "legacy_wall_includes_warmup")
            self.assertAlmostEqual(client["output_token_rate"], 1.5, places=2)
            self.assertIn("旧口径", v02_analyze.render_markdown(summary))

    def test_analyze_reports_missing_events(self):
        with scratch_dir() as tmp:
            out = Path(tmp)
            (out / "profiles" / "radix").mkdir(parents=True)
            summary = v02_analyze.analyze(out)
            self.assertIn("error", summary["profiles"]["radix"])


class RecomputeTests(unittest.TestCase):
    """`scripts/v02_recompute.py` 刷新聚合摘要时的行为。

    它处理的目录里 `summary.json` 受回传 `SHA256SUMS` 覆盖，因此默认必须只预览、
    不落盘；只有显式 `--write` 才覆盖。这条约束是防止"重算顺手改掉原始产物、
    导致 SHA256SUMS 再也无法校验"。
    """

    def test_preview_leaves_summary_untouched_and_write_updates_it(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import v02_recompute

        with scratch_dir() as tmp:
            out = Path(tmp)
            profile_dir = out / "profiles" / "radix"
            scenario_dir = profile_dir / "scenarios" / "S1"
            scenario_dir.mkdir(parents=True)
            key = v02_probe.request_key([1, 2])
            events = [
                {"e": "boot", "t": 0.0, "num_pages": 8, "page_size": 1},
                {"e": "arrive", "t": 1.0, "uid": 0, "key": key, "input_len": 2,
                 "max_tokens": 3},
                {"e": "schedule", "t": 1.1, "phase": "prefill", "n": 1, "dt": 0.001,
                 "reqs": [[0, 2, 0, 2]]},
                {"e": "match", "t": 1.05, "uid": 0, "matched": 1, "dt": 0.0005},
                {"e": "token", "t": 1.4, "uid": 0, "tok": 9, "finished": 1},
            ]
            (profile_dir / "scheduler.jsonl").write_text(
                "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
            (scenario_dir / "client.jsonl").write_text(json.dumps({
                "scenario": "S1", "index": 1, "key": key, "input_len": 2,
                "max_tokens": 3, "ntokens": 1, "ttft_ms": 50.0, "tpot_ms": 5.0,
                "e2e_ms": 60.0, "error": None,
            }) + "\n", encoding="utf-8")
            (scenario_dir / "bench.json").write_text(
                json.dumps({"scenario": "S1", "wall_s": 2.0, "requests": 1,
                            "errors": 0}), encoding="utf-8")
            (profile_dir / "profile.json").write_text(
                json.dumps({"config": {"cache_type": "radix"}}), encoding="utf-8")
            original = json.dumps({"scenarios": {"radix": {"S1": {"engine": {
                "cache_hit_ratio": 0.5, "engine_tokens": 9}}}}}, indent=2) + "\n"
            (out / "summary.json").write_text(original, encoding="utf-8")

            self.assertEqual(v02_recompute.recompute(out, report=False, write=False), 0)
            self.assertEqual((out / "summary.json").read_text(encoding="utf-8"), original)

            self.assertEqual(v02_recompute.recompute(out, report=False, write=True), 0)
            updated = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            engine = updated["scenarios"]["radix"]["S1"]["engine"]
            self.assertEqual(engine["engine_tokens"], 1)
            self.assertAlmostEqual(engine["cache_hit_ratio"], 0.5)


class ConfigTests(unittest.TestCase):
    def test_profile_records_load_and_proceeds_to_port_without_retry(self):
        import v02

        gpu = {"free_mib": 4096, "utilization_pct": 85}
        with (
            scratch_dir() as out,
            mock.patch.object(v02.v01, "check_gpu", return_value=gpu) as probe,
            mock.patch.object(v02.v01, "compute_apps", return_value=[{"pid": 42}]) as apps,
            mock.patch.object(v02.time, "sleep") as sleep,
            mock.patch.object(v02.socket, "socket", side_effect=RuntimeError("stop at port")),
        ):
            with self.assertRaisesRegex(RuntimeError, "stop at port"):
                v02.run_profile(out, "radix", v02.PROFILES["radix"], "model", "GPU-test", {})
        probe.assert_called_once_with("GPU-test")
        apps.assert_called_once_with("GPU-test")
        sleep.assert_not_called()

    def test_profiles_have_expected_scenarios(self):
        import v02

        self.assertEqual(set(v02.PROFILES),
                         {"radix", "naive", "radix-ns", "pressure",
                          "reuse-radix", "reuse-naive",
                          "radix-set", "radix-heap",
                          "pressure-set", "pressure-heap"})
        names = [scenario["name"] for scenario in v02.PROFILES["radix"]["scenarios"]]
        for expected in ("S1-multiturn", "S2-c1", "S2-c2", "S2-c4", "S2-c8", "S4-arrivals"):
            self.assertIn(expected, names)
        self.assertEqual(v02.PROFILES["pressure"]["num_pages"], 2048)
        # S3-reuse 是"同一 prompt 重复出现"的自一致性对照：radix 与 naive 必须跑完全
        # 相同的场景定义，否则无法把差异归因到缓存类型本身。
        self.assertEqual(v02.PROFILES["reuse-radix"]["scenarios"],
                         v02.PROFILES["reuse-naive"]["scenarios"])
        reuse = v02.PROFILES["reuse-radix"]["scenarios"][0]
        self.assertEqual(reuse["kind"], "reuse")
        self.assertGreaterEqual(reuse["repeats"], 2)
        self.assertEqual(v02.PROFILES["reuse-radix"]["cache_type"], "radix")
        self.assertEqual(v02.PROFILES["reuse-naive"]["cache_type"], "naive")
        self.assertEqual(v02.PROFILES["radix-ns"]["env"],
                         {"MINISGL_DISABLE_OVERLAP_SCHEDULING": "1"})
        arrivals = [s for s in v02.PROFILES["radix"]["scenarios"]
                    if s["name"] == "S4-arrivals"][0]
        self.assertEqual(arrivals["kind"], "openloop")
        self.assertGreater(arrivals["background"], 0)

    def test_command_flags_are_fixed(self):
        import v02

        cmd = v02.command("/models/qwen3", v02.PROFILES["radix"])
        for flag, value in (("--tp-size", "1"), ("--page-size", "1"),
                            ("--max-running-requests", "8"), ("--cache-type", "radix"),
                            ("--num-pages", "16384"), ("--max-seq-len-override", "2560")):
            self.assertIn(flag, cmd)
            self.assertEqual(cmd[cmd.index(flag) + 1], value)
        self.assertIn("-m", cmd)
        self.assertEqual(cmd[cmd.index("-m") + 1], "v02_server")

    def test_context_text_is_reproducible(self):
        tokenizer = FakeTokenizer()
        first = v02_bench.context_text(tokenizer, 10, seed=3)
        second = v02_bench.context_text(tokenizer, 10, seed=3)
        self.assertEqual(first, second)
        self.assertNotEqual(first, v02_bench.context_text(tokenizer, 10, seed=4))


class TraceTests(unittest.TestCase):
    def test_invariants_and_prefix_stats(self):
        import v02_trace

        records = [
            {"timestamp": 0, "input_length": 1024, "output_length": 8,
             "hash_ids": [1, 2]},
            {"timestamp": 3000, "input_length": 700, "output_length": 8,
             "hash_ids": [1, 3]},
        ]
        summary = v02_trace.check_records(records, block=512)
        self.assertEqual(summary["records"], 2)
        self.assertEqual(summary["violations"], 0)
        self.assertEqual(summary["token_hit_ratio"], round(512 / 1724, 4))

    def test_invariant_violation_is_counted(self):
        import v02_trace

        records = [{"timestamp": 0, "input_length": 900, "output_length": 8,
                    "hash_ids": [1]}]
        summary = v02_trace.check_records(records, block=512)
        self.assertEqual(summary["violations"], 1)


class CorrectnessTests(unittest.TestCase):
    def test_compare_detects_mismatch_and_repeats(self):
        import v02_correctness

        left = {
            "k1": {"key": "k1", "ntokens": 8, "text_sha256": "aa", "text_chars": 10},
            "k2": {"key": "k2", "ntokens": 8, "text_sha256": "bb", "text_chars": 10},
        }
        right = {
            "k1": {"key": "k1", "ntokens": 8, "text_sha256": "aa", "text_chars": 10},
            "k2": {"key": "k2", "ntokens": 8, "text_sha256": "cc", "text_chars": 12},
        }
        result = v02_correctness.compare(left, right)
        self.assertEqual(result["compared"], 2)
        self.assertEqual(result["text_equal"], 1)
        self.assertEqual(result["mismatch_examples"][0]["key"], "k2")

        rows = [
            {"key": "a", "text_sha256": "11"},
            {"key": "a", "text_sha256": "11"},
            {"key": "b", "text_sha256": "22"},
            {"key": "b", "text_sha256": "33"},
        ]
        repeat = v02_correctness.repeat_consistency(rows)
        self.assertEqual(repeat["repeated_prompts"], 2)
        self.assertEqual(repeat["inconsistent_prompts"], 1)
        self.assertEqual(repeat["examples"][0]["key"], "b")

    def test_analyze_reads_returned_run_layout(self):
        import v02_correctness

        with scratch_dir() as tmp:
            root = Path(tmp) / "run"
            for profile, sha in (("radix", "aa"), ("naive", "aa")):
                sdir = root / "profiles" / profile / "scenarios" / "S2-c1"
                sdir.mkdir(parents=True)
                rows = [{"key": "k1", "ntokens": 8, "text_sha256": sha, "text_chars": 4}]
                (sdir / "client.jsonl").write_text(
                    "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            summary = v02_correctness.analyze(root)
            entry = summary["scenarios"]["S2-c1"]
            self.assertEqual(entry["baseline"], "radix")
            self.assertEqual(entry["naive"]["compare_to_baseline"]["text_equal"], 1)
            self.assertIn("跨档位输出一致性", v02_correctness.render_markdown(summary))

    def test_reuse_profiles_use_their_own_baseline(self):
        """S3-reuse 只在 reuse-* 档位出现，不能要求 radix 档位也有该场景。"""
        import v02_correctness

        with scratch_dir() as tmp:
            root = Path(tmp) / "run"
            for profile in ("reuse-radix", "reuse-naive"):
                sdir = root / "profiles" / profile / "scenarios" / "S3-reuse"
                sdir.mkdir(parents=True)
                rows = [
                    {"key": "k1", "ntokens": 8, "text_sha256": "aa", "text_chars": 4, "index": 1},
                    {"key": "k1", "ntokens": 8, "text_sha256": "aa", "text_chars": 4, "index": 2},
                    {"key": "k2", "ntokens": 8, "text_sha256": "bb", "text_chars": 4, "index": 3},
                ]
                (sdir / "client.jsonl").write_text(
                    "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            summary = v02_correctness.analyze(root)
            entry = summary["scenarios"]["S3-reuse"]
            self.assertEqual(entry["baseline"], "reuse-radix")
            self.assertEqual(entry["reuse-naive"]["compare_to_baseline"]["compared"], 2)
            self.assertEqual(entry["reuse-naive"]["repeat_consistency"]["inconsistent_prompts"], 0)

    def test_pressure_profiles_use_pressure_baseline(self):
        """V0.3 的 pressure 候选档位要与 pressure 原版比较，并检查缓存候选输出。"""
        import v02_correctness

        with scratch_dir() as tmp:
            root = Path(tmp) / "run"
            for profile in ("pressure", "pressure-set", "pressure-heap"):
                sdir = root / "profiles" / profile / "scenarios" / "S3-reuse"
                sdir.mkdir(parents=True)
                rows = [
                    {"key": "k1", "ntokens": 8, "text_sha256": "aa", "text_chars": 4, "index": 1},
                    {"key": "k1", "ntokens": 8, "text_sha256": "aa", "text_chars": 4, "index": 2},
                ]
                (sdir / "client.jsonl").write_text(
                    "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            summary = v02_correctness.analyze(root)
            entry = summary["scenarios"]["S3-reuse"]
            self.assertEqual(entry["baseline"], "pressure")
            self.assertEqual(entry["pressure-heap"]["compare_to_baseline"]["compared"], 1)
            self.assertEqual(entry["pressure-set"]["repeat_consistency"]["inconsistent_prompts"], 0)


class WorkflowCpuTests(unittest.TestCase):
    @staticmethod
    def _write(out: Path, payload: dict, commit: str) -> None:
        import workflow

        out.mkdir(parents=True, exist_ok=True)
        (out / "cpu.json").write_text(json.dumps(payload), encoding="utf-8")
        (out / "cpu.md").write_text("# cpu\n", encoding="utf-8")
        (out / "cpu.remote.log").write_text("log\n", encoding="utf-8")
        (out / "commit.txt").write_text(commit + "\n", encoding="utf-8")
        (out / "exit.txt").write_text("0\n", encoding="utf-8")
        lines = [f"{workflow.v01.file_sha256(path)}  {path.name}"
                 for path in sorted(out.iterdir())]
        # 远端清单用 `sha256sum` 生成时会把刚创建的空 SHA256SUMS 自己也算进去，
        # 校验端需要容忍这一行；这里按“空文件”的 SHA256 复现该行为。
        lines.append(f"{hashlib.sha256(b'').hexdigest()}  SHA256SUMS")
        (out / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_verify_cpu_accepts_complete_manifest(self):
        import workflow

        with scratch_dir() as tmp:
            out = Path(tmp) / "res"
            self._write(out, {"meta": {"page_size": 1, "device": "cpu"},
                              "results": [{"insert": {"count": 1},
                                           "evictions": [{"fraction": 0.05}]}]}, "abc123")
            workflow.verify_cpu(out, "abc123", 0)

    def test_verify_cpu_rejects_unexpected_payload(self):
        import workflow

        with scratch_dir() as tmp:
            out = Path(tmp) / "res"
            self._write(out, {"meta": {"page_size": 4, "device": "cpu"},
                              "results": [{"insert": {"count": 1},
                                           "evictions": [{"fraction": 0.05}]}]}, "abc123")
            with self.assertRaises(ValueError):
                workflow.verify_cpu(out, "abc123", 0)


if __name__ == "__main__":
    unittest.main()

class ProbeV03Tests(unittest.TestCase):
    def test_evict_records_candidate_counters_when_prefix_cache_exposes_stats(self):
        import v02_probe

        class StatsPrefixCache(FakePrefixCache):
            def __init__(self):
                self.calls = 0
                self.size_info = type("Info", (), {"evictable_size": 100,
                                                   "protected_size": 5})()

            def stats(self):
                self.calls += 1
                return {"candidates": 7, "heap_len": 9,
                        "pushes": 10 * self.calls, "refreshes": 2 * self.calls,
                        "stale_pops": 1 * self.calls, "compactions": self.calls - 1}

        scheduler = FakeScheduler()
        scheduler.cache_manager.prefix_cache = StatsPrefixCache()
        events: list[dict] = []
        v02_probe.install(scheduler, lambda event, **fields: events.append({"e": event, **fields}))
        scheduler.cache_manager._allocate(99)
        evict = next(event for event in events if event["e"] == "evict")
        for key in ("candidates", "heap_len", "heap_pushes", "heap_refreshes",
                    "heap_stale_pops", "heap_compactions", "evictable_before"):
            self.assertIn(key, evict)

    def test_evict_records_plain_fields_without_stats(self):
        scheduler = FakeScheduler()
        events: list[dict] = []
        v02_probe.install(scheduler, lambda event, **fields: events.append({"e": event, **fields}))
        scheduler.cache_manager._allocate(99)
        evict = next(event for event in events if event["e"] == "evict")
        self.assertNotIn("candidates", evict)
        self.assertIn("dt", evict)
