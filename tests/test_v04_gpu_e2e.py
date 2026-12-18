"""V0.4 端到端实验脚本与探针的离线单元测试（仅标准库）。"""

from __future__ import annotations

import json
import importlib.util
import os
import shutil
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

TMP_ROOT = ROOT / ".v04-test-tmp"
_TMP_COUNTER = 0


class WorkspaceTempDir:
    """在已被 .gitignore 忽略的工作区临时目录中创建/清理测试目录。"""

    def __enter__(self):
        global _TMP_COUNTER
        TMP_ROOT.mkdir(exist_ok=True)
        _TMP_COUNTER += 1
        # 不用 tempfile.mkdtemp：它在 Windows 上创建的 0700 目录在沙箱令牌下无法写入。
        self.path = TMP_ROOT / f"t-{os.getpid()}-{_TMP_COUNTER}"
        self.path.mkdir()
        return str(self.path)

    def __exit__(self, *exc):
        shutil.rmtree(self.path, ignore_errors=True)
        try:
            TMP_ROOT.rmdir()
        except OSError:
            pass
        return False

import v04_gpu_e2e as e2e  # noqa: E402
import v04_probe  # noqa: E402
import v04_server  # noqa: E402


def make_client_row(uid: int, kind: str, key: str, input_len: int,
                    max_tokens: int, *, delta: int | None = None,
                    content_chunks: int | None = None,
                    text_sha256: str | None = "0123456789abcdef",
                    text: str = "",
                    warmup: bool = False, warmup_index: int = 0,
                    warmup_key: str | None = None, topology: str = "shared",
                    long_inputs: int = 1, pattern: str = "midstream",
                    counted: bool = True) -> dict:
    if delta is None:
        delta = -1 if max_tokens > 1 else 0
    ack_chunks = max_tokens + delta
    if content_chunks is None:
        content_chunks = ack_chunks
    content_chunks = max(0, min(content_chunks, ack_chunks))
    content_tokens = content_chunks
    # 两个内容步才定义 TPOT；都是内容 chunk 的相对间隔。
    tpot_ms = 7.5 if content_chunks >= 2 else None
    row = {
        "uid": uid,
        "request_kind": kind,
        "http_status": 200,
        "error": None,
        "done": True,
        "ntokens": ack_chunks,
        "ack_chunks": ack_chunks,
        "content_chunks": content_chunks,
        "content_tokens": content_tokens,
        "content_chars": content_chunks * 2,
        "role_only_chunks": 0,
        "empty_delta_chunks": ack_chunks - content_chunks,
        "sse_events": ack_chunks + 1,
        "parse_errors": 0,
        "finish_chunks": 1,
        "finish_reasons": ["stop"],
        "steps_delta": delta,
        "max_tokens": max_tokens,
        "text": text,
        "text_chars": len(text),
        "text_sha256": text_sha256,
        "tpot_ms": tpot_ms,
        "tpot_basis": "first_last_content_chunk_over_content_chunks_minus_one",
        "first_chunk_ms": 10.0,
        "c1_ms": 10.0,
        "first_content_ms": 20.0 if content_chunks else None,
        "first_ack_ms": 10.0,
        "last_ack_ms": 30.0 if ack_chunks else None,
        "first_content_chunk_ms": 20.0 if content_chunks else None,
        "last_content_chunk_ms": 30.0 if content_chunks >= 2 else None,
        "first_token_ms": 20.0 if content_chunks else None,
        "last_token_ms": 30.0 if content_chunks >= 2 else None,
        "finish_chunk_ms": 40.0,
        "done_ms": 41.0,
        "e2e_ms": 41.0,
        "key": key,
        "input_len": input_len,
        "topology": topology,
        "long_inputs": long_inputs,
        "pattern": pattern,
    }
    if warmup:
        row.update({
            "warmup": True,
            "request_kind": "warmup",
            "counted": False,
            "warmup_index": warmup_index,
            "warmup_key": warmup_key or f"warmup:{topology}:{long_inputs}:{pattern}:{warmup_index}",
            "warmup_seed": 9000 + warmup_index,
            "scenario": pattern,
            "topology": topology,
            "long_inputs": long_inputs,
            "pattern": pattern,
        })
    else:
        row["counted"] = counted
    return row


def make_prompt_set(target_key: str = "abc", long_key: str = "def",
                    target_tokens: int = 12) -> dict:
    return {
        "target": {"key": target_key, "input_len": 10, "max_tokens": target_tokens},
        "long": {"key": long_key, "input_len": 3000, "max_tokens": 1},
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def build_fixture_rows(*, long_inputs: int = 1, target_delta: int = -1,
                       long_delta: int = 0, target_hash: str = "0123456789abcdef",
                       target_text: str = "",
                       topology: str = "shared", pattern: str = "midstream",
                       target_content_chunks: int | None = None) -> list[dict]:
    rows = [
        make_client_row(100, "warmup", "", 8, 4, delta=-1,
                        warmup=True, warmup_index=0, topology=topology,
                        long_inputs=long_inputs, pattern=pattern),
        make_client_row(101, "warmup", "", 8, 4, delta=-1,
                        warmup=True, warmup_index=1, topology=topology,
                        long_inputs=long_inputs, pattern=pattern),
        make_client_row(1, "target", "abc", 10, 12, delta=target_delta,
                        text_sha256=target_hash, text=target_text,
                        content_chunks=target_content_chunks,
                        topology=topology, pattern=pattern),
    ]
    if long_inputs:
        rows.append(make_client_row(2, "long_input", "def", 3000, 1,
                                    delta=long_delta, topology=topology, pattern=pattern))
    return rows


def write_fixture_run(out: Path, run_name: str, *, rows: list[dict] | None = None,
                      topology: str = "shared", pattern: str = "midstream",
                      long_inputs: int = 1, repeat: int = 0, order_index: int = 0,
                      prompts: dict | None = None,
                      add_bad: dict[str, str] | None = None,
                      run_validation: bool = True,
                      cleanup_released: bool = True,
                      target_hash: str | None = "0123456789abcdef") -> tuple[Path, list[dict], dict]:
    rows = rows if rows is not None else build_fixture_rows(
        long_inputs=long_inputs, topology=topology, pattern=pattern,
        target_hash=target_hash if target_hash is not None else None)
    prompts = prompts or make_prompt_set()
    run_dir = out / run_name
    (run_dir / "workers").mkdir(parents=True)
    write_jsonl(run_dir / "rows.jsonl", rows)
    plan_item = {
        "order_index": order_index, "index": order_index,
        "topology": topology, "long_inputs": long_inputs,
        "pattern": pattern, "repeat": repeat,
    }
    sched = [{"e": "boot", "max_seq_len": 4096}]
    api = [{"e": "api_boot"}]
    worker_uids = []
    for row in rows:
        uid = int(row["uid"])
        sched.append({
            "e": "arrive", "uid": uid,
            "key": row.get("key") or row.get("warmup_key"),
            "input_len": row.get("input_len") or 8,
            "max_tokens": row.get("max_tokens"),
        })
        for i in range(int(row.get("max_tokens") or 0)):
            sched.append({
                "e": "token", "uid": uid, "tok": i,
                "finished": 1 if i == int(row["max_tokens"]) - 1 else 0,
                "t": uid * 10000 + i,
            })
        api.extend([
            {"e": "api_recv", "uid": uid},
            {"e": "api_stream_start", "uid": uid},
        ])
        worker_uids.append(uid)
    write_jsonl(run_dir / "scheduler.jsonl", sched)
    write_jsonl(run_dir / "api.jsonl", api)
    write_jsonl(run_dir / "workers" / "worker_shared_detok_0.jsonl",
                [{"e": "encode_start", "uids": worker_uids},
                 {"e": "detok_start", "uids": worker_uids}])
    if add_bad:
        for rel, line in add_bad.items():
            path = run_dir / rel
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
    driver = object.__new__(e2e.Driver)
    validation = driver.validate_run(run_dir, rows, prompts, plan_item=plan_item)
    validation["cleanup_released"] = cleanup_released
    if not cleanup_released:
        validation["ok"] = False
    run_json = {
        "run_name": run_name,
        "plan_item": plan_item,
        "status": "done" if validation["ok"] else "failed_validation",
        "validation": validation,
        "errors": [],
    }
    (run_dir / "run.json").write_text(json.dumps(run_json), encoding="utf-8")
    (run_dir / "spec.json").write_text(json.dumps({
        "plan_item": plan_item,
    }), encoding="utf-8")
    e2e.write_sha256sums(run_dir)
    return run_dir, rows, plan_item


class FakeTensor:
    """模拟 transformers BatchEncoding / torch tensor 的二维返回值。"""

    def __init__(self, shape):
        self.shape = tuple(shape)

    def numel(self):
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def __len__(self):
        return self.shape[0]


class TestServerTopology(unittest.TestCase):
    def make_args(self, num_tokenizer):
        class Args:
            model_path = "/models/Qwen3-0.6B"
            num_tokenizer = 0
            share_tokenizer = True
            zmq_detokenizer_addr = "ipc:///tmp/detok"
            zmq_tokenizer_addr = "ipc:///tmp/tok"
            zmq_backend_addr = "ipc:///tmp/backend"
            zmq_frontend_addr = "ipc:///tmp/frontend"
            tokenizer_create_addr = False

        args = Args()
        args.num_tokenizer = num_tokenizer
        args.share_tokenizer = num_tokenizer == 0
        args.tokenizer_create_addr = args.share_tokenizer
        return args

    def test_shared_has_only_detokenizer(self):
        args = self.make_args(0)
        detok, tokenizers = v04_server.worker_topology(args)
        self.assertEqual(tokenizers, [])
        self.assertEqual(detok["tokenizer_id"], 0)
        self.assertEqual(detok["addr"], args.zmq_detokenizer_addr)
        self.assertEqual(detok["backend_addr"], args.zmq_backend_addr)
        self.assertEqual(detok["tokenizer_path"], args.model_path)
        self.assertTrue(detok["create"])

    def test_split_tokenizer_worker_params_match_upstream(self):
        args = self.make_args(1)
        detok, tokenizers = v04_server.worker_topology(args)
        self.assertEqual(len(tokenizers), 1)
        tok = tokenizers[0]
        # 旧 v02_server.py 漏掉的参数与新启动器的修正
        self.assertEqual(tok["frontend_addr"], args.zmq_frontend_addr)
        self.assertEqual(tok["local_bs"], 1)
        self.assertEqual(tok["create"], args.tokenizer_create_addr)
        self.assertEqual(tok["addr"], args.zmq_tokenizer_addr)
        self.assertEqual(tok["backend_addr"], args.zmq_backend_addr)
        self.assertEqual(tok["tokenizer_id"], 0)
        self.assertEqual(detok["tokenizer_id"], 1)
        self.assertEqual(detok["addr"], args.zmq_detokenizer_addr)
        self.assertEqual(detok["frontend_addr"], args.zmq_frontend_addr)
        self.assertEqual(detok["local_bs"], 1)
        self.assertEqual(detok["create"], args.tokenizer_create_addr)

    @unittest.skipUnless(
        importlib.util.find_spec("minisgl") is not None
        and importlib.util.find_spec("torch") is not None,
        "server-only diagnostic message codec test",
    )
    def test_diagnostic_message_codecs_roundtrip(self):
        diag = v04_server.diagnostic_support()
        from minisgl.core import SamplingParams
        from minisgl.message import BaseTokenizerMsg

        cases = [
            (diag.TokenizeOnlyMsg, {"text": "hello"}),
            (diag.PretokenizedMsg, {"input_ids": [1, 2, 3]}),
        ]
        for cls, kwargs in cases:
            message = cls(uid=7, sampling_params=SamplingParams(), **kwargs)
            encoded = BaseTokenizerMsg.encoder(message)
            decoded = BaseTokenizerMsg.decoder(encoded)
            self.assertIsInstance(decoded, cls)
            self.assertEqual(decoded.uid, 7)

    def test_multiple_tokenizers_have_distinct_ids(self):
        args = self.make_args(2)
        detok, tokenizers = v04_server.worker_topology(args)
        self.assertEqual([t["tokenizer_id"] for t in tokenizers], [0, 1])
        self.assertEqual(detok["tokenizer_id"], 2)


class TestServerCommand(unittest.TestCase):
    def test_only_num_tokenizer_differs(self):
        shared = e2e.build_server_command("/py", "/srv.py", "/model", "shared")
        split = e2e.build_server_command("/py", "/srv.py", "/model", "split")
        self.assertEqual(len(shared), len(split))
        diffs = [(a, b) for a, b in zip(shared, split) if a != b]
        self.assertEqual(len(diffs), 1)
        i = shared.index("--num-tokenizer")
        self.assertEqual(shared[i + 1], "0")
        self.assertEqual(split[i + 1], "1")
        for flag in ("--page-size", "--num-pages", "--max-seq-len-override",
                     "--max-prefill-length", "--max-running-requests",
                     "--cuda-graph-max-bs", "--cache-type"):
            self.assertIn(flag, shared)
            self.assertEqual(shared[shared.index(flag) + 1], split[split.index(flag) + 1])

    def test_invalid_topology_rejected(self):
        with self.assertRaises(ValueError):
            e2e.build_server_command("/py", "/srv.py", "/model", "weird")


class TestSSEParser(unittest.TestCase):
    def test_first_finish_none_chunk_for_c1_and_first_content_for_v(self):
        c0 = 100.0
        parser = e2e.SSEParser(c0)
        # 首 chunk 只有 role，无 content、finish_reason 为 None -> 是 C1
        first = json.dumps({
            "id": "cmpl-7", "object": "text_completion.chunk",
            "choices": [{"delta": {"role": "assistant"}, "index": 0, "finish_reason": None}],
        }) + "\n\n"
        parser.feed(("data: " + first.replace("\n\n", "\n")).encode(), 100.010)
        self.assertEqual(parser.steps, 1)
        self.assertAlmostEqual(parser.c1, 100.010)
        self.assertIsNone(parser.v)
        self.assertAlmostEqual(parser.first_chunk, 100.010)
        self.assertEqual(parser.uid, 7)
        # 第二个 chunk 有增量 token 但内容为空（特殊 token），仍是解码步
        second = json.dumps({
            "id": "cmpl-7", "choices": [
                {"delta": {"content": ""}, "index": 0, "finish_reason": None}]}) + "\n\n"
        parser.feed(("data: " + second).encode(), 100.020)
        self.assertEqual(parser.steps, 2)
        self.assertIsNone(parser.v)
        # 第三个 chunk 首个非空内容
        third = json.dumps({
            "id": "cmpl-7", "choices": [
                {"delta": {"content": "Hello"}, "index": 0, "finish_reason": None}]}) + "\n\n"
        parser.feed(("data: " + third).encode(), 100.030)
        self.assertAlmostEqual(parser.v, 100.030)
        # finish_reason chunk 只记录不增加 steps
        finish = json.dumps({
            "id": "cmpl-7", "choices": [
                {"delta": {}, "index": 0, "finish_reason": "stop"}]}) + "\n\n"
        parser.feed(("data: " + finish).encode(), 100.040)
        self.assertEqual(parser.finish_chunks, 1)
        self.assertEqual(parser.steps, 3)
        final = "data: [DONE]\n\n"
        parser.feed(final.encode(), 100.050)
        self.assertTrue(parser.done)
        row = parser.result()
        self.assertEqual(row["uid"], 7)
        self.assertEqual(row["ntokens"], 3)
        self.assertAlmostEqual(row["first_chunk_ms"], 10.0, places=6)
        self.assertAlmostEqual(row["c1_ms"], 10.0, places=6)
        self.assertAlmostEqual(row["first_content_ms"], 30.0, places=6)
        self.assertAlmostEqual(row["e2e_ms"], 50.0, places=6)
        self.assertEqual(row["text"], "Hello")
        self.assertEqual(len(row["chunks"]), 5)

    def test_split_lines_across_reads_and_error(self):
        c0 = 50.0
        parser = e2e.SSEParser(c0)
        payload = b'data: {"id":"cmpl-1","choices":[{"delta":{"content":"A"},"finish_reason":null}]}\n\ndata: {"id":"cmpl-1","choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        # 故意在一个 UTF-8/JSON 中间切开两次
        parser.feed(payload[:20], 50.020)
        parser.feed(payload[20:80], 50.030)
        parser.feed(payload[80:], 50.040)
        self.assertEqual(parser.uid, 1)
        self.assertEqual(parser.steps, 1)
        self.assertEqual(parser.finish_chunks, 1)
        self.assertEqual(parser.text_parts, ["A"])
        self.assertIsNone(parser.done_ts)

    def test_parse_error_does_not_raise(self):
        parser = e2e.SSEParser(0.0)
        parser.feed(b"data: not-json\n", 1.0)
        self.assertTrue(any(ev["kind"] == "parse_error" for ev in parser.events))


class TestPlan(unittest.TestCase):
    def test_repeat_order_is_interleaved_and_balanced(self):
        order = e2e.balanced_topology_order(3)
        self.assertEqual(order, ["shared", "split", "shared", "split", "shared", "split"])
        self.assertEqual(order.count("shared"), 3)
        self.assertEqual(order.count("split"), 3)
        # 3 次重复时两次启动之间拓扑交替，无连续同一拓扑
        for a, b in zip(order, order[1:]):
            self.assertNotEqual(a, b)

    def test_plan_negative_control_and_long_inputs(self):
        groups = e2e.plan_long_inputs(2, "both")
        self.assertEqual(len(groups), 2)
        neg, long_group = groups
        self.assertEqual([i["topology"] for i in neg], ["shared", "split", "shared", "split"])
        self.assertTrue(all(i["long_inputs"] == 0 for i in neg))
        self.assertTrue(all(i["pattern"] == "negative_control" for i in neg))
        self.assertEqual([i["topology"] for i in long_group],
                         ["shared", "split", "shared", "split",
                          "shared", "split", "shared", "split"])
        self.assertEqual([i["pattern"] for i in long_group],
                         ["midstream", "head", "head", "midstream",
                          "head", "midstream", "midstream", "head"])
        self.assertTrue(all(i["long_inputs"] == 1 for i in long_group))
        # 每个拓扑每个 pattern 都有 repeat 次，repeat 编号 0..repeat-1
        for topo in ("shared", "split"):
            for pat in ("midstream", "head"):
                reps = sorted(i["repeat"] for i in long_group
                              if i["topology"] == topo and i["pattern"] == pat)
                self.assertEqual(reps, [0, 1])

    def test_repeat_must_be_positive(self):
        with self.assertRaises(ValueError):
            e2e.balanced_topology_order(0)


class TestRequestKeyAndTooling(unittest.TestCase):
    def test_request_key_stable_and_matches_struct_sha1(self):
        import hashlib
        import struct

        ids = [1, 2, 3, 40000]
        expected = hashlib.sha1(struct.pack("<4i", *ids)).hexdigest()[:16]
        self.assertEqual(e2e.request_key(ids), expected)
        self.assertEqual(e2e.request_key(ids), e2e.request_key(ids))
        self.assertNotEqual(e2e.request_key(ids), e2e.request_key([1, 2, 3, 40001]))

    def test_parse_cmpl_uid(self):
        self.assertEqual(e2e.parse_cmpl_uid("cmpl-12"), 12)
        self.assertIsNone(e2e.parse_cmpl_uid("cmpl-x"))
        self.assertIsNone(e2e.parse_cmpl_uid(None))

    def test_sha256sums_roundtrip_and_tamper_detection(self):
        with WorkspaceTempDir() as tmp:
            directory = Path(tmp)
            (directory / "a.txt").write_text("hello\n", encoding="utf-8")
            (directory / "sub").mkdir()
            (directory / "sub" / "b.bin").write_bytes(b"\x00\x01")
            count = e2e.write_sha256sums(directory)
            self.assertEqual(count, 2)
            self.assertTrue(e2e.verify_sha256sums(directory)["ok"])
            (directory / "a.txt").write_text("tampered\n", encoding="utf-8")
            result = e2e.verify_sha256sums(directory)
            self.assertFalse(result["ok"])
            self.assertEqual(result["mismatches"], ["a.txt"])

    def test_non_overwrite_output_dir(self):
        with WorkspaceTempDir() as tmp:
            out = Path(tmp) / "existing"
            out.mkdir()
            (out / "x").write_text("x", encoding="utf-8")
            # Driver.prepare 在目录非空时拒绝覆盖
            driver = object.__new__(e2e.Driver)
            driver.out = out
            with self.assertRaises(SystemExit):
                driver.prepare()


class TestProbeWrappers(unittest.TestCase):
    def test_worker_probe_records_and_preserves_result_and_order(self):
        events = []

        class TokenizeManager:
            def tokenize(self, msgs):
                events.append(("orig_tokenize", [m.uid for m in msgs]))
                return [FakeTensor((1, 17)) for _ in msgs]

        class DetokenizeManager:
            def detokenize(self, msgs):
                events.append(("orig_detok", [m.uid for m in msgs]))
                return ["text"]

        class Msg:
            def __init__(self, uid, text):
                self.uid = uid
                self.text = text

        recorded = []
        v04_probe.install_worker_probe(
            TokenizeManager, DetokenizeManager, lambda e, **kw: recorded.append({"e": e, **kw}),
            role="shared_detok", tokenizer_id=0)
        msgs = [Msg(3, "abc"), Msg(4, "defg")]
        result = TokenizeManager().tokenize(msgs)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].numel(), 17)
        names = [ev["e"] for ev in recorded]
        self.assertEqual(names, ["worker_boot", "encode_start", "encode_end"])
        end = recorded[-1]
        self.assertEqual(end["uids"], [3, 4])
        # 2D tensor [1, 17] 的长度必须是 17 而不是 1
        self.assertEqual(end["token_lens"], [17, 17])
        self.assertGreaterEqual(end["dt"], 0.0)
        self.assertEqual(events[0], ("orig_tokenize", [3, 4]))
        detok = DetokenizeManager().detokenize(msgs)
        self.assertEqual(detok, ["text"])
        self.assertEqual(recorded[-1]["e"], "detok_end")
        self.assertEqual(recorded[-1]["uids"], [3, 4])

    def test_worker_probe_reraises_and_records_error(self):
        class TokenizeManager:
            def tokenize(self, msgs):
                raise ValueError("boom")

        class DetokenizeManager:
            def detokenize(self, msgs):
                return []

        recorded = []
        v04_probe.install_worker_probe(
            TokenizeManager, DetokenizeManager, lambda e, **kw: recorded.append({"e": e, **kw}),
            role="detokenizer", tokenizer_id=1)
        with self.assertRaises(ValueError):
            TokenizeManager().tokenize([])
        self.assertEqual([ev["e"] for ev in recorded], ["worker_boot", "encode_start", "encode_error"])

    def test_recorder_fields(self):
        with WorkspaceTempDir() as tmp:
            path = Path(tmp) / "events.jsonl"
            recorder = v04_probe.Recorder(str(path))
            recorder.emit("boot", role="api")
            recorder.close()
            row = json.loads(path.read_text(encoding="utf-8").strip())
            self.assertEqual(row["e"], "boot")
            for field in ("t", "t_unix", "clock", "pid"):
                self.assertIn(field, row)
            self.assertEqual(row["clock"], "perf_counter")


class TestClockAndC0(unittest.TestCase):
    def test_chat_request_records_c0_before_serialization_failure(self):
        # 用一个不可序列化对象模拟序列化失败，但 C0 已经在之前记录；
        # 这里直接通过源码检查保证顺序（chat_request 内 C0 先于 json.dumps）。
        source = Path(e2e.__file__).read_text(encoding="utf-8")
        c0_pos = source.index("c0_perf = time.perf_counter()")
        dump_pos = source.index("body = json.dumps(payload")
        conn_pos = source.index("connection = http.client.HTTPConnection")
        self.assertLess(c0_pos, dump_pos)
        self.assertLess(dump_pos, conn_pos)

    def test_scheduled_chat_offset_uses_same_clock(self):
        source = Path(e2e.__file__).read_text(encoding="utf-8")
        self.assertIn("target_perf = base_perf + offset_ms / 1000.0", source)
        self.assertIn("time.perf_counter() < target_perf", source)

    def test_negative_control_uses_threaded_target_and_sham_wait(self):
        calls = []

        def fake_chat(*args):
            host, port, model, messages, max_tokens, base, offset, barrier, out, slot, timeout = args
            calls.append(("target", base, offset, slot))
            out[slot] = {"uid": 7, "http_status": 200}

        def fake_noop(base, offset, barrier):
            calls.append(("sham", base, offset, None))

        base = 1234.0
        with (
            mock.patch.object(e2e, "scheduled_chat", side_effect=fake_chat),
            mock.patch.object(e2e, "scheduled_noop", side_effect=fake_noop),
        ):
            row = e2e.run_negative_control_request(
                "127.0.0.1", 1919, "model", [], 12,
                base, 0.0, 60.0,
            )
        self.assertEqual(row["uid"], 7)
        self.assertIn(("target", base, 0.0, "target"), calls)
        self.assertIn(("sham", base, 60.0, None), calls)


class TestValidation(unittest.TestCase):
    def test_uid_and_key_pairing(self):
        with WorkspaceTempDir() as tmp:
            out = Path(tmp)
            run_dir, rows, plan_item = write_fixture_run(out, "01_shared_1_midstream_r0")
            driver = object.__new__(e2e.Driver)
            result = driver.validate_run(run_dir, rows, make_prompt_set(),
                                         plan_item=plan_item)
            self.assertTrue(result["ok"], result["errors"])
            # 篡改 uid 后必须失败
            rows[-1]["uid"] = 99
            bad = driver.validate_run(run_dir, rows, make_prompt_set(),
                                      plan_item=plan_item)
            self.assertFalse(bad["ok"])
            self.assertTrue(any("arrive_pair" in e for e in bad["errors"]))

    def test_target_token_count_out_of_range_fails(self):
        with WorkspaceTempDir() as tmp:
            run_dir = Path(tmp)
            (run_dir / "workers").mkdir()
            prompt_set = {"target": {"key": "abc", "input_len": 10, "max_tokens": 12},
                          "long": {"key": "def", "input_len": 3000, "max_tokens": 1}}
            rows = [{"request_kind": "target", "http_status": 200, "error": None, "done": True,
                     "ntokens": 6, "max_tokens": 12, "uid": 1, "key": "abc", "input_len": 10}]
            driver = object.__new__(e2e.Driver)
            result = driver.validate_run(run_dir, rows, prompt_set)
            self.assertFalse(result["ok"])
            self.assertTrue(any("ntokens_range" in e for e in result["errors"]))


def _chunk_event(finish_reason=None, content=None, role=None, uid=7):
    delta = {}
    if role is not None:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    return {
        "id": f"cmpl-{uid}",
        "choices": [{"delta": delta, "index": 0, "finish_reason": finish_reason}],
    }


def feed_sse(parser, items, start=10.0, step=0.01):
    now = start
    for item in items:
        if item == "[DONE]":
            parser.feed(b"data: [DONE]\n\n", now)
        else:
            parser.feed(("data: " + json.dumps(item) + "\n\n").encode(), now)
        now += step


class TestUpstreamSseCounting(unittest.TestCase):
    def test_role_only_and_finished_empty_chunk_are_acked_but_not_content(self):
        parser = e2e.SSEParser(0.0)
        feed_sse(parser, [
            _chunk_event(role="assistant"),
            _chunk_event(content="A"),
            _chunk_event(content="B"),
            _chunk_event(),
            _chunk_event(finish_reason="stop"),
            "[DONE]",
        ])
        row = parser.result()
        self.assertEqual(row["ack_chunks"], 4)
        self.assertEqual(row["ntokens"], 4)
        self.assertEqual(row["content_chunks"], 2)
        self.assertEqual(row["content_tokens"], 2)
        self.assertEqual(row["role_only_chunks"], 1)
        self.assertEqual(row["empty_delta_chunks"], 2)
        self.assertEqual(row["finish_chunks"], 1)
        self.assertEqual(row["sse_events"], 5)
        self.assertEqual(row["finish_reasons"], ["stop"])
        self.assertEqual(row["tpot_basis"],
                         "first_last_content_chunk_over_content_chunks_minus_one")
        self.assertAlmostEqual(row["tpot_ms"], 10.0, places=6)
        self.assertAlmostEqual(row["first_content_ms"], 10010.0, places=6)

    def test_single_content_chunk_has_no_tpot(self):
        parser = e2e.SSEParser(0.0)
        feed_sse(parser, [
            _chunk_event(role="assistant"),
            _chunk_event(content="only"),
            _chunk_event(),
            _chunk_event(finish_reason="stop"),
        ])
        row = parser.result()
        self.assertEqual(row["content_chunks"], 1)
        self.assertIsNone(row["tpot_ms"])

    def test_parse_error_counted_in_sse_parse_errors(self):
        parser = e2e.SSEParser(0.0)
        parser.feed(b"data: not-json\n", 1.0)
        row = parser.result()
        self.assertEqual(row["parse_errors"], 1)
        self.assertEqual(row["sse_events"], 0)


class TestStepsDeltaGate(unittest.TestCase):
    def _validate(self, *, delta, long_delta=0, long_inputs=1):
        with WorkspaceTempDir() as tmp:
            out = Path(tmp)
            rows = build_fixture_rows(long_inputs=long_inputs, target_delta=delta,
                                      long_delta=long_delta)
            run_dir, rows, plan_item = write_fixture_run(
                out, "run", rows=rows, long_inputs=long_inputs)
            driver = object.__new__(e2e.Driver)
            return driver.validate_run(run_dir, rows, make_prompt_set(),
                                       plan_item=plan_item)

    def test_zero_delta_passes(self):
        result = self._validate(delta=0)
        self.assertTrue(result["ok"], result["errors"])
        target = [x for x in result["token_audit"] if x["uid"] == 1][0]
        self.assertEqual(target["steps_delta"], 0)

    def test_minus_one_passes_only_with_matching_probe_evidence(self):
        result = self._validate(delta=-1)
        self.assertTrue(result["ok"], result["errors"])
        target = [x for x in result["token_audit"] if x["uid"] == 1][0]
        self.assertEqual(target["steps_delta"], -1)
        self.assertEqual(target["scheduler_token_events"], 12)

    def test_minus_one_without_probe_evidence_fails(self):
        with WorkspaceTempDir() as tmp:
            out = Path(tmp)
            rows = build_fixture_rows(target_delta=-1)
            run_dir, rows, plan_item = write_fixture_run(out, "run", rows=rows)
            path = run_dir / "scheduler.jsonl"
            events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            events = [ev for ev in events if not (ev.get("e") == "token" and ev.get("uid") == 1)]
            write_jsonl(path, events)
            driver = object.__new__(e2e.Driver)
            result = driver.validate_run(run_dir, rows, make_prompt_set(),
                                         plan_item=plan_item)
            self.assertFalse(result["ok"])
            names = {a["name"] for a in result["scheduler_audit_anomalies"]}
            self.assertIn("missing_token_events", names)
            self.assertIn("steps_delta_unexplained", names)

    def test_minus_two_and_plus_one_fail(self):
        for delta in (-2, 1):
            with self.subTest(delta=delta):
                result = self._validate(delta=delta)
                self.assertFalse(result["ok"])
                names = {a["name"] for a in result["scheduler_audit_anomalies"]}
                self.assertIn("steps_delta_invalid", names)

    def test_long_input_max_tokens_one_with_finished_empty_step_passes(self):
        for long_delta in (-1, 0):
            with self.subTest(long_delta=long_delta):
                result = self._validate(delta=0, long_delta=long_delta)
                self.assertTrue(result["ok"], result["errors"])

    def test_target_token_range_still_enforced(self):
        with WorkspaceTempDir() as tmp:
            out = Path(tmp)
            rows = build_fixture_rows()
            rows[2]["ntokens"] = 6
            rows[2]["ack_chunks"] = 6
            rows[2]["content_chunks"] = 6
            rows[2]["sse_events"] = 7
            rows[2]["steps_delta"] = -6
            run_dir, rows, plan_item = write_fixture_run(out, "run", rows=rows)
            driver = object.__new__(e2e.Driver)
            result = driver.validate_run(run_dir, rows, make_prompt_set(),
                                         plan_item=plan_item)
            self.assertFalse(result["ok"])
            self.assertTrue(any("target_ntokens_range" in e for e in result["errors"]))


class TestJsonlAudit(unittest.TestCase):
    def _validate(self, *, add_bad=None, rows=None):
        with WorkspaceTempDir() as tmp:
            out = Path(tmp)
            rows = rows if rows is not None else build_fixture_rows()
            run_dir, rows, plan_item = write_fixture_run(
                out, "run", rows=rows, add_bad=add_bad)
            driver = object.__new__(e2e.Driver)
            return driver.validate_run(run_dir, rows, make_prompt_set(),
                                       plan_item=plan_item)

    def test_bad_json_in_each_required_file_is_counted(self):
        for rel in ("rows.jsonl", "scheduler.jsonl", "api.jsonl",
                    "workers/worker_shared_detok_0.jsonl"):
            with self.subTest(rel=rel):
                result = self._validate(add_bad={rel: "{not-json"})
                self.assertFalse(result["ok"])
                self.assertEqual(result["bad_json_lines"], 1)
                self.assertIn(rel, result["bad_json_lines_by_file"])

    def test_duplicate_token_event_is_an_audit_anomaly(self):
        with WorkspaceTempDir() as tmp:
            out = Path(tmp)
            rows = build_fixture_rows()
            run_dir, rows, plan_item = write_fixture_run(out, "run", rows=rows)
            path = run_dir / "scheduler.jsonl"
            events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            target_event = next(ev for ev in events if ev.get("e") == "token" and ev.get("uid") == 1)
            events.append(dict(target_event))
            write_jsonl(path, events)
            driver = object.__new__(e2e.Driver)
            result = driver.validate_run(run_dir, rows, make_prompt_set(),
                                         plan_item=plan_item)
            self.assertFalse(result["ok"])
            self.assertGreater(result["scheduler_audit_total"], 0)
            names = {a["name"] for a in result["scheduler_audit_anomalies"]}
            self.assertIn("duplicate_token_event", names)
            self.assertIn("extra_token_events", names)

    def test_unknown_uid_is_an_audit_anomaly(self):
        with WorkspaceTempDir() as tmp:
            out = Path(tmp)
            rows = build_fixture_rows()
            run_dir, rows, plan_item = write_fixture_run(out, "run", rows=rows)
            path = run_dir / "scheduler.jsonl"
            events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            events.append({"e": "token", "uid": 999, "tok": 1, "finished": 0, "t": 999999})
            write_jsonl(path, events)
            driver = object.__new__(e2e.Driver)
            result = driver.validate_run(run_dir, rows, make_prompt_set(),
                                         plan_item=plan_item)
            self.assertFalse(result["ok"])
            self.assertIn("unknown_uid",
                          {a["name"] for a in result["scheduler_audit_anomalies"]})

    def test_client_steps_mismatch_is_an_audit_anomaly(self):
        result = self._validate(rows=build_fixture_rows(target_delta=-2))
        self.assertFalse(result["ok"])
        self.assertIn("steps_delta_invalid",
                      {a["name"] for a in result["scheduler_audit_anomalies"]})


class TestWarmupAndKeys(unittest.TestCase):
    def test_warmup_count_and_isolation(self):
        rows = build_fixture_rows()
        warm = [r for r in rows if r.get("warmup")]
        self.assertEqual(len(warm), 2)
        self.assertTrue(all(r["counted"] is False for r in warm))
        self.assertEqual([r["warmup_index"] for r in warm], [0, 1])
        self.assertEqual(len({r["warmup_key"] for r in warm}), 2)
        msgs0, key0, seed0 = e2e.warmup_messages("shared", 1, "midstream", 0)
        msgs1, key1, seed1 = e2e.warmup_messages("split", 1, "head", 0)
        self.assertNotEqual(key0, key1)
        self.assertNotEqual(msgs0[0]["content"], msgs1[0]["content"])
        self.assertNotEqual(seed0, seed1)
        self.assertTrue(key0.startswith("warmup:"))

    def test_one_warmup_fails_validation(self):
        with WorkspaceTempDir() as tmp:
            out = Path(tmp)
            rows = [r for r in build_fixture_rows() if not r.get("warmup") or r["warmup_index"] == 0]
            run_dir, rows, plan_item = write_fixture_run(out, "run", rows=rows)
            driver = object.__new__(e2e.Driver)
            result = driver.validate_run(run_dir, rows, make_prompt_set(),
                                         plan_item=plan_item)
            self.assertFalse(result["ok"])
            self.assertTrue(any("warmup_count" in e for e in result["errors"]))

    def test_duplicate_measured_key_fails(self):
        with WorkspaceTempDir() as tmp:
            out = Path(tmp)
            rows = build_fixture_rows()
            rows[-1]["key"] = rows[2]["key"]
            run_dir, rows, plan_item = write_fixture_run(out, "run", rows=rows)
            driver = object.__new__(e2e.Driver)
            result = driver.validate_run(run_dir, rows, make_prompt_set(),
                                         plan_item=plan_item)
            self.assertFalse(result["ok"])
            self.assertTrue(any("measured_key_unique" in e for e in result["errors"]))


class TestPlanRotation(unittest.TestCase):
    def test_execution_plan_matches_groups_and_rotates(self):
        groups, items = e2e.build_execution_plan(3, "both", ("midstream", "head"))
        self.assertEqual(items, [item for group in groups for item in group])
        self.assertEqual([i["order_index"] for i in items], list(range(len(items))))
        long_items = [i for i in items if i["long_inputs"]]
        for topology in ("shared", "split"):
            for pattern in ("midstream", "head"):
                self.assertEqual(
                    sorted(i["repeat"] for i in long_items
                           if i["topology"] == topology and i["pattern"] == pattern),
                    [0, 1, 2])
        self.assertEqual([i["topology"] for i in long_items],
                         ["shared", "split", "shared", "split"] * 3)

    def test_pilot_and_partial_patterns_only_include_executed_items(self):
        _groups, pilot = e2e.build_execution_plan(1, "1", ("midstream",))
        self.assertEqual(len(pilot), 2)
        self.assertTrue(all(i["pattern"] == "midstream" for i in pilot))
        self.assertTrue(all(i["repeat"] == 0 for i in pilot))
        _groups, partial = e2e.build_execution_plan(2, "1", ("head",))
        self.assertEqual(len(partial), 4)
        self.assertTrue(all(i["pattern"] == "head" for i in partial))

    def test_invalid_pattern_is_rejected(self):
        with self.assertRaises(ValueError):
            e2e.normalize_patterns(("foo",))
        parser = e2e.build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args([
                "run", "--gpu", "GPU-e4bfc7c6-f546-475b-0999-58541c9b1004",
                "--model", "x", "--out", "y", "--patterns", "foo",
            ])

    def test_diagnostic_patterns_are_known(self):
        self.assertEqual(
            e2e.normalize_patterns(("tokenize_only", "prefill_only", "midstream")),
            ("tokenize_only", "prefill_only", "midstream"),
        )
        parser = e2e.build_parser()
        args = parser.parse_args([
            "run", "--gpu", "GPU-e4bfc7c6-f546-475b-0999-58541c9b1004",
            "--model", "x", "--out", "y", "--patterns",
            "tokenize_only,prefill_only,midstream", "--target-token-trigger", "3",
        ])
        self.assertEqual(args.target_token_trigger, 3)


class TestRootCauseHelpers(unittest.TestCase):
    def test_wait_for_target_token_event_ignores_warmup(self):
        with WorkspaceTempDir() as tmp:
            path = Path(tmp) / "scheduler.jsonl"
            events = [
                {"e": "arrive", "uid": 1, "key": "warmup", "input_len": 8},
                {"e": "token", "uid": 1},
                {"e": "token", "uid": 1},
                {"e": "arrive", "uid": 2, "key": "target", "input_len": 29},
                {"e": "token", "uid": 2},
                {"e": "token", "uid": 2},
                {"e": "token", "uid": 2},
                {"e": "token", "uid": 2},
            ]
            path.write_text("\n".join(json.dumps(event) for event in events) + "\n",
                            encoding="utf-8")
            result = e2e.wait_for_target_token_event(
                path, "target", 3, timeout_s=1.0)
            self.assertTrue(result["ok"])
            self.assertEqual(result["target_uid"], 2)
            self.assertEqual(result["token_count"], 3)

    def test_content_stall_metrics_keep_full_visible_sequence(self):
        row = {"chunks": [
            {"kind": "chunk", "t_ms": 0.0, "has_content": False},
            {"kind": "chunk", "t_ms": 5.0, "has_content": True},
            {"kind": "chunk", "t_ms": 10.0, "has_content": True},
            {"kind": "chunk", "t_ms": 31.0, "has_content": True},
            {"kind": "chunk", "t_ms": 32.0, "finish_reason": "stop",
             "has_content": False},
        ]}
        metrics = e2e.content_stall_metrics(row)
        self.assertEqual(metrics["content_chunks"], 3)
        self.assertEqual(metrics["content_gaps_ms"], [5.0, 21.0])
        self.assertEqual(metrics["primary_threshold_ms"], 15.0)
        self.assertEqual(metrics["by_threshold"]["15"]["count"], 1)
        self.assertEqual(metrics["by_threshold"]["10"]["count"], 1)
        self.assertEqual(metrics["by_threshold"]["20"]["count"], 1)
        self.assertNotIn(0.0, [gap for gap in metrics["content_gaps_ms"]])

    def test_tokenize_only_diagnostic_validation_accepts_worker_encode_without_scheduler(self):
        with WorkspaceTempDir() as tmp:
            run_dir = Path(tmp) / "run"
            (run_dir / "workers").mkdir(parents=True)
            prompts = make_prompt_set()
            rows = build_fixture_rows(pattern="tokenize_only")
            long_row = rows[-1]
            long_row["diagnostic_mode"] = "tokenize_only"
            long_row["encoded_length"] = prompts["long"]["input_len"]
            write_jsonl(run_dir / "rows.jsonl", rows)
            sched = [{"e": "boot", "max_seq_len": 4096}]
            for row in rows:
                if row.get("request_kind") == "long_input":
                    continue
                uid = int(row["uid"])
                sched.append({"e": "arrive", "uid": uid,
                              "key": row.get("key") or row.get("warmup_key")})
                for i in range(int(row.get("max_tokens") or 0)):
                    sched.append({"e": "token", "uid": uid, "tok": i})
            write_jsonl(run_dir / "scheduler.jsonl", sched)
            api = [{"e": "api_boot"}, {"e": "api_recv", "uid": 1},
                   {"e": "api_stream_start", "uid": 1}]
            write_jsonl(run_dir / "api.jsonl", api)
            write_jsonl(run_dir / "workers" / "worker_shared_detok_0.jsonl",
                        [{"e": "encode_start", "uids": [100, 101, 1, 2]}])
            driver = object.__new__(e2e.Driver)
            validation = driver.validate_root_cause_run(
                run_dir, rows, prompts, plan_item={"pattern": "tokenize_only"})
            self.assertTrue(validation["ok"], validation["errors"])

    def test_prefill_only_diagnostic_validation_requires_no_worker_encode(self):
        with WorkspaceTempDir() as tmp:
            run_dir = Path(tmp) / "run"
            (run_dir / "workers").mkdir(parents=True)
            prompts = make_prompt_set()
            rows = build_fixture_rows(pattern="prefill_only")
            write_jsonl(run_dir / "rows.jsonl", rows)
            sched = [{"e": "boot", "max_seq_len": 4096}]
            for row in rows:
                uid = int(row["uid"])
                sched.append({"e": "arrive", "uid": uid,
                              "key": row.get("key") or row.get("warmup_key"),
                              "input_len": row.get("input_len")})
                for i in range(int(row.get("max_tokens") or 0)):
                    sched.append({"e": "token", "uid": uid, "tok": i})
            write_jsonl(run_dir / "scheduler.jsonl", sched)
            write_jsonl(run_dir / "api.jsonl", [
                {"e": "api_boot"},
                {"e": "api_recv", "uid": 1}, {"e": "api_stream_start", "uid": 1},
                {"e": "api_recv", "uid": 2}, {"e": "api_stream_start", "uid": 2},
            ])
            write_jsonl(run_dir / "workers" / "worker_tokenizer_0.jsonl",
                        [{"e": "encode_start", "uids": [100, 101, 1]}])
            driver = object.__new__(e2e.Driver)
            validation = driver.validate_root_cause_run(
                run_dir, rows, prompts, plan_item={"pattern": "prefill_only"})
            self.assertTrue(validation["ok"], validation["errors"])


class TestServerConfigDeviation(unittest.TestCase):
    def test_deviation_metadata_and_command(self):
        self.assertEqual(e2e.SERVER_CONFIG["max_seq_len_override"], 4096)
        self.assertEqual(e2e.MATRIX_BASE_SERVER_CONFIG["max_seq_len_override"], 2560)
        self.assertEqual(e2e.expected_actual_max_seq_len(), 4096)
        facts = e2e.config_deviation_facts()
        self.assertEqual(facts["actual_max_seq_len"], 4096)
        self.assertEqual(facts["deviation"]["approval_status"], "approved")
        cmd = e2e.build_server_command("py", "server.py", "model", "shared")
        self.assertEqual(cmd[cmd.index("--max-seq-len-override") + 1], "4096")
        with self.assertRaises(ValueError):
            e2e.build_server_command("py", "server.py", "model", "shared",
                                     dict(e2e.SERVER_CONFIG, max_seq_len_override=2560))


class FakeProc:
    def __init__(self, poll_value=0, pid=4242):
        self.pid = pid
        self._poll = poll_value
        self.returncode = poll_value

    def poll(self):
        return self._poll

    def wait(self, timeout=None):
        return self._poll

    def terminate(self):
        self._poll = -15
        self.returncode = -15


class TestPortAndReadiness(unittest.TestCase):
    def test_check_port_free_detects_listener(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        try:
            port = listener.getsockname()[1]
            result = e2e.check_port_free("127.0.0.1", port)
            self.assertFalse(result["free"])
            self.assertIn("listening", result["reason"])
        finally:
            listener.close()

    def test_wait_http_ready_rejects_exited_process_even_if_http_would_work(self):
        with WorkspaceTempDir() as tmp:
            ready = Path(tmp) / "ready.json"
            ready.write_text(json.dumps({"pid": 123}), encoding="utf-8")
            proc = FakeProc(poll_value=3)
            with mock.patch.object(e2e, "_fetch_models", return_value={"data": []}):
                with self.assertRaises(RuntimeError):
                    e2e.wait_http_ready("127.0.0.1", 1919, timeout_s=0.2,
                                        proc=proc, ready_path=ready, pgid=4242)

    def test_wait_http_ready_rejects_missing_ready_file(self):
        with WorkspaceTempDir() as tmp:
            proc = FakeProc(poll_value=None)
            with mock.patch.object(e2e, "_fetch_models", return_value={"data": []}):
                with self.assertRaises(RuntimeError):
                    e2e.wait_http_ready("127.0.0.1", 1919, timeout_s=0.05,
                                        proc=proc, ready_path=Path(tmp) / "missing.json",
                                        pgid=4242)

    def test_wait_http_ready_rejects_foreign_ready_pid(self):
        with WorkspaceTempDir() as tmp:
            ready = Path(tmp) / "ready.json"
            ready.write_text(json.dumps({"pid": 999}), encoding="utf-8")
            proc = FakeProc(poll_value=None)
            with mock.patch.object(e2e, "pid_in_process_group", return_value=False), \
                    mock.patch.object(e2e, "_fetch_models", return_value={"data": []}):
                with self.assertRaises(RuntimeError):
                    e2e.wait_http_ready("127.0.0.1", 1919, timeout_s=0.05,
                                        proc=proc, ready_path=ready, pgid=4242)

    def test_wait_http_ready_accepts_owned_ready_pid(self):
        with WorkspaceTempDir() as tmp:
            ready = Path(tmp) / "ready.json"
            ready.write_text(json.dumps({"pid": 123}), encoding="utf-8")
            proc = FakeProc(poll_value=None)
            with mock.patch.object(e2e, "pid_in_process_group", return_value=True), \
                    mock.patch.object(e2e, "group_owns_listener", return_value=None), \
                    mock.patch.object(e2e, "_fetch_models", return_value={"data": ["m"]}):
                result = e2e.wait_http_ready("127.0.0.1", 1919, timeout_s=1.0,
                                             proc=proc, ready_path=ready, pgid=4242)
            self.assertEqual(result["ready_pid"], 123)
            self.assertTrue(result["ready_pid_owned"])
            self.assertEqual(result["models"], {"data": ["m"]})


class TestCleanupAndStatus(unittest.TestCase):
    def test_parent_exited_but_group_alive_still_gets_signal(self):
        proc = FakeProc(poll_value=0)
        signals = []
        with mock.patch.object(e2e, "process_group_pids", side_effect=[{555}, set(), set()]), \
                mock.patch.object(e2e, "_killpg_safe",
                                  side_effect=lambda pgid, sig: signals.append((pgid, sig))):
            result = e2e.stop_process_group(proc, timeout_s=0.01, pgid=4242)
        self.assertEqual(signals[0][1], e2e.signal.SIGTERM)
        self.assertTrue(result["group_empty"])
        self.assertFalse(result["forced"])

    def test_sigterm_timeout_upgrades_to_sigkill(self):
        proc = FakeProc(poll_value=0)
        signals = []
        with mock.patch.object(e2e, "process_group_pids",
                              side_effect=[{555}, {555}, set(), set()]), \
                mock.patch.object(e2e, "_killpg_safe",
                                  side_effect=lambda pgid, sig: signals.append((pgid, sig))):
            result = e2e.stop_process_group(proc, timeout_s=-1.0, pgid=4242)
        self.assertIn(e2e.SIGKILL, [sig for _pgid, sig in signals])
        self.assertTrue(result["forced"])
        self.assertTrue(result["group_empty"])

    def test_normal_sigterm_reports_group_empty(self):
        proc = FakeProc(poll_value=0)
        signals = []
        with mock.patch.object(e2e, "process_group_pids", side_effect=[{555}, set(), set()]), \
                mock.patch.object(e2e, "_killpg_safe",
                                  side_effect=lambda pgid, sig: signals.append((pgid, sig))):
            result = e2e.stop_process_group(proc, timeout_s=0.01, pgid=4242)
        self.assertEqual([sig for _pgid, sig in signals], [e2e.signal.SIGTERM])
        self.assertTrue(result["group_empty"])
        self.assertFalse(result["forced"])

    def test_cleanup_failure_blocks_done_and_valid_summary(self):
        self.assertEqual(e2e.classify_run_status(None, False, False, True),
                         "failed_cleanup")
        with WorkspaceTempDir() as tmp:
            out = Path(tmp)
            write_fixture_run(out, "01_shared_1_midstream_r0", cleanup_released=False)
            summary = e2e.summarize(out)
            group = summary["groups"]["shared:long1:midstream"]
            self.assertEqual(group["valid_count"], 0)
            self.assertFalse(summary["gates_ok"])


class TestProvenancePrepare(unittest.TestCase):
    def _setup(self, tmp: Path, *, mutate_script: bool = False):
        import argparse
        import hashlib

        repo = tmp / "repo"
        scripts = repo / "scripts"
        scripts.mkdir(parents=True)
        source_dir = Path(e2e.__file__).resolve().parent
        for name in ("v04_gpu_e2e.py", "v04_server.py", "v04_probe.py",
                     "v02_worker.py", "v02_probe.py"):
            shutil.copyfile(source_dir / name, scripts / name)
        if mutate_script:
            with (scripts / "v04_gpu_e2e.py").open("a", encoding="utf-8") as handle:
                handle.write("\n# altered copy\n")
        minisgl = repo / "third_party" / "mini-sglang"
        minisgl.mkdir(parents=True)
        model = tmp / "testrev"
        model.mkdir()
        (model / "model.safetensors").write_bytes(b"weights")
        weight_sha = hashlib.sha256(b"weights").hexdigest()
        args = argparse.Namespace(
            gpu="GPU-e4bfc7c6-f546-475b-0999-58541c9b1004",
            model=str(model),
            out=str(tmp / "out"),
            server_script=str(scripts / "v04_server.py"),
            client_dir=None,
            repo_root=str(repo),
            minisgl_root=str(minisgl),
            output_tokens=12,
            long_tokens=3000,
            repeat=3,
            midstream_delay_ms=60,
            head_delay_ms=30,
            pilot=False,
            host="127.0.0.1",
            port=1919,
        )
        return args, repo, minisgl, weight_sha

    def _run_prepare(self, tmp: Path, *, git_error: str | None = None,
                     minisgl_head: str | None = None,
                     repo_status: str = "", minisgl_status: str = "",
                     weight_mismatch: bool = False,
                     mutate_script: bool = False):
        args, repo, minisgl, weight_sha = self._setup(tmp, mutate_script=mutate_script)
        expected_weight = "0" * 64 if weight_mismatch else weight_sha
        http_head = "a" * 40
        real_head = minisgl_head if minisgl_head is not None else e2e.MINISGL_COMMIT

        def fake_check_output(command, env=None, timeout=20.0):
            if command[:1] == ["git"]:
                root = command[2]
                op = command[3]
                if Path(root).resolve() == repo.resolve():
                    if git_error == "repo":
                        raise RuntimeError("repo git failed")
                    return http_head if op == "rev-parse" else repo_status
                if git_error == "minisgl":
                    raise RuntimeError("minisgl git failed")
                return real_head if op == "rev-parse" else minisgl_status
            if command[:1] == ["nvidia-smi"]:
                return "GPU-x,RTX 4090,24564,4,24560,550,0"
            if command[:1] == [sys.executable]:
                return "1.0"
            raise RuntimeError(f"unexpected command: {command}")

        with mock.patch.object(e2e, "check_output", side_effect=fake_check_output), \
                mock.patch.object(e2e, "REV", "testrev"), \
                mock.patch.object(e2e, "WEIGHT_SHA256", expected_weight):
            driver = e2e.Driver(args)
            raised = None
            try:
                driver.prepare()
            except SystemExit as exc:
                raised = exc
            env_path = Path(args.out) / "env.json"
            facts = json.loads(env_path.read_text(encoding="utf-8")) if env_path.exists() else None
            return raised, facts, args

    def test_all_provenance_fields_present_on_success(self):
        with WorkspaceTempDir() as tmp:
            raised, facts, args = self._run_prepare(Path(tmp))
            self.assertIsNone(raised)
            self.assertTrue(facts["provenance_ok"], facts["provenance_errors"])
            self.assertEqual(facts["repo_root"], str(Path(args.repo_root).resolve()))
            self.assertEqual(facts["minisgl_head"], e2e.MINISGL_COMMIT)
            self.assertEqual(facts["model_revision_observed"], "testrev")
            self.assertTrue(facts["scripts_match_repo"])
            for field in ("driver_script_sha256", "server_script_sha256",
                          "probe_script_sha256", "v02_worker_sha256",
                          "v02_probe_sha256"):
                self.assertTrue(facts[field])
            self.assertEqual(facts["actual_max_seq_len"], 4096)
            self.assertEqual(facts["config_deviation"]["deviation"]["approval_status"],
                             "approved")

    def test_rejection_cases_write_env_evidence(self):
        scenarios = {
            "repo git failure": dict(git_error="repo"),
            "minisgl git failure": dict(git_error="minisgl"),
            "minisgl commit mismatch": dict(minisgl_head="b" * 40),
            "dirty repo": dict(repo_status=" M docs/progress.md"),
            "dirty minisgl": dict(minisgl_status="?? extra"),
            "weight mismatch": dict(weight_mismatch=True),
            "script copy mismatch": dict(mutate_script=True),
        }
        for name, kwargs in scenarios.items():
            with self.subTest(name=name), WorkspaceTempDir() as tmp:
                raised, facts, args = self._run_prepare(Path(tmp), **kwargs)
                self.assertIsNotNone(raised)
                self.assertIsNotNone(facts)
                self.assertFalse(facts["provenance_ok"])
                self.assertTrue(facts["provenance_errors"])


class TestSummaryAndAnalyze(unittest.TestCase):
    def test_output_equivalence_is_a_hard_gate(self):
        with WorkspaceTempDir() as tmp:
            out = Path(tmp)
            write_fixture_run(out, "01_shared_1_midstream_r0",
                              order_index=0, target_hash="aaaaaaaaaaaaaaaa")
            write_fixture_run(out, "02_shared_1_midstream_r1",
                              order_index=1, target_hash="aaaaaaaaaaaaaaaa")
            write_fixture_run(out, "03_split_1_midstream_r0", topology="split",
                              order_index=2, target_hash="aaaaaaaaaaaaaaaa")
            summary = e2e.summarize(out)
            group = summary["groups"]["shared:long1:midstream"]
            self.assertEqual(group["valid_count"], 2)
            self.assertTrue(group["output_equivalence_ok"])
            self.assertTrue(summary["gates_ok"])
            self.assertTrue(summary["cross_topology_output_equivalence_ok"])

            write_fixture_run(out, "04_shared_1_midstream_r2",
                              order_index=3, target_hash="bbbbbbbbbbbbbbbb")
            summary = e2e.summarize(out)
            group = summary["groups"]["shared:long1:midstream"]
            self.assertFalse(group["output_equivalence_ok"])
            self.assertIn("target text_sha256 mismatch",
                          " ".join(group["output_equivalence_reasons"]))
            self.assertFalse(summary["gates_ok"])

    def test_engine_tokens_allow_only_trailing_client_ack_omission(self):
        with WorkspaceTempDir() as tmp:
            out = Path(tmp)
            for topology, order in (("shared", 0), ("split", 2)):
                full_rows = build_fixture_rows(
                    target_delta=0, target_content_chunks=12,
                    target_hash="ffffffffffffffff", target_text="full",
                    topology=topology, pattern="midstream")
                short_rows = build_fixture_rows(
                    target_delta=-1, target_content_chunks=11,
                    target_hash="1111111111111111", target_text="ful",
                    topology=topology, pattern="midstream")
                write_fixture_run(out, f"0{order}_{topology}_1_midstream_r0",
                                  rows=full_rows, order_index=order,
                                  topology=topology)
                write_fixture_run(out, f"0{order + 1}_{topology}_1_midstream_r1",
                                  rows=short_rows, order_index=order + 1,
                                  topology=topology)
            summary = e2e.summarize(out)
            group = summary["groups"]["shared:long1:midstream"]
            self.assertTrue(group["output_equivalence_ok"],
                            group["output_equivalence_reasons"])
            self.assertTrue(summary["cross_topology_output_equivalence_ok"])
            self.assertTrue(summary["gates_ok"], summary["gate_failures"])
            self.assertIn(
                "01_shared_1_midstream_r1",
                group["output_equivalence"]["client"]["allowed_tail_missing_runs"])

    def test_engine_token_mismatch_is_not_masked_by_identical_client_text(self):
        with WorkspaceTempDir() as tmp:
            out = Path(tmp)
            run_dir, _, _ = write_fixture_run(
                out, "01_shared_1_midstream_r0", order_index=0)
            write_fixture_run(out, "02_shared_1_midstream_r1", order_index=1)
            path = run_dir / "scheduler.jsonl"
            events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            target_event = next(ev for ev in events
                                if ev.get("e") == "token" and ev.get("uid") == 1)
            target_event["tok"] = 999
            write_jsonl(path, events)
            summary = e2e.summarize(out)
            group = summary["groups"]["shared:long1:midstream"]
            self.assertFalse(group["output_equivalence_ok"])
            self.assertIn("target engine token sequence mismatch",
                          " ".join(group["output_equivalence_reasons"]))

    def test_client_text_difference_must_be_a_trailing_prefix(self):
        with WorkspaceTempDir() as tmp:
            out = Path(tmp)
            full_rows = build_fixture_rows(
                target_delta=0, target_content_chunks=12,
                target_hash="ffffffffffffffff", target_text="full")
            bad_rows = build_fixture_rows(
                target_delta=-1, target_content_chunks=11,
                target_hash="1111111111111111", target_text="bad")
            write_fixture_run(out, "01_shared_1_midstream_r0", rows=full_rows, order_index=0)
            write_fixture_run(out, "02_shared_1_midstream_r1", rows=bad_rows, order_index=1)
            summary = e2e.summarize(out)
            group = summary["groups"]["shared:long1:midstream"]
            self.assertFalse(group["output_equivalence_ok"])
            self.assertIn("not a strict prefix", " ".join(group["output_equivalence_reasons"]))

    def test_missing_target_hash_is_not_default_consistent(self):
        with WorkspaceTempDir() as tmp:
            out = Path(tmp)
            write_fixture_run(out, "01_shared_1_midstream_r0", target_hash=None)
            summary = e2e.summarize(out)
            group = summary["groups"]["shared:long1:midstream"]
            self.assertFalse(group["output_equivalence_ok"])
            self.assertIn("missing target text_sha256",
                          " ".join(group["output_equivalence_reasons"]))

    def test_bad_json_run_is_excluded_from_valid_summary(self):
        with WorkspaceTempDir() as tmp:
            out = Path(tmp)
            write_fixture_run(out, "01_shared_1_midstream_r0",
                              add_bad={"scheduler.jsonl": "{not-json"})
            summary = e2e.summarize(out)
            self.assertGreater(summary["bad_json_lines"], 0)
            group = summary["groups"]["shared:long1:midstream"]
            self.assertEqual(group["valid_count"], 0)
            self.assertFalse(summary["gates_ok"])

    def test_analyze_writes_new_dir_and_preserves_input(self):
        with WorkspaceTempDir() as tmp:
            out = Path(tmp) / "run"
            out.mkdir()
            write_fixture_run(out, "01_shared_1_midstream_r0",
                              target_hash="aaaaaaaaaaaaaaaa")
            write_fixture_run(out, "02_split_1_midstream_r0", topology="split",
                              order_index=1, target_hash="aaaaaaaaaaaaaaaa")
            e2e.write_sha256sums(out)
            before = {p.relative_to(out).as_posix(): p.read_bytes()
                      for p in out.rglob("*") if p.is_file()}
            analysis = Path(tmp) / "analysis"
            rc = e2e.analyze(out, analysis)
            self.assertEqual(rc, 0)
            self.assertTrue(analysis.is_dir())
            self.assertTrue((analysis / "SHA256SUMS").exists())
            self.assertTrue(e2e.verify_sha256sums(analysis)["ok"])
            self.assertTrue(e2e.verify_sha256sums(out)["ok"])
            after = {p.relative_to(out).as_posix(): p.read_bytes()
                     for p in out.rglob("*") if p.is_file()}
            self.assertEqual(before, after)

    def test_analyze_rejects_existing_or_nested_output(self):
        with WorkspaceTempDir() as tmp:
            out = Path(tmp) / "run"
            out.mkdir()
            write_fixture_run(out, "01_shared_1_midstream_r0")
            e2e.write_sha256sums(out)
            existing = Path(tmp) / "analysis"
            existing.mkdir()
            self.assertEqual(e2e.analyze(out, existing), 2)
            self.assertEqual(e2e.analyze(out, out / "nested"), 2)
            self.assertFalse((out / "nested").exists())

    def test_analyze_returns_nonzero_on_output_mismatch_and_bad_json(self):
        with WorkspaceTempDir() as tmp:
            out = Path(tmp) / "run"
            out.mkdir()
            write_fixture_run(out, "01_shared_1_midstream_r0", target_hash="aaaaaaaaaaaaaaaa")
            write_fixture_run(out, "02_shared_1_midstream_r1", target_hash="bbbbbbbbbbbbbbbb")
            e2e.write_sha256sums(out)
            self.assertEqual(e2e.analyze(out, Path(tmp) / "analysis"), 1)
            # 坏 JSON 也必须返回非零。
            out2 = Path(tmp) / "bad"
            out2.mkdir()
            write_fixture_run(out2, "01_shared_1_midstream_r0",
                              add_bad={"scheduler.jsonl": "{not-json"})
            e2e.write_sha256sums(out2)
            self.assertEqual(e2e.analyze(out2, Path(tmp) / "analysis2"), 1)


class TestRunPlanArtifact(unittest.TestCase):
    def _driver(self, tmp: Path, *, repeat=2, pilot=False, patterns="midstream,head",
                only="both"):
        import argparse

        out = tmp / "out"
        out.mkdir()
        args = argparse.Namespace(
            gpu="GPU-e4bfc7c6-f546-475b-0999-58541c9b1004",
            model="model", out=str(out), server_script="server.py", client_dir=None,
            repo_root=str(tmp), minisgl_root=str(tmp), repeat=repeat,
            output_tokens=12, long_tokens=3000, long_min_tokens=2850,
            long_max_tokens=3150, patterns=patterns,
            midstream_delay_ms=60, head_delay_ms=30,
            only_long_inputs=only, host="127.0.0.1", port=1919,
            startup_timeout=1.0, pilot=pilot,
        )
        return e2e.Driver(args), out

    def _run_with_fake(self, driver, out, *, gates_ok=True):
        calls = []

        def fake_run_one(self, item, prompts, seq):
            calls.append(item)
            name = f"{seq:02d}_{item['topology']}_{item['long_inputs']}_{item['pattern']}_r{item['repeat']}"
            return {"run_name": name, "plan_item": item, "status": "done",
                    "validation": {}, "errors": []}

        summary = {
            "out": str(out), "all_done": True, "all_statuses": {},
            "groups": {}, "runs": [], "clock_policy": "x",
            "bad_json_lines": 0, "scheduler_audit_total": 0,
            "output_equivalence_ok": gates_ok, "gates_ok": gates_ok, "gate_failures": [],
        }
        with (
            mock.patch.object(e2e.Driver, "prepare", lambda self: None),
            mock.patch.object(e2e.Driver, "build_prompts",
                              lambda self: {"target": {"key": "a", "input_len": 1,
                                                       "max_tokens": 12,
                                                       "messages": []},
                                            "long": {"key": "b", "input_len": 1,
                                                     "max_tokens": 1, "messages": []}}),
            mock.patch.object(e2e.Driver, "run_one", fake_run_one),
            mock.patch.object(e2e, "summarize", lambda out, results=None: dict(summary)),
            mock.patch.object(e2e, "render_summary_md", lambda s: "x"),
            mock.patch.object(e2e, "write_sha256sums", lambda out: 0),
        ):
            rc = driver.run()
        plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
        return rc, calls, plan

    def test_plan_items_match_executed_in_pilot_full_and_partial(self):
        for mode in ({"repeat": 2, "pilot": False, "patterns": "midstream,head", "only": "both"},
                     {"repeat": 3, "pilot": True, "patterns": "midstream,head", "only": "both"},
                     {"repeat": 1, "pilot": False, "patterns": "head", "only": "1"}):
            with self.subTest(mode=mode), WorkspaceTempDir() as tmp:
                driver, out = self._driver(Path(tmp), **mode)
                rc, calls, plan = self._run_with_fake(driver, out)
                self.assertEqual(rc, 0)
                self.assertEqual(plan["items"], calls)
                self.assertTrue(plan["plan_matches_execution"])
                self.assertEqual(plan["planned_items"], calls)
                self.assertEqual(plan["actual_max_seq_len"], 4096)
                self.assertEqual(plan["config_deviation"]["deviation"]["approval_status"],
                                 "approved")

    def test_run_returns_nonzero_when_summary_gate_fails(self):
        with WorkspaceTempDir() as tmp:
            driver, out = self._driver(Path(tmp), repeat=1, patterns="head", only="1")
            rc, _calls, _plan = self._run_with_fake(driver, out, gates_ok=False)
            self.assertEqual(rc, 2)


class TestGpuVisibility(unittest.TestCase):
    UUID = "GPU-e4bfc7c6-f546-475b-0999-58541c9b1004"

    def env(self):
        return {"CUDA_VISIBLE_DEVICES": self.UUID,
                "NVIDIA_VISIBLE_DEVICES": self.UUID}

    def test_mismatched_visibility_env_rejected_without_subprocess(self):
        env = dict(self.env(), CUDA_VISIBLE_DEVICES="GPU-00000000-0000-0000-0000-000000000000")
        with mock.patch.object(e2e.subprocess, "run") as run:
            result = e2e.check_gpu_visibility(self.UUID, env, sys.executable, ".")
        self.assertFalse(result["ok"])
        self.assertTrue(any("CUDA_VISIBLE_DEVICES" in e for e in result["errors"]))
        run.assert_not_called()

    def test_child_runs_v01_visible_device_and_accepts_zero_exit(self):
        with mock.patch.object(
                e2e.subprocess, "run",
                return_value=mock.Mock(returncode=0, stdout="", stderr="")) as run:
            result = e2e.check_gpu_visibility(self.UUID, self.env(), sys.executable, ".")
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["returncode"], 0)
        command = run.call_args.args[0]
        self.assertEqual(command[1], "-c")
        self.assertIn("scripts.v01 import visible_device", command[2])
        self.assertEqual(command[3], self.UUID)

    def test_child_nonzero_exit_is_rejected(self):
        with mock.patch.object(
                e2e.subprocess, "run",
                return_value=mock.Mock(returncode=1, stdout="out", stderr="bad gpu")):
            result = e2e.check_gpu_visibility(self.UUID, self.env(), sys.executable, ".")
        self.assertFalse(result["ok"])
        self.assertEqual(result["stderr"], "bad gpu")
        self.assertTrue(any("返回非零" in e for e in result["errors"]))


class TestSignalAndCleanupSafety(unittest.TestCase):
    UUID = "GPU-e4bfc7c6-f546-475b-0999-58541c9b1004"

    def _driver(self, tmp):
        out = Path(tmp) / "out"
        out.mkdir()
        driver = object.__new__(e2e.Driver)
        driver.out = out
        driver.uuid = self.UUID
        driver.host = "127.0.0.1"
        driver.port = 1919
        driver.model_path = "model"
        driver.server_script = "server.py"
        driver.repo_root = Path(tmp)
        driver.client_dir = None
        driver.args = mock.Mock(head_delay_ms=30, midstream_delay_ms=60,
                                startup_timeout=1.0)
        item = {"topology": "shared", "long_inputs": 0,
                "pattern": "negative_control", "repeat": 0, "order_index": 0}
        prompts = {
            "target": {"messages": [{"role": "user", "content": "x"}],
                       "max_tokens": 12, "key": "abc", "input_len": 10},
            "long": {"messages": [{"role": "user", "content": "y"}],
                     "max_tokens": 1, "key": "def", "input_len": 3000},
        }
        return driver, item, prompts, out

    def test_gpu_load_is_recorded_and_visibility_still_enforced(self):
        with WorkspaceTempDir() as tmp:
            driver, item, prompts, out = self._driver(tmp)
            gpu = {"uuid": self.UUID, "used_mib": 20000, "free_mib": 4564,
                   "utilization_pct": 80}
            apps = [{"pid": 42, "used_mib": 19990}]
            with (
                mock.patch.object(e2e, "_sample_gpu", return_value=(gpu, apps)),
                mock.patch.object(e2e, "check_gpu_visibility",
                                  return_value={"ok": False, "errors": ["wrong device"]}),
                mock.patch.object(e2e.subprocess, "Popen") as launch,
            ):
                result = driver.run_one(item, prompts, 0)
            self.assertEqual(result["status"], "failed_gpu_visibility")
            launch.assert_not_called()
            spec = json.loads((out / result["run_name"] / "spec.json").read_text(encoding="utf-8"))
            self.assertEqual(spec["gpu_before"], gpu)
            self.assertEqual(spec["apps_before"], apps)
            self.assertNotIn("preflight", spec)

    def test_signal_handler_raises_keyboard_interrupt(self):
        with self.assertRaises(KeyboardInterrupt):
            e2e._raise_on_signal(e2e.signal.SIGTERM, None)

    def test_keyboard_interrupt_during_run_cleans_group_and_writes_evidence(self):
        with WorkspaceTempDir() as tmp:
            driver, item, prompts, out = self._driver(tmp)
            proc = FakeProc(poll_value=None, pid=555)
            cleanup = {"pid": 555, "pgid": 555, "group_empty": True, "forced": False}
            with (
                mock.patch.object(e2e, "check_gpu_visibility",
                                  return_value={"ok": True, "errors": []}),
                mock.patch.object(e2e, "check_port_free",
                                  return_value={"free": True, "reason": ""}),
                mock.patch.object(e2e, "build_server_command",
                                  return_value=["python", "server.py"]),
                mock.patch.object(e2e.subprocess, "Popen", return_value=proc),
                mock.patch.object(e2e, "monitor_gpu", lambda *a, **k: None),
                mock.patch.object(e2e, "wait_http_ready",
                                  side_effect=KeyboardInterrupt("interrupt")),
                mock.patch.object(e2e, "stop_process_group",
                                  return_value=dict(cleanup)) as stop,
                mock.patch.object(e2e, "_sample_gpu",
                                  return_value=({"used_mib": 0}, [])),
                mock.patch.object(e2e, "process_group_pids", return_value=set()),
                mock.patch.object(e2e.Driver, "validate_run",
                                  return_value={"ok": True, "errors": [], "checks": []}),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    driver.run_one(item, prompts, 0)
            stop.assert_called_once()
            run_dir = out / "00_shared_0_negative_control_r0"
            run_json = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(run_json["status"], "failed")
            self.assertIn("KeyboardInterrupt", run_json["interrupted"])
            self.assertTrue((run_dir / "cleanup.json").exists())
            cleanup_json = json.loads((run_dir / "cleanup.json").read_text(encoding="utf-8"))
            self.assertTrue(cleanup_json["released"])

    def test_monitor_join_error_does_not_skip_process_group_cleanup(self):
        class BadJoinThread:
            def __init__(self, *args, **kwargs):
                pass

            def start(self):
                pass

            def join(self, timeout=None):
                raise RuntimeError("cannot join thread before it is started")

        with WorkspaceTempDir() as tmp:
            driver, item, prompts, out = self._driver(tmp)
            proc = FakeProc(poll_value=None, pid=555)
            cleanup = {"pid": 555, "pgid": 555, "group_empty": True, "forced": False}
            with (
                mock.patch.object(e2e, "check_gpu_visibility",
                                  return_value={"ok": True, "errors": []}),
                mock.patch.object(e2e, "check_port_free",
                                  return_value={"free": True, "reason": ""}),
                mock.patch.object(e2e, "build_server_command",
                                  return_value=["python", "server.py"]),
                mock.patch.object(e2e.subprocess, "Popen", return_value=proc),
                mock.patch.object(e2e.threading, "Thread",
                                  return_value=BadJoinThread()),
                mock.patch.object(e2e, "wait_http_ready",
                                  side_effect=RuntimeError("request failure")),
                mock.patch.object(e2e, "stop_process_group",
                                  return_value=dict(cleanup)) as stop,
                mock.patch.object(e2e, "_sample_gpu",
                                  return_value=({"used_mib": 0}, [])),
                mock.patch.object(e2e, "process_group_pids", return_value=set()),
                mock.patch.object(e2e.Driver, "validate_run",
                                  return_value={"ok": True, "errors": [], "checks": []}),
            ):
                result = driver.run_one(item, prompts, 0)
            stop.assert_called_once()
            run_dir = out / "00_shared_0_negative_control_r0"
            cleanup_json = json.loads((run_dir / "cleanup.json").read_text(encoding="utf-8"))
            self.assertIn("monitor_cleanup_error", cleanup_json)
            self.assertTrue(result["validation"]["cleanup_released"])


class TestMonitorOwnership(unittest.TestCase):
    def test_own_process_group_is_not_contamination(self):
        with WorkspaceTempDir() as tmp:
            run_dir = Path(tmp)
            stop = e2e.threading.Event()
            samples = [
                ({"used_mib": 15, "free_mib": 24000, "utilization_pct": 0},
                 [{"pid": 733006, "used_mib": 3686}]),
            ]
            calls = {"n": 0}

            def fake_sample(uuid):
                calls["n"] += 1
                if calls["n"] > 1:
                    stop.set()
                return samples[0]

            with (
                mock.patch.object(e2e, "_sample_gpu", side_effect=fake_sample),
                mock.patch.object(e2e, "process_group_pids", return_value={733006}),
                mock.patch.object(e2e, "own_descendant_pids", return_value=set()),
            ):
                e2e.monitor_gpu(run_dir, "GPU-test", 733006, stop, 0.0)
            self.assertFalse((run_dir / "contamination.jsonl").exists())

    def test_process_exiting_between_snapshots_is_not_contamination(self):
        with WorkspaceTempDir() as tmp:
            run_dir = Path(tmp)
            stop = e2e.threading.Event()
            # 第一次采样前仍在，GPU 采样返回时进程已经退出：两次 /proc 查询都看不到它。
            snapshot = {"n": 0}

            def own_descendants(root):
                snapshot["n"] += 1
                return {733006} if snapshot["n"] < 3 else set()

            def sample(uuid):
                return ({"used_mib": 15, "free_mib": 24000, "utilization_pct": 0},
                        [{"pid": 733006, "used_mib": 3686}])

            with (
                mock.patch.object(e2e, "_sample_gpu", side_effect=sample),
                mock.patch.object(e2e, "process_group_pids", return_value=None),
                mock.patch.object(e2e, "own_descendant_pids", side_effect=own_descendants),
            ):
                # 运行一个采样周期后由测试线程停止；这里用 3 个快照保证退出竞态已发生。
                timer = e2e.threading.Timer(0.5, stop.set)
                timer.start()
                e2e.monitor_gpu(run_dir, "GPU-test", 733006, stop, 0.0)
                timer.cancel()
            self.assertFalse((run_dir / "contamination.jsonl").exists())

    def test_foreign_process_is_recorded_as_contamination(self):
        with WorkspaceTempDir() as tmp:
            run_dir = Path(tmp)
            stop = e2e.threading.Event()
            calls = {"n": 0}

            def fake_sample(uuid):
                calls["n"] += 1
                if calls["n"] > 1:
                    stop.set()
                return ({"used_mib": 15, "free_mib": 24000, "utilization_pct": 0},
                        [{"pid": 4242, "used_mib": 100}])

            with (
                mock.patch.object(e2e, "_sample_gpu", side_effect=fake_sample),
                mock.patch.object(e2e, "process_group_pids", return_value={733006}),
                mock.patch.object(e2e, "own_descendant_pids", return_value={733006}),
            ):
                e2e.monitor_gpu(run_dir, "GPU-test", 733006, stop, 0.0)
            self.assertTrue((run_dir / "contamination.jsonl").exists())


class TestStopPolicy(unittest.TestCase):
    def test_cleanup_visibility_or_port_failure_stops(self):
        self.assertTrue(e2e.should_stop_after_result(
            {"status": "failed", "validation": {"cleanup_released": False}}))
        self.assertFalse(e2e.should_stop_after_result(
            {"status": "done", "validation": {"cleanup_released": True}}))
        for status in ("failed_gpu_visibility", "failed_port_in_use"):
            self.assertTrue(e2e.should_stop_after_result({"status": status}))

    def test_run_stops_subsequent_items_after_cleanup_failure(self):
        with WorkspaceTempDir() as tmp:
            driver, out = TestRunPlanArtifact()._driver(
                Path(tmp), repeat=1, patterns="midstream", only="1")
            calls = []

            def fake_run_one(self, item, prompts, seq):
                calls.append(item)
                return {"run_name": f"{seq:02d}", "plan_item": item,
                        "status": "failed",
                        "validation": {"cleanup_released": False},
                        "errors": ["cleanup failed"]}

            summary = {
                "out": str(out), "all_done": False, "all_statuses": {},
                "groups": {}, "runs": [], "clock_policy": "x",
                "bad_json_lines": 0, "scheduler_audit_total": 0,
                "output_equivalence_ok": False,
                "cross_topology_output_equivalence_ok": False,
                "gates_ok": False, "gate_failures": ["cleanup"],
            }
            with (
                mock.patch.object(e2e.Driver, "prepare", lambda self: None),
                mock.patch.object(e2e.Driver, "build_prompts",
                                  lambda self: {"target": {"messages": [], "key": "a",
                                                           "input_len": 1, "max_tokens": 12},
                                                "long": {"messages": [], "key": "b",
                                                         "input_len": 1, "max_tokens": 1}}),
                mock.patch.object(e2e.Driver, "run_one", fake_run_one),
                mock.patch.object(e2e, "summarize", lambda out, results=None: dict(summary)),
                mock.patch.object(e2e, "render_summary_md", lambda s: "x"),
                mock.patch.object(e2e, "write_sha256sums", lambda out: 0),
            ):
                rc = driver.run()
            self.assertEqual(rc, 2)
            self.assertEqual(len(calls), 1)
            plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
            self.assertEqual(len(plan["executed_items"]), 1)
            self.assertFalse(plan["plan_matches_execution"])
            self.assertEqual(len(plan["unexecuted_items"]), 1)


class TestCrossTopologyEquivalence(unittest.TestCase):
    def test_same_output_passes_and_different_or_missing_topology_fails(self):
        with WorkspaceTempDir() as tmp:
            base = Path(tmp)
            same = base / "same"
            same.mkdir()
            write_fixture_run(same, "01_shared_1_midstream_r0",
                              target_hash="aaaaaaaaaaaaaaaa")
            write_fixture_run(same, "02_split_1_midstream_r0", topology="split",
                              order_index=1, target_hash="aaaaaaaaaaaaaaaa")
            summary = e2e.summarize(same)
            self.assertTrue(summary["cross_topology_output_equivalence_ok"])
            self.assertTrue(summary["gates_ok"])
            diff = base / "diff"
            diff.mkdir()
            write_fixture_run(diff, "01_shared_1_midstream_r0",
                              target_hash="aaaaaaaaaaaaaaaa")
            write_fixture_run(diff, "02_split_1_midstream_r0", topology="split",
                              order_index=1, target_hash="bbbbbbbbbbbbbbbb")
            summary = e2e.summarize(diff)
            self.assertFalse(summary["cross_topology_output_equivalence_ok"])
            self.assertTrue(summary["groups"]["shared:long1:midstream"]["output_equivalence_ok"])
            self.assertTrue(summary["groups"]["split:long1:midstream"]["output_equivalence_ok"])
            self.assertFalse(summary["gates_ok"])
            e2e.write_sha256sums(diff)
            self.assertEqual(e2e.analyze(diff, base / "diff-analysis"), 1)
            only_shared = base / "only_shared"
            only_shared.mkdir()
            write_fixture_run(only_shared, "01_shared_1_midstream_r0",
                              target_hash="aaaaaaaaaaaaaaaa")
            summary = e2e.summarize(only_shared)
            self.assertFalse(summary["cross_topology_output_equivalence_ok"])
            self.assertFalse(summary["gates_ok"])


if __name__ == "__main__":
    unittest.main()
