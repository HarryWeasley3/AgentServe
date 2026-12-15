"""AgentServe V0.4 前端与 tokenizer worker 只读阶段探针。

本模块只依赖标准库，可以在没有 torch / minisgl 的开发机上做单元测试。
所有包装器都是“记录后原样调用原实现”，不改变返回值、异常或调用顺序；
事件写入各自 worker 进程独立的 JSONL 文件，时间戳均为该进程的
`time.perf_counter()`。每条事件都带 `t`、`t_unix`、`clock` 和 `pid`，
`worker_boot`/`api_boot` 另带 `monotonic`；本模块不写单独的文件头校准记录。
跨进程时间不得直接相减（矩阵 4.1 要求的文件头校准信息仍是待补项）。

事件语义：
- worker_boot：worker 进程启动，含 role、tokenizer_id、pid、时钟原点；
- encode_start / encode_end：`TokenizeManager.tokenize` 调用前后，含 uids、
  输入文本字符数、输出 token 长度与 dt（服务端进程内单调时钟）；
- detok_start / detok_end：`DetokenizeManager.detokenize` 调用前后，含 uids、
  批量大小与 dt；
- api_recv / api_enqueued：API 收到 HTTP 请求并生成 uid、消息入队完成；
- api_stream_start / api_first_yield / api_stream_end：流式响应生成器阶段；
- api_stream_end：uid 对应的流式响应生成器迭代结束（当前实现不产生 api_done）。
"""

from __future__ import annotations

import json
import os
import socket
import sys
import time
from typing import Any, Callable

Emit = Callable[..., None]


class Recorder:
    """行缓冲 JSONL 记录器；写入失败时停用记录，不影响推理/API 进程。"""

    def __init__(self, path: str) -> None:
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        self.path = path
        self.dropped = 0
        self.error: str | None = None
        self._handle = open(path, "a", encoding="utf-8", buffering=1)

    def emit(self, event: str, **fields: Any) -> None:
        if self._handle is None or self._handle.closed:
            return
        record = {
            "e": event,
            "t": time.perf_counter(),
            "t_unix": time.time(),
            "clock": "perf_counter",
            "pid": os.getpid(),
        }
        record.update(fields)
        try:
            self._handle.write(
                json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n"
            )
        except Exception as exc:  # pragma: no cover - 防御性分支
            self.dropped += 1
            self.error = f"{type(exc).__name__}: {exc}"
            if self.dropped == 1:
                print(f"[v04-probe] recorder disabled: {self.error}", file=sys.stderr)
            try:
                self._handle.close()
            except Exception:
                pass

    def close(self) -> None:
        if self._handle is not None and not self._handle.closed:
            self._handle.close()


def _uids_of(msgs: Any) -> list[int]:
    return [int(getattr(msg, "uid", -1)) for msg in msgs]


def _text_chars(msgs: Any) -> int:
    total = 0
    for msg in msgs:
        text = getattr(msg, "text", "")
        if isinstance(text, list):
            total += sum(len(str(item.get("content", ""))) for item in text
                         if isinstance(item, dict))
        else:
            total += len(str(text))
    return total


def _token_len(item: Any) -> int:
    """安全获取单条 tokenize 结果的 token 数。

    上游 `TokenizeManager.tokenize` 返回的通常是 `[1, N]` 的 tensor，
    `len(tensor)` 只会得到 1，因此优先用 `numel()`；也兼容 list/tuple。
    任何无法识别的类型记 -1，绝不影响原调用。
    """
    try:
        if hasattr(item, "numel"):
            return int(item.numel())
        return int(len(item))
    except Exception:
        return -1


def install_worker_probe(
    tokenize_cls: Any,
    detokenize_cls: Any,
    record: Emit,
    *,
    role: str,
    tokenizer_id: int,
) -> None:
    """包装 TokenizeManager.tokenize 与 DetokenizeManager.detokenize。

    上游 `minisgl.tokenizer.server.tokenize_worker` 在 worker 进程里构造这两个
    管理器并同步调用它们；包装只记录开始/结束与耗时，不改变批处理、顺序或
    返回对象。shared 模式下两个方法的记录落在同一个 worker 文件里，可直接
    看到 encode 与 detok 在同一进程串行的先后顺序。
    """
    record(
        "worker_boot",
        role=role,
        tokenizer_id=int(tokenizer_id),
        host=socket.gethostname(),
        monotonic=time.monotonic(),
    )
    original_tokenize = tokenize_cls.tokenize
    original_detokenize = detokenize_cls.detokenize

    def tokenize(self: Any, msgs: Any) -> Any:
        start = time.perf_counter()
        uids = _uids_of(msgs)
        record("encode_start", uids=uids, n=len(uids), text_chars=_text_chars(msgs))
        try:
            result = original_tokenize(self, msgs)
        except BaseException as exc:
            record("encode_error", uids=uids, error=f"{type(exc).__name__}: {exc}",
                   dt=time.perf_counter() - start)
            raise
        try:
            lengths = [_token_len(item) for item in result]
        except Exception:
            lengths = []
        record("encode_end", uids=uids, n=len(uids), token_lens=lengths,
               dt=time.perf_counter() - start)
        return result

    def detokenize(self: Any, msgs: Any) -> Any:
        start = time.perf_counter()
        uids = _uids_of(msgs)
        record("detok_start", uids=uids, n=len(uids))
        try:
            result = original_detokenize(self, msgs)
        except BaseException as exc:
            record("detok_error", uids=uids, error=f"{type(exc).__name__}: {exc}",
                   dt=time.perf_counter() - start)
            raise
        record("detok_end", uids=uids, n=len(uids), dt=time.perf_counter() - start)
        return result

    tokenize_cls.tokenize = tokenize
    detokenize_cls.detokenize = detokenize


def install_api_probe(frontend_cls: Any, record: Emit) -> None:
    """包装 FrontendManager 的请求接收与流式响应生成器阶段（只读）。"""
    record(
        "api_boot",
        role="api",
        host=socket.gethostname(),
        monotonic=time.monotonic(),
    )
    original_send_one = frontend_cls.send_one
    original_stream = frontend_cls.stream_chat_completions

    async def send_one(self: Any, msg: Any) -> Any:
        uid = int(getattr(msg, "uid", -1))
        start = time.perf_counter()
        record("api_recv", uid=uid, msg_type=type(msg).__name__)
        result = await original_send_one(self, msg)
        record("api_enqueued", uid=uid, dt=time.perf_counter() - start)
        return result

    async def stream_chat_completions(self: Any, uid: int) -> Any:
        uid = int(uid)
        record("api_stream_start", uid=uid)
        first = True
        try:
            async for chunk in original_stream(self, uid):
                if first:
                    record("api_first_yield", uid=uid)
                    first = False
                yield chunk
        except BaseException as exc:
            record("api_stream_error", uid=uid, error=f"{type(exc).__name__}: {exc}")
            raise
        record("api_stream_end", uid=uid)

    frontend_cls.send_one = send_one
    frontend_cls.stream_chat_completions = stream_chat_completions
