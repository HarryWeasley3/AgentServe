"""AgentServe V0.4 探针版 Mini-SGLang 启动器。

派生自上游 `minisgl/server/launch.py`（固定 commit
9a91cfafe754aa85daee49998176275667eb58f2）。与上游相比只有三点：
1. 调度器子进程使用 `v02_worker.run_probed_scheduler`，保留既有调度器事件；
2. tokenizer/detokenizer worker 与 API 进程安装只读阶段探针（v04_probe）。
3. 根因诊断接口：`/v04/tokenize-only` 让同一个 worker 编码但不发 backend
   UserMsg；`/v04/pretokenized` 把预分词 token ID 直接送入 backend UserMsg。
   两者只新增项目消息类型，调度器与上游调度策略未改动。

同时修复了本地旧启动器 `scripts/v02_server.py` 在 split 拓扑下的参数缺陷：
旧代码启动 tokenizer worker 时缺少 `frontend_addr` 与 `local_bs`，且 `create`
使用 `frontend_create_tokenizer_link`；本启动器与上游一致地使用
`frontend_addr=server_args.zmq_frontend_addr`、`local_bs=1`、
`create=server_args.tokenizer_create_addr`，detokenizer 与 tokenizer worker
的地址分别取 `zmq_detokenizer_addr` 与 `zmq_tokenizer_addr`。

进程拓扑（与上游一致）：
- world_size 个 scheduler（primary rank 发 ack 与 ready 文件）；
- 1 个 detokenizer worker（addr=zmq_detokenizer_addr）；
- num_tokenizer 个 tokenizer worker（addr=zmq_tokenizer_addr）。
`--num-tokenizer 0`（默认，shared）时只有 detokenizer worker，它同时处理
DetokenizeMsg 与 TokenizeMsg；`--num-tokenizer 1`（split）时两者分开。

环境变量：
- AGENTSERVE_V02_PROBE / AGENTSERVE_V02_READY：调度器事件与 ready 文件；
- AGENTSERVE_V04_API_PROBE：API 进程阶段事件 JSONL；
- AGENTSERVE_V04_WORKER_DIR：worker 阶段事件目录，每个 worker 一个文件。
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import sys
from dataclasses import replace
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


_DIAGNOSTIC = None


def diagnostic_support() -> Any:
    """Lazily load server-only diagnostic messages and register their codecs.

    Keeping minisgl/torch imports here lets the host-side standard-library
    tests import this module without the GPU environment.
    """
    global _DIAGNOSTIC
    if _DIAGNOSTIC is None:
        from dataclasses import dataclass
        from types import SimpleNamespace

        import torch
        from minisgl.core import SamplingParams
        from minisgl.message import (
            AbortBackendMsg,
            AbortMsg,
            BaseBackendMsg,
            BaseFrontendMsg,
            BaseTokenizerMsg,
            BatchBackendMsg,
            BatchFrontendMsg,
            BatchTokenizerMsg,
            DetokenizeMsg,
            TokenizeMsg,
            UserMsg,
            UserReply,
        )
        import minisgl.message.tokenizer as tokenizer_messages

        @dataclass
        class TokenizeOnlyMsg(BaseTokenizerMsg):
            uid: int
            text: Any
            sampling_params: SamplingParams

        @dataclass
        class PretokenizedMsg(BaseTokenizerMsg):
            uid: int
            input_ids: list[int]
            sampling_params: SamplingParams

        # BaseTokenizerMsg.decoder resolves classes by name from this module's
        # globals. Register the project-only message types in both API and worker
        # processes; upstream message definitions stay unchanged.
        tokenizer_messages.TokenizeOnlyMsg = TokenizeOnlyMsg
        tokenizer_messages.PretokenizedMsg = PretokenizedMsg
        _DIAGNOSTIC = SimpleNamespace(
            TokenizeOnlyMsg=TokenizeOnlyMsg,
            PretokenizedMsg=PretokenizedMsg,
            SamplingParams=SamplingParams,
            AbortMsg=AbortMsg,
            AbortBackendMsg=AbortBackendMsg,
            BaseBackendMsg=BaseBackendMsg,
            BaseFrontendMsg=BaseFrontendMsg,
            BatchBackendMsg=BatchBackendMsg,
            BatchFrontendMsg=BatchFrontendMsg,
            BatchTokenizerMsg=BatchTokenizerMsg,
            DetokenizeMsg=DetokenizeMsg,
            TokenizeMsg=TokenizeMsg,
            UserMsg=UserMsg,
            UserReply=UserReply,
            torch=torch,
        )
    return _DIAGNOSTIC


def _v04_tokenize_worker(
    *,
    tokenizer_path: str,
    addr: str,
    create: bool,
    backend_addr: str,
    frontend_addr: str,
    local_bs: int,
    tokenizer_id: int = -1,
    model_source: str = "huggingface",
    ack_queue: Any = None,
) -> None:
    """Word-for-word worker loop with project-only diagnostic messages."""
    diag = diagnostic_support()
    from minisgl.tokenizer.detokenize import DetokenizeManager
    from minisgl.tokenizer.tokenize import TokenizeManager
    from minisgl.utils import ZmqPullQueue, ZmqPushQueue, init_logger, load_tokenizer

    send_backend = ZmqPushQueue(backend_addr, create=False, encoder=diag.BaseBackendMsg.encoder)
    send_frontend = ZmqPushQueue(frontend_addr, create=False, encoder=diag.BaseFrontendMsg.encoder)
    recv_listener = ZmqPullQueue(addr, create=create, decoder=diag.BatchTokenizerMsg.decoder)
    assert local_bs > 0
    tokenizer = load_tokenizer(tokenizer_path)
    logger = init_logger(__name__, f"tokenizer_{tokenizer_id}")
    tokenize_manager = TokenizeManager(tokenizer)
    detokenize_manager = DetokenizeManager(tokenizer)

    if ack_queue is not None:
        ack_queue.put(f"Tokenize server {tokenizer_id} is ready")

    def unwrap(message: Any) -> list[Any]:
        if isinstance(message, diag.BatchTokenizerMsg):
            return list(message.data)
        return [message]

    with diag.torch.inference_mode():
        while True:
            pending_msg = unwrap(recv_listener.get())
            while len(pending_msg) < local_bs and not recv_listener.empty():
                pending_msg.extend(unwrap(recv_listener.get()))

            detokenize_msg = [m for m in pending_msg if isinstance(m, diag.DetokenizeMsg)]
            tokenize_msg = [m for m in pending_msg if isinstance(m, diag.TokenizeMsg)]
            tokenize_only_msg = [
                m for m in pending_msg if isinstance(m, diag.TokenizeOnlyMsg)
            ]
            pretokenized_msg = [
                m for m in pending_msg if isinstance(m, diag.PretokenizedMsg)
            ]
            abort_msg = [m for m in pending_msg if isinstance(m, diag.AbortMsg)]
            assert (
                len(detokenize_msg) + len(tokenize_msg) + len(tokenize_only_msg)
                + len(pretokenized_msg) + len(abort_msg) == len(pending_msg)
            )

            if detokenize_msg:
                replies = detokenize_manager.detokenize(detokenize_msg)
                data = [
                    diag.UserReply(
                        uid=msg.uid,
                        incremental_output=reply,
                        finished=msg.finished,
                    )
                    for msg, reply in zip(detokenize_msg, replies, strict=True)
                ]
                send_frontend.put(
                    data[0] if len(data) == 1 else diag.BatchFrontendMsg(data=data))

            if tokenize_msg:
                tensors = tokenize_manager.tokenize(tokenize_msg)
                data = [
                    diag.UserMsg(
                        uid=msg.uid,
                        input_ids=tensor,
                        sampling_params=msg.sampling_params,
                    )
                    for msg, tensor in zip(tokenize_msg, tensors, strict=True)
                ]
                send_backend.put(data[0] if len(data) == 1 else diag.BatchBackendMsg(data=data))

            if tokenize_only_msg:
                tensors = tokenize_manager.tokenize(tokenize_only_msg)
                for msg, tensor in zip(tokenize_only_msg, tensors, strict=True):
                    token_ids = tensor.view(-1).tolist()
                    send_frontend.put(
                        diag.UserReply(
                            uid=msg.uid,
                            incremental_output=json.dumps(
                                {"input_ids": token_ids, "length": len(token_ids)}
                            ),
                            finished=True,
                        )
                    )

            if pretokenized_msg:
                data = [
                    diag.UserMsg(
                        uid=msg.uid,
                        input_ids=diag.torch.tensor(msg.input_ids, dtype=diag.torch.int32),
                        sampling_params=msg.sampling_params,
                    )
                    for msg in pretokenized_msg
                ]
                send_backend.put(data[0] if len(data) == 1 else diag.BatchBackendMsg(data=data))

            if abort_msg:
                data = [diag.AbortBackendMsg(uid=msg.uid) for msg in abort_msg]
                send_backend.put(data[0] if len(data) == 1 else diag.BatchBackendMsg(data=data))


def worker_topology(server_args: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """返回 (detokenizer kwargs, tokenizer kwargs 列表)，与上游 launch.py 对齐。"""
    num_tokenizers = int(server_args.num_tokenizer)
    detok = {
        "tokenizer_path": server_args.model_path,
        "addr": server_args.zmq_detokenizer_addr,
        "backend_addr": server_args.zmq_backend_addr,
        "frontend_addr": server_args.zmq_frontend_addr,
        "local_bs": 1,
        "create": server_args.tokenizer_create_addr,
        "tokenizer_id": num_tokenizers,
    }
    tokenizers = []
    for i in range(num_tokenizers):
        tokenizers.append({
            "tokenizer_path": server_args.model_path,
            "addr": server_args.zmq_tokenizer_addr,
            "backend_addr": server_args.zmq_backend_addr,
            "frontend_addr": server_args.zmq_frontend_addr,
            "local_bs": 1,
            "create": server_args.tokenizer_create_addr,
            "tokenizer_id": i,
        })
    return detok, tokenizers


def _run_probed_worker(
    kwargs: dict[str, Any],
    *,
    role: str,
    tokenizer_id: int,
    probe_dir: str | None,
    ack_queue: Any,
) -> None:
    """在子进程内安装只读 worker 探针，再运行 V0.4 诊断版 worker。"""
    from minisgl.tokenizer.detokenize import DetokenizeManager
    from minisgl.tokenizer.tokenize import TokenizeManager

    import v04_probe

    recorder = None
    if probe_dir:
        os.makedirs(probe_dir, exist_ok=True)
        path = os.path.join(
            probe_dir,
            f"worker_{role}_{tokenizer_id}.jsonl",
        )
        recorder = v04_probe.Recorder(path)
        v04_probe.install_worker_probe(
            TokenizeManager,
            DetokenizeManager,
            recorder.emit,
            role=role,
            tokenizer_id=tokenizer_id,
        )
    try:
        _v04_tokenize_worker(ack_queue=ack_queue, **kwargs)
    finally:
        if recorder is not None:
            recorder.close()


def main() -> int:
    from fastapi import Request
    from fastapi.responses import StreamingResponse
    from minisgl.distributed import DistributedInfo
    from minisgl.server import api_server as api_server_module
    from minisgl.server.api_server import FrontendManager, run_api_server
    from minisgl.server.args import parse_args
    from minisgl.utils import init_logger

    import v04_probe
    from v02_worker import run_probed_scheduler

    # v04_server uses postponed annotation evaluation. FastAPI resolves the
    # `request: Request` route parameter through this module's globals, while
    # the import intentionally stays inside main() so host CPU tests do not
    # require FastAPI.
    globals()["Request"] = Request
    diag = diagnostic_support()
    logger = init_logger(__name__, "initializer")
    server_args, run_shell = parse_args(sys.argv[1:], False)
    if run_shell:
        raise SystemExit("v04_server 不支持 --shell-mode")
    if not os.environ.get("AGENTSERVE_V02_PROBE"):
        raise SystemExit("必须设置 AGENTSERVE_V02_PROBE 指向调度器事件文件")
    api_probe_path = os.environ.get("AGENTSERVE_V04_API_PROBE")
    api_recorder = None
    if api_probe_path:
        api_recorder = v04_probe.Recorder(api_probe_path)
        v04_probe.install_api_probe(FrontendManager, api_recorder.emit)

    def _sampling_params(body: dict[str, Any]) -> Any:
        return diag.SamplingParams(
            temperature=float(body.get("temperature", 0.0)),
            top_k=int(body.get("top_k", 1)),
            top_p=float(body.get("top_p", 1.0)),
            ignore_eos=bool(body.get("ignore_eos", True)),
            max_tokens=int(body.get("max_tokens", 1)),
        )

    @api_server_module.app.post("/v04/tokenize-only")
    async def v04_tokenize_only(request: Request) -> Any:
        """Tokenize through the same worker queue, but never call the scheduler."""
        body = await request.json()
        state = api_server_module.get_global_state()
        uid = state.new_user()
        text = body.get("messages") if body.get("messages") is not None else body.get("prompt")
        await state.send_one(
            diag.TokenizeOnlyMsg(
                uid=uid,
                text=text,
                sampling_params=_sampling_params(body),
            )
        )
        payload = None
        async for ack in state.wait_for_ack(uid):
            if ack.finished:
                payload = json.loads(ack.incremental_output)
                payload["uid"] = uid
        if payload is not None:
            return payload
        return {"error": "tokenize-only worker returned no reply"}

    @api_server_module.app.post("/v04/pretokenized")
    async def v04_pretokenized(request: Request) -> Any:
        """Inject already-tokenized input through the normal backend entry."""
        body = await request.json()
        state = api_server_module.get_global_state()
        uid = state.new_user()
        await state.send_one(
            diag.PretokenizedMsg(
                uid=uid,
                input_ids=[int(token_id) for token_id in body["input_ids"]],
                sampling_params=_sampling_params(body),
            )
        )
        return StreamingResponse(
            state.stream_with_cancellation(
                state.stream_chat_completions(uid), request, uid
            ),
            media_type="text/event-stream",
        )

    def start_backend() -> None:
        mp.set_start_method("spawn", force=True)
        world_size = server_args.tp_info.size
        ack_queue: mp.Queue[str] = mp.Queue()
        probe_dir = os.environ.get("AGENTSERVE_V04_WORKER_DIR")

        for i in range(world_size):
            new_args = replace(server_args, tp_info=DistributedInfo(i, world_size))
            mp.Process(
                target=run_probed_scheduler,
                args=(new_args, ack_queue),
                daemon=False,
                name=f"v04-TP{i}-scheduler",
            ).start()

        detok, tokenizers = worker_topology(server_args)
        detokenizer_id = int(server_args.num_tokenizer)
        detok_role = "shared_detok" if server_args.share_tokenizer else "detokenizer"
        mp.Process(
            target=_run_probed_worker,
            args=(detok,),
            kwargs={
                "role": detok_role,
                "tokenizer_id": detokenizer_id,
                "probe_dir": probe_dir,
                "ack_queue": ack_queue,
            },
            daemon=False,
            name="v04-detokenizer-0",
        ).start()
        for i, kwargs in enumerate(tokenizers):
            mp.Process(
                target=_run_probed_worker,
                args=(kwargs,),
                kwargs={
                    "role": "tokenizer",
                    "tokenizer_id": i,
                    "probe_dir": probe_dir,
                    "ack_queue": ack_queue,
                },
                daemon=False,
                name=f"v04-tokenizer-{i}",
            ).start()

        # 上游约定：primary scheduler 1 个 ack + num_tokenizers 个 tokenizer
        # + 1 个 detokenizer，共 num_tokenizers + 2 个。
        for _ in range(int(server_args.num_tokenizer) + 2):
            logger.info(ack_queue.get())

    try:
        run_api_server(server_args, start_backend, run_shell=False)
    finally:
        if api_recorder is not None:
            api_recorder.close()
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
