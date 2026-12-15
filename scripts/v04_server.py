"""AgentServe V0.4 探针版 Mini-SGLang 启动器。

派生自上游 `minisgl/server/launch.py`（固定 commit
9a91cfafe754aa85daee49998176275667eb58f2）。与上游相比只有两点：
1. 调度器子进程使用 `v02_worker.run_probed_scheduler`，保留既有调度器事件；
2. tokenizer/detokenizer worker 与 API 进程安装只读阶段探针（v04_probe）。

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

import logging
import multiprocessing as mp
import os
import sys
from dataclasses import replace
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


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
    """在子进程内安装只读 worker 探针，再原样调用上游 tokenize_worker。"""
    from minisgl.tokenizer.detokenize import DetokenizeManager
    from minisgl.tokenizer.server import tokenize_worker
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
        tokenize_worker(ack_queue=ack_queue, **kwargs)
    finally:
        if recorder is not None:
            recorder.close()


def main() -> int:
    from minisgl.distributed import DistributedInfo
    from minisgl.server.api_server import FrontendManager, run_api_server
    from minisgl.server.args import parse_args
    from minisgl.utils import init_logger

    import v04_probe
    from v02_worker import run_probed_scheduler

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
