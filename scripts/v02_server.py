"""V0.2 探针版 Mini-SGLang 启动器。

派生自 minisgl/server/launch.py 的 `launch_server` / `start_subprocess`
（MIT License, Copyright (c) 2026 sgl-project，固定 commit
9a91cfafe754aa85daee49998176275667eb58f2）。进程拓扑、参数解析、ack
等待顺序与上游一致，唯一区别是把 `_run_scheduler` 换成了会安装只读探针的
`v02_worker.run_probed_scheduler`，因此调度语义仍由未修改的上游实现决定。

用法（由 scripts/v02.py 驱动，不手工启动）：
    AGENTSERVE_V02_PROBE=/path/scheduler.jsonl \
    AGENTSERVE_V02_READY=/path/scheduler.ready \
    PYTHONPATH=<repo>/scripts python -m v02_server <上游 minisgl 的全部参数>
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from v02_worker import run_probed_scheduler  # noqa: E402


def main() -> int:
    from minisgl.distributed import DistributedInfo
    from minisgl.server.api_server import run_api_server
    from minisgl.server.args import parse_args
    from minisgl.tokenizer import tokenize_worker
    from minisgl.utils import init_logger

    logger = init_logger(__name__, "initializer")
    # V0.3 候选缓存类型（radix-set / radix-heap）必须在 parse_args 校验 choices 之前
    # 注册进上游的缓存工厂；注册只在运行期发生，upstream 源码保持不变。
    if any(item in ("radix-set", "radix-heap") for item in sys.argv[1:]):
        import v03_cache

        v03_cache.register_cache_types()
    server_args, run_shell = parse_args(sys.argv[1:], False)
    if run_shell:
        raise SystemExit("v02_server 不支持 --shell-mode")
    if not os.environ.get("AGENTSERVE_V02_PROBE"):
        raise SystemExit("必须设置 AGENTSERVE_V02_PROBE 指向调度器事件文件")

    def start_backend() -> None:
        mp.set_start_method("spawn", force=True)
        world_size = server_args.tp_info.size
        num_tokenizers = server_args.num_tokenizer
        ack_queue = mp.Queue()

        for i in range(world_size):
            new_args = replace(server_args, tp_info=DistributedInfo(i, world_size))
            mp.Process(
                target=run_probed_scheduler,
                args=(new_args, ack_queue),
                daemon=False,
                name=f"v02-TP{i}-scheduler",
            ).start()

        # 先启动 detokenizer，再启动 tokenizer worker，顺序与上游一致。
        mp.Process(
            target=tokenize_worker,
            kwargs={
                "tokenizer_path": server_args.model_path,
                "addr": server_args.zmq_detokenizer_addr,
                "backend_addr": server_args.zmq_backend_addr,
                "frontend_addr": server_args.zmq_frontend_addr,
                "local_bs": 1,
                "create": server_args.tokenizer_create_addr,
                "tokenizer_id": num_tokenizers,
                "ack_queue": ack_queue,
            },
            daemon=False,
            name="v02-detokenizer-0",
        ).start()

        for i in range(num_tokenizers):
            mp.Process(
                target=tokenize_worker,
                kwargs={
                    "tokenizer_path": server_args.model_path,
                    "addr": server_args.zmq_tokenizer_addr,
                    "backend_addr": server_args.zmq_backend_addr,
                    "create": server_args.frontend_create_tokenizer_link,
                    "tokenizer_id": i,
                    "ack_queue": ack_queue,
                },
                daemon=False,
                name=f"v02-tokenizer-{i}",
            ).start()

        for _ in range(num_tokenizers + 2):
            logger.info(ack_queue.get())

    run_api_server(server_args, start_backend, run_shell=False)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
