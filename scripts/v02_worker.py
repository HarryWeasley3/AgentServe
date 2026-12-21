"""V0.2 探针版调度器子进程入口。

本模块派生自 Mini-SGLang 的 minisgl/server/launch.py:`_run_scheduler`
（MIT License, Copyright (c) 2026 sgl-project，固定 commit
9a91cfafe754aa85daee49998176275667eb58f2）。差别只有两点：
1. 使用 ProbeScheduler 子类，在构造完成后安装只读探针并写 ready 文件；
2. 把探针事件写入 AGENTSERVE_V02_PROBE 指定的 JSONL 文件。

进程拓扑、启动顺序、ack 机制与原实现保持一致，调度逻辑不作任何修改。
"""

from __future__ import annotations

import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from v02_probe import Recorder, boot_facts, install, write_ready  # noqa: E402


def run_probed_scheduler(args, ack_queue):
    import torch
    from minisgl.scheduler.scheduler import Scheduler
    from minisgl.utils import init_logger

    logger = init_logger(__name__)
    scheduler_base = Scheduler
    p1_mode = os.environ.get("AGENTSERVE_P1_MODE", "off")
    if p1_mode != "off":
        import p1_lightweight

        scheduler_base = p1_lightweight.install()
        logger.info("P1 lightweight intermediate-prefill mode enabled: %s", p1_mode)

    scheduler_policy = os.environ.get(
        "AGENTSERVE_SCHEDULER_POLICY", "prefill_first").strip().lower()
    if scheduler_policy == "adaptive_round_robin":
        import p3_4_scheduler

        scheduler_base = p3_4_scheduler.install(
            scheduler_base,
            policy=scheduler_policy,
            p1_enabled=(p1_mode != "off"),
        )
        logger.info("P3.4 scheduler policy enabled: %s", scheduler_policy)
    else:
        import p2_scheduler

        if scheduler_policy not in p2_scheduler.POLICIES:
            raise ValueError(f"未知调度策略：{scheduler_policy!r}")
        if scheduler_policy != "prefill_first":
            scheduler_base = p2_scheduler.install(
                scheduler_base,
                policy=scheduler_policy,
                p1_enabled=(p1_mode != "off"),
            )
            logger.info(
                "P2 scheduler policy enabled: %s", scheduler_policy)

        # Decode-priority delivery and the P3.4 observation layer are
        # independent of the policy registry.  ``install`` validates the
        # switch/policy pair and returns ``scheduler_base`` unchanged when
        # neither is requested.
        import p3_4_scheduler

        scheduler_base = p3_4_scheduler.install(
            scheduler_base,
            policy=scheduler_policy,
            p1_enabled=(p1_mode != "off"),
        )
        if scheduler_policy != "prefill_first":
            logger.info(
                "P3.4 delivery/observation layer ready: %s",
                scheduler_policy)

    # V0.3：若请求使用候选缓存类型（radix-set / radix-heap），在运行期把候选类
    # 注册进上游的缓存工厂。上游源码保持不动，--cache-type radix 仍是原版实现。
    if getattr(args, "cache_type", "radix") in ("radix-set", "radix-heap"):
        import v03_cache

        v03_cache.register_cache_types()

    class ProbeScheduler(scheduler_base):
        def __init__(self, config):
            super().__init__(config)
            probe_path = os.environ.get("AGENTSERVE_V02_PROBE")
            if not probe_path:
                raise RuntimeError("AGENTSERVE_V02_PROBE 未设置")
            self.v02_recorder = Recorder(probe_path)
            install(self, self.v02_recorder.emit)
            # P3.3 diagnostics are optional. They wrap the existing forward
            # path without changing scheduler selection or stream order.
            import p3_3_profile
            self.p33_recorder = p3_3_profile.install_from_env(self)
            self.v02_recorder.emit("boot", **boot_facts(config, self.engine, torch))

    with torch.inference_mode():
        scheduler = ProbeScheduler(args)
        scheduler.sync_all_ranks()
        if args.tp_info.is_primary():
            ack_queue.put("Scheduler is ready")
            ready_path = os.environ.get("AGENTSERVE_V02_READY")
            if ready_path:
                write_ready(
                    ready_path, role="scheduler", pid=os.getpid(),
                    p33_level=os.environ.get("AGENTSERVE_P33_PROFILE", "<unset>"),
                    p33_output=os.environ.get("AGENTSERVE_P33_OUTPUT", "<unset>"),
                    p33_control=os.environ.get("AGENTSERVE_P33_CONTROL", "<unset>"))
        if args.silent_output:
            logging.disable(logging.INFO)
        try:
            scheduler.run_forever()
        except KeyboardInterrupt:
            if args.tp_info.is_primary():
                print()
                logger.info("Scheduler exiting gracefully...")
            scheduler.shutdown()
        finally:
            if getattr(scheduler, "p33_recorder", None) is not None:
                scheduler.p33_recorder.close()
            scheduler.v02_recorder.close()
