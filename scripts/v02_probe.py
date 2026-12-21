"""V0.2 调度器侧探针：只记录，不改变 Mini-SGLang 的调度语义。

本模块故意不依赖 torch / minisgl / transformers，因此可以在只有标准库的
Windows 开发机上直接做单元测试；install() 只替换运行中 Scheduler 实例的
绑定方法，每个包装器都先记录再原样调用原实现，所以引擎行为与未插桩时一致。

事件以 JSONL 追加写入，字段是记录发生时刻的时间戳 t（time.perf_counter）
以及可序列化的上下文字段，具体含义见 docs/experiments/v02-baseline.md。
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import threading
import time
from typing import Any, Callable

Record = Callable[..., None]


def request_key(token_ids: Any) -> str:
    """给一段 prompt token ids 生成稳定 id，客户端和调度器两侧用同一个 key 关联。"""
    ids = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
    payload = struct.pack(f"<{len(ids)}i", *(int(token) for token in ids))
    return hashlib.sha1(payload).hexdigest()[:16]


def write_ready(path: str, **fields: Any) -> None:
    """原子写入 ready 文件，供驱动脚本判断探针已安装、服务可开始接收负载。"""
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump({"t": time.time(), **fields}, handle, ensure_ascii=False)
    os.replace(tmp, path)


class Recorder:
    """行缓冲的 JSONL 记录器；写入失败时只计数并停用记录，不影响推理进程。"""

    def __init__(self, path: str) -> None:
        self.path = path
        self.dropped = 0
        self.error: str | None = None
        self._handle = open(path, "a", encoding="utf-8", buffering=1)
        self._lock = threading.Lock()

    def emit(self, event: str, **fields: Any) -> None:
        if self._handle is None or self._handle.closed:
            return
        record = {"e": event, "t": time.perf_counter()}
        record.update(fields)
        try:
            with self._lock:
                self._handle.write(
                    json.dumps(record, separators=(",", ":"),
                               ensure_ascii=False) + "\n")
        except Exception as exc:  # pragma: no cover - 防御性分支
            self.dropped += 1
            self.error = f"{type(exc).__name__}: {exc}"
            if self.dropped == 1:
                print(f"[v02-probe] recorder disabled: {self.error}", file=sys.stderr)
            try:
                self._handle.close()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            if self._handle is not None and not self._handle.closed:
                self._handle.close()


def install(scheduler: Any, record: Record) -> None:
    """在 Scheduler 实例上安装只读探针。

    覆盖的事件：
    - arrive：请求进入 PrefillManager（含 key、input_len、max_tokens、当时队列长度）
    - match：前缀匹配结果（matched 为可复用的 token 数）
    - alloc / evict：页分配与淘汰（evict 只在确实发生淘汰时记录）
    - schedule：每次调度决策的 phase、批内请求、队列与解码中请求数
    - forward：engine.forward_batch 的调用耗时（含 CUDA Graph replay）
    - process / sync：生成一个 token 前后的处理时间（sync 含等待 GPU 完成）
    - token：每个输出 token 的产生时刻（用于流式 TPOT 与完成时间）
    - cache：cache_req 的结果（matched、finished、缓存规模、空闲页）
    - idle：调度器阻塞等待新消息的时间（本批为空时）
    """
    prefill = scheduler.prefill_manager
    decode = scheduler.decode_manager
    cache = scheduler.cache_manager

    def pending() -> int:
        return len(prefill.pending_list)

    original_add = prefill.add_one_req

    def add_one_req(msg: Any) -> Any:
        record("arrive", uid=int(msg.uid), key=request_key(msg.input_ids),
               input_len=int(len(msg.input_ids)),
               max_tokens=int(msg.sampling_params.max_tokens),
               queued=pending(), decoding=len(decode.running_reqs))
        return original_add(msg)

    prefill.add_one_req = add_one_req

    original_receive = scheduler.receive_msg

    def receive_msg(blocking: bool = False) -> Any:
        if not blocking:
            return original_receive(blocking=False)
        start = time.perf_counter()
        messages = original_receive(blocking=True)
        record("idle", dt=time.perf_counter() - start, msgs=len(messages))
        return messages

    scheduler.receive_msg = receive_msg

    original_schedule = scheduler._schedule_next_batch

    def schedule_next_batch(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        forward_input = original_schedule(*args, **kwargs)
        cost = time.perf_counter() - start
        p2_decision = getattr(scheduler, "p2_last_decision", None)
        extra = {"p2": p2_decision} if p2_decision is not None else {}
        if forward_input is None:
            record("schedule", phase=None, n=0, dt=cost, queued=pending(),
                   decoding=len(decode.running_reqs), **extra)
        else:
            batch = forward_input.batch
            p1_skip = bool(getattr(batch, "p1_skip_output", False))
            record("schedule", phase=batch.phase, n=len(batch.reqs), dt=cost,
                   queued=pending(), decoding=len(decode.running_reqs),
                   p1_skip=p1_skip,
                   p1_skip_head=bool(getattr(batch, "p1_skip_head", False)),
                   reqs=[[int(req.uid), int(req.extend_len), int(req.cached_len),
                          int(req.device_len)] for req in batch.reqs],
                   **extra)
        return forward_input

    scheduler._schedule_next_batch = schedule_next_batch

    original_forward = scheduler._forward

    def forward(forward_input: Any) -> Any:
        start = time.perf_counter()
        output = original_forward(forward_input)
        record("forward", phase=forward_input.batch.phase,
               n=len(forward_input.batch.reqs), dt=time.perf_counter() - start,
               p1_skip=bool(getattr(forward_input.batch, "p1_skip_output", False)))
        return output

    scheduler._forward = forward

    original_process = scheduler._process_last_data

    def process_last_data(last_data: Any) -> Any:
        if last_data is None:
            return original_process(last_data)
        batch = last_data[0].batch
        start = time.perf_counter()
        record("process", phase=batch.phase, n=len(batch.reqs),
               p1_skip=bool(getattr(batch, "p1_skip_output", False)))
        output = original_process(last_data)
        record("sync", phase=batch.phase, n=len(batch.reqs), dt=time.perf_counter() - start)
        return output

    scheduler._process_last_data = process_last_data

    original_send = scheduler.send_result

    def send_result(reply: Any) -> Any:
        for message in reply:
            record("token", uid=int(message.uid), tok=int(message.next_token),
                   finished=int(bool(message.finished)))
        return original_send(reply)

    scheduler.send_result = send_result

    original_cache_req = cache.cache_req

    def cache_req(req: Any, *, finished: bool) -> Any:
        matched = int(req.cached_len)
        device_len = int(req.device_len)
        output = original_cache_req(req, finished=finished)
        info = cache.prefix_cache.size_info
        record("cache", uid=int(req.uid), matched=matched, device_len=device_len,
               finished=int(bool(finished)), evictable=int(info.evictable_size),
               protected=int(info.protected_size), total=int(info.total_size),
               free_pages=int(len(cache.free_slots)))
        return output

    cache.cache_req = cache_req

    original_match = cache.match_req

    def match_req(req: Any) -> Any:
        start = time.perf_counter()
        result = original_match(req)
        record("match", uid=int(req.uid), input_len=int(req.input_len),
               matched=int(result.cuda_handle.cached_len), dt=time.perf_counter() - start)
        return result

    cache.match_req = match_req

    original_allocate_paged = cache.allocate_paged

    def allocate_paged(reqs: Any) -> Any:
        free_before = int(len(cache.free_slots))
        start = time.perf_counter()
        output = original_allocate_paged(reqs)
        record("alloc", n=len(reqs), free_before=free_before,
               free_after=int(len(cache.free_slots)), dt=time.perf_counter() - start)
        return output

    cache.allocate_paged = allocate_paged

    original_allocate = cache._allocate

    def allocate(needed_pages: int) -> Any:
        free_before = int(len(cache.free_slots))
        prefix_cache = getattr(cache, "prefix_cache", None)
        will_evict = needed_pages > free_before
        # 只在确实要淘汰时才取候选结构的统计，避免给候选档位的每次普通分配都
        # 加一次 stats() 调用，污染原版与候选之间的测量口径。
        stats_before = (prefix_cache.stats()
                        if will_evict and hasattr(prefix_cache, "stats") else None)
        info_before = prefix_cache.size_info if will_evict and prefix_cache is not None else None
        start = time.perf_counter()
        output = original_allocate(needed_pages)
        cost = time.perf_counter() - start
        if will_evict:
            fields = {"needed": int(needed_pages), "free_before": free_before,
                      "free_after": int(len(cache.free_slots)), "dt": cost}
            # V0.3 候选缓存实现的额外观测：淘汰前后的可淘汰规模、被淘汰 token 数
            # 与候选结构的内部计数。原版没有 stats()，字段保持缺省。
            if stats_before is not None and info_before is not None:
                stats_after = prefix_cache.stats()
                info_after = prefix_cache.size_info
                fields.update(
                    evicted_tokens=int(info_before.evictable_size - info_after.evictable_size),
                    evictable_before=int(info_before.evictable_size),
                    evictable_after=int(info_after.evictable_size),
                    candidates=int(stats_after.get("candidates", stats_before.get("candidates", 0))),
                    heap_len=int(stats_after.get("heap_len", 0)),
                    heap_pushes=int(stats_after.get("pushes", 0) - stats_before.get("pushes", 0)),
                    heap_refreshes=int(stats_after.get("refreshes", 0) - stats_before.get("refreshes", 0)),
                    heap_stale_pops=int(stats_after.get("stale_pops", 0) - stats_before.get("stale_pops", 0)),
                    heap_compactions=int(stats_after.get("compactions", 0) - stats_before.get("compactions", 0)),
                )
            record("evict", **fields)
        return output

    cache._allocate = allocate


def boot_facts(config: Any, engine: Any, torch_module: Any) -> dict[str, Any]:
    """服务启动时记录一次与显存预算、容量相关的静态事实。"""
    model_config = config.model_config
    dtype_size = torch_module.tensor([], dtype=config.dtype).element_size()
    kv_bytes = 2 * model_config.num_layers * model_config.num_kv_heads * model_config.head_dim * dtype_size
    facts = {
        "num_pages": int(engine.num_pages),
        "page_size": int(config.page_size),
        "max_seq_len": int(engine.max_seq_len),
        "max_running_req": int(config.max_running_req),
        "max_extend_tokens": int(config.max_extend_tokens),
        "cache_type": str(config.cache_type),
        "p1_mode": os.environ.get("AGENTSERVE_P1_MODE", "off"),
        "scheduler_policy": os.environ.get(
            "AGENTSERVE_SCHEDULER_POLICY", "prefill_first"),
        "slack_slo_ms": os.environ.get("AGENTSERVE_SLACK_SLO_MS"),
        "slack_candidates": os.environ.get("AGENTSERVE_SLACK_CANDIDATES"),
        "slack_max_decode_streak": os.environ.get(
            "AGENTSERVE_SLACK_MAX_DECODE_STREAK"),
        "slack_margin_ms": os.environ.get("AGENTSERVE_SLACK_MARGIN_MS"),
        "slack_calibration": os.environ.get("AGENTSERVE_SLACK_CALIBRATION"),
        "slack_init_prefill_overhead_ms": os.environ.get(
            "AGENTSERVE_SLACK_INIT_PREFILL_OVERHEAD_MS"),
        "slack_init_prefill_ms_per_token": os.environ.get(
            "AGENTSERVE_SLACK_INIT_PREFILL_MS_PER_TOKEN"),
        "slack_init_decode_ms": os.environ.get(
            "AGENTSERVE_SLACK_INIT_DECODE_MS"),
        "slack_ewma_alpha": os.environ.get("AGENTSERVE_SLACK_EWMA_ALPHA"),
        "decode_priority": os.environ.get("AGENTSERVE_DECODE_PRIORITY"),
        "arr_slo_ms": os.environ.get("AGENTSERVE_ARR_SLO_MS"),
        "arr_margin_ms": os.environ.get("AGENTSERVE_ARR_MARGIN_MS"),
        "arr_candidates": os.environ.get("AGENTSERVE_ARR_CANDIDATES"),
        "arr_max_decode_streak": os.environ.get(
            "AGENTSERVE_ARR_MAX_DECODE_STREAK"),
        "arr_ewma_alpha": os.environ.get("AGENTSERVE_ARR_EWMA_ALPHA"),
        "arr_init_cycle_ms": os.environ.get("AGENTSERVE_ARR_INIT_CYCLE_MS"),
        "arr_init_cycle_ms_per_token": os.environ.get(
            "AGENTSERVE_ARR_INIT_CYCLE_MS_PER_TOKEN"),
        "arr_init_pending_ms": os.environ.get("AGENTSERVE_ARR_INIT_PENDING_MS"),
        "arr_init_pending_ms_per_token": os.environ.get(
            "AGENTSERVE_ARR_INIT_PENDING_MS_PER_TOKEN"),
        "arr_explore_after_turns": os.environ.get(
            "AGENTSERVE_ARR_EXPLORE_AFTER_TURNS"),
        "arr_outlier_factor": os.environ.get("AGENTSERVE_ARR_OUTLIER_FACTOR"),
        "p35": os.environ.get("AGENTSERVE_P35"),
        "p34_profile": os.environ.get("AGENTSERVE_P34_PROFILE"),
        "cost_retention": os.environ.get(
            "AGENTSERVE_COST_RETENTION", "none"),
        "cost_control": os.environ.get("AGENTSERVE_COST_CONTROL"),
        "p3_repeat_id": os.environ.get("AGENTSERVE_P3_REPEAT_ID"),
        "dtype": str(config.dtype),
        "model_path": str(config.model_path),
        "page_table_shape": [int(item) for item in engine.page_table.shape],
        "kv_bytes_per_token": int(kv_bytes),
        "kv_pool_mib": round(kv_bytes * engine.num_pages * config.page_size / 2**20, 3),
        "memory_pool_allocated_mib": round(torch_module.cuda.memory_allocated() / 2**20, 1),
        "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "torch": torch_module.__version__,
    }
    return facts
