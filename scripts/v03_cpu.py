"""V0.3 CPU 微基准：Radix Cache 淘汰路径的分项成本、规模与压力矩阵。

回答的问题：上游 `RadixPrefixCache.evict()` 每次淘汰都整树遍历、重建堆，
候选改进（增量候选集合 / 持久化惰性堆）在同一树上能省多少；省下的成本在
"树遍历 / 建堆 / 节点淘汰 / 淘汰后重算"里各占多少；以及读路径新增的堆维护
开销有多大。被测对象是真实的 Python 代码路径（原版与 scripts/v03_cache.py
中的两个候选），不是模拟。

设计要点：
- **控制淘汰数量**：同一棵树比较 1% / 5% / 25% 的请求量，并额外构造
  "节点多但叶子少"（chain）和"叶子少但 token 多"（long-tail）的树，避免把
  "树规模增长"与"单次淘汰工作量增长"混为一谈。每行都记录请求量与实际
  淘汰量。
- **确定性时钟**：通过替换 `minisgl.kvcache.radix_cache.time` 为一个每次调用
  递增 1ns 的假时钟，让三种实现拿到同一串时间戳，从而可逐位比较淘汰结果；
  meta 中注明。计时仍用 `time.perf_counter_ns`，不受假时钟影响。
- **分项**：原版单独测 `_collect_leave_nodes_for_evict()`（遍历）与
  `heapq.heapify`（建堆），再测完整 `evict()`；方案 A 测其 heapify 与完整
  evict；方案 B 测完整 evict 与内部计数（push / refresh / stale pop / 压缩）。
- **负收益也测**：访问分布组把读路径刷新堆的成本单独计时；淘汰频繁但单次
  量小的场景由 frequency 组覆盖。
- **重算**：只统计淘汰后哪些 token 需要重新 prefill；真实重算耗时只能由
  GPU 端到端侧体现，本脚本不虚构。

运行（服务器 .venv-v01，CPU）：`.venv-v01/bin/python scripts/v03_cpu.py --out <dir>`。
输出 `cpu.json` 与 `cpu.md`。
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import heapq
import json
import os
import platform
import random
import statistics
import struct
import sys
import time
import tracemalloc
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_PYTHON = ROOT / "third_party" / "mini-sglang" / "python"
for entry in (str(UPSTREAM_PYTHON), str(ROOT / "scripts")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import torch  # noqa: E402

from minisgl.core import Context, set_global_ctx  # noqa: E402
import minisgl.kvcache.radix_cache as radix_module  # noqa: E402
from minisgl.kvcache.radix_cache import RadixPrefixCache  # noqa: E402

from v03_cache import CandidateSetRadixCache, HeapRadixPrefixCache  # noqa: E402

VOCAB = 1_000_003  # 足够大的 token 空间，避免随机尾部之间的意外撞前缀
IMPLS = {"orig": RadixPrefixCache, "set": CandidateSetRadixCache,
         "heap": HeapRadixPrefixCache}
SHAPES = ("shared-tail", "no-shared", "long-tail", "chain")


# --------------------------------------------------------------------------- 计时
class FakeClock:
    """严格递增的假时钟；每次调用 +1ns。只用于让淘汰顺序可复现、可比较。"""

    def __init__(self, start: int = 1_000_000_000) -> None:
        self.now = start
        self.calls = 0

    def monotonic_ns(self) -> int:
        self.calls += 1
        self.now += 1
        return self.now


@contextmanager
def patched_clock(start: int = 1_000_000_000):
    clock = FakeClock(start)
    original = radix_module.time
    radix_module.time = clock
    try:
        yield clock
    finally:
        radix_module.time = original


def timed(fn: Callable[[], Any]) -> tuple[float, Any]:
    start = time.perf_counter_ns()
    result = fn()
    return (time.perf_counter_ns() - start) / 1e6, result


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def describe(values_ms: list[float]) -> dict[str, Any]:
    if not values_ms:
        return {"count": 0}
    ordered = sorted(values_ms)
    return {
        "count": len(ordered),
        "min": round(ordered[0], 4),
        "median": round(percentile(ordered, 0.5), 4),
        "mean": round(statistics.fmean(ordered), 4),
        "p95": round(percentile(ordered, 0.95), 4),
        "max": round(ordered[-1], 4),
    }


# --------------------------------------------------------------------------- 语料
def gen_ids(length: int, generator: torch.Generator) -> torch.Tensor:
    return torch.randint(1, VOCAB, (length,), generator=generator, dtype=torch.int32)


def build_corpus(shape: str, size_tokens: int, seed: int) -> dict[str, Any]:
    """按目标缓存规模构造上下文；返回 contexts（tensor 列表）与共享前缀。"""
    gen = torch.Generator().manual_seed(seed)
    if shape == "shared-tail":
        shared, tail = 384, 128
        count = max(1, size_tokens // (shared + tail))
        prefix = gen_ids(shared, gen)
        contexts = [torch.cat([prefix, gen_ids(tail, gen)]) for _ in range(count)]
    elif shape == "no-shared":
        tail = 1024
        count = max(1, size_tokens // tail)
        prefix = None
        contexts = [gen_ids(tail, gen) for _ in range(count)]
    elif shape == "long-tail":
        shared, tail = 384, 3712
        count = max(1, size_tokens // (shared + tail))
        prefix = gen_ids(shared, gen)
        contexts = [torch.cat([prefix, gen_ids(tail, gen)]) for _ in range(count)]
    elif shape == "chain":
        segment = 256
        count = max(1, size_tokens // segment)
        base = gen_ids(count * segment, gen)
        # 每个上下文是前一个的延长：树退化为一条链，节点多、叶子恒为 1。
        contexts = [base[: (index + 1) * segment] for index in range(count)]
        prefix = None
    else:
        raise ValueError(shape)
    return {"shape": shape, "contexts": contexts, "prefix": prefix}


def build_cache(impl: str, corpus: dict[str, Any]) -> Any:
    cache = IMPLS[impl](torch.device("cpu"))
    offset = 0
    for ids in corpus["contexts"]:
        indices = torch.arange(offset, offset + len(ids), dtype=torch.int32)
        offset += len(ids)
        cache.match_prefix(ids)
        cache.insert_prefix(ids, indices)
    return cache


def tree_stats(root: Any) -> dict[str, int]:
    nodes = leaves = candidates = 0
    stack = [root]
    while stack:
        node = stack.pop()
        if node.is_root():
            pass
        else:
            nodes += 1
        if node.is_leaf():
            if not node.is_root():
                leaves += 1
                if node.ref_count == 0:
                    candidates += 1
        stack.extend(node.children.values())
    return {"nodes": nodes, "leaves": leaves, "candidates": candidates}


def digest_tokens(tensor: torch.Tensor) -> dict[str, Any]:
    values = sorted(int(item) for item in tensor.tolist())
    payload = struct.pack(f"<{len(values)}i", *values)
    return {"count": len(values), "sha1": hashlib.sha1(payload).hexdigest()[:16]}


def heap_delta(before: dict[str, int], after: dict[str, int], keys: tuple[str, ...]) -> dict[str, int]:
    return {key: int(after.get(key, 0)) - int(before.get(key, 0)) for key in keys}


HEAP_KEYS = ("pushes", "refreshes", "stale_pops", "compactions")


# --------------------------------------------------------------------------- 1 规模
def group_scale(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for shape in SHAPES:
        sizes = cfg["sizes"] if shape != "chain" else [size for size in cfg["sizes"] if size <= 65536]
        for size in sizes:
            for fraction in (0.01, 0.05, 0.25):
                row: dict[str, Any] = {"shape": shape, "size_tokens": size, "fraction": fraction}
                evicts: dict[str, list[float]] = {impl: [] for impl in IMPLS}
                collect: list[float] = []
                heapify: dict[str, list[float]] = {impl: [] for impl in IMPLS}
                actual: dict[str, int] = {}
                digest: dict[str, dict[str, Any]] = {}
                deltas: dict[str, list[dict[str, int]]] = defaultdict(list)
                consistency = True
                for trial in range(cfg["trials"]):
                    corpus = build_corpus(shape, size, cfg["seed"] + trial * 13)
                    trial_digests: dict[str, str] = {}
                    for impl in IMPLS:
                        with patched_clock():
                            cache = build_cache(impl, corpus)
                            before_stats = tree_stats(cache.root_node)
                            before = cache.evictable_size
                            request = max(1, min(before, int(before * fraction)))
                            if impl == "orig":
                                dt, leaves = timed(lambda: cache._collect_leave_nodes_for_evict())
                                collect.append(dt)
                                collected = list(leaves)
                                dt2, _ = timed(lambda: heapq.heapify(collected))
                                heapify[impl].append(dt2)
                            if impl == "set":
                                candidates = list(cache._leaves)
                                dt2, _ = timed(lambda: heapq.heapify(candidates))
                                heapify[impl].append(dt2)
                            stats_before = cache.stats() if hasattr(cache, "stats") else {}
                            dt3, out = timed(lambda: cache.evict(request))
                            stats_after = cache.stats() if hasattr(cache, "stats") else {}
                            evicts[impl].append(dt3)
                            actual[impl] = len(out)
                            digest[impl] = digest_tokens(out)
                            trial_digests[impl] = digest[impl]["sha1"]
                            if impl == "heap":
                                deltas[impl].append(heap_delta(stats_before, stats_after, HEAP_KEYS))
                            cache.check_integrity()
                            if trial == 0:
                                row.setdefault("initial", {})[impl] = {
                                    "evictable": before, "protected": cache.protected_size,
                                    "nodes": before_stats["nodes"],
                                    "leaves": before_stats["leaves"],
                                    "candidates": before_stats["candidates"],
                                    "requested": request, "actual_evicted": len(out),
                                    "stats_after": stats_after,
                                }
                            if impl == "orig" and trial == 0:
                                row["evicted_digest"] = digest[impl]
                    if len(set(trial_digests.values())) != 1:
                        consistency = False
                        row.setdefault("mismatch_trials", []).append(
                            {"trial": trial, "digests": trial_digests})
                row["consistent"] = consistency
                row["impls"] = {}
                for impl in IMPLS:
                    entry: dict[str, Any] = {"evict_ms": describe(evicts[impl])}
                    if heapify[impl]:
                        entry["heapify_ms"] = describe(heapify[impl])
                    if impl == "orig":
                        entry["collect_ms"] = describe(collect)
                        entry["evict_ms"]["note"] = "完整 evict（内部重新 collect + heapify）"
                    if impl == "heap":
                        merged: dict[str, list[int]] = defaultdict(list)
                        for item in deltas[impl]:
                            for key, value in item.items():
                                merged[key].append(value)
                        entry["per_evict"] = {key: describe([float(v) for v in values])
                                              for key, values in merged.items()}
                    row["impls"][impl] = entry
                row["actual_evicted_tokens"] = actual["orig"]
                rows.append(row)
    return rows


# --------------------------------------------------------------------------- 2 频率
def group_frequency(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    calls = cfg.get("frequency_calls", 20)
    for size in (65536, 262144):
        for batch in (128, 512):
            row: dict[str, Any] = {"size_tokens": size, "batch_tokens": batch, "calls": calls}
            row["impls"] = {}
            for impl in IMPLS:
                per_call: list[float] = []
                consistency = True
                for trial in range(cfg["trials"]):
                    corpus = build_corpus("shared-tail", size, cfg["seed"] + trial * 17)
                    with patched_clock():
                        cache = build_cache(impl, corpus)
                        for _ in range(calls):
                            if cache.evictable_size < batch:
                                break
                            dt, _ = timed(lambda: cache.evict(batch))
                            per_call.append(dt)
                        cache.check_integrity()
                row["impls"][impl] = {
                    "per_call_ms": describe(per_call),
                    "total_ms_mean_per_trial": round(sum(per_call) / max(1, cfg["trials"]), 3),
                }
            rows.append(row)
    return rows


# --------------------------------------------------------------------------- 3 压力
def group_pressure(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lock_fraction in (0.0, 0.25, 0.5, 0.75):
        row: dict[str, Any] = {"lock_fraction": lock_fraction}
        row["impls"] = {}
        trial_digests: list[dict[str, str]] = []
        shared_detail: dict[str, Any] = {}
        for impl in IMPLS:
            evict_samples: list[float] = []
            detail: dict[str, Any] = {}
            for trial in range(cfg["trials"]):
                corpus = build_corpus("shared-tail", 65536, cfg["seed"] + trial * 19)
                with patched_clock():
                    cache = build_cache(impl, corpus)
                    handles = [cache.match_prefix(ids).cuda_handle for ids in corpus["contexts"]]
                    lock_count = int(len(handles) * lock_fraction)
                    for handle in handles[:lock_count]:
                        cache.lock_handle(handle, unlock=False)
                    before_info = cache.size_info
                    attempt = max(1, int(before_info.evictable_size * 0.25))
                    dt, out = timed(lambda: cache.evict(attempt))
                    evict_samples.append(dt)
                    digest = digest_tokens(out)["sha1"]
                    if trial >= len(trial_digests):
                        trial_digests.append({})
                    trial_digests[trial][impl] = digest
                    if trial == 0:
                        detail = {"evictable": before_info.evictable_size,
                                  "protected": before_info.protected_size,
                                  "allowed_tokens": before_info.evictable_size,
                                  "requested_tokens": attempt,
                                  "actual_evicted": len(out),
                                  "candidates": tree_stats(cache.root_node)["candidates"]}
                        shared_detail = detail
                    cache.check_integrity()
            row["impls"][impl] = {"evict_ms": describe(evict_samples), **detail}
        out_evicted = {impl: row["impls"][impl].get("actual_evicted") for impl in IMPLS}
        row["consistent"] = (len({json.dumps(item, sort_keys=True) for item in trial_digests}) <= 1
                             and len(set(out_evicted.values())) == 1)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- 4 访问
def apply_access(cache: Any, corpus: dict[str, Any], pattern: str, seed: int) -> int:
    contexts = corpus["contexts"]
    if pattern == "none":
        return 0
    if pattern == "all_sequential":
        for ids in contexts:
            cache.match_prefix(ids)
        return len(contexts)
    if pattern == "random25":
        rng = random.Random(seed)
        chosen = rng.sample(range(len(contexts)), max(1, len(contexts) // 4))
        for index in chosen:
            cache.match_prefix(contexts[index])
        return len(chosen)
    if pattern == "hot_single":
        for _ in range(100):
            cache.match_prefix(contexts[0])
        return 100
    if pattern == "shared_only":
        prefix = corpus["prefix"]
        assert prefix is not None
        for _ in range(100):
            cache.match_prefix(prefix)
        return 100
    raise ValueError(pattern)


ACCESS_PATTERNS = ("none", "all_sequential", "random25", "hot_single", "shared_only")


def group_access(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pattern in ACCESS_PATTERNS:
        row: dict[str, Any] = {"pattern": pattern, "size_tokens": 65536}
        row["impls"] = {}
        trial_digests: list[dict[str, str]] = []
        for impl in IMPLS:
            access_times: list[float] = []
            evict_times: list[float] = []
            detail: dict[str, Any] = {}
            for trial in range(cfg["trials"]):
                corpus = build_corpus("shared-tail", 65536, cfg["seed"] + trial * 23)
                with patched_clock():
                    cache = build_cache(impl, corpus)
                    # 访问与淘汰分开计时：访问只做一次，之后的状态用于淘汰。
                    dt_access, calls = timed(
                        lambda: apply_access(cache, corpus, pattern, cfg["seed"] + trial))
                    attempt = max(1, int(cache.evictable_size * 0.05))
                    dt_evict, out = timed(lambda: cache.evict(attempt))
                    access_times.append(dt_access)
                    evict_times.append(dt_evict)
                    if trial >= len(trial_digests):
                        trial_digests.append({})
                    trial_digests[trial][impl] = digest_tokens(out)["sha1"]
                    if trial == 0:
                        detail = {"access_calls": calls,
                                  "evictable": cache.evictable_size,
                                  "actual_evicted": len(out),
                                  "stats_after": cache.stats() if hasattr(cache, "stats") else {}}
                    cache.check_integrity()
            row["impls"][impl] = {
                "access_ms": describe(access_times),
                "evict_ms": describe(evict_times),
                **detail,
            }
        row["consistent"] = all(len(set(item.values())) == 1 for item in trial_digests)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- 5 churn
def group_churn(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    rounds = cfg.get("churn_rounds", 80)
    rows: list[dict[str, Any]] = []
    for size in (65536, 262144):
        row: dict[str, Any] = {"size_tokens": size, "rounds": rounds}
        row["impls"] = {}
        for impl in IMPLS:
            evict_rounds: list[float] = []
            update_rounds: list[float] = []
            eviction_calls = 0
            detail: dict[str, Any] = {}
            for trial in range(cfg["trials"]):
                corpus = build_corpus("shared-tail", size, cfg["seed"] + trial * 29)
                gen = torch.Generator().manual_seed(cfg["seed"] + trial * 31 + 5)
                with patched_clock():
                    cache = build_cache(impl, corpus)
                    capacity = cache.evictable_size
                    shared = corpus["prefix"]
                    assert shared is not None
                    tail_len = 128
                    offset = sum(len(ids) for ids in corpus["contexts"])
                    for _ in range(rounds):
                        ids = torch.cat([shared, gen_ids(tail_len, gen)])
                        indices = torch.arange(offset, offset + len(ids), dtype=torch.int32)
                        offset += len(ids)
                        dt_update, _ = timed(
                            lambda: (cache.match_prefix(ids),
                                     cache.insert_prefix(ids, indices)))
                        update_rounds.append(dt_update)
                        target = cache.evictable_size - capacity
                        if target > 0:
                            dt_evict, _ = timed(lambda: cache.evict(target))
                            evict_rounds.append(dt_evict)
                            eviction_calls += 1
                    cache.check_integrity()
                    if trial == 0:
                        detail = {"capacity_tokens": capacity,
                                  "final_evictable": cache.evictable_size,
                                  "final_nodes": tree_stats(cache.root_node)["nodes"],
                                  "final_candidates": tree_stats(cache.root_node)["candidates"],
                                  "stats_after": cache.stats() if hasattr(cache, "stats") else {}}
            row["impls"][impl] = {
                "evict_ms": describe(evict_rounds),
                "update_ms": describe(update_rounds),
                "evict_total_ms_mean_per_trial": round(
                    sum(evict_rounds) / max(1, cfg["trials"]), 3),
                "update_total_ms_mean_per_trial": round(
                    sum(update_rounds) / max(1, cfg["trials"]), 3),
                "eviction_calls_per_trial": eviction_calls // max(1, cfg["trials"]),
                **detail,
            }
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- 6 内存
def structure_bytes(cache: Any, impl: str) -> dict[str, int]:
    result: dict[str, int] = {"nodes": tree_stats(cache.root_node)["nodes"]}
    if impl == "set":
        result["candidate_set"] = sys.getsizeof(cache._leaves)
        result["candidates"] = len(cache._leaves)
    if impl == "heap":
        heap = cache._heap
        result["candidate_set"] = sys.getsizeof(cache._leaves)
        result["candidates"] = len(cache._leaves)
        result["heap_list"] = sys.getsizeof(heap._heap)
        result["heap_entries"] = len(heap._heap)
        result["heap_tuple_bytes"] = len(heap._heap) * sys.getsizeof((0, 0, None))
        result["entry_dict"] = sys.getsizeof(heap._entries)
        result["entry_dict_items"] = len(heap._entries)
    return result


def measure_memory(impl: str, corpus: dict[str, Any]) -> tuple[int, dict[str, int]]:
    gc.collect()
    tracemalloc.start()
    with patched_clock():
        cache = build_cache(impl, corpus)
        current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    structure = structure_bytes(cache, impl)
    del cache
    gc.collect()
    return current, structure


def group_memory(cfg: dict[str, Any]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for shape in ("shared-tail", "no-shared"):
        for size in (65536, 262144):
            row: dict[str, Any] = {"shape": shape, "size_tokens": size}
            row["impls"] = {}
            for impl in IMPLS:
                samples: list[int] = []
                structures: dict[str, int] = {}
                for trial in range(max(1, min(2, cfg["trials"]))):
                    corpus = build_corpus(shape, size, cfg["seed"] + trial * 37)
                    current, structure = measure_memory(impl, corpus)
                    samples.append(current)
                    structures = structure
                row["impls"][impl] = {
                    "traced_kib": {key: round(value / 1024, 1)
                                   for key, value in describe([s / 1024 for s in samples]).items()
                                   if key != "count"},
                    "min_traced_kib": round(min(samples) / 1024, 1),
                    "structure": structures,
                }
            orig_min = row["impls"]["orig"]["min_traced_kib"]
            for impl in ("set", "heap"):
                row["impls"][impl]["extra_over_orig_kib"] = round(
                    row["impls"][impl]["min_traced_kib"] - orig_min, 1)
            rows.append(row)

    # 刷新风暴：持续命中可淘汰叶子，看惰性堆会不会无界增长、压缩是否按预期发生。
    row = {"size_tokens": 65536, "shape": "shared-tail", "accesses": 5000}
    corpus = build_corpus("shared-tail", 65536, cfg["seed"] + 101)
    for impl in ("orig", "heap"):
        with patched_clock():
            cache = build_cache(impl, corpus)
            stats_before = cache.stats() if hasattr(cache, "stats") else {}
            t0 = time.perf_counter_ns()
            contexts = corpus["contexts"]
            for index in range(row["accesses"]):
                cache.match_prefix(contexts[index % len(contexts)])
            dt = (time.perf_counter_ns() - t0) / 1e6
            stats_after = cache.stats() if hasattr(cache, "stats") else {}
            row[impl] = {
                "access_total_ms": round(dt, 3),
                "stats_before": stats_before,
                "stats_after": stats_after,
                "heap_len_after": (stats_after or {}).get("heap_len"),
            }
            cache.check_integrity()
    return {"rows": rows, "refresh_storm": row}


# --------------------------------------------------------------------------- 7 重算
def group_recompute(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for impl in IMPLS:
        matched: list[int] = []
        evicted: list[int] = []
        remaining: list[int] = []
        for trial in range(cfg["trials"]):
            corpus = build_corpus("shared-tail", 65536, cfg["seed"] + trial * 41)
            with patched_clock():
                cache = build_cache(impl, corpus)
                attempt = max(1, int(cache.evictable_size * 0.25))
                dt, out = timed(lambda: cache.evict(attempt))
                evicted.append(len(out))
                total = 0
                for ids in corpus["contexts"]:
                    total += int(cache.match_prefix(ids).cuda_handle.cached_len)
                matched.append(total)
                remaining.append(cache.evictable_size + cache.protected_size)
                cache.check_integrity()
        context_tokens = sum(len(ids) for ids in corpus["contexts"])
        rows.append({
            "impl": impl,
            "context_tokens": context_tokens,
            "matched_tokens": matched[0],
            "recompute_tokens": context_tokens - matched[0],
            "remaining_cache_tokens": remaining[0],
            "evicted_tokens": evicted[0],
            "consistent": len(set(matched)) == 1 and len(set(remaining)) == 1,
            "matched_samples": matched,
            "remaining_samples": remaining,
        })
    baseline = rows[0]
    for row in rows[1:]:
        row["cross_impl_consistent"] = (
            row["matched_tokens"] == baseline["matched_tokens"]
            and row["remaining_cache_tokens"] == baseline["remaining_cache_tokens"]
            and row["evicted_tokens"] == baseline["evicted_tokens"]
        )
    return rows


# --------------------------------------------------------------------------- 渲染
def render_markdown(result: dict[str, Any]) -> str:
    meta = result["meta"]
    lines = [
        "# V0.3 CPU 淘汰路径微基准",
        "",
        "真实上游 `RadixPrefixCache` 与候选实现（`scripts/v03_cache.py`），"
        "page_size=1、CPU、单线程。耗时单位为毫秒；同一棵树对比不同淘汰比例，"
        "行内给出树节点、叶子与请求/实际淘汰量。假时钟只用于让三种实现的淘汰"
        "顺序可逐位比较，不影响 `perf_counter_ns` 计时。",
        "",
        f"- 生成时间：{meta['generated_at']}（UTC）",
        f"- Python {meta['python']} / torch {meta['torch']} / {meta['platform']}",
        f"- 重复次数：{meta['trials']}；seed={meta['seed']}；规模档位：{meta['sizes']}",
        "- 实现：`orig` = 原版；`set` = 增量可淘汰叶子集合（仍每次 heapify）；"
        "`heap` = 持久化惰性堆。",
        "",
        "## 1. 规模 × 单次淘汰量（遍历 / 建堆 / 淘汰）",
        "",
        "| 形态 | 规模 token | 节点 | 叶子 | 淘汰比例 | 请求 token | 实际淘汰 | orig 完整 p50 | orig 遍历 p50 | orig 建堆 p50 | set p50 | heap p50 | 结果一致 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in result["scale"]:
        init = row["initial"]["orig"]
        impls = row["impls"]
        lines.append(
            "| {shape} | {size} | {nodes} | {leaves} | {frac} | {req} | {actual} | {o} | {c} | {h} | {s} | {hh} | {ok} |".format(
                shape=row["shape"], size=row["size_tokens"], nodes=init["nodes"],
                leaves=init["leaves"], frac=row["fraction"], req=init["requested"],
                actual=row["actual_evicted_tokens"],
                o=impls["orig"]["evict_ms"]["median"],
                c=impls["orig"]["collect_ms"]["median"],
                h=impls["orig"]["heapify_ms"]["median"],
                s=impls["set"]["evict_ms"]["median"],
                hh=impls["heap"]["evict_ms"]["median"],
                ok="是" if row["consistent"] else "否"))
    lines += [
        "",
        "读法：`orig 完整` 已包含遍历与建堆；`orig 遍历`、`orig 建堆` 是分项。"
        "`set`/`heap` 的完整 evict 不再调用 `_collect_leave_nodes_for_evict()`（压缩时除外，"
        "见 heap 计数）。",
        "",
        "## 2. 淘汰频率（固定树、重复小批量 evict）",
        "",
        "| 规模 token | 每批 token | 调用次数 | orig 单次 p50 | set 单次 p50 | heap 单次 p50 | orig 单次 p95 | heap 单次 p95 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["frequency"]:
        impls = row["impls"]
        lines.append(
            "| {size} | {batch} | {calls} | {o} | {s} | {h} | {op95} | {hp95} |".format(
                size=row["size_tokens"], batch=row["batch_tokens"], calls=row["calls"],
                o=impls["orig"]["per_call_ms"]["median"],
                s=impls["set"]["per_call_ms"]["median"],
                h=impls["heap"]["per_call_ms"]["median"],
                op95=impls["orig"]["per_call_ms"]["p95"],
                hp95=impls["heap"]["per_call_ms"]["p95"]))
    lines += [
        "",
        "## 3. 缓存压力与保护比例（锁定部分叶子）",
        "",
        "| 锁定比例 | 可淘汰 token | 受保护 token | 候选叶子 | orig 单次 p50 | set 单次 p50 | heap 单次 p50 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["pressure"]:
        impls = row["impls"]
        detail = next(iter(impls.values()))
        lines.append(
            "| {frac} | {ev} | {prot} | {cand} | {o} | {s} | {h} |".format(
                frac=row["lock_fraction"], ev=detail["evictable"],
                prot=detail["protected"], cand=detail["candidates"],
                o=impls["orig"]["evict_ms"]["median"],
                s=impls["set"]["evict_ms"]["median"],
                h=impls["heap"]["evict_ms"]["median"]))
    lines += [
        "",
        "## 4. 访问分布与读路径维护成本（65536 token 树，访问后 evict 5%）",
        "",
        "| 访问模式 | 访问次数 | orig 访问总 ms | set 访问总 ms | heap 访问总 ms | orig evict p50 | set evict p50 | heap evict p50 | heap 刷新 | heap 陈旧弹出 | heap 压缩 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["access"]:
        impls = row["impls"]
        stats = impls["heap"].get("stats_after") or {}
        lines.append(
            "| {pat} | {calls} | {o} | {s} | {h} | {oe} | {se} | {he} | {ref} | {stale} | {comp} |".format(
                pat=row["pattern"], calls=impls["orig"]["access_calls"],
                o=impls["orig"]["access_ms"]["median"],
                s=impls["set"]["access_ms"]["median"],
                h=impls["heap"]["access_ms"]["median"],
                oe=impls["orig"]["evict_ms"]["median"],
                se=impls["set"]["evict_ms"]["median"],
                he=impls["heap"]["evict_ms"]["median"],
                ref=stats.get("refreshes", "-"), stale=stats.get("stale_pops", "-"),
                comp=stats.get("compactions", "-")))
    lines += [
        "",
        "`heap` 的刷新计数包含构建阶段的 push；它列在这是为了说明读路径确实在向堆里"
        "写条目，绝对值见 JSON 的 `stats_after`。",
        "",
        "## 5. 稳态 churn（填满后每轮插入新上下文并淘汰回容量）",
        "",
        "| 规模 token | 实现 | 每轮 evict p50 | 每轮 evict p95 | 每轮 update p50 | 每轮总淘汰 ms（均值） | 每轮总 update ms（均值） | 最终节点 | 淘汰调用 |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["churn"]:
        for impl in IMPLS:
            item = row["impls"][impl]
            lines.append(
                "| {size} | {impl} | {e50} | {e95} | {u50} | {et} | {ut} | {nodes} | {calls} |".format(
                    size=row["size_tokens"], impl=impl,
                    e50=item["evict_ms"]["median"], e95=item["evict_ms"]["p95"],
                    u50=item["update_ms"]["median"],
                    et=item["evict_total_ms_mean_per_trial"],
                    ut=item["update_total_ms_mean_per_trial"],
                    nodes=item["final_nodes"], calls=item["eviction_calls_per_trial"]))
    lines += [
        "",
        "`update` = `match_prefix` + `insert_prefix`（含候选实现读路径的堆维护）。",
        "",
        "## 6. 内存开销（tracemalloc 当前值，取多次最小）",
        "",
        "| 形态 | 规模 token | orig KiB | set KiB | heap KiB | set 超出 orig KiB | heap 超出 orig KiB | 候选叶子 | 堆条目 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["memory"]["rows"]:
        impls = row["impls"]
        lines.append(
            "| {shape} | {size} | {o} | {s} | {h} | {se} | {he} | {cand} | {entries} |".format(
                shape=row["shape"], size=row["size_tokens"],
                o=impls["orig"]["min_traced_kib"], s=impls["set"]["min_traced_kib"],
                h=impls["heap"]["min_traced_kib"],
                se=impls["set"].get("extra_over_orig_kib", "-"),
                he=impls["heap"].get("extra_over_orig_kib", "-"),
                cand=impls["heap"]["structure"].get("candidates", "-"),
                entries=impls["heap"]["structure"].get("heap_entries", "-")))
    storm = result["memory"]["refresh_storm"]
    lines += [
        "",
        f"刷新风暴：65536 token 树连续 5000 次命中可淘汰叶子；orig 访问总耗时 "
        f"{storm['orig']['access_total_ms']} ms，heap {storm['heap']['access_total_ms']} ms；"
        f"heap 结束时堆长度 {storm['heap']['heap_len_after']}，"
        f"压缩 {storm['heap']['stats_after'].get('compactions', '-')} 次、"
        f"陈旧弹出 {storm['heap']['stats_after'].get('stale_pops', '-')} 次。",
        "",
        "## 7. 淘汰后重算语义（65536 token 树淘汰 25% 后逐条 match）",
        "",
        "| 实现 | 上下文总 token | 命中 token | 需重算 token | 剩余缓存 token | 实际淘汰 | 一致 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in result["recompute"]:
        lines.append(
            "| {impl} | {total} | {matched} | {recompute} | {remaining} | {evicted} | {ok} |".format(
                impl=row["impl"], total=row["context_tokens"], matched=row["matched_tokens"],
                recompute=row["recompute_tokens"],
                remaining=row["remaining_cache_tokens"],
                evicted=row["evicted_tokens"], ok="是" if row["consistent"] else "否"))
    lines += [
        "",
        "CPU 侧只说明“哪些 token 需要重新 prefill”；真实重算耗时与端到端收益必须由"
        "GPU 实验判断，本表不把它换算成端到端加速。",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- 入口
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V0.3 radix eviction CPU microbenchmark")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--sizes", default="16384,65536,262144")
    parser.add_argument("--churn-rounds", type=int, default=80)
    parser.add_argument("--frequency-calls", type=int, default=20)
    parser.add_argument("--groups", default="scale,frequency,pressure,access,churn,memory,recompute")
    args = parser.parse_args(argv)

    os.environ["AGENTSERVE_V03_FULL_CHECK"] = "1"  # 校验时完整比对集合与树（不计时）
    set_global_ctx(Context(page_size=1))
    cfg = {"trials": args.trials, "seed": args.seed,
           "sizes": [int(item) for item in args.sizes.split(",") if item.strip()],
           "churn_rounds": args.churn_rounds,
           "frequency_calls": args.frequency_calls}
    groups = [item.strip() for item in args.groups.split(",") if item.strip()]
    result: dict[str, Any] = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "seed": args.seed,
            "trials": args.trials,
            "sizes": cfg["sizes"],
            "page_size": 1,
            "device": "cpu",
            "clock": "deterministic FakeClock (+1ns/call) for timestamps; "
                     "perf_counter_ns for timing",
            "groups": groups,
        }
    }
    runners = {
        "scale": lambda: group_scale(cfg),
        "frequency": lambda: group_frequency(cfg),
        "pressure": lambda: group_pressure(cfg),
        "access": lambda: group_access(cfg),
        "churn": lambda: group_churn(cfg),
        "memory": lambda: group_memory(cfg),
        "recompute": lambda: group_recompute(cfg),
    }
    for name in groups:
        print(f"[v03-cpu] group {name} ...", flush=True)
        result[name] = runners[name]()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "cpu.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
    (out / "cpu.md").write_text(render_markdown(result), encoding="utf-8")
    ok = True
    if "scale" in result:
        ok = ok and all(row["consistent"] for row in result["scale"])
    if "access" in result:
        ok = ok and all(row["consistent"] for row in result["access"])
    if "pressure" in result:
        ok = ok and all(row["consistent"] for row in result["pressure"])
    print(f"[v03-cpu] 写出 {out / 'cpu.json'} 与 {out / 'cpu.md'}；跨实现一致：{ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
