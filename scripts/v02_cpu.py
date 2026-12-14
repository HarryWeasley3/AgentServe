"""V0.2 CPU 微基准：用上游真实 RadixPrefixCache 测量缓存管理的耗时与内存。

这个脚本回答 PROJECT_SPEC 5.1 要求的 CPU 侧问题：在模型和负载不变的前提下，
前缀缓存的核心操作（match / insert / evict）随缓存规模、访问分布和淘汰压力
如何变化。它不模拟 GPU 内核，也不声称代表 GPU 上的实测性能；它只测量真实
Python 代码路径的 CPU 开销，用来判断“候选问题 #143 每步调度开销”“候选问题 #3
淘汰成本”是否值得进入 GPU 端到端实验。

为什么直接使用 RadixPrefixCache 而不是 CacheManager：CacheManager 的价值在
页分配与命中/未命中状态机，而本实验要测的是基数树本身在规模增长时的成本，
直接调用真实实现可以避免把页分配器的开销混进来；淘汰开销则通过 `evict()`
单独测量，因为上游实现每次淘汰都要遍历整棵树收集叶子节点。

运行方式（服务器个人目录，纯 CPU，不需要 GPU 授权）：

    cd ~/projects/AgentServe
    export PATH=$HOME/projects/AgentServe/.venv-v01/bin:$PATH
    .venv-v01/bin/python scripts/v02_cpu.py --out results/v02-cpu-<UTC>

脚本输出 `cpu.json`（结构化原始结果）与 `cpu.md`（可直接粘贴进实验记录的表）。
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_PYTHON = ROOT / "third_party" / "mini-sglang" / "python"
if str(UPSTREAM_PYTHON) not in sys.path:
    # 允许在未安装 editable 包的环境里直接运行本脚本。
    sys.path.insert(0, str(UPSTREAM_PYTHON))

import torch  # noqa: E402

from minisgl.core import Context, set_global_ctx  # noqa: E402
from minisgl.kvcache.radix_cache import RadixPrefixCache  # noqa: E402

CTX_LEN = 512  # 单条上下文的 token 数：384 共享系统前缀 + 128 唯一尾部
SHARED_LEN = 384
TAIL_LEN = CTX_LEN - SHARED_LEN


def percentile(values: list[float], q: float) -> float:
    """线性插值分位数，避免额外依赖 numpy。"""
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    base = int(pos)
    rest = pos - base
    if base + 1 >= len(ordered):
        return ordered[base]
    return ordered[base] + (ordered[base + 1] - ordered[base]) * rest


def describe(samples_ms: list[float]) -> dict[str, Any]:
    return {
        "count": len(samples_ms),
        "mean_ms": round(sum(samples_ms) / len(samples_ms), 4),
        "p50_ms": round(percentile(samples_ms, 0.50), 4),
        "p95_ms": round(percentile(samples_ms, 0.95), 4),
        "p99_ms": round(percentile(samples_ms, 0.99), 4),
        "max_ms": round(max(samples_ms), 4),
    }


def tree_stats(root: Any) -> dict[str, int]:
    """遍历真实树结构，统计节点数与 key/value 张量占用。"""
    nodes = 0
    key_bytes = 0
    value_bytes = 0
    stack = [root]
    while stack:
        node = stack.pop()
        nodes += 1
        if not node.is_root():
            key_bytes += node.length * 4  # int32 key
            value_bytes += node.length * 4  # int32 page index
        stack.extend(node.children.values())
    return {"nodes": nodes, "key_bytes": key_bytes, "value_bytes": value_bytes}


def build_contexts(
    count: int, seed: int, vocab: int = 32000
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """构造共享系统前缀 + 唯一尾部，模拟多轮 Agent 的前缀复用形态。"""
    gen = torch.Generator().manual_seed(seed)
    prefix = torch.randint(1, vocab, (SHARED_LEN,), generator=gen, dtype=torch.int32)
    tails = [
        torch.randint(1, vocab, (TAIL_LEN,), generator=gen, dtype=torch.int32)
        for _ in range(count)
    ]
    return prefix, tails


def run_size(size_tokens: int, ops: int, seed: int) -> dict[str, Any]:
    count = max(1, size_tokens // CTX_LEN)
    prefix, tails = build_contexts(count, seed)
    cache = RadixPrefixCache(torch.device("cpu"))
    rng = random.Random(seed + 1)

    insert_samples: list[float] = []
    match_samples: list[float] = []
    hit_samples: list[float] = []
    partial_samples: list[float] = []
    cold_samples: list[float] = []
    contexts: list[torch.Tensor] = []
    offset = 0

    for tail in tails:
        ids = torch.cat([prefix, tail])
        indices = torch.arange(offset, offset + len(ids), dtype=torch.int32)
        offset += len(ids)

        tic = time.perf_counter_ns()
        cache.match_prefix(ids)
        match_samples.append((time.perf_counter_ns() - tic) / 1e6)

        tic = time.perf_counter_ns()
        result = cache.insert_prefix(ids, indices)
        insert_samples.append((time.perf_counter_ns() - tic) / 1e6)
        # 第一条上下文新建共享前缀节点（cached_len=0），后续上下文通常只追加
        # 唯一尾部；随机尾部偶发与已有内容撞前缀时，cached_len 会略大于共享
        # 前缀长度，因此这里只校验 handle 覆盖整条上下文。
        assert 0 <= result.cached_len <= len(ids), result
        assert result.handle.cached_len == len(ids), result.handle.cached_len
        contexts.append(ids)

    # 共享前缀只缓存一份，因此缓存 token 数约等于共享前缀 + 每个上下文的唯一
    # 尾部；随机尾部偶发撞前缀会让实际值略小，用实际 evictable_size 记录规模。
    expected_tokens = SHARED_LEN + count * TAIL_LEN
    evictable = cache.evictable_size
    assert evictable <= expected_tokens, (evictable, expected_tokens)
    assert evictable >= expected_tokens - count, (evictable, expected_tokens)
    total_tokens = evictable

    # 命中：均匀抽样已经完整缓存的上下文，match 应当返回整条长度。
    for _ in range(min(ops, count)):
        ids = contexts[rng.randrange(count)]
        tic = time.perf_counter_ns()
        result = cache.match_prefix(ids)
        hit_samples.append((time.perf_counter_ns() - tic) / 1e6)
        assert result.cuda_handle.cached_len == len(ids), result.cuda_handle.cached_len

    # 部分命中：共享前缀命中 384 token，尾部是全新的随机内容；这是多轮 Agent
    # 的常见形态（历史被复用、新请求带新问题）。随机尾部偶尔会和已有尾部撞上
    # 开头几个 token，因此只要求命中长度不小于共享前缀。
    gen = torch.Generator().manual_seed(seed + 3)
    for _ in range(min(ops, count)):
        ids = torch.cat([prefix, torch.randint(1, 32000, (TAIL_LEN,), generator=gen,
                                                dtype=torch.int32)])
        tic = time.perf_counter_ns()
        result = cache.match_prefix(ids)
        partial_samples.append((time.perf_counter_ns() - tic) / 1e6)
        matched = result.cuda_handle.cached_len
        assert SHARED_LEN <= matched <= len(ids), matched

    # 完全未命中：随机序列，match 应返回 0。
    gen = torch.Generator().manual_seed(seed + 7)
    for _ in range(min(ops, count)):
        ids = torch.randint(1, 32000, (CTX_LEN,), generator=gen, dtype=torch.int32)
        tic = time.perf_counter_ns()
        result = cache.match_prefix(ids)
        cold_samples.append((time.perf_counter_ns() - tic) / 1e6)
        assert result.cuda_handle.cached_len == 0, result.cuda_handle.cached_len

    stats = tree_stats(cache.root_node)

    # 淘汰：上游实现每次 evict 都 O(树节点数) 收集叶子，这里按比例连续触发，
    # 记录单次调用耗时与剔除 token 吞吐。
    evictions: list[dict[str, Any]] = []
    for fraction, calls in ((0.05, 25), (0.25, 25)):
        remaining = cache.evictable_size
        target = int(remaining * fraction)
        per_call = max(1, target // calls)
        samples: list[float] = []
        evicted = 0
        for _ in range(calls):
            size = min(per_call, cache.evictable_size)
            if size <= 0:
                break
            tic = time.perf_counter_ns()
            out = cache.evict(size)
            samples.append((time.perf_counter_ns() - tic) / 1e6)
            evicted += int(len(out))
        if samples:
            summary = describe(samples)
            summary["tokens_evicted"] = evicted
            summary["tokens_per_ms"] = round(evicted / max(sum(samples), 1e-9), 2)
            summary["fraction"] = fraction
            evictions.append(summary)

    return {
        "size_tokens": total_tokens,
        "contexts": count,
        "ctx_len": CTX_LEN,
        "shared_len": SHARED_LEN,
        "insert": describe(insert_samples),
        "match_on_insert": describe(match_samples),
        "match_hit": describe(hit_samples),
        "match_partial_miss": describe(partial_samples),
        "match_cold_miss": describe(cold_samples),
        "evictions": evictions,
        "tree": stats,
        "tensor_mb": round((stats["key_bytes"] + stats["value_bytes"]) / 1e6, 3),
    }


def render_markdown(results: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    lines = [
        "# V0.2 CPU 前缀缓存微基准",
        "",
        "真实上游 `RadixPrefixCache`（page_size=1，CPU），共享系统前缀 384 token + "
        "唯一尾部 128 token，单条上下文 512 token。耗时单位为毫秒，剔除按连续调用统计。",
        "",
        f"- 生成时间：{meta['generated_at']}",
        f"- Python {meta['python']} / torch {meta['torch']} / {meta['platform']}",
        f"- seed={meta['seed']}，命中/未命中采样上限 ops={meta['ops']}",
        "",
        "| 缓存规模 | 上下文 | 插入 p50/p95 | 命中 p50/p95 | 部分命中 p50/p95 | 冷未命中 p50/p95 | 淘汰 5% 单次 p50 | 淘汰 25% 单次 p50 | 节点数 | 张量 MB |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in results:
        ins = row["insert"]
        hit = row["match_hit"]
        part = row["match_partial_miss"]
        cold = row["match_cold_miss"]
        ev = {item.get("fraction"): item for item in row["evictions"]}
        e5 = ev.get(0.05, {})
        e25 = ev.get(0.25, {})
        lines.append(
            "| {size} | {ctx} | {i50}/{i95} | {h50}/{h95} | {p50}/{p95} | {c50}/{c95} | "
            "{e5} | {e25} | {nodes} | {mb} |".format(
                size=row["size_tokens"],
                ctx=row["contexts"],
                i50=ins["p50_ms"],
                i95=ins["p95_ms"],
                h50=hit["p50_ms"],
                h95=hit["p95_ms"],
                p50=part["p50_ms"],
                p95=part["p95_ms"],
                c50=cold["p50_ms"],
                c95=cold["p95_ms"],
                e5=e5.get("p50_ms", "-"),
                e25=e25.get("p50_ms", "-"),
                nodes=row["tree"]["nodes"],
                mb=row["tensor_mb"],
            )
        )
    lines += [
        "",
        "## 淘汰随规模的变化",
        "",
        "| 缓存规模 | 5% 单次 p50 | 5% 单次 p95 | 5% token/ms | 25% 单次 p50 | 25% 单次 p95 | 25% token/ms |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in results:
        ev = {item.get("fraction"): item for item in row["evictions"]}
        e5 = ev.get(0.05, {})
        e25 = ev.get(0.25, {})
        lines.append(
            "| {size} | {a50} | {a95} | {at} | {b50} | {b95} | {bt} |".format(
                size=row["size_tokens"],
                a50=e5.get("p50_ms", "-"),
                a95=e5.get("p95_ms", "-"),
                at=e5.get("tokens_per_ms", "-"),
                b50=e25.get("p50_ms", "-"),
                b95=e25.get("p95_ms", "-"),
                bt=e25.get("tokens_per_ms", "-"),
            )
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V0.2 CPU radix cache microbenchmark")
    parser.add_argument("--out", type=Path, required=True, help="输出目录")
    parser.add_argument(
        "--sizes",
        default="64000,256000,1024000",
        help="按 token 计的缓存规模，逗号分隔",
    )
    parser.add_argument("--ops", type=int, default=500, help="每类采样的最大操作数")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    sizes = [int(item) for item in args.sizes.split(",") if item.strip()]
    # RadixPrefixCache 在构造时读取全局 Context 的 page_size，CPU 侧需要先显式设置。
    set_global_ctx(Context(page_size=1))
    results = [run_size(size, args.ops, args.seed) for size in sizes]
    meta = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "seed": args.seed,
        "ops": args.ops,
        "sizes": sizes,
        "page_size": 1,
        "device": "cpu",
    }
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "cpu.json").write_text(
        json.dumps({"meta": meta, "results": results}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    (out / "cpu.md").write_text(render_markdown(results, meta), encoding="utf-8")
    print(f"已写入 {out / 'cpu.json'} 与 {out / 'cpu.md'}")
    for row in results:
        print(
            "size={size} contexts={ctx} nodes={nodes} insert_p50={i}ms hit_p50={h}ms "
            "evict5_p50={e}ms".format(
                size=row["size_tokens"],
                ctx=row["contexts"],
                nodes=row["tree"]["nodes"],
                i=row["insert"]["p50_ms"],
                h=row["match_hit"]["p50_ms"],
                e=row["evictions"][0]["p50_ms"] if row["evictions"] else "-",
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
