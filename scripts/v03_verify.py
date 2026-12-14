"""V0.3 候选淘汰实现的正确性验证（需要 torch，只在服务器 .venv-v01 运行）。

内容：
1. 确定性时钟下，对原版 `RadixPrefixCache`、方案 A（`radix-set`）、方案 B
   （`radix-heap`）执行同一串随机操作（新建请求、匹配、加锁、解锁、淘汰），
   逐步比较淘汰 token、命中长度、evictable/protected 规模与最终树内容；同时校验
   三种实现的假时钟调用次数一致，确保淘汰顺序的可比性来自同一时间戳序列。
2. 定向用例：共享前缀与节点分裂、活动请求保护、淘汰后重算、重复访问改变 LRU
   顺序、容量边界与超额淘汰报错、空闲时 check_integrity。

输出 `verify.json`（含每个用例的通过状态、随机种子、操作数、差异信息），供实验
记录引用。失败时保留第一处差异并继续其余用例。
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
for entry in (str(UPSTREAM_PYTHON), str(ROOT / "scripts")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import torch  # noqa: E402

from minisgl.core import Context, set_global_ctx  # noqa: E402
import minisgl.kvcache.radix_cache as radix_module  # noqa: E402
from minisgl.kvcache.radix_cache import RadixPrefixCache  # noqa: E402

from v03_cache import CandidateSetRadixCache, HeapRadixPrefixCache  # noqa: E402


class FakeClock:
    """每次调用返回严格递增的纳秒时间戳；用于可复现地比较淘汰顺序。"""

    def __init__(self, start: int = 1_000_000) -> None:
        self.now = start
        self.calls = 0

    def monotonic_ns(self) -> int:
        self.calls += 1
        self.now += 1
        return self.now


class ClockPatch:
    def __init__(self, cache_module: Any) -> None:
        self.module = cache_module

    def __enter__(self) -> FakeClock:
        self.clock = FakeClock()
        self.original = self.module.time
        self.module.time = self.clock
        return self.clock

    def __exit__(self, *exc: Any) -> None:
        self.module.time = self.original


FACTORIES = {
    "orig": RadixPrefixCache,
    "set": CandidateSetRadixCache,
    "heap": HeapRadixPrefixCache,
}


def make_contexts(count: int, seed: int, shared: int = 96, tail: int = 32,
                  vocab: int = 4096) -> tuple[list[list[int]], list[int]]:
    rng = random.Random(seed)
    prefix = [rng.randrange(1, vocab) for _ in range(shared)]
    contexts = [prefix + [rng.randrange(1, vocab) for _ in range(tail)] for _ in range(count)]
    return contexts, prefix


def tensor(ids: list[int]) -> torch.Tensor:
    return torch.tensor(ids, dtype=torch.int32)


def token_set(cache: Any) -> set[int]:
    result: set[int] = set()
    stack = [cache.root_node]
    while stack:
        node = stack.pop()
        if not node.is_root():
            result.update(int(x) for x in node.value.tolist())
        stack.extend(node.children.values())
    return result


def candidate_leaves(cache: Any) -> set[int]:
    """按上游定义收集候选叶子，返回节点 uuid 集合作为身份。

    不能用 value 的首个 page index 当身份：淘汰后页号会被复用，不同叶子可能
    指向同一个页，造成假相等。uuid 在 RadixTreeNode 构造时全局递增，唯一。
    """
    leaves = cache._collect_leave_nodes_for_evict()
    return {int(node.uuid) for node in leaves}


def leaf_paths(cache: Any) -> list[list[Any]]:
    """返回整棵树的叶子路径签名，用于跨实现比较（uuid 跨实例不可比）。

    签名包含从根到叶子的 token 序列、叶子长度、ref_count 和时间戳。时间戳在
    确定性时钟下应一致，因此能同时校验访问是否按相同顺序刷新了 LRU。
    """
    result: list[list[Any]] = []
    stack: list[tuple[Any, tuple[int, ...]]] = [(cache.root_node, ())]
    while stack:
        node, path = stack.pop()
        if node.is_root():
            current = path
        else:
            current = path + tuple(int(x) for x in node._key.tolist())
        if node.is_leaf():
            result.append([list(current), int(node.length), int(node.ref_count),
                           int(node.timestamp)])
        else:
            for child in node.children.values():
                stack.append((child, current))
    result.sort()
    return result


def leaves_from_impl(cache: Any) -> set[int]:
    if isinstance(cache, CandidateSetRadixCache):
        return {int(node.uuid) for node in cache._leaves}
    return candidate_leaves(cache)


def check_invariants(cache: Any, label: str) -> None:
    info = cache.size_info
    if info.evictable_size + info.protected_size != len(token_set(cache)):
        raise AssertionError(
            f"{label}: size_info {info} != tree tokens {len(token_set(cache))}"
        )
    if isinstance(cache, CandidateSetRadixCache):
        expected = candidate_leaves(cache)
        actual = leaves_from_impl(cache)
        if expected != actual:
            raise AssertionError(
                f"{label}: candidate set mismatch missing={expected - actual} extra={actual - expected}"
            )
    if hasattr(cache, "check_integrity"):
        cache.check_integrity()


def simulate(name: str, seed: int, ops: int) -> dict[str, Any]:
    contexts, prefix = make_contexts(12, seed)
    factory = FACTORIES[name]
    events: list[dict[str, Any]] = []
    rng = random.Random(seed * 7919 + 17)
    next_id = 0
    with ClockPatch(radix_module) as clock:
        cache = factory(torch.device("cpu"))
        handles: list[dict[str, Any]] = []
        trace: list[dict[str, Any]] = []
        for step in range(ops):
            choice = rng.random()
            locked = [item for item in handles if item["locked"]]
            unlocked = [item for item in handles if not item["locked"]]
            if choice < 0.45 or (not handles and choice < 0.8):
                ids = list(rng.choice(contexts))
                matched = int(cache.match_prefix(tensor(ids)).cuda_handle.cached_len)
                indices = torch.arange(next_id, next_id + len(ids), dtype=torch.int32)
                next_id += len(ids)
                inserted = cache.insert_prefix(tensor(ids), indices)
                trace.append({"op": "insert", "matched": matched,
                              "cached_len": int(inserted.cached_len),
                              "clock": clock.calls})
                entry = {"handle": inserted.handle, "locked": False}
                # 类似 CacheManager.cache_req(finished=False)：插入后常常立刻加锁，
                # 用来制造活动请求保护与解锁后重新可淘汰的路径。
                if rng.random() < 0.5:
                    cache.lock_handle(inserted.handle, unlock=False)
                    entry["locked"] = True
                handles.append(entry)
            elif choice < 0.60 and unlocked:
                entry = rng.choice(unlocked)
                cache.lock_handle(entry["handle"], unlock=False)
                entry["locked"] = True
                trace.append({"op": "lock", "clock": clock.calls})
            elif choice < 0.72 and locked:
                entry = rng.choice(locked)
                cache.lock_handle(entry["handle"], unlock=True)
                entry["locked"] = False
                trace.append({"op": "unlock", "clock": clock.calls})
            elif choice < 0.84 and handles:
                ids = list(rng.choice(contexts))
                matched = int(cache.match_prefix(tensor(ids)).cuda_handle.cached_len)
                trace.append({"op": "match", "matched": matched, "clock": clock.calls})
            else:
                evictable = cache.evictable_size
                if evictable <= 0:
                    trace.append({"op": "evict-skip", "clock": clock.calls})
                    continue
                size = rng.choice([1, 4, 16, 32, evictable])
                size = min(size, evictable)
                out = cache.evict(size)
                trace.append({"op": "evict", "size": size,
                              "tokens": sorted(int(x) for x in out.tolist()),
                              "clock": clock.calls})
                # 被淘汰的节点旧 handle 不再操作；活动请求（带锁）的节点不会被淘汰。
                alive = _reachable_nodes(cache)
                handles = [item for item in handles if item["handle"].node in alive]
            if step % 37 == 36:
                check_invariants(cache, f"{name}/seed{seed}/step{step}")
        check_invariants(cache, f"{name}/seed{seed}/final")
        final_tokens = sorted(token_set(cache))
        final_info = [cache.size_info.evictable_size, cache.size_info.protected_size]
        final_leaves = leaf_paths(cache)
        events = trace
    return {"trace": events, "tokens": final_tokens, "size": final_info,
            "leaves": final_leaves, "clock_calls": clock.calls}


def _reachable_nodes(cache: Any) -> set[Any]:
    nodes: set[Any] = set()
    stack = [cache.root_node]
    while stack:
        node = stack.pop()
        nodes.add(node)
        stack.extend(node.children.values())
    return nodes


def compare_runs(seeds: list[int], ops: int) -> dict[str, Any]:
    cases = []
    ok = True
    for seed in seeds:
        runs = {name: simulate(name, seed, ops) for name in FACTORIES}
        detail: dict[str, Any] = {"seed": seed, "ops": ops}
        for key, label in (("tokens", "final_tokens"), ("size", "final_size"),
                           ("leaves", "final_leaves"), ("clock_calls", "clock_calls")):
            values = {name: run[key] for name, run in runs.items()}
            if len({json.dumps(value, sort_keys=True) for value in values.values()}) != 1:
                ok = False
                detail[label] = values
        base = runs["orig"]["trace"]
        for name in ("set", "heap"):
            other = runs[name]["trace"]
            if len(base) != len(other):
                ok = False
                detail[f"{name}_trace_length"] = [len(base), len(other)]
                continue
            for index, (left, right) in enumerate(zip(base, other)):
                if left != right:
                    ok = False
                    detail[f"{name}_first_diff"] = {"step": index, "orig": left,
                                                   "candidate": right}
                    break
        cases.append(detail)
    return {"passed": ok, "seeds": seeds, "ops": ops, "cases": cases}


def directed_checks() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    def record(name: str, func: Any) -> None:
        try:
            detail = func()
            results.append({"name": name, "passed": True, "detail": detail})
        except Exception as exc:  # 保留失败原因，继续其余用例
            results.append({"name": name, "passed": False,
                            "error": f"{type(exc).__name__}: {exc}"})

    def shared_prefix_split() -> dict[str, Any]:
        # 共享前缀 96 + 各自尾部 32：第二次插入共享前缀节点分裂；淘汰最早上下文后，
        # 新请求应只命中共享前缀，不命中被淘汰的尾部。
        context_a = list(range(1000, 1128))
        context_b = context_a[:96] + list(range(2000, 2032))
        detail = {}
        for name, factory in FACTORIES.items():
            with ClockPatch(radix_module) as clock:
                cache = factory(torch.device("cpu"))
                ids_a, ids_b = tensor(context_a), tensor(context_b)
                cache.insert_prefix(ids_a, torch.arange(0, 128, dtype=torch.int32))
                result = cache.insert_prefix(ids_b, torch.arange(128, 256, dtype=torch.int32))
                if result.cached_len != 96:
                    raise AssertionError(f"{name}: expected 96 shared cached, got {result.cached_len}")
                # 只淘汰最早的尾部叶子（32 token），共享前缀 96 仍应保留。
                out = cache.evict(32)
                matched = int(cache.match_prefix(tensor(context_a)).cuda_handle.cached_len)
                if matched != 96:
                    raise AssertionError(f"{name}: expected 96 after evict, got {matched}")
                check_invariants(cache, f"{name}/split")
                detail[name] = {"evicted": len(out), "matched_after": matched,
                                "evictable": cache.evictable_size,
                                "clock": clock.calls}
        return detail

    def active_request_protection() -> dict[str, Any]:
        detail = {}
        for name, factory in FACTORIES.items():
            with ClockPatch(radix_module):
                cache = factory(torch.device("cpu"))
                locked = tensor(list(range(1, 65)))
                other = list(range(100, 164))
                cache.insert_prefix(locked, torch.arange(0, 64, dtype=torch.int32))
                handle = cache.match_prefix(locked).cuda_handle
                cache.lock_handle(handle, unlock=False)
                cache.insert_prefix(tensor(other), torch.arange(64, 128, dtype=torch.int32))
                out = cache.evict(cache.evictable_size)
                evicted_other = sorted(int(x) for x in out.tolist())
                if evicted_other != list(range(64, 128)):
                    raise AssertionError(f"{name}: evicted {evicted_other[:4]}...")
                # 活动请求（带锁）节点仍受保护。
                if cache.protected_size != 64 or cache.evictable_size != 0:
                    raise AssertionError(f"{name}: size info {cache.size_info}")
                cache.lock_handle(handle, unlock=True)
                if cache.evictable_size != 64 or cache.protected_size != 0:
                    raise AssertionError(f"{name}: unlock not reflected {cache.size_info}")
                out2 = cache.evict(64)
                if len(out2) != 64:
                    raise AssertionError(f"{name}: expected 64 evicted, got {len(out2)}")
                check_invariants(cache, f"{name}/protection")
                detail[name] = {"protected_after_lock": 64, "evicted_locked": len(out2)}
        return detail

    def recompute_after_evict() -> dict[str, Any]:
        detail = {}
        for name, factory in FACTORIES.items():
            with ClockPatch(radix_module):
                cache = factory(torch.device("cpu"))
                context = list(range(3000, 3128))
                cache.insert_prefix(tensor(context), torch.arange(0, 128, dtype=torch.int32))
                cache.evict(128)
                matched = int(cache.match_prefix(tensor(context)).cuda_handle.cached_len)
                if matched != 0:
                    raise AssertionError(f"{name}: expected miss after full eviction, got {matched}")
                if cache.evictable_size != 0 or cache.protected_size != 0:
                    raise AssertionError(f"{name}: unexpected size after eviction: {cache.size_info}")
                check_invariants(cache, f"{name}/recompute")
                detail[name] = {"matched_after_evict": matched}
        return detail

    def repeated_access_lru() -> dict[str, Any]:
        # A 先插入、B 后插入；访问 A 后，淘汰应先发生在 B 上（LRU）。
        detail = {}
        for name, factory in FACTORIES.items():
            with ClockPatch(radix_module):
                cache = factory(torch.device("cpu"))
                a, b = list(range(4000, 4032)), list(range(4100, 4132))
                cache.insert_prefix(tensor(a), torch.arange(0, 32, dtype=torch.int32))
                cache.insert_prefix(tensor(b), torch.arange(32, 64, dtype=torch.int32))
                cache.match_prefix(tensor(a))
                # 淘汰返回的是 page index 而非 token id；a 的页是 0..31，b 是 32..63。
                out = sorted(int(x) for x in cache.evict(32).tolist())
                if out != list(range(32, 64)):
                    raise AssertionError(f"{name}: expected b evicted, got {out[:4]}...")
                if int(cache.match_prefix(tensor(a)).cuda_handle.cached_len) != 32:
                    raise AssertionError(f"{name}: a should still be cached")
                check_invariants(cache, f"{name}/lru")
                detail[name] = {"evicted": "b"}
        return detail

    def capacity_boundary() -> dict[str, Any]:
        detail = {}
        for name, factory in FACTORIES.items():
            with ClockPatch(radix_module):
                cache = factory(torch.device("cpu"))
                context = list(range(5000, 5032))
                cache.insert_prefix(tensor(context), torch.arange(0, 32, dtype=torch.int32))
                if cache.evictable_size != 32:
                    raise AssertionError(f"{name}: evictable {cache.evictable_size}, expected 32")
                raised = False
                try:
                    cache.evict(33)
                except AssertionError:
                    raised = True
                if not raised:
                    raise AssertionError(f"{name}: over-eviction should raise")
                out = cache.evict(32)
                if len(out) != 32 or cache.evictable_size != 0:
                    raise AssertionError(f"{name}: boundary eviction wrong: {len(out)}")
                if cache.evict(0) is None:
                    raise AssertionError(f"{name}: evict(0) should return empty tensor")
                check_invariants(cache, f"{name}/boundary")
                detail[name] = {"over_eviction_raised": raised, "evicted": len(out)}
        return detail

    record("shared_prefix_split", shared_prefix_split)
    record("active_request_protection", active_request_protection)
    record("recompute_after_evict", recompute_after_evict)
    record("repeated_access_lru", repeated_access_lru)
    record("capacity_boundary", capacity_boundary)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V0.3 cache correctness verification")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", default="1,2,3,4,5")
    parser.add_argument("--ops", type=int, default=200)
    args = parser.parse_args(argv)
    set_global_ctx(Context(page_size=1))
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    fuzz = compare_runs(seeds, args.ops)
    directed = directed_checks()
    report = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "page_size": 1,
            "device": "cpu",
            "clock": "deterministic FakeClock: +1ns per call",
        },
        "differential": fuzz,
        "directed": directed,
        "passed": bool(fuzz["passed"]) and all(item["passed"] for item in directed),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "verify.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"],
                      "differential": fuzz["passed"],
                      "directed": {item["name"]: item["passed"] for item in directed}},
                     ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
