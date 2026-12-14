"""V0.3 候选改进：可增量维护可淘汰叶子集合、并把淘汰堆持久化的 RadixPrefixCache。

原版 `RadixPrefixCache.evict()`（固定上游 commit
9a91cfafe754aa85daee49998176275667eb58f2，`radix_cache.py` 第 148-203 行）每次调用
都先对整棵树做 DFS 收集 `ref_count == 0` 的叶子，再对收集结果重建最小堆，最后按
`timestamp`（LRU）逐个弹出。淘汰越频繁，每次调用为"整棵树 + 全部可淘汰叶子"付费
的问题越明显。

本模块通过**子类**实现两个候选层级，不修改 `third_party/mini-sglang`：

A. `CandidateSetRadixCache`：在 insert / lock / unlock / evict 这几个会改变"叶子
   状态"或"引用计数"的入口增量维护一个可淘汰叶子集合，淘汰时直接从集合取叶子。
   它消除了每次淘汰的整树遍历，但仍然每次 `heapify`。对应"增量维护"。

B. `HeapRadixPrefixCache`：在 A 的基础上再加一个持久化惰性最小堆（对应"持久化堆 +
   Lazy Deletion"）。访问路径刷新时间戳时只对可淘汰叶子做一次 O(log n) 的版本化
   入堆，淘汰时惰性丢弃陈旧条目，不再每次重建堆。逻辑与 SGLang PR #48939 的
   `LazyEvictionHeap`、SGLang-Omni PR #1724 的 `EvictHeapRadixCache` 同一思路，
   但适配了 mini-sglang 没有 `evictable_leaves` 集合、没有策略对象的事实。

设计取舍
--------
- 候选集合 `_leaves` 由钩子精确维护：新的可淘汰叶子只会在"插入新节点""解锁后
  引用计数归零""淘汰子节点后父节点变成叶子"三种情况下产生；会离开集合的只有
  "给叶子挂上子节点""加锁""被淘汰"三种情况。`_tree_walk` 里的 `split_at` 只会
  把内部节点一分为二，不会改变"谁是叶子"，因此不需要钩子。
- 堆条目是 `(timestamp, version, node)`。`version` 在每次入堆时递增，用来丢弃
  同一节点重新入堆后的旧条目；`_leaves` 成员判断兜底。弹出时如果时间戳已被
  刷新（条目过旧），就以当前时间戳重新入堆，而不是直接信任旧优先级。
- 惰性删除会留下陈旧条目，所以方案 B 依赖偶发压缩：当堆长度超过
  `max(1024, 2 * 候选数)` 时扫描一次树重建集合与堆。压缩是 O(树) 的最坏单次
  操作，摊还后每次淘汰仍是 O(log n)；方案 A 没有陈旧条目，因此不需要压缩。
  这一点在实验记录中如实说明。
- 淘汰顺序与上游一致：按节点 `timestamp` 的 LRU。上游在时间戳并列时依赖
  `RadixTreeNode.__lt__`（只比较 timestamp）与 `heapify` 的内部结构，并列顺序本
  就不确定；候选实现的时间戳来源与原版相同（`RadixTreeNode` 自己维护），因此
  在相同操作序列下（尤其使用确定性时钟做测试时）淘汰顺序一致。

额外内存与维护成本
------------------
每个可淘汰叶子在 `_leaves` 里一份引用；堆里每个活条目一个 3 元组，陈旧条目在
压缩前最多使堆长度达到 `max(1024, 2 × 候选数)`。版本表以节点为键，条目数等于
当前有效条目数。所有成本都在 CPU 侧、由调度器线程承担；CPU 微基准测量其绝对值。
"""

from __future__ import annotations

import heapq
from typing import List

import torch

from minisgl.kvcache.base import BaseCacheHandle, InsertResult, SizeInfo
from minisgl.kvcache.radix_cache import RadixCacheHandle, RadixPrefixCache, RadixTreeNode
from minisgl.utils import align_down

from v03_heap import LazyNodeHeap


class CandidateSetRadixCache(RadixPrefixCache):
    """原版语义 + 增量维护可淘汰叶子集合；每次淘汰仍重建堆（方案 A）。"""

    def __init__(self, device: torch.device):
        super().__init__(device)
        self._leaves: set[RadixTreeNode] = set()
        self._stats = {"evictions": 0, "heapifies": 0}

    # ------------------------------------------------------------------ 集合维护
    def _is_candidate(self, node: RadixTreeNode) -> bool:
        return not node.is_root() and node.ref_count == 0 and node.is_leaf()

    def _admit(self, node: RadixTreeNode) -> None:
        """把节点加入可淘汰集合；非候选状态时什么都不做。"""
        if self._is_candidate(node):
            self._leaves.add(node)

    def _discard(self, node: RadixTreeNode) -> None:
        self._leaves.discard(node)

    def _maybe_compact(self) -> None:
        # 方案 A 的集合里没有陈旧条目，不需要压缩；方案 B 覆盖这个钩子。
        return None

    # -------------------------------------------------------------- 与上游对齐的接口
    def insert_prefix(self, input_ids: torch.Tensor, indices: torch.Tensor) -> InsertResult:
        # 与上游 RadixPrefixCache.insert_prefix 逻辑一致，差别只在挂新子节点前把
        # 原来的叶子从候选集合里摘掉、挂完后把新节点加入候选集合。
        insert_len = align_down(len(input_ids), self.page_size)
        input_ids, indices = input_ids[:insert_len], indices[:insert_len]
        node, prefix_len = self._tree_walk(input_ids)
        if prefix_len != insert_len:  # NOTE: prefix_len < insert_len
            new_node = RadixTreeNode(self.key_fn)
            new_node.set_key_value(input_ids[prefix_len:], indices[prefix_len:].clone())
            self._discard(node)
            new_node.set_parent(node)
            self.evictable_size += new_node.length
            node = new_node
            self._admit(node)
        self._maybe_compact()
        return InsertResult(prefix_len, RadixCacheHandle(insert_len, node))

    def lock_handle(self, handle: BaseCacheHandle, unlock: bool = False) -> None:
        node = handle.node
        if not unlock:
            # 加锁后路径上节点的 ref_count 都 >= 1，handle 节点若曾是叶子也不再可淘汰。
            self._discard(node)
        super().lock_handle(handle, unlock=unlock)
        if unlock and self._is_candidate(node):
            # 解锁可能让 handle 节点重新成为可淘汰叶子；祖先节点都有子节点，不可能是叶子。
            self._admit(node)
        self._maybe_compact()

    def evict(self, size: int) -> torch.Tensor:
        if size == 0:
            return self.empty_tensor
        assert (
            size <= self.evictable_size
        ), f"Cannot evict {size}, only {self.evictable_size} is evictable"
        self._stats["evictions"] += 1
        # 淘汰集合直接来自增量维护的集合，不再遍历整棵树；堆仍按上游方式重建。
        leave_nodes: List[RadixTreeNode] = list(self._leaves)
        heapq.heapify(leave_nodes)
        self._stats["heapifies"] += 1
        evicted_indices: List[torch.Tensor] = []
        evicted_size = 0
        while evicted_size < size:
            assert (
                leave_nodes
            ), f"Cannot evict enough cache, need {size}, only {evicted_size} evicted"
            node = heapq.heappop(leave_nodes)
            assert node.ref_count == 0 and node.is_leaf() and not node.is_root()
            evicted_size += node.length
            evicted_indices.append(node.value)
            self.evictable_size -= node.length
            self._discard(node)
            parent = node.parent
            del parent.children[self.key_fn(node._key)]
            # root 始终受保护（ref_count=1），不会进入候选集合。
            if parent.is_leaf() and parent.ref_count == 0:
                self._admit(parent)
                heapq.heappush(leave_nodes, parent)
        return torch.cat(evicted_indices)

    def check_integrity(self) -> None:
        # 上游 check_integrity 是 pass。这里默认只做 O(1) 的结构检查，完整的一致性
        # 校验留给 scripts/v03_verify.py（每个随机步骤都对比树与集合），避免空闲时
        # 的 O(树) 校验反过来污染端到端测量。需要在线校验时设置
        # AGENTSERVE_V03_FULL_CHECK=1。
        import os

        if os.environ.get("AGENTSERVE_V03_FULL_CHECK") != "1":
            return
        actual = set(self._collect_leave_nodes_for_evict())
        if actual != self._leaves:
            missing = len(actual - self._leaves)
            extra = len(self._leaves - actual)
            raise RuntimeError(
                "CandidateSetRadixCache integrity: candidate set differs from tree:"
                f" missing={missing} extra={extra}"
            )

    def stats(self) -> dict[str, int]:
        return {"candidates": len(self._leaves), "heap_len": 0, **self._stats}


class HeapRadixPrefixCache(CandidateSetRadixCache):
    """方案 B：在方案 A 的候选集合之上使用持久化惰性最小堆。"""

    def __init__(self, device: torch.device):
        super().__init__(device)
        self._heap = LazyNodeHeap(
            priority=lambda node: node.timestamp,
            candidate=self._is_candidate,
            minimum_compaction_size=1024,
            compaction_factor=2,
        )
        self._stats = {"evictions": 0, "heapifies": 0, "pushes": 0, "refreshes": 0,
                       "stale_pops": 0, "compactions": 0, "max_heap_len": 0}

    # ------------------------------------------------------------------ 堆维护
    def _admit(self, node: RadixTreeNode) -> None:
        if not self._is_candidate(node):
            return
        self._leaves.add(node)
        self._heap.push(node)

    def _discard(self, node: RadixTreeNode) -> None:
        self._leaves.discard(node)
        self._heap.remove(node)

    def _refresh(self, node: RadixTreeNode) -> None:
        """时间戳更新后为新优先级入堆；只对可淘汰叶子做，避免给内部节点制造垃圾。"""
        if node in self._leaves:
            self._heap.refresh(node)

    def _compact(self) -> None:
        """扫描一次树，重建候选集合与堆。O(树节点数)。"""
        nodes = self._collect_leave_nodes_for_evict()
        self._leaves = set(nodes)
        self._heap.rebuild(nodes)

    def _maybe_compact(self) -> None:
        if self._heap.needs_compaction(len(self._leaves)):
            self._compact()

    # -------------------------------------------------------------- 与上游对齐的接口
    def _tree_walk(self, input_ids: torch.Tensor):
        node, prefix_len = super()._tree_walk(input_ids)
        # 上游已在该函数里更新访问路径上节点的 timestamp。可淘汰叶子只会出现在
        # 返回节点上：路径中间的节点都有子节点。这里只为它刷新堆内优先级。
        self._refresh(node)
        self._maybe_compact()
        return node, prefix_len

    def evict(self, size: int) -> torch.Tensor:
        if size == 0:
            return self.empty_tensor
        assert (
            size <= self.evictable_size
        ), f"Cannot evict {size}, only {self.evictable_size} is evictable"
        self._stats["evictions"] += 1
        if self._heap.needs_compaction(len(self._leaves)):
            self._compact()
        evicted_indices: List[torch.Tensor] = []
        evicted_size = 0
        while evicted_size < size:
            node = self._heap.pop()
            if node is None:
                # 候选集合若因未预见的状态变化漏了叶子，重建一次再从堆取；
                # 正常情况下不会走到这里，这条分支保证正确性不依赖维护路径完备。
                self._compact()
                node = self._heap.pop()
                if node is None:
                    raise AssertionError(
                        f"Cannot evict enough cache, need {size}, only {evicted_size} evicted"
                    )
            evicted_size += node.length
            evicted_indices.append(node.value)
            self.evictable_size -= node.length
            self._leaves.discard(node)
            parent = node.parent
            del parent.children[self.key_fn(node._key)]
            if parent.is_leaf() and parent.ref_count == 0:
                self._admit(parent)
        # 收尾检查：堆若超过阈值就压缩一次，维持 check_integrity 的 O(1) 不变量。
        self._maybe_compact()
        return torch.cat(evicted_indices)

    def check_integrity(self) -> None:
        # 不变量：任何操作结束后，堆长度都不超过压缩阈值；否则说明某条维护路径
        # 漏了压缩判断，或堆在无界增长。`_refresh` 后与 `evict` 后都会检查，
        # 因此这里只需做 O(1) 断言，完整的集合/堆内容比对交给 v03_verify.py。
        super().check_integrity()
        if self._heap.needs_compaction(len(self._leaves)):
            raise RuntimeError(
                "HeapRadixPrefixCache integrity: heap grew beyond bound:"
                f" heap={len(self._heap)} candidates={len(self._leaves)}"
                f" threshold={max(self._heap.minimum_compaction_size, self._heap.compaction_factor * len(self._leaves))}"
            )

    def stats(self) -> dict[str, int]:
        heap = self._heap
        return {
            "candidates": len(self._leaves),
            "heap_len": len(heap),
            **self._stats,
            "pushes": heap.pushes,
            "refreshes": heap.refreshes,
            "stale_pops": heap.stale_pops,
            "compactions": heap.compactions,
            "max_heap_len": heap.max_heap_len,
        }


def register_cache_types() -> None:
    """把候选缓存类型注册进 minisgl 的缓存工厂（运行期注册，不改上游源码）。"""
    from minisgl.kvcache import SUPPORTED_CACHE_MANAGER

    creators = {
        "radix-set": CandidateSetRadixCache,
        "radix-heap": HeapRadixPrefixCache,
    }
    existing = set(SUPPORTED_CACHE_MANAGER.supported_names())
    for name, cls in creators.items():
        if name in existing:
            continue
        SUPPORTED_CACHE_MANAGER.register(name)(lambda device, _cls=cls: _cls(device))


__all__ = [
    "CandidateSetRadixCache",
    "HeapRadixPrefixCache",
    "register_cache_types",
]
