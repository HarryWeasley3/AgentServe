"""V0.3 惰性淘汰堆：与 torch 无关的纯 Python 数据结构，便于本地单元测试。

为什么单独成模块：淘汰堆的逻辑（版本化条目、惰性丢弃、偶发压缩）是候选改进的
核心正确性风险，把它与 torch 解耦后，可以在没有 GPU 和 torch 的 Windows 开发机
上直接测试。缓存类只负责“何时 push / 何时从候选集合移除”。

设计要点：
- 堆条目是 `(priority, seq, node)`。`seq` 全局递增且唯一，因此元组比较永远不会
  落到 `node` 上，不要求节点支持大小比较，也不依赖节点在同一优先级下的确定性。
- 每次 `push` 都会生成新 `seq`，同时把 `entries[node]` 指向它；旧条目在弹出时
  因 `entries[node] != seq` 被判定为陈旧并丢弃（Lazy Deletion）。
- `pop` 返回当前仍是候选、且优先级未变化的节点。若节点优先级被外部更新但尚未
  refresh（例如时间戳被改写），会把新优先级重新入堆，而不是按陈旧优先级淘汰。
- 惰性删除产生的陈旧条目由偶发压缩回收：`needs_compaction` 由调用方传入当前候选
  数判断，`rebuild(nodes)` 用一次树扫描的结果重构堆。调用方在 insert / lock /
  unlock / 每次访问 / 每次淘汰的返回前都检查一次阈值，因此任何操作结束时堆长度
  都满足 `len(heap) <= max(minimum, factor * 候选数)`，内存有界。
"""

from __future__ import annotations

import heapq
from typing import Any, Callable, Iterable, Optional

Priority = Callable[[Any], Any]
Candidate = Callable[[Any], bool]


class LazyNodeHeap:
    def __init__(
        self,
        priority: Priority,
        candidate: Candidate,
        *,
        minimum_compaction_size: int = 1024,
        compaction_factor: int = 2,
    ) -> None:
        self._priority = priority
        self._candidate = candidate
        self.minimum_compaction_size = minimum_compaction_size
        self.compaction_factor = compaction_factor
        self._heap: list[tuple[Any, int, Any]] = []
        self._entries: dict[Any, int] = {}
        self._seq = 0
        self.pushes = 0
        self.refreshes = 0
        self.stale_pops = 0
        self.compactions = 0
        self.max_heap_len = 0

    def __len__(self) -> int:
        return len(self._heap)

    def entry_count(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._heap.clear()
        self._entries.clear()

    def push(self, node: Any, *, refresh: bool = False) -> bool:
        """入堆；非候选节点不产生条目。refresh 只影响计数，语义相同。"""
        if not self._candidate(node):
            return False
        self._seq += 1
        self._entries[node] = self._seq
        heapq.heappush(self._heap, (self._priority(node), self._seq, node))
        self.pushes += 1
        if refresh:
            self.refreshes += 1
        if len(self._heap) > self.max_heap_len:
            self.max_heap_len = len(self._heap)
        return True

    def refresh(self, node: Any) -> bool:
        return self.push(node, refresh=True)

    def remove(self, node: Any) -> None:
        """节点不再参与淘汰（被锁、被淘汰）；堆内旧条目会在弹出时被丢弃。"""
        self._entries.pop(node, None)

    def needs_compaction(self, active_count: int) -> bool:
        return len(self._heap) > max(
            self.minimum_compaction_size, self.compaction_factor * active_count
        )

    def rebuild(self, nodes: Iterable[Any]) -> None:
        """用一次树扫描的结果重建堆；遗留的陈旧条目全部丢弃。"""
        heap: list[tuple[Any, int, Any]] = []
        entries: dict[Any, int] = {}
        for node in nodes:
            self._seq += 1
            entries[node] = self._seq
            heap.append((self._priority(node), self._seq, node))
        heapq.heapify(heap)
        self._heap = heap
        self._entries = entries
        self.compactions += 1

    def pop(self) -> Optional[Any]:
        """弹出最小优先级且仍有效的节点；没有有效节点时返回 None。"""
        while self._heap:
            priority, seq, node = heapq.heappop(self._heap)
            if self._entries.get(node) != seq:
                self.stale_pops += 1
                continue
            if not self._candidate(node):
                self.stale_pops += 1
                del self._entries[node]
                continue
            current = self._priority(node)
            if current != priority:
                # 优先级变了但调用方没有 refresh：以当前优先级重新入堆。
                self.stale_pops += 1
                self.push(node)
                continue
            del self._entries[node]
            return node
        return None

    def discard(self, node: Any) -> None:
        """从有效条目表删除节点（不做堆整理），用于淘汰后的清理。"""
        self._entries.pop(node, None)
