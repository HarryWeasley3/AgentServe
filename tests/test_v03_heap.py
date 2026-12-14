"""V0.3 惰性淘汰堆的纯 Python 单元测试（不需要 torch/GPU，Windows 本地可跑）。

覆盖：版本化条目、陈旧条目惰性丢弃、优先级变化后重排、重新入堆不复活旧条目、
压缩回收陈旧条目、候选判断与外部分离（remove/clear）等。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from v03_heap import LazyNodeHeap  # noqa: E402


class Node:
    def __init__(self, name: str, priority: int) -> None:
        self.name = name
        self.priority = priority

    def __repr__(self) -> str:  # 仅用于失败时的可读输出
        return f"Node({self.name!r}, {self.priority})"


class LazyNodeHeapTests(unittest.TestCase):
    def make(self, nodes, *, minimum=1024, factor=2):
        active = {node for node in nodes}

        def candidate(node):
            return node in active

        heap = LazyNodeHeap(
            priority=lambda node: node.priority,
            candidate=candidate,
            minimum_compaction_size=minimum,
            compaction_factor=factor,
        )
        return heap, active

    def test_pops_in_priority_order(self):
        nodes = [Node("a", 3), Node("b", 1), Node("c", 2)]
        heap, _ = self.make(nodes)
        for node in nodes:
            heap.push(node)
        self.assertEqual([heap.pop().name for _ in range(3)], ["b", "c", "a"])
        self.assertIsNone(heap.pop())

    def test_non_candidate_is_not_pushed(self):
        node = Node("a", 1)
        heap, _ = self.make([])
        self.assertFalse(heap.push(node))
        self.assertIsNone(heap.pop())

    def test_refresh_invalidates_old_entry(self):
        node = Node("a", 5)
        other = Node("b", 6)
        heap, _ = self.make([node, other])
        heap.push(node)
        heap.push(other)
        node.priority = 1  # 例如时间戳更新为更晚（LRU 中越大越晚淘汰）
        heap.refresh(node)
        self.assertEqual(heap.pop().name, "a")
        self.assertEqual(heap.pop().name, "b")
        self.assertIsNone(heap.pop())

    def test_stale_entry_is_discarded_without_refresh(self):
        node = Node("a", 1)
        other = Node("b", 2)
        heap, _ = self.make([node, other])
        heap.push(node)
        heap.push(other)
        node.priority = 5  # 优先级变化但调用方没有 refresh
        # pop 发现条目优先级与当前不一致，会以新优先级重新入堆，因此 b 先出。
        self.assertEqual(heap.pop().name, "b")
        self.assertEqual(heap.pop().name, "a")
        self.assertIsNone(heap.pop())

    def test_remove_marks_entry_stale(self):
        node = Node("a", 1)
        heap, active = self.make([node])
        heap.push(node)
        heap.remove(node)
        self.assertIsNone(heap.pop())
        self.assertGreaterEqual(heap.stale_pops, 1)

    def test_readd_after_remove_keeps_one_live_entry(self):
        node = Node("a", 10)
        other = Node("b", 20)
        heap, active = self.make([node, other])
        heap.push(node)
        heap.remove(node)
        heap.push(node)
        heap.push(other)
        self.assertEqual(heap.pop().name, "a")
        self.assertEqual(heap.pop().name, "b")
        self.assertIsNone(heap.pop())

    def test_candidate_false_at_pop_is_discarded(self):
        node = Node("a", 1)
        heap, active = self.make([node])
        heap.push(node)
        active.discard(node)
        self.assertIsNone(heap.pop())

    def test_compaction_trigger_and_rebuild(self):
        nodes = [Node(f"n{i}", i) for i in range(10)]
        heap, active = self.make(nodes, minimum=4)
        for node in nodes:
            heap.push(node)
        self.assertFalse(heap.needs_compaction(active_count=10))
        active.intersection_update({nodes[5]})
        self.assertTrue(heap.needs_compaction(active_count=len(active)))
        heap.rebuild([node for node in nodes if node in active])
        self.assertEqual(heap.pop().name, "n5")
        self.assertIsNone(heap.pop())
        self.assertEqual(len(heap), 0)

    def test_clear_resets_heap(self):
        node = Node("a", 1)
        heap, _ = self.make([node])
        heap.push(node)
        heap.clear()
        self.assertEqual(len(heap), 0)
        heap.push(node)
        self.assertEqual(heap.pop().name, "a")

    def test_equal_priorities_do_not_compare_nodes(self):
        class Uncomparable:
            def __init__(self, name: str) -> None:
                self.name = name

            def __lt__(self, other):  # 节点本身不可比较，堆只能靠 seq 区分
                raise AssertionError("node comparison must not be used")

        a, b = Uncomparable("a"), Uncomparable("b")
        heap = LazyNodeHeap(priority=lambda node: 0, candidate=lambda node: True)
        heap.push(a)
        heap.push(b)
        self.assertEqual(heap.pop().name, "a")
        self.assertEqual(heap.pop().name, "b")

    def test_heap_length_is_bounded_by_compaction_threshold(self):
        nodes = [Node(f"n{i}", i) for i in range(50)]
        heap, active = self.make(nodes, minimum=8, factor=2)
        for _ in range(20):
            for node in nodes:
                if node in active:
                    heap.refresh(node)
            if heap.needs_compaction(len(active)):
                heap.rebuild([node for node in nodes if node in active])
            self.assertLessEqual(
                len(heap), max(8, 2 * len(active)) + len(nodes),
                "heap should be compacted before it grows without bound",
            )


if __name__ == "__main__":
    unittest.main()
