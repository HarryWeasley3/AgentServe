"""V0.3 CPU 微基准的本地单测：只测纯函数，不依赖 torch。

Windows 开发机没有 torch，`v03_cpu` 导入 torch 会失败，所以这里用
`importlib.util.find_spec("torch")` 判断；有 torch 的环境（服务器）才真正
导入并测试纯函数。性能数字只由服务器运行产生，这里不 mock。
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "torch 只在服务器 .venv-v01 可用")
class CpuBenchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import v03_cpu

        cls.bench = v03_cpu

    def test_percentile_and_describe(self):
        self.assertEqual(self.bench.percentile([], 0.5) != self.bench.percentile([], 0.5), True)
        self.assertEqual(self.bench.percentile([5.0], 0.5), 5.0)
        self.assertAlmostEqual(self.bench.percentile([1.0, 2.0, 3.0], 0.5), 2.0)
        self.assertAlmostEqual(self.bench.percentile([1.0, 2.0, 3.0, 4.0], 0.5), 2.5)
        stats = self.bench.describe([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(stats["count"], 4)
        self.assertEqual(stats["min"], 1.0)
        self.assertEqual(stats["max"], 4.0)
        self.assertAlmostEqual(stats["median"], 2.5)

    def test_corpus_shapes(self):
        corpora = {shape: self.bench.build_corpus(shape, 16384, seed=7)
                   for shape in self.bench.SHAPES}
        shared = corpora["shared-tail"]
        self.assertEqual(len(shared["prefix"]), 384)
        self.assertTrue(all(len(ids) == 512 for ids in shared["contexts"]))
        self.assertTrue(all(int((ids[:384] == shared["prefix"]).all()) for ids in shared["contexts"]))
        self.assertEqual(len({tuple(ids[384:].tolist()) for ids in shared["contexts"]}), len(shared["contexts"]))

        no_shared = corpora["no-shared"]
        self.assertIsNone(no_shared["prefix"])
        self.assertTrue(all(len(ids) == 1024 for ids in no_shared["contexts"]))

        chain = corpora["chain"]
        lengths = [len(ids) for ids in chain["contexts"]]
        self.assertEqual(lengths, sorted(lengths))
        for shorter, longer in zip(chain["contexts"], chain["contexts"][1:]):
            self.assertEqual(int((longer[:len(shorter)] == shorter).all()), 1)

    def test_corpus_is_seed_deterministic(self):
        first = self.bench.build_corpus("shared-tail", 16384, seed=11)
        second = self.bench.build_corpus("shared-tail", 16384, seed=11)
        self.assertEqual(int(first["prefix"][0]), int(second["prefix"][0]))
        for left, right in zip(first["contexts"][:3], second["contexts"][:3]):
            self.assertTrue(bool((left == right).all()))

    def test_digest_ignores_order(self):
        import torch

        first = self.bench.digest_tokens(torch.tensor([3, 1, 2], dtype=torch.int32))
        second = self.bench.digest_tokens(torch.tensor([1, 3, 2], dtype=torch.int32))
        self.assertEqual(first, second)
        third = self.bench.digest_tokens(torch.tensor([1, 2, 4], dtype=torch.int32))
        self.assertNotEqual(first, third)


class RenderTests(unittest.TestCase):
    def test_render_markdown_does_not_crash_without_torch(self):
        if not HAS_TORCH:
            self.skipTest("渲染依赖 v03_cpu（需要 torch）")
        import v03_cpu

        minimal = {
            "meta": {"generated_at": "t", "python": "3", "torch": "2", "platform": "p",
                     "trials": 1, "seed": 1, "sizes": [1]},
            "scale": [{"shape": "shared-tail", "size_tokens": 1, "fraction": 0.05,
                       "consistent": True, "actual_evicted_tokens": 1,
                       "initial": {"orig": {"nodes": 1, "leaves": 1, "requested": 1}},
                       "impls": {impl: {"evict_ms": {"median": 1.0},
                                        "heapify_ms": {"median": 1.0},
                                        "collect_ms": {"median": 1.0}}
                                 for impl in ("orig", "set", "heap")}}],
            "frequency": [], "pressure": [], "access": [], "churn": [],
            "memory": {"rows": [], "refresh_storm": {
                "orig": {"access_total_ms": 1.0}, "heap": {"access_total_ms": 1.0}
            }},
            "recompute": [],
        }
        text = v03_cpu.render_markdown(minimal)
        self.assertIn("V0.3 CPU", text)


if __name__ == "__main__":
    unittest.main()
