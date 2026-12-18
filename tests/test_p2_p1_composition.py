"""Runtime composition tests, skipped without the 3060 torch/minisgl stack."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

try:
    import torch  # noqa: F401
    from minisgl.scheduler.scheduler import Scheduler  # noqa: F401
    import p1_lightweight
    import p2_scheduler

    RUNTIME_AVAILABLE = True
    RUNTIME_ERROR = ""
except Exception as exc:  # pragma: no cover - exercised only on other hosts
    RUNTIME_AVAILABLE = False
    RUNTIME_ERROR = f"{type(exc).__name__}: {exc}"


class FakePrefillManager:
    def __init__(self) -> None:
        self.runnable = True
        self.calls = 0

    def schedule_next_batch(self, budget):
        self.calls += 1
        assert budget == 16
        return SimpleNamespace(
            is_prefill=True, phase="prefill", reqs=[])


class FakeDecodeManager:
    runnable = True
    running_reqs = set()

    def schedule_next_batch(self):
        return SimpleNamespace(
            is_prefill=False, phase="decode", reqs=[])


@unittest.skipUnless(
    RUNTIME_AVAILABLE,
    f"需要 3060 的 torch/minisgl 环境: {RUNTIME_ERROR}")
class TestP1P2RuntimeComposition(unittest.TestCase):
    def test_p1_scheduler_exposes_selection_hook(self):
        p1_scheduler = p1_lightweight.install()
        self.assertTrue(hasattr(p1_scheduler, "_select_next_batch"))

    def test_round_robin_p1_schedule_keeps_p1_postprocessing(self):
        p1_scheduler = p1_lightweight.install()
        combined = p2_scheduler.install(
            p1_scheduler, policy="round_robin", p1_enabled=True)
        scheduler = object.__new__(combined)
        scheduler.prefill_budget = 16
        scheduler._p2_prefer_decode = False
        scheduler.p2_last_decision = None
        scheduler.p1_mode = "skip_output"
        scheduler.p1_overlap_scheduling = True
        scheduler.engine = SimpleNamespace(supports_hidden_only=True)
        scheduler.prefill_manager = FakePrefillManager()
        scheduler.decode_manager = FakeDecodeManager()
        scheduler._prepare_batch = lambda batch: SimpleNamespace(batch=batch)
        with mock.patch.object(
                p1_lightweight, "skip_decision", return_value=(True, True)):
            forward = scheduler._schedule_next_batch()
        self.assertTrue(forward.batch.p1_skip_output)
        self.assertTrue(forward.batch.p1_skip_head)
        self.assertEqual(scheduler.prefill_manager.calls, 1)
        self.assertEqual(scheduler.p2_last_decision["decision"], "prefill")


if __name__ == "__main__":
    unittest.main()
