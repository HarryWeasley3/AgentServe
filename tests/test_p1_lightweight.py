"""P1 lightweight intermediate-prefill policy tests (standard library only)."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import p1_lightweight  # noqa: E402


class FakeReq:
    def __init__(self, *, chunked=True, greedy=True):
        self.chunked = chunked
        self.sampling_params = SimpleNamespace(is_greedy=greedy)


class FakeBatch:
    def __init__(self, reqs, *, is_prefill=True):
        self.reqs = reqs
        self.is_prefill = is_prefill


def is_chunked(req):
    return bool(req.chunked)


class TestP1Policy(unittest.TestCase):
    def test_mode_env_validation(self):
        self.assertEqual(p1_lightweight.mode_from_env({"AGENTSERVE_P1_MODE": "skip_output"}),
                         "skip_output")
        self.assertEqual(p1_lightweight.mode_from_env({}), "off")
        with self.assertRaises(ValueError):
            p1_lightweight.mode_from_env({"AGENTSERVE_P1_MODE": "bogus"})

    def test_off_and_non_eligible_batches_fall_back(self):
        batch = FakeBatch([FakeReq()])
        self.assertEqual(p1_lightweight.skip_decision(
            batch, "off", supports_hidden_only=True, is_chunked=is_chunked), (False, False))
        self.assertEqual(p1_lightweight.skip_decision(
            FakeBatch([FakeReq(chunked=False)]), "skip_output",
            supports_hidden_only=True, is_chunked=is_chunked), (False, False))
        self.assertEqual(p1_lightweight.skip_decision(
            FakeBatch([FakeReq()], is_prefill=False), "skip_output",
            supports_hidden_only=True, is_chunked=is_chunked), (False, False))
        self.assertEqual(p1_lightweight.skip_decision(
            FakeBatch([FakeReq(), FakeReq(chunked=False)]), "skip_output",
            supports_hidden_only=True, is_chunked=is_chunked), (False, False))

    def test_only_greedy_pure_chunked_batches_are_eligible(self):
        self.assertEqual(p1_lightweight.skip_decision(
            FakeBatch([FakeReq()]), "skip_sampling",
            supports_hidden_only=True, is_chunked=is_chunked), (True, False))
        self.assertEqual(p1_lightweight.skip_decision(
            FakeBatch([FakeReq()]), "skip_sampling",
            supports_hidden_only=False, is_chunked=is_chunked), (False, False))
        self.assertEqual(p1_lightweight.skip_decision(
            FakeBatch([FakeReq()]), "skip_output",
            supports_hidden_only=True, is_chunked=is_chunked), (True, True))
        self.assertEqual(p1_lightweight.skip_decision(
            FakeBatch([FakeReq(greedy=False)]), "skip_output",
            supports_hidden_only=True, is_chunked=is_chunked), (False, False))
        self.assertEqual(p1_lightweight.skip_decision(
            FakeBatch([FakeReq()]), "skip_output",
            supports_hidden_only=False, is_chunked=is_chunked), (False, False))

    def test_multiple_chunked_requests_are_all_skipped(self):
        batch = FakeBatch([FakeReq(), FakeReq()])
        self.assertEqual(p1_lightweight.skip_decision(
            batch, "skip_output", supports_hidden_only=True,
            is_chunked=is_chunked), (True, True))
        self.assertEqual(p1_lightweight.skip_decision(
            batch, "skip_output", supports_hidden_only=True,
            is_chunked=is_chunked, overlap_scheduling=False), (False, False))


if __name__ == "__main__":
    unittest.main()
