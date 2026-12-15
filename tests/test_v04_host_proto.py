"""V0.4 host proto 合成离散事件模拟器的本地单测。

只测纯标准库模拟器，不依赖 tempfile、网络、GPU 或真实 tokenizer。
所有断言只针对合成模型的行为与契约，不代表真实 AgentServe 性能。
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import v04_host_proto as proto  # noqa: E402


REQUEST_FIELDS = {
    "request_id",
    "policy",
    "first_content_ms",
    "delivery_gaps_ms",
    "completion_ms",
    "blocked_ms",
    "delivered_tokens",
}
SUMMARY_FIELDS = {
    "policy",
    "request_count",
    "output_tokens_per_request",
    "max_first_content_ms",
    "mean_first_content_ms",
    "max_delivery_gap_ms",
    "mean_delivery_gap_ms",
    "max_completion_ms",
    "mean_completion_ms",
    "max_blocked_ms",
    "mean_blocked_ms",
    "encode_total_cost_ms",
    "encode_completion_ms",
    "encode_chunk_count",
}


class V04HostProtoTests(unittest.TestCase):
    def _requests_without_policy(self, result):
        return [
            {key: value for key, value in req.items() if key != "policy"}
            for req in result["requests"]
        ]

    def _summary_without_policy(self, result):
        return {
            key: value
            for key, value in result["summary"].items()
            if key != "policy"
        }

    def test_same_params_repeat_runs_identical(self):
        for policy in proto.POLICIES:
            first = proto.simulate(policy)
            second = proto.simulate(policy)
            self.assertEqual(first, second)
            self.assertEqual(
                json.dumps(first, ensure_ascii=False, sort_keys=True),
                json.dumps(second, ensure_ascii=False, sort_keys=True),
            )
        self.assertEqual(proto.simulate_all(), proto.simulate_all())

    def test_shared_blocking_greater_than_split(self):
        both = proto.simulate_all()
        shared = both["policies"]["shared"]
        split = both["policies"]["split"]
        shared_req = shared["requests"][0]
        split_req = split["requests"][0]

        self.assertGreater(shared_req["first_content_ms"], split_req["first_content_ms"])
        self.assertGreater(shared["summary"]["max_delivery_gap_ms"],
                           split["summary"]["max_delivery_gap_ms"])
        self.assertGreater(shared["summary"]["mean_delivery_gap_ms"],
                           split["summary"]["mean_delivery_gap_ms"])
        self.assertGreater(shared_req["blocked_ms"], split_req["blocked_ms"])
        self.assertGreater(shared_req["blocked_ms"], 0)
        self.assertEqual(split_req["blocked_ms"], 0)
        self.assertGreater(shared["summary"]["max_blocked_ms"],
                           split["summary"]["max_blocked_ms"])
        self.assertTrue(both["comparison"]["shared_has_higher_blocking"])
        self.assertGreater(both["comparison"]["first_content_ms_delta"], 0)
        self.assertGreater(both["comparison"]["max_delivery_gap_ms_delta"], 0)
        # 默认参数下 shared 的首内容等待和最大交付间隔都应出现明显放大。
        self.assertGreaterEqual(shared_req["first_content_ms"],
                                5 * split_req["first_content_ms"])
        self.assertGreaterEqual(shared["summary"]["max_delivery_gap_ms"],
                                5 * split["summary"]["max_delivery_gap_ms"])

    def test_negative_controls_do_not_false_positive(self):
        cases = [
            {"long_inputs": 0},
            {"long_encode_cost_ms": 0},
            {"long_inputs": 0, "long_encode_cost_ms": 800},
            {
                "long_inputs": 1,
                "long_encode_cost_ms": 0,
                "short_requests": 2,
                "short_encode_cost_ms": 0,
            },
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                both = proto.simulate_all(**overrides)
                shared = both["policies"]["shared"]
                split = both["policies"]["split"]
                self.assertEqual(
                    self._requests_without_policy(shared),
                    self._requests_without_policy(split),
                )
                self.assertEqual(
                    self._summary_without_policy(shared),
                    self._summary_without_policy(split),
                )
                self.assertEqual(shared["summary"]["max_blocked_ms"], 0)
                self.assertEqual(shared["summary"]["mean_blocked_ms"], 0)
                self.assertEqual(shared["summary"]["encode_total_cost_ms"], 0)
                self.assertEqual(shared["summary"]["encode_chunk_count"], 0)
                self.assertFalse(both["comparison"]["shared_has_higher_blocking"])
                for req in shared["requests"]:
                    self.assertEqual(req["blocked_ms"], 0)
                    self.assertEqual(req["policy"], "shared")

        # 即使多流与 local_bs=1 在 detok 上本身有排队，负对照也不应报 encode 阻塞。
        both = proto.simulate_all(
            long_inputs=0,
            target_streams=2,
            local_bs=1,
        )
        self.assertEqual(
            self._requests_without_policy(both["policies"]["shared"]),
            self._requests_without_policy(both["policies"]["split"]),
        )
        self.assertEqual(both["policies"]["shared"]["summary"]["max_blocked_ms"], 0)
        self.assertFalse(both["comparison"]["shared_has_higher_blocking"])

    def test_short_requests_and_overlap_delay_are_configurable(self):
        base = proto.simulate_all()
        with_short = proto.simulate_all(short_requests=2, short_encode_cost_ms=100)
        self.assertGreater(
            with_short["policies"]["shared"]["summary"]["max_blocked_ms"],
            base["policies"]["shared"]["summary"]["max_blocked_ms"],
        )
        # 只有 short_requests>0 且 short_encode_cost_ms>0 时，shared 的短请求编码
        # 才会继续阻塞目标流 detok；负对照结论应限定在无正成本编码工作时。
        self.assertGreater(
            with_short["comparison"]["shared_max_blocked_ms"], 0
        )
        # split 的 encode 在独立 worker，短请求不会阻塞目标流 detok。
        self.assertEqual(
            with_short["policies"]["split"]["requests"],
            base["policies"]["split"]["requests"],
        )

        short_zero_cost = proto.simulate_all(long_inputs=0, short_requests=2,
                                             short_encode_cost_ms=0)
        self.assertEqual(
            self._requests_without_policy(short_zero_cost["policies"]["shared"]),
            self._requests_without_policy(short_zero_cost["policies"]["split"]),
        )
        self.assertEqual(short_zero_cost["comparison"]["shared_max_blocked_ms"], 0)

        # 长输入编码成本为 0 但短请求仍有正成本时，shared 仍会被短请求阻塞。
        short_positive_cost = proto.simulate_all(long_inputs=0, short_requests=2,
                                                 short_encode_cost_ms=100)
        self.assertGreater(
            short_positive_cost["comparison"]["shared_max_blocked_ms"], 0
        )
        self.assertEqual(
            short_positive_cost["comparison"]["split_max_blocked_ms"], 0
        )

        split0 = proto.simulate("split", overlap_delay_ms=0)
        split25 = proto.simulate("split", overlap_delay_ms=25)
        self.assertEqual(
            split25["requests"][0]["first_content_ms"]
            - split0["requests"][0]["first_content_ms"],
            25,
        )
        self.assertEqual(
            split25["requests"][0]["completion_ms"]
            - split0["requests"][0]["completion_ms"],
            25,
        )
        self.assertEqual(split0["requests"][0]["blocked_ms"], 0)
        self.assertEqual(split25["requests"][0]["blocked_ms"], 0)

    def test_overlap_delay_only_shifts_delivery_time(self):
        base = proto.simulate_all()
        minus_ten = proto.simulate_all(overlap_delay_ms=0)
        for policy in proto.POLICIES:
            old = base["policies"][policy]
            new = minus_ten["policies"][policy]
            self.assertEqual(
                old["requests"][0]["first_content_ms"]
                - new["requests"][0]["first_content_ms"],
                10,
            )
            self.assertEqual(
                old["requests"][0]["completion_ms"]
                - new["requests"][0]["completion_ms"],
                10,
            )
            self.assertEqual(old["requests"][0]["blocked_ms"],
                             new["requests"][0]["blocked_ms"])
            self.assertEqual(old["summary"]["encode_completion_ms"],
                             new["summary"]["encode_completion_ms"])
            self.assertEqual(
                base["comparison"]["shared_has_higher_blocking"],
                minus_ten["comparison"]["shared_has_higher_blocking"],
            )

    def test_parameter_boundaries(self):
        # 合法边界
        valid_cases = [
            {"local_bs": 1},
            {"local_bs": 2},
            {"local_bs": 8},
            {"long_inputs": 0},
            {"short_requests": 0},
            {"target_streams": 1},
            {"target_streams": 2},
            {"output_tokens": 1},
            {"overlap_delay_ms": 0},
            {"detok_ms": 0},
            {"long_encode_cost_ms": 0},
            {"short_encode_cost_ms": 0},
            {"target_prefill_ms": 0},
            {"token_interval_ms": 1},
            {"encode_chunk_ms": 1},
            {"encode_chunk_ms": 1000},
        ]
        for overrides in valid_cases:
            with self.subTest(valid=overrides):
                result = proto.simulate("shared", **overrides)
                self.assertEqual(result["summary"]["request_count"],
                                 result["params"]["target_streams"])

        single = proto.simulate("split", output_tokens=1)
        self.assertEqual(single["requests"][0]["delivery_gaps_ms"], [])
        self.assertEqual(single["summary"]["max_delivery_gap_ms"], 0)
        self.assertEqual(single["summary"]["mean_delivery_gap_ms"], 0)

        two_streams = proto.simulate("shared", target_streams=2, local_bs=2)
        self.assertEqual(len(two_streams["requests"]), 2)
        self.assertEqual(
            [req["request_id"] for req in two_streams["requests"]],
            ["target-0", "target-1"],
        )

    def test_tiny_positive_encode_cost_keeps_chunk(self):
        # 极小正成本不应被截成 0 个分块却保留非零总成本。
        for cost in (1e-12, 1e-9, 5e-10):
            with self.subTest(cost=cost):
                result = proto.simulate_all(
                    long_inputs=1,
                    long_encode_cost_ms=cost,
                    encode_chunk_ms=200,
                )
                for policy in proto.POLICIES:
                    summary = result["policies"][policy]["summary"]
                    self.assertEqual(summary["encode_chunk_count"], 1)
                    self.assertEqual(summary["encode_total_cost_ms"], cost)
                shared = result["policies"]["shared"]
                split = result["policies"]["split"]
                self.assertGreaterEqual(shared["summary"]["max_blocked_ms"], 0)
                self.assertEqual(split["summary"]["max_blocked_ms"], 0)

        zero = proto.simulate_all(long_inputs=1, long_encode_cost_ms=0)
        for policy in proto.POLICIES:
            summary = zero["policies"][policy]["summary"]
            self.assertEqual(summary["encode_chunk_count"], 0)
            self.assertEqual(summary["encode_total_cost_ms"], 0)

    def test_invalid_parameters_raise(self):
        invalid_overrides = [
            {"local_bs": 0},
            {"local_bs": -1},
            {"local_bs": 1.5},
            {"local_bs": True},
            {"local_bs": "1"},
            {"target_streams": 0},
            {"output_tokens": 0},
            {"long_inputs": -1},
            {"short_requests": -1},
            {"token_interval_ms": 0},
            {"token_interval_ms": -5},
            {"encode_chunk_ms": 0},
            {"encode_chunk_ms": -1},
            {"long_encode_cost_ms": -1},
            {"short_encode_cost_ms": -1},
            {"detok_ms": -0.5},
            {"target_prefill_ms": -1},
            {"overlap_delay_ms": -1},
            {"long_encode_cost_ms": math.nan},
            {"token_interval_ms": math.inf},
            {"unknown_param": 1},
            # 上限校验与超大整数（float() 会抛 OverflowError）必须变成 ValueError。
            {"long_inputs": 10**400},
            {"local_bs": 10**400},
            {"output_tokens": 10**400},
            {"long_encode_cost_ms": 10**400},
            {"tokens": 1},
            {"long_inputs": proto.INT_MAX["long_inputs"] + 1},
            {"short_requests": proto.INT_MAX["short_requests"] + 1},
            {"local_bs": proto.INT_MAX["local_bs"] + 1},
            {"target_streams": proto.INT_MAX["target_streams"] + 1},
            {"output_tokens": proto.INT_MAX["output_tokens"] + 1},
            {"long_encode_cost_ms": proto.NUMBER_MAX["long_encode_cost_ms"] + 1},
            {"encode_chunk_ms": proto.NUMBER_MAX["encode_chunk_ms"] + 1},
            {"target_streams": 128, "output_tokens": 1024},
        ]
        for overrides in invalid_overrides:
            with self.subTest(invalid=overrides):
                with self.assertRaises(ValueError):
                    proto.simulate("shared", **overrides)
                with self.assertRaises(ValueError):
                    proto.simulate_all(**overrides)

        for bad_policy in ("", "SHARED", "bogus", None):
            with self.subTest(policy=bad_policy):
                with self.assertRaises(ValueError):
                    proto.simulate(bad_policy)

    def test_output_fields_complete_and_json_serializable(self):
        for policy in proto.POLICIES:
            result = proto.simulate(policy)
            self.assertEqual(result["schema"], proto.SCHEMA)
            self.assertTrue(result["synthetic"])
            self.assertEqual(result["unit"], "ms")
            self.assertEqual(result["policy"], policy)
            self.assertEqual(set(result["params"]), set(proto.DEFAULTS))
            self.assertEqual(result["summary"]["policy"], policy)
            self.assertTrue(SUMMARY_FIELDS.issubset(result["summary"].keys()))
            self.assertTrue(result["requests"])
            for req in result["requests"]:
                self.assertTrue(REQUEST_FIELDS.issubset(req.keys()))
                self.assertEqual(req["policy"], policy)
                self.assertEqual(req["delivered_tokens"],
                                 result["params"]["output_tokens"])
                self.assertEqual(
                    len(req["delivery_gaps_ms"]),
                    result["params"]["output_tokens"] - 1,
                )
                self.assertGreaterEqual(req["first_content_ms"], 0)
                self.assertGreaterEqual(req["completion_ms"], req["first_content_ms"])
                self.assertGreaterEqual(req["blocked_ms"], 0)
                self.assertTrue(all(gap >= 0 for gap in req["delivery_gaps_ms"]))

            encoded = json.dumps(result, ensure_ascii=False)
            decoded = json.loads(encoded)
            self.assertEqual(decoded, result)

        both = proto.simulate_all()
        self.assertEqual(set(both["policies"]), {"shared", "split"})
        self.assertTrue(both["synthetic"])
        self.assertIn("comparison", both)
        self.assertEqual(json.loads(json.dumps(both, ensure_ascii=False)), both)

    def test_cli_json_output_and_invalid_param_exit(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = proto.main([])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["schema"], proto.SCHEMA)
        self.assertEqual(set(payload["policies"]), {"shared", "split"})

        buf = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            code = proto.main(["--policy", "split", "--set", "local_bs=0"])
        self.assertEqual(code, 2)
        self.assertEqual(buf.getvalue(), "")
        self.assertIn("local_bs", err.getvalue())

    def test_cli_invalid_numeric_values_exit_2(self):
        cases = [
            ["--set", "long_inputs=999999999999999999999999999999999999999999"],
            ["--set", "local_bs=0"],
            ["--set", "token_interval_ms=-1"],
            ["--set", "local_bs=1e999"],
            ["--set", "encode_chunk_ms=1e-12", "--set",
             "long_encode_cost_ms=1000000000", "--set", "long_inputs=1000"],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                buf = io.StringIO()
                err = io.StringIO()
                with contextlib.redirect_stdout(buf), \
                        contextlib.redirect_stderr(err):
                    code = proto.main(argv)
                self.assertEqual(code, 2)
                self.assertEqual(buf.getvalue(), "")
                self.assertTrue(err.getvalue().startswith("error:"))


if __name__ == "__main__":
    unittest.main()
