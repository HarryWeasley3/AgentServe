#!/usr/bin/env python3
"""V0.4 宿主侧 tokenizer/detokenizer 阻塞最小离散事件原型（纯合成）。

本文件只使用 Python 标准库，不访问网络、GPU 或真实 tokenizer，也不读取
AgentServe 源码。它用可配置的合成毫秒参数演示两个策略的差异：

* ``shared``：tokenizer 与 detokenizer 共用单 worker。worker 每个批次先处理
  已就绪 token 的 detok 并发往前端，然后同步串行执行一块 encode；encode 会
  推迟后续批次的 detok，因此会放大目标流的首内容等待和交付间隔。
* ``split``：tokenizer/detokenizer 拆分，或者输入已预分词。encode 移到独立
  worker 上，不再占用目标流 detok worker 的时间。

所有时间单位均为毫秒（ms），默认参数是用于展示机制的合成假设，不是真实
AgentServe 的性能测量。源码机制摘要来自本轮任务提供的阅读说明，精确源码
行号以既有 Reviewer 报告为准。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any

SCHEMA = "v04_host_proto/v1"
POLICIES = ("shared", "split")
UNIT = "ms"

# 默认参数：全部是合成假设，单位均为毫秒；整数参数除外。
DEFAULTS: dict[str, Any] = {
    "long_inputs": 1,               # 长输入请求数量
    "long_encode_cost_ms": 800,     # 每个长输入请求的 encode 合成成本
    "short_requests": 0,            # 短请求数量
    "short_encode_cost_ms": 40,     # 每个短请求的 encode 合成成本
    "encode_chunk_ms": 200,         # 单个批次最多占用的 encode 预算（分块大小）
    "local_bs": 1,                  # 每批最多处理的 token/流数量
    "target_streams": 1,            # 目标输出流数量
    "output_tokens": 12,            # 每条目标流输出的 token 数
    "token_interval_ms": 20,        # 目标流相邻 token 的合成就绪间隔
    "detok_ms": 5,                  # 每个 token 的 detok 合成成本
    "target_prefill_ms": 20,        # 目标流首个 token 就绪前的合成 prefill 延迟
    "overlap_delay_ms": 10,         # overlap 调度在 detok 完成后附加的额外交付延迟
}

INT_PARAMS: dict[str, int] = {
    "long_inputs": 0,
    "short_requests": 0,
    "local_bs": 1,
    "target_streams": 1,
    "output_tokens": 1,
}

INT_MAX: dict[str, int] = {
    "long_inputs": 1000,
    "short_requests": 1000,
    "local_bs": 4096,
    "target_streams": 256,
    "output_tokens": 4096,
}

NUMBER_PARAMS: dict[str, float] = {
    "long_encode_cost_ms": 0.0,
    "short_encode_cost_ms": 0.0,
    "encode_chunk_ms": 0.0,         # 另外要求 > 0
    "token_interval_ms": 0.0,       # 另外要求 > 0
    "detok_ms": 0.0,
    "target_prefill_ms": 0.0,
    "overlap_delay_ms": 0.0,
}

NUMBER_MAX: dict[str, float] = {
    "long_encode_cost_ms": 1_000_000_000.0,
    "short_encode_cost_ms": 1_000_000_000.0,
    "encode_chunk_ms": 1_000_000_000.0,
    "token_interval_ms": 1_000_000_000.0,
    "detok_ms": 1_000_000_000.0,
    "target_prefill_ms": 1_000_000_000.0,
    "overlap_delay_ms": 1_000_000_000.0,
}

POSITIVE_NUMBER_PARAMS = ("encode_chunk_ms", "token_interval_ms")
MAX_TOTAL_TOKENS = 100_000
MAX_ENCODE_CHUNKS = 100_000

ASSUMPTIONS = [
    "所有时间数值的单位为毫秒（ms），均为合成假设，不是 AgentServe 实测数据。",
    "机制摘要来自本轮任务提供的源码阅读说明，精确源码行号以既有 Reviewer 报告为准。",
    "shared：tokenizer 与 detokenizer 共享单 worker，local_bs 默认 1；每批先处理 detok 并发往前端，再同步串行 encode；encode 阻塞后续批次的 detok。",
    "split：tokenizer/detokenizer 拆分或预分词，encode 放在独立 worker 上；目标流 detok 不再被 encode 阻塞，encode 完成时间按独立 worker 连续执行估算。",
    "简化 1：原型中的 local_bs 是每批 detok 的 token 数上限；真实 tokenize_worker 中它是每次 recv_listener.get() 聚合的消息条数，二者语义不同，原型未建模消息聚合。",
    "简化 2：encode 工作按 encode_chunk_ms 分块，仅把所有长输入编码块排在短请求之前，用来说明 prefill 优先与 chunked prefill 占用预算的方向；未建模真实 schedule_next_batch 的队首不可准入即 break、小请求饥饿、GPU kernel、真实 tokenizer 吞吐、prefill 对 decode 计算本身的延迟或网络。",
    "目标流 token 按 target_prefill_ms + k * token_interval_ms 合成就绪；worker 按 (就绪时间, token 序号, 流序号) 的确定顺序每次最多取 local_bs 个就绪 token 做 detok。",
    "overlap_delay_ms 仅作为交付路径额外延迟的合成灵敏度参数，同时加到 shared、split 和无编码基准的交付时间上；当前不模拟 overlap 调度顺序变化。",
    "blocked_ms 定义为：同一 policy、相同参数下，去掉全部编码工作量后得到的基准交付时间，与实际交付时间之差的正部之和，按目标流请求汇总；它不是墙钟总耗时。",
]


def _is_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        # 超大整数无法转成有限 float，按非法数值处理。
        return False


def _clean(value: Any) -> Any:
    """让 JSON 数值稳定、整洁：整数值的浮点数还原成 int，其余保留 6 位小数。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite result: {value!r}")
        rounded = round(value, 6)
        if rounded == 0 and value != 0:
            # 极小正成本不能被四舍五入成 0，否则会与分块计数不自洽。
            return value
        if rounded == int(rounded):
            return int(rounded)
        return rounded
    return value


def validate_params(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """合并默认参数并校验；非法参数一律抛出 ValueError。"""
    params = dict(DEFAULTS)
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise ValueError("params overrides must be a mapping")
        unknown = sorted(set(overrides) - set(DEFAULTS))
        if unknown:
            raise ValueError(f"unknown parameter(s): {', '.join(unknown)}")
        params.update(overrides)

    for key, minimum in INT_PARAMS.items():
        value = params[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{key} must be an integer, got {value!r}")
        if value < minimum:
            raise ValueError(f"{key} must be >= {minimum}, got {value!r}")
        maximum = INT_MAX[key]
        if value > maximum:
            raise ValueError(f"{key} must be <= {maximum}, got {value!r}")

    for key, minimum in NUMBER_PARAMS.items():
        value = params[key]
        if not _is_number(value):
            raise ValueError(f"{key} must be a finite number, got {value!r}")
        if value < minimum:
            raise ValueError(f"{key} must be >= {minimum}, got {value!r}")
        maximum = NUMBER_MAX[key]
        if value > maximum:
            raise ValueError(f"{key} must be <= {maximum}, got {value!r}")
        if key in POSITIVE_NUMBER_PARAMS and value <= 0:
            raise ValueError(f"{key} must be > 0, got {value!r}")

    total_tokens = params["target_streams"] * params["output_tokens"]
    if total_tokens > MAX_TOTAL_TOKENS:
        raise ValueError(
            f"target_streams * output_tokens must be <= {MAX_TOTAL_TOKENS}, "
            f"got {total_tokens}"
        )

    return params


def _build_encode_chunks(params: dict[str, Any]) -> tuple[list[Any], Any]:
    """按工作顺序生成 encode 分块；长输入优先于短请求。"""
    costs: list[Any] = []
    for _ in range(params["long_inputs"]):
        costs.append(params["long_encode_cost_ms"])
    for _ in range(params["short_requests"]):
        costs.append(params["short_encode_cost_ms"])

    chunk_ms = params["encode_chunk_ms"]
    chunks: list[Any] = []
    total_cost: Any = 0
    for cost in costs:
        remaining = cost
        total_cost = total_cost + cost
        if cost <= 0:
            continue
        produced = 0
        while remaining > 1e-9:
            chunk = chunk_ms if remaining > chunk_ms else remaining
            chunks.append(chunk)
            produced += 1
            if len(chunks) > MAX_ENCODE_CHUNKS:
                raise ValueError(
                    f"derived encode chunk count exceeds {MAX_ENCODE_CHUNKS}; "
                    "increase encode_chunk_ms or reduce encode cost/request counts"
                )
            remaining = remaining - chunk
            if remaining <= 1e-9:
                break
        if produced == 0:
            # 极小正成本（<= 1e-9 ms）也至少形成一个分块，避免总成本非零却零分块。
            chunks.append(cost)
            if len(chunks) > MAX_ENCODE_CHUNKS:
                raise ValueError(
                    f"derived encode chunk count exceeds {MAX_ENCODE_CHUNKS}"
                )
    return chunks, total_cost


def _build_tokens(params: dict[str, Any]) -> list[dict[str, Any]]:
    tokens: list[dict[str, Any]] = []
    for stream in range(params["target_streams"]):
        for index in range(params["output_tokens"]):
            ready_ms = params["target_prefill_ms"] + index * params["token_interval_ms"]
            tokens.append(
                {
                    "stream": stream,
                    "index": index,
                    "ready_ms": ready_ms,
                }
            )
    # 确定性就绪顺序：先按就绪时刻，再按 token 序号，最后按流序号。
    tokens.sort(key=lambda tok: (tok["ready_ms"], tok["index"], tok["stream"]))
    return tokens


def _run_worker(
    policy: str,
    params: dict[str, Any],
    encode_chunks: list[Any],
) -> dict[str, Any]:
    """运行一次确定性的 worker/调度器模拟，返回每个 token 的交付时间。"""
    tokens = _build_tokens(params)
    local_bs = params["local_bs"]
    detok_ms = params["detok_ms"]
    overlap_delay_ms = params["overlap_delay_ms"]
    total_tokens = len(tokens)

    delivered: set[tuple[int, int]] = set()
    deliveries: dict[tuple[int, int], Any] = {}
    encode_completion_ms: Any = 0
    t: Any = 0

    if policy == "split":
        # 独立 encode worker 从 0 开始连续处理所有 encode 分块。
        if encode_chunks:
            encode_completion_ms = sum(encode_chunks)
        while len(delivered) < total_tokens:
            batch = [
                tok
                for tok in tokens
                if (tok["stream"], tok["index"]) not in delivered
                and tok["ready_ms"] <= t
            ][:local_bs]
            if not batch:
                future = [
                    tok["ready_ms"]
                    for tok in tokens
                    if (tok["stream"], tok["index"]) not in delivered
                    and tok["ready_ms"] > t
                ]
                if not future:
                    break
                t = min(future)
                continue
            detok_time = len(batch) * detok_ms
            delivery_time = t + detok_time + overlap_delay_ms
            for tok in batch:
                key = (tok["stream"], tok["index"])
                deliveries[key] = delivery_time
                delivered.add(key)
            t = t + detok_time
        return {
            "deliveries": deliveries,
            "encode_completion_ms": _clean(encode_completion_ms),
        }

    # shared：单 worker 每批先 detok 就绪 token，再同步串行处理一个 encode 分块。
    pending_chunks = list(encode_chunks)
    while len(delivered) < total_tokens or pending_chunks:
        batch = [
            tok
            for tok in tokens
            if (tok["stream"], tok["index"]) not in delivered
            and tok["ready_ms"] <= t
        ][:local_bs]

        chunk = pending_chunks.pop(0) if pending_chunks else None
        if not batch and chunk is None:
            future = [
                tok["ready_ms"]
                for tok in tokens
                if (tok["stream"], tok["index"]) not in delivered
                and tok["ready_ms"] > t
            ]
            if not future:
                break
            t = min(future)
            continue

        detok_time = len(batch) * detok_ms
        delivery_time = t + detok_time + overlap_delay_ms
        for tok in batch:
            key = (tok["stream"], tok["index"])
            deliveries[key] = delivery_time
            delivered.add(key)

        encode_start = t + detok_time
        encode_time = chunk if chunk is not None else 0
        if chunk is not None:
            encode_completion_ms = encode_start + encode_time
        t = encode_start + encode_time

    return {
        "deliveries": deliveries,
        "encode_completion_ms": _clean(encode_completion_ms),
    }


def _simulate_with_params(policy: str, params: dict[str, Any]) -> dict[str, Any]:
    chunks, total_encode_cost = _build_encode_chunks(params)

    actual = _run_worker(policy, params, chunks)
    # 基准：相同 policy、相同参数，但没有任何 encode 工作。
    baseline = _run_worker(policy, params, [])

    requests: list[dict[str, Any]] = []
    output_tokens = params["output_tokens"]
    target_streams = params["target_streams"]

    for stream in range(target_streams):
        times = [actual["deliveries"][(stream, k)] for k in range(output_tokens)]
        gaps = [times[k] - times[k - 1] for k in range(1, output_tokens)]
        blocked = sum(
            max(0, times[k] - baseline["deliveries"][(stream, k)])
            for k in range(output_tokens)
        )
        requests.append(
            {
                "request_id": f"target-{stream}",
                "policy": policy,
                "first_content_ms": _clean(times[0]),
                "delivery_gaps_ms": [_clean(gap) for gap in gaps],
                "completion_ms": _clean(times[-1]),
                "blocked_ms": _clean(blocked),
                "delivered_tokens": output_tokens,
            }
        )

    firsts = [req["first_content_ms"] for req in requests]
    completions = [req["completion_ms"] for req in requests]
    blockeds = [req["blocked_ms"] for req in requests]
    all_gaps = [gap for req in requests for gap in req["delivery_gaps_ms"]]
    request_count = len(requests)

    summary = {
        "policy": policy,
        "request_count": request_count,
        "output_tokens_per_request": output_tokens,
        "max_first_content_ms": _clean(max(firsts)),
        "mean_first_content_ms": _clean(sum(firsts) / request_count),
        "max_delivery_gap_ms": _clean(max(all_gaps)) if all_gaps else 0,
        "mean_delivery_gap_ms": _clean(sum(all_gaps) / len(all_gaps)) if all_gaps else 0,
        "max_completion_ms": _clean(max(completions)),
        "mean_completion_ms": _clean(sum(completions) / request_count),
        "max_blocked_ms": _clean(max(blockeds)),
        "mean_blocked_ms": _clean(sum(blockeds) / request_count),
        "encode_total_cost_ms": _clean(total_encode_cost),
        "encode_completion_ms": actual["encode_completion_ms"],
        "encode_chunk_count": len(chunks),
    }

    return {
        "schema": SCHEMA,
        "synthetic": True,
        "unit": UNIT,
        "policy": policy,
        "params": dict(params),
        "assumptions": list(ASSUMPTIONS),
        "requests": requests,
        "summary": summary,
    }


def simulate(policy: str = "shared", **overrides: Any) -> dict[str, Any]:
    """按指定 policy 运行模拟；overrides 覆盖 DEFAULTS 中的参数。"""
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
    params = validate_params(overrides)
    return _simulate_with_params(policy, params)


def simulate_all(**overrides: Any) -> dict[str, Any]:
    """用同一组参数运行 shared 与 split，并附上直接对比摘要。"""
    params = validate_params(overrides)
    results = {
        policy: _simulate_with_params(policy, params) for policy in POLICIES
    }
    shared = results["shared"]
    split = results["split"]
    comparison = {
        "shared_max_first_content_ms": shared["summary"]["max_first_content_ms"],
        "split_max_first_content_ms": split["summary"]["max_first_content_ms"],
        "first_content_ms_delta": _clean(
            shared["summary"]["max_first_content_ms"]
            - split["summary"]["max_first_content_ms"]
        ),
        "shared_max_delivery_gap_ms": shared["summary"]["max_delivery_gap_ms"],
        "split_max_delivery_gap_ms": split["summary"]["max_delivery_gap_ms"],
        "max_delivery_gap_ms_delta": _clean(
            shared["summary"]["max_delivery_gap_ms"]
            - split["summary"]["max_delivery_gap_ms"]
        ),
        "shared_max_blocked_ms": shared["summary"]["max_blocked_ms"],
        "split_max_blocked_ms": split["summary"]["max_blocked_ms"],
        "max_blocked_ms_delta": _clean(
            shared["summary"]["max_blocked_ms"] - split["summary"]["max_blocked_ms"]
        ),
        "shared_has_higher_blocking": bool(
            shared["summary"]["max_blocked_ms"] > split["summary"]["max_blocked_ms"]
        ),
    }
    return {
        "schema": SCHEMA,
        "synthetic": True,
        "unit": UNIT,
        "assumptions": list(ASSUMPTIONS),
        "params": dict(params),
        "policies": results,
        "comparison": comparison,
    }


def _parse_set_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"value must be valid JSON number (or boolean/null for rejection): {raw!r}"
        ) from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "V0.4 宿主侧 tokenizer/detokenizer 阻塞合成离散事件原型；"
            "输出为 JSON，所有时间参数单位为 ms 且均为合成假设。"
        )
    )
    parser.add_argument(
        "--policy",
        choices=("both", "shared", "split"),
        default="both",
        help="运行策略，默认 both 同时对比 shared 与 split",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="覆盖一个合成参数，可重复；VALUE 按 JSON 解析（例如 --set long_inputs=0）",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON 缩进空格数，默认 2",
    )
    args = parser.parse_args(argv)

    overrides: dict[str, Any] = {}
    try:
        for item in args.set:
            if "=" not in item:
                raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
            key, raw = item.split("=", 1)
            key = key.strip()
            if key not in DEFAULTS:
                raise ValueError(f"unknown parameter in --set: {key!r}")
            overrides[key] = _parse_set_value(raw.strip())
        if args.policy == "both":
            payload = simulate_all(**overrides)
        else:
            payload = simulate(args.policy, **overrides)
    except (ValueError, OverflowError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=args.indent,
            sort_keys=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
