"""V0.4 real-tokenizer CPU benchmark: does long-input encoding block streaming detok delivery?

This script measures, on CPU only, whether a long-input `TokenizeMsg` handled by the
real mini-sglang tokenizer worker delays `DetokenizeMsg` replies for active streaming
targets.  It instantiates the real fixed-revision Qwen3-0.6B tokenizer
(c1899de289a04d12100db370d81485cdf75e47ca) and the real mini-sglang tokenizer
worker code path (`tokenize_worker`, `TokenizeManager`, `DetokenizeManager`) and, when
the mini-sglang package is importable, launches real `tokenize_worker` processes over
real ZMQ IPC queues.

Two strategies are compared with identical inputs, target streams, output token
counts and arrival schedules:

- ``shared``: one real tokenizer worker process serves both detok and encode on the
  same queue, mirroring production ``share_tokenizer=True`` (``--num-tokenizer 0``):
  server.py handles detok messages first, then synchronously encodes every
  TokenizeMsg in order.
- ``split``: a dedicated real detokenizer worker process serves only detok traffic,
  and a separate real tokenizer worker process serves encode traffic, mirroring
  production ``--num-tokenizer N`` (``share_tokenizer=False``): the two paths no
  longer share a Python process / execution queue.

Deterministic inputs (no randomness, no seed): long inputs are generated from a fixed
sentence template and target stream token IDs are the real tokenizer's encoding of
fixed answer sentences.  All timestamps come from `time.perf_counter_ns()` in the
driver process around real ZMQ message send/receive calls.

The script accepts either a single configuration (``--strategy shared|split``) or the
built-in suite (``--suite``, both strategies over pilot / batch4 / half-encode /
negative control).  Output is structured JSON plus CSV files, env metadata and a
SHA256SUMS manifest.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_VERSION = "v04-tokenizer-bench-1.1"
EXPERIMENT_NAME = "v04-tokenizer-real"

TOKENIZER_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
EXPECTED_TOKENIZER_SHA256 = {
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
}
DEFAULT_MODEL_PATH = os.path.expanduser(
    "~/.cache/agentserve/hf-verified-c1899de2/hub/models--Qwen--Qwen3-0.6B/"
    f"snapshots/{TOKENIZER_REVISION}"
)
DEFAULT_MINISGL_PYTHON = os.path.expanduser(
    "~/projects/AgentServe/third_party/mini-sglang/python"
)

SUMMARY_METRIC_NAMES = (
    "first_content_ms",
    "first_content_max_ms",
    "first_reply_ms",
    "max_delivery_gap_ms",
    "max_latency_ms",
    "mean_latency_ms",
    "total_detok_latency_ms",
    "total_blocking_ms",
    "tail_overrun_vs_scheduled_ms",
    "tail_overrun_vs_sent_ms",
    "excess_over_baseline_ms",
    "max_schedule_lag_ms",
    "encode_reply_ms",
    "encode_total_ms",
    "arrivals_during_encode",
    "detok_messages",
    "encode_messages",
)

COMPARED_METRICS = (
    "first_content_ms",
    "first_content_max_ms",
    "first_reply_ms",
    "max_delivery_gap_ms",
    "total_detok_latency_ms",
    "total_blocking_ms",
    "tail_overrun_vs_scheduled_ms",
    "tail_overrun_vs_sent_ms",
    "excess_over_baseline_ms",
    "max_latency_ms",
    "mean_latency_ms",
    "encode_reply_ms",
    "encode_total_ms",
    "arrivals_during_encode",
)

# Fixed deterministic corpus.  Variant 0 matches the paragraphs used during smoke
# probing (60 paragraphs = 3009 real tokens, 30 paragraphs = 1499 real tokens).
_SUBJECTS = [
    "The scheduling layer records every request arrival and completion timestamp.",
    "A tokenizer worker decodes incremental tokens before it handles a new long prompt.",
    "Prefix caching can reuse previously computed key and value tensors.",
    "Streaming delivery latency depends on both the model step and the host side queue.",
]
_NOUNS = [
    "queue", "worker", "request", "prefix", "cache", "bucket", "slice", "token", "stream", "scheduler",
]

# Fixed answer sentences whose real token IDs serve as streaming output tokens.
_TARGET_SENTENCES = [
    "The quick brown fox jumps over the lazy dog while the tokenizer streams each piece.",
    "A small cache stores recent prefixes and evicts old entries when the pool fills.",
    "Every request carries a list of token identifiers from the front end to the engine.",
    "The host scheduler wakes each step and forwards one decoded token to every active stream.",
    "Measurements record first content time and the largest gap between adjacent deliveries.",
    "A dedicated worker keeps the streaming path free of long input encoding work.",
    "The experiment repeats each configuration with identical inputs and arrival times.",
    "All timestamps come from real execution on the shared CPU host without any GPU use.",
]


def build_long_text(paragraphs: int, variant: int = 0) -> str:
    """Deterministic long prompt: fixed sentence templates, no randomness."""
    if paragraphs <= 0:
        raise ValueError("paragraphs must be positive")
    lines = []
    for i in range(paragraphs):
        a = _SUBJECTS[(i + variant) % len(_SUBJECTS)]
        b = _SUBJECTS[(i * 3 + 1 + variant) % len(_SUBJECTS)]
        c = _NOUNS[(i + variant) % len(_NOUNS)]
        d = _NOUNS[(i * 7 + 3 + variant) % len(_NOUNS)]
        lines.append(
            f"Paragraph {i + 1:04d} ({c}-{d}): {a} {b} "
            f"The measured interval is {(i * 37) % 97 + 1} milliseconds for step {i + 1}."
        )
    return "\n".join(lines)


def long_paragraphs_for_tokens(long_tokens: int) -> int:
    """Choose a deterministic paragraph count for an approximate real token count."""
    if long_tokens <= 0:
        raise ValueError("long_tokens must be positive")
    return max(1, int(round(long_tokens / 50.1)))


def target_text(stream_index: int) -> str:
    return _TARGET_SENTENCES[stream_index % len(_TARGET_SENTENCES)]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_loadavg() -> list[float] | None:
    try:
        return [round(v, 2) for v in os.getloadavg()]
    except OSError:
        return None


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def describe(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "median": None, "mean": None, "max": None}
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "min": round(ordered[0], 4),
        "median": round(percentile(ordered, 0.5), 4),
        "mean": round(statistics.fmean(ordered), 4),
        "max": round(ordered[-1], 4),
    }


# --------------------------------------------------------------------------- plans
def build_trial_plan(config: dict[str, Any], target_tokens: list[list[int]]) -> dict[str, Any]:
    """Build the identical arrival plan used by both strategies.

    The plan contains only strategy-independent facts: which messages are sent at
    which offset from trial start, their uid/token ids, and the deterministic input
    texts.  Strategy only decides which real worker queue receives each action.
    """
    long_inputs = int(config["long_inputs"])
    target_streams = int(config["target_streams"])
    output_tokens = int(config["output_tokens"])
    start_ms = float(config["detok_start_ms"])
    interval_ms = float(config["detok_interval_ms"])
    long_spacing_ms = float(config["long_spacing_ms"])
    if long_inputs < 0 or target_streams <= 0 or output_tokens <= 0:
        raise ValueError("invalid plan sizes")
    if len(target_tokens) != target_streams:
        raise ValueError("target token list count does not match target_streams")
    for tokens in target_tokens:
        if len(tokens) < output_tokens:
            raise ValueError("target stream has fewer tokens than output_tokens")

    actions: list[dict[str, Any]] = []
    for i in range(long_inputs):
        actions.append(
            {
                "type": "encode",
                "offset_ms": round(i * long_spacing_ms, 6),
                "long_index": i,
            }
        )
    for k in range(output_tokens):
        offset = round(start_ms + k * interval_ms, 6)
        messages = []
        for j in range(target_streams):
            messages.append(
                {
                    "stream_index": j,
                    "token_index": k,
                    "token_id": int(target_tokens[j][k]),
                    "finished": k == output_tokens - 1,
                }
            )
        actions.append({"type": "detok", "offset_ms": offset, "messages": messages})
    actions.sort(key=lambda item: (item["offset_ms"], 0 if item["type"] == "encode" else 1))
    return {
        "config_name": config["name"],
        "long_inputs": long_inputs,
        "target_streams": target_streams,
        "output_tokens": output_tokens,
        "detok_start_ms": start_ms,
        "detok_interval_ms": interval_ms,
        "long_spacing_ms": long_spacing_ms,
        "actions": actions,
    }


def plan_signature(plan: dict[str, Any]) -> str:
    """Hash of the strategy-independent plan; shared/split must produce equal values."""
    return sha256_text(json.dumps(plan, sort_keys=True, ensure_ascii=False))


# --------------------------------------------------------------------------- metrics
def analyze_replies(
    plan: dict[str, Any],
    arrivals: dict[int, dict[str, Any]],
    frontend_records: list[tuple[int, str, dict[str, Any]]],
    backend_records: list[tuple[int, str, dict[str, Any]]],
    config: dict[str, Any],
    expected_target_texts: list[str],
    reference_long: list[dict[str, Any]],
    detok_baseline_ms: float,
) -> dict[str, Any]:
    """Turn raw reply timestamps into per-message and per-trial metrics.

    ``frontend_records`` and ``backend_records`` are (timestamp_ns, uid, payload)
    tuples decoded from real ZMQ replies.  ``arrivals`` maps uid -> arrival info.
    """
    output_tokens = int(config["output_tokens"])
    target_streams = int(config["target_streams"])
    long_inputs = int(config["long_inputs"])

    frontend_by_uid: dict[int, list[tuple[int, dict[str, Any]]]] = {}
    for ts_ns, uid, payload in frontend_records:
        frontend_by_uid.setdefault(uid, []).append((ts_ns, payload))
    backend_by_uid: dict[int, list[tuple[int, dict[str, Any]]]] = {}
    for ts_ns, uid, payload in backend_records:
        backend_by_uid.setdefault(uid, []).append((ts_ns, payload))

    detok_rows: list[dict[str, Any]] = []
    stream_outputs: list[dict[str, Any]] = []
    validation_ok = True

    for j in range(target_streams):
        uid = arrivals["target_uids"][j]
        replies = sorted(frontend_by_uid.get(uid, []), key=lambda item: item[0])
        arrival = arrivals["detok"][uid]
        # The per-stream arrival list is built from the identical plan; its token
        # sequence must match the planned output length and token ids.
        if len(arrival["tokens"]) != output_tokens:
            raise RuntimeError(
                f"uid {uid}: arrival token count {len(arrival['tokens'])} != {output_tokens}"
            )
        if len(arrival["offsets_ms"]) != output_tokens:
            raise RuntimeError(f"uid {uid}: arrival offsets mismatch")
        if len(replies) != output_tokens:
            raise RuntimeError(
                f"uid {uid}: expected {output_tokens} frontend replies, got {len(replies)}"
            )
        chunks: list[str] = []
        reply_offsets: list[float] = []
        latency_values: list[float] = []
        send_offsets: list[float] = []
        stream_rows: list[dict[str, Any]] = []
        empty_count = 0
        for k, (reply_ns, payload) in enumerate(replies):
            token_id = int(arrival["tokens"][k])
            text = str(payload.get("incremental_output", ""))
            if payload.get("finished") != (k == output_tokens - 1):
                validation_ok = False
            if int(payload.get("uid", -1)) != uid:
                validation_ok = False
            if text == "":
                empty_count += 1
            chunks.append(text)
            reply_offset_ms = (reply_ns - arrivals["t0_ns"]) / 1e6
            send_ns = arrival["send_ns"][k]
            send_offset_ms = (send_ns - arrivals["t0_ns"]) / 1e6
            latency_ms = (reply_ns - send_ns) / 1e6
            scheduled_ms = float(arrival["offsets_ms"][k])
            reply_offsets.append(reply_offset_ms)
            send_offsets.append(send_offset_ms)
            latency_values.append(latency_ms)
            row = {
                "stream_index": j,
                "uid": uid,
                "token_index": k,
                "token_id": token_id,
                "scheduled_ms": round(scheduled_ms, 4),
                "sent_ms": round(send_offset_ms, 4),
                "recv_ms": round(reply_offset_ms, 4),
                "schedule_lag_ms": round(send_offset_ms - scheduled_ms, 4),
                "service_latency_ms": round(latency_ms, 4),
                "incremental_output": text,
                "incremental_output_len": len(text),
                "is_empty": text == "",
                "finished": bool(payload.get("finished")),
            }
            detok_rows.append(row)
            stream_rows.append(row)
        reconstructed = "".join(chunks)
        expected = expected_target_texts[j]
        matches = reconstructed == expected
        if not matches:
            validation_ok = False
        adjacent_gaps = [
            reply_offsets[k] - reply_offsets[k - 1] for k in range(1, len(reply_offsets))
        ]
        first_non_empty = next(
            (row["recv_ms"] for row in stream_rows if not row["is_empty"]),
            None,
        )
        first_delivery_ms = reply_offsets[0] - send_offsets[0]
        last_recv_ms = reply_offsets[-1]
        last_scheduled_ms = float(arrival["offsets_ms"][-1])
        last_sent_ms = send_offsets[-1]
        tail_lag_scheduled = max(0.0, last_recv_ms - last_scheduled_ms)
        tail_lag_sent = max(0.0, last_recv_ms - last_sent_ms)
        stream_outputs.append(
            {
                "stream_index": j,
                "uid": uid,
                "token_ids": [int(value) for value in arrival["tokens"]],
                "reconstructed_text": reconstructed,
                "expected_text": expected,
                "matches_decode": matches,
                "output_sha256": sha256_text(reconstructed),
                "empty_chunks": empty_count,
                "first_content_ms": first_non_empty,
                "first_content_after_stream_start_ms": round(
                    first_non_empty - send_offsets[0], 4
                )
                if first_non_empty is not None
                else None,
                "first_delivery_ms": round(first_delivery_ms, 4),
                "first_token_delivery_ms": round(first_delivery_ms, 4),
                "max_adjacent_gap_ms": round(max(adjacent_gaps), 4) if adjacent_gaps else None,
                "min_adjacent_gap_ms": round(min(adjacent_gaps), 4) if adjacent_gaps else None,
                "sum_token_latency_ms": round(sum(latency_values), 4),
                "max_token_latency_ms": round(max(latency_values), 4),
                "tail_lag_ms": round(tail_lag_scheduled, 4),
                "tail_lag_vs_last_sent_ms": round(tail_lag_sent, 4),
                "total_blocking_ms": round(tail_lag_scheduled, 4),
                "last_recv_ms": round(last_recv_ms, 4),
                "last_scheduled_ms": round(last_scheduled_ms, 4),
                "last_sent_ms": round(last_sent_ms, 4),
                "scheduled_offsets_ms": [round(value, 4) for value in arrival["offsets_ms"]],
                "sent_offsets_ms": [round(value, 4) for value in send_offsets],
                "delivery_offsets_ms": [round(value, 4) for value in reply_offsets],
            }
        )

    encode_rows: list[dict[str, Any]] = []
    for i in range(long_inputs):
        uid = arrivals["encode_uids"][i]
        replies = sorted(backend_by_uid.get(uid, []), key=lambda item: item[0])
        if len(replies) != 1:
            raise RuntimeError(f"encode uid {uid}: expected 1 backend reply, got {len(replies)}")
        reply_ns, payload = replies[0]
        arrival = arrivals["encode"][uid]
        input_ids = payload.get("input_ids")
        token_list = input_ids.tolist() if hasattr(input_ids, "tolist") else list(input_ids)
        ids_sha = sha256_bytes(
            b"".join(int(t).to_bytes(4, "little", signed=True) for t in token_list)
        )
        if input_ids is not None and hasattr(input_ids, "dtype") and str(input_ids.dtype) != "torch.int32":
            validation_ok = False
        reference = reference_long[i]
        matches_ref = (
            len(token_list) == reference["token_count"]
            and ids_sha == reference["token_ids_sha256"]
        )
        if not matches_ref:
            validation_ok = False
        encode_rows.append(
            {
                "long_index": i,
                "uid": uid,
                "arrival_offset_ms": round(arrival["offset_ms"], 4),
                "actual_send_offset_ms": round(arrival["actual_offset_ms"], 4),
                "reply_offset_ms": round((reply_ns - arrivals["t0_ns"]) / 1e6, 4),
                "latency_ms": round((reply_ns - arrival["send_ns"]) / 1e6, 4),
                "input_tokens": len(token_list),
                "input_dtype": str(payload["input_ids"].dtype)
                if hasattr(payload.get("input_ids"), "dtype")
                else None,
                "input_ids_sha256": ids_sha,
                "matches_reference": matches_ref,
                "scheduled_ms": round(arrival["offset_ms"], 4),
                "sent_ms": round(arrival["actual_offset_ms"], 4),
                "recv_ms": round((reply_ns - arrivals["t0_ns"]) / 1e6, 4),
                "schedule_lag_ms": round(arrival["actual_offset_ms"] - arrival["offset_ms"], 4),
            }
        )

    expected_frontend_count = target_streams * output_tokens
    expected_backend_count = long_inputs
    frontend_count_ok = len(frontend_records) == expected_frontend_count
    backend_count_ok = len(backend_records) == expected_backend_count
    if not frontend_count_ok or not backend_count_ok:
        validation_ok = False

    all_latencies = [row["service_latency_ms"] for row in detok_rows]
    total_detok_latency = sum(all_latencies)
    total_blocking = max((stream["tail_lag_ms"] for stream in stream_outputs), default=0.0)
    mean_service_baseline = float(detok_baseline_ms)
    excess_over_baseline = sum(
        max(0.0, value - mean_service_baseline) for value in all_latencies
    )
    first_contents = [s["first_content_ms"] for s in stream_outputs if s["first_content_ms"] is not None]
    first_content_ms = min(first_contents) if first_contents else None
    first_content_max_ms = max(first_contents) if first_contents else None
    first_reply_ms = min(row["recv_ms"] for row in detok_rows)
    max_gap_values = [s["max_adjacent_gap_ms"] for s in stream_outputs if s["max_adjacent_gap_ms"] is not None]
    max_gap = max(max_gap_values) if max_gap_values else None
    all_send_offsets = [row["sent_ms"] for row in detok_rows]
    all_scheduled_offsets = [row["scheduled_ms"] for row in detok_rows]
    all_recv_offsets = [row["recv_ms"] for row in detok_rows]
    arrivals_during_encode = 0
    if encode_rows:
        enc_start = min(row["actual_send_offset_ms"] for row in encode_rows)
        enc_end = max(row["reply_offset_ms"] for row in encode_rows)
        for row in detok_rows:
            if enc_start <= row["sent_ms"] <= enc_end:
                arrivals_during_encode += 1
    metrics = {
        "first_content_ms": round(first_content_ms, 4) if first_content_ms is not None else None,
        "first_content_max_ms": round(first_content_max_ms, 4) if first_content_max_ms is not None else None,
        "first_reply_ms": round(first_reply_ms, 4),
        "max_delivery_gap_ms": round(max_gap, 4) if max_gap is not None else None,
        "max_latency_ms": round(max(all_latencies), 4),
        "mean_latency_ms": round(statistics.fmean(all_latencies), 4),
        "total_detok_latency_ms": round(total_detok_latency, 4),
        "total_blocking_ms": round(total_blocking, 4),
        "tail_overrun_vs_scheduled_ms": round(
            max(0.0, max(all_recv_offsets) - max(all_scheduled_offsets)), 4
        ),
        "tail_overrun_vs_sent_ms": round(
            max(0.0, max(all_recv_offsets) - max(all_send_offsets)), 4
        ),
        "excess_over_baseline_ms": round(excess_over_baseline, 4),
        "max_schedule_lag_ms": round(max(row["schedule_lag_ms"] for row in detok_rows), 4),
        "first_content_streams": [
            s["first_content_ms"] for s in stream_outputs
        ],
        "stream_first_content_after_start_ms": [
            s["first_content_after_stream_start_ms"] for s in stream_outputs
        ],
        "stream_max_adjacent_gap_ms": [
            s["max_adjacent_gap_ms"] for s in stream_outputs
        ],
        "encode_reply_ms": round(max(row["latency_ms"] for row in encode_rows), 4) if encode_rows else None,
        "encode_total_ms": round(sum(row["latency_ms"] for row in encode_rows), 4) if encode_rows else 0.0,
        "arrivals_during_encode": arrivals_during_encode,
        "detok_messages": len(detok_rows),
        "encode_messages": len(encode_rows),
    }
    return {
        "detok_rows": detok_rows,
        "encode_rows": encode_rows,
        "stream_outputs": stream_outputs,
        "metrics": metrics,
        "validation": {
            "frontend_reply_count_ok": frontend_count_ok,
            "backend_reply_count_ok": backend_count_ok,
            "frontend_reply_count": len(frontend_records),
            "backend_reply_count": len(backend_records),
            "reconstructed_outputs_match": all(s["matches_decode"] for s in stream_outputs),
            "input_ids_match_reference": (
                all(r["matches_reference"] for r in encode_rows) if encode_rows else None
            ),
            "input_dtype_int32": (
                all(r.get("input_dtype") == "torch.int32" for r in encode_rows)
                if encode_rows
                else None
            ),
            "all_ok": validation_ok,
        },
    }


# --------------------------------------------------------------------------- environment
def collect_env(model_path: Path, minisgl_python: Path, started_utc: str, args_dict: dict[str, Any]) -> dict[str, Any]:
    import importlib

    packages: dict[str, Any] = {}
    for name in ("tokenizers", "transformers", "torch", "zmq", "msgpack", "numpy"):
        try:
            mod = importlib.import_module(name)
            packages[name] = getattr(mod, "__version__", "unknown")
        except Exception as exc:  # noqa: BLE001
            packages[name] = f"unavailable: {type(exc).__name__}"
    cpu_model = platform.processor() or "unknown"
    logical_cores = os.cpu_count()
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        pairs: set[tuple[str, str]] = set()
        current_physical = None
        current_core = None
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    if current_physical is not None and current_core is not None:
                        pairs.add((current_physical, current_core))
                    current_physical = None
                    current_core = None
                elif line.startswith("physical id"):
                    current_physical = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    current_core = line.split(":", 1)[1].strip()
        if current_physical is not None and current_core is not None:
            pairs.add((current_physical, current_core))
        physical_cores = len(pairs) if pairs else None
    except Exception:  # noqa: BLE001
        physical_cores = None
    try:
        loadavg = list(os.getloadavg())
    except OSError:
        loadavg = None
    tokenizer_files = {}
    for name in ("tokenizer.json", "tokenizer_config.json"):
        path = model_path / name
        if path.exists():
            digest = sha256_file(path)
            tokenizer_files[name] = {
                "sha256": digest,
                "bytes": path.stat().st_size,
                "matches_expected_revision": digest == EXPECTED_TOKENIZER_SHA256[name],
            }
    minisgl_files = {}
    minisgl_root = minisgl_python / "minisgl"
    for rel in ("tokenizer/server.py", "tokenizer/tokenize.py", "tokenizer/detokenize.py"):
        path = minisgl_root / rel
        if path.exists():
            minisgl_files[rel] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    repo_commit = None
    repo_root = minisgl_python.parents[2]
    if (repo_root / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode == 0:
            repo_commit = proc.stdout.strip()
    script_path = Path(__file__).resolve()
    return {
        "experiment": EXPERIMENT_NAME,
        "script_version": SCRIPT_VERSION,
        "script_path": str(script_path),
        "script_sha256": sha256_file(script_path),
        "started_at_utc": started_utc,
        "command": [sys.executable, *sys.argv],
        "args": args_dict,
        "hostname": platform.node(),
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "python_version": sys.version,
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "packages": packages,
        "cpu": {
            "model_name": cpu_model,
            "logical_cores": logical_cores,
            "physical_cores": physical_cores,
            "loadavg_at_start": loadavg,
        },
        "env": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "TOKENIZERS_PARALLELISM": os.environ.get("TOKENIZERS_PARALLELISM"),
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        },
        "tokenizer": {
            "revision": TOKENIZER_REVISION,
            "path": str(model_path),
            "files": tokenizer_files,
            "fixed_revision_verified": all(v.get("matches_expected_revision") for v in tokenizer_files.values())
            and len(tokenizer_files) == 2,
        },
        "minisgl": {
            "python_path": str(minisgl_python),
            "repo_root": str(repo_root),
            "repo_commit": repo_commit,
            "source_files": minisgl_files,
        },
    }


# --------------------------------------------------------------------------- calibration
def run_calibration(tokenizer: Any, configs: list[dict[str, Any]], repeat_encode: int = 20, repeat_detok: int = 20) -> dict[str, Any]:
    """Real-tokenizer roundtrip, encode time distribution and detok batch timings."""
    import torch  # noqa: F401
    from minisgl.core import SamplingParams
    from minisgl.message import DetokenizeMsg, TokenizeMsg
    from minisgl.tokenizer.detokenize import DetokenizeManager
    from minisgl.tokenizer.tokenize import TokenizeManager

    tm = TokenizeManager(tokenizer)
    dm = DetokenizeManager(tokenizer)
    out: dict[str, Any] = {
        "tokenizer_class": type(tokenizer).__name__,
        "eos_token_id": tokenizer.eos_token_id,
        "vocab_size": len(tokenizer),
        "encode": {},
        "detok_batch": {},
        "roundtrip": {},
    }
    sampling = SamplingParams(temperature=0.0, top_k=1, top_p=1.0, ignore_eos=True, max_tokens=16)

    # Distinct long texts across configs.
    long_texts: dict[str, str] = {}
    for cfg in configs:
        if int(cfg["long_inputs"]) > 0:
            for i in range(int(cfg["long_inputs"])):
                key = f"paragraphs={cfg['long_paragraphs']}:variant={i}"
                if key not in long_texts:
                    long_texts[key] = build_long_text(int(cfg["long_paragraphs"]), variant=i)

    for key, text in long_texts.items():
        ids_tensor = tokenizer.encode(text, return_tensors="pt")
        ids_list = ids_tensor[0].tolist()
        decoded = tokenizer.decode(ids_tensor[0])
        ref_ids = tm.tokenize([TokenizeMsg(uid=1, text=text, sampling_params=sampling)])[0]
        ids_sha = sha256_bytes(b"".join(int(t).to_bytes(4, "little", signed=True) for t in ids_list))
        tm_sha = sha256_bytes(ref_ids.numpy().tobytes())
        out["roundtrip"][key] = {
            "chars": len(text),
            "token_count": len(ids_list),
            "encode_ids_sha256": ids_sha,
            "tokenize_manager_ids_sha256": tm_sha,
            "encode_and_manager_match": ids_sha == tm_sha,
            "decode_exact": decoded == text,
            "decoded_chars": len(decoded),
            "first_tokens": [int(t) for t in ids_list[:8]],
            "last_tokens": [int(t) for t in ids_list[-8:]],
        }
        for _ in range(3):
            tm.tokenize([TokenizeMsg(uid=2, text=text, sampling_params=sampling)])
        raw_ms = []
        for _ in range(repeat_encode):
            t0 = time.perf_counter_ns()
            tm.tokenize([TokenizeMsg(uid=3, text=text, sampling_params=sampling)])
            raw_ms.append((time.perf_counter_ns() - t0) / 1e6)
        out["encode"][key] = {
            "token_count": len(ids_list),
            "warmup_rounds": 3,
            "repeats": repeat_encode,
            "raw_ms": [round(v, 4) for v in raw_ms],
            **describe(raw_ms),
        }

    # Target stream tokenization (pure output tokens, no special tokens).
    target_sets: dict[int, list[list[int]]] = {}
    for cfg in configs:
        n = int(cfg["target_streams"])
        if n in target_sets:
            continue
        tokens_list = []
        for j in range(n):
            ids = tokenizer.encode(target_text(j), add_special_tokens=False)
            if len(ids) < int(cfg["output_tokens"]):
                raise RuntimeError(
                    f"target sentence {j} has {len(ids)} tokens, need {cfg['output_tokens']}"
                )
            tokens_list.append([int(t) for t in ids[: int(cfg["output_tokens"])]])
        target_sets[n] = tokens_list
    out["target_tokens"] = {str(n): tokens for n, tokens in target_sets.items()}

    # Detok single-batch timings for batch sizes used by configs (fresh state per call).
    batch_sizes = sorted({1} | {int(cfg["target_streams"]) for cfg in configs})
    uid_counter = 900000
    for bs in batch_sizes:
        tokens_list = target_sets.get(bs)
        if tokens_list is None:
            tokens_list = []
            for j in range(bs):
                ids = tokenizer.encode(target_text(j), add_special_tokens=False)
                tokens_list.append([int(t) for t in ids])
        one_token_batch = [tokens_list[j][0] for j in range(bs)]
        for _ in range(3):
            uid_counter += 1
            msgs = [
                DetokenizeMsg(uid=uid_counter + j, next_token=one_token_batch[j], finished=True)
                for j in range(bs)
            ]
            dm.detokenize(msgs)
        raw_ms = []
        for _ in range(repeat_detok):
            uid_counter += bs
            msgs = [
                DetokenizeMsg(uid=uid_counter + j, next_token=one_token_batch[j], finished=True)
                for j in range(bs)
            ]
            t0 = time.perf_counter_ns()
            dm.detokenize(msgs)
            raw_ms.append((time.perf_counter_ns() - t0) / 1e6)
        out["detok_batch"][str(bs)] = {
            "batch_size": bs,
            "warmup_rounds": 3,
            "repeats": repeat_detok,
            "raw_ms": [round(v, 4) for v in raw_ms],
            **describe(raw_ms),
        }
    return out


# --------------------------------------------------------------------------- workers
def _ensure_minisgl_path(minisgl_python: Path) -> None:
    entry = str(minisgl_python)
    if entry not in sys.path:
        sys.path.insert(0, entry)
    os.environ["PYTHONPATH"] = entry + (
        os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""
    )


def _make_ipc_dir() -> Path:
    path = Path(tempfile.mkdtemp(prefix="lx-v04-ipc-", dir="/tmp"))
    os.chmod(path, 0o700)
    return path


class WorkerSession:
    """Owns real tokenize_worker process(es) and real ZMQ driver queues."""

    def __init__(self, strategy: str, tokenizer_path: str, minisgl_python: Path, ipc_dir: Path) -> None:
        self.strategy = strategy
        self.tokenizer_path = tokenizer_path
        self.minisgl_python = minisgl_python
        self.ipc_dir = ipc_dir
        self.processes: list[Any] = []
        self.queues: list[Any] = []
        self.ack_queues: list[Any] = []
        self.push_detok = None
        self.push_encode = None
        self.pull_frontend = None
        self.pull_backend = None
        # A unique socket directory per session so repeated sequential sessions
        # (interleaved mode creates one session per trial) never reuse a path.
        sock_dir = Path(tempfile.mkdtemp(prefix=f"{strategy}-", dir=str(ipc_dir)))
        self.detok_addr = f"ipc://{sock_dir}/detok.sock"
        self.encode_addr = self.detok_addr if strategy == "shared" else f"ipc://{sock_dir}/encode.sock"
        self.frontend_addr = f"ipc://{sock_dir}/frontend.sock"
        self.backend_addr = f"ipc://{sock_dir}/backend.sock"
        self._receiver: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._records_lock = threading.Lock()
        self._records: list[tuple[str, int, bytes]] = []
        self._receiver_error: BaseException | None = None

    def start(self) -> None:
        import multiprocessing as mp

        from minisgl.message import BaseBackendMsg, BaseFrontendMsg, BaseTokenizerMsg
        from minisgl.tokenizer.server import tokenize_worker
        from minisgl.utils import ZmqPullQueue, ZmqPushQueue

        ctx = mp.get_context("spawn")
        # Bind driver PULL queues before workers start their PUSH connects.
        self.pull_frontend = ZmqPullQueue(
            self.frontend_addr, create=True, decoder=BaseFrontendMsg.decoder
        )
        self.pull_backend = ZmqPullQueue(
            self.backend_addr, create=True, decoder=BaseBackendMsg.decoder
        )
        self.queues.extend([self.pull_frontend, self.pull_backend])

        def launch(addr: str, create: bool, tokenizer_id: int, name: str) -> None:
            ack = ctx.Queue()
            proc = ctx.Process(
                target=tokenize_worker,
                kwargs={
                    "tokenizer_path": self.tokenizer_path,
                    "addr": addr,
                    "create": create,
                    "backend_addr": self.backend_addr,
                    "frontend_addr": self.frontend_addr,
                    "local_bs": 1,
                    "tokenizer_id": tokenizer_id,
                    "model_source": "huggingface",
                    "ack_queue": ack,
                },
                name=name,
                daemon=False,
            )
            proc.start()
            self.processes.append(proc)
            self.ack_queues.append(ack)
            ready = ack.get(timeout=120)
            if not isinstance(ready, str) or "ready" not in ready:
                raise RuntimeError(f"unexpected worker ack: {ready!r}")

        if self.strategy == "shared":
            launch(self.detok_addr, True, 0, "v04-tokenizer-shared")
            self.push_detok = self.push_encode = ZmqPushQueue(
                self.detok_addr, create=False, encoder=BaseTokenizerMsg.encoder
            )
            self.queues.append(self.push_detok)
        else:
            # Mirror production --num-tokenizer N (>0): the harness side binds the
            # two PUSH queues first, then both workers connect their PULL listeners.
            self.push_detok = ZmqPushQueue(
                self.detok_addr, create=True, encoder=BaseTokenizerMsg.encoder
            )
            self.push_encode = ZmqPushQueue(
                self.encode_addr, create=True, encoder=BaseTokenizerMsg.encoder
            )
            self.queues.extend([self.push_detok, self.push_encode])
            launch(self.detok_addr, False, 1, "v04-detokenizer")
            launch(self.encode_addr, False, 0, "v04-tokenizer")

        self._stop_event = threading.Event()
        self._records = []
        self._receiver_error = None
        self._receiver = threading.Thread(target=self._receiver_loop, name="v04-recv", daemon=True)
        self._receiver.start()

    def _receiver_loop(self) -> None:
        import zmq

        try:
            poller = zmq.Poller()
            poller.register(self.pull_frontend.socket, zmq.POLLIN)
            poller.register(self.pull_backend.socket, zmq.POLLIN)
            while not self._stop_event.is_set():
                events = dict(poller.poll(timeout=1))
                if self.pull_frontend.socket in events:
                    raw = self.pull_frontend.get_raw()
                    ts = time.perf_counter_ns()
                    with self._records_lock:
                        self._records.append(("frontend", ts, raw))
                if self.pull_backend.socket in events:
                    raw = self.pull_backend.get_raw()
                    ts = time.perf_counter_ns()
                    with self._records_lock:
                        self._records.append(("backend", ts, raw))
        except BaseException as exc:  # noqa: BLE001
            self._receiver_error = exc

    def reset_records(self) -> None:
        with self._records_lock:
            self._records = []

    def restart_receiver(self) -> None:
        """Clear the buffer and start a fresh receiver thread before a trial."""
        self.stop_receiver()
        with self._records_lock:
            self._records = []
        self._receiver_error = None
        self._stop_event = threading.Event()
        self._receiver = threading.Thread(
            target=self._receiver_loop, name="v04-recv", daemon=True
        )
        self._receiver.start()

    def wait_records(self, expected_frontend: int, expected_backend: int, timeout_s: float = 10.0) -> list[tuple[str, int, bytes]]:
        """Wait until decoded frontend/backend message counts reach expectations.

        Counts are decoded message items, not raw ZMQ frames, because the real
        worker batches replies to messages that arrive in the same batch.
        """
        deadline = time.perf_counter() + timeout_s
        while True:
            with self._records_lock:
                records = list(self._records)
            frontend_items, backend_items = self.decode_records(records)
            if (
                len(frontend_items) >= expected_frontend
                and len(backend_items) >= expected_backend
            ):
                # Short quiet period to catch accidental extra replies.
                time.sleep(0.01)
                with self._records_lock:
                    return list(self._records)
            if self._receiver_error is not None:
                raise RuntimeError(f"receiver thread failed: {self._receiver_error!r}")
            if time.perf_counter() >= deadline:
                raise TimeoutError(
                    f"timed out waiting for replies: expected frontend={expected_frontend}, "
                    f"backend={expected_backend}, got frontend={len(frontend_items)}, "
                    f"backend={len(backend_items)} raw_messages={len(records)}"
                )
            time.sleep(0.001)

    def decode_records(self, records: list[tuple[str, int, bytes]]) -> tuple[list[tuple[int, str, dict[str, Any]]], list[tuple[int, str, dict[str, Any]]]]:
        from minisgl.message import BaseBackendMsg, BaseFrontendMsg

        frontend: list[tuple[int, str, dict[str, Any]]] = []
        backend: list[tuple[int, str, dict[str, Any]]] = []
        for kind, ts, raw in records:
            if kind == "frontend":
                msg = BaseFrontendMsg.decoder(_unpack(raw))
                items = msg.data if hasattr(msg, "data") else [msg]
                for item in items:
                    frontend.append((ts, item.uid, item.__dict__))
            else:
                msg = BaseBackendMsg.decoder(_unpack(raw))
                items = msg.data if hasattr(msg, "data") else [msg]
                for item in items:
                    backend.append((ts, item.uid, item.__dict__))
        return frontend, backend

    def stop_receiver(self) -> None:
        if self._receiver is not None:
            self._stop_event.set()
            self._receiver.join(timeout=2)
            self._receiver = None

    def close(self) -> None:
        self.stop_receiver()
        for proc in self.processes:
            if proc.is_alive():
                proc.terminate()
            proc.join(timeout=5)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=2)
        for q in self.queues:
            try:
                q.stop()
            except Exception:  # noqa: BLE001
                pass
        for ack in self.ack_queues:
            try:
                ack.close()
            except Exception:  # noqa: BLE001
                pass
        self.processes = []
        self.queues = []
        self.ack_queues = []


def _unpack(raw: bytes) -> dict[str, Any]:
    import msgpack

    return msgpack.unpackb(raw, raw=False)


def _sleep_until_ns(target_ns: int) -> None:
    while True:
        now = time.perf_counter_ns()
        delta = target_ns - now
        if delta <= 0:
            return
        if delta > 600_000:
            time.sleep((delta - 400_000) / 1e9)
        else:
            # Spin the last few hundred microseconds for cleaner arrival timing.
            while time.perf_counter_ns() < target_ns:
                pass
            return


def trial_uids(
    strategy: str,
    cfg_idx: int,
    repeat_idx: int,
    target_streams: int,
    long_inputs: int,
) -> tuple[list[int], list[int]]:
    """Deterministic, globally unique request UIDs for one trial.

    UIDs are strategy-isolated (shared starts at 10000, split at 510000) so a
    stale message from one worker session can never be mistaken for a reply in
    another; the relative structure (streams, then encode inputs) is identical.
    Each (configuration, repeat) owns a 1000-wide UID block so runs with ten or
    more repeats never collide with the encode UIDs of an earlier repeat.
    """
    strategy_offset = 0 if strategy == "shared" else 500_000
    if target_streams > 100:
        raise ValueError("target_streams must be <= 100 for UID allocation")
    if long_inputs > 800:
        raise ValueError("long_inputs must be <= 800 for UID allocation")
    base_uid = strategy_offset + 10000 + cfg_idx * 100_000 + repeat_idx * 1_000
    encode_uids = [base_uid + 100 + i for i in range(long_inputs)]
    target_uids = [base_uid + j for j in range(target_streams)]
    return target_uids, encode_uids


def run_trial(
    session: WorkerSession,
    strategy: str,
    config: dict[str, Any],
    plan: dict[str, Any],
    repeat_idx: int,
    cfg_idx: int,
    inputs: dict[str, Any],
    calibration: dict[str, Any],
) -> dict[str, Any]:
    """Execute one real trial and return raw per-message records + metrics."""
    from minisgl.core import SamplingParams
    from minisgl.message import BatchTokenizerMsg, DetokenizeMsg, TokenizeMsg

    sampling = SamplingParams(
        temperature=0.0, top_k=1, top_p=1.0, ignore_eos=True, max_tokens=int(config["output_tokens"])
    )
    long_inputs = int(config["long_inputs"])
    target_streams = int(config["target_streams"])
    output_tokens = int(config["output_tokens"])
    target_uids, encode_uids = trial_uids(
        strategy, cfg_idx, repeat_idx, target_streams, long_inputs
    )

    session.reset_records()
    frontend_records: list[tuple[int, str, dict[str, Any]]] = []
    backend_records: list[tuple[int, str, dict[str, Any]]] = []

    started_at_utc = utc_now()
    loadavg_before = read_loadavg()
    t0 = time.perf_counter_ns()
    arrivals: dict[int, dict[str, Any]] = {
        "t0_ns": t0,
        "encode_uids": encode_uids,
        "target_uids": target_uids,
        "encode": {},
        "detok": {},
    }
    # Seed per-target arrival records in stream order so offsets/send timestamps
    # are aligned with token_index regardless of send scheduling.
    for j in range(target_streams):
        uid = target_uids[j]
        arrivals["detok"][uid] = {
            "stream_index": j,
            "uid": uid,
            "tokens": [],
            "offsets_ms": [],
            "send_ns": [],
        }
    for action in plan["actions"]:
        offset = float(action["offset_ms"])
        target_ns = t0 + int(round(offset * 1e6))
        _sleep_until_ns(target_ns)
        send_ns = time.perf_counter_ns()
        actual_offset = (send_ns - t0) / 1e6
        if action["type"] == "encode":
            i = int(action["long_index"])
            uid = encode_uids[i]
            text = inputs["long_texts"][i]
            session.push_encode.put(TokenizeMsg(uid=uid, text=text, sampling_params=sampling))
            arrivals["encode"][uid] = {
                "offset_ms": offset,
                "actual_offset_ms": actual_offset,
                "send_ns": send_ns,
                "long_index": i,
            }
        else:
            messages = action["messages"]
            detok_msgs = []
            for item in messages:
                j = int(item["stream_index"])
                uid = target_uids[j]
                detok_msgs.append(
                    DetokenizeMsg(
                        uid=uid, next_token=int(item["token_id"]), finished=bool(item["finished"])
                    )
                )
                entry = arrivals["detok"][uid]
                entry["tokens"].append(int(item["token_id"]))
                entry["offsets_ms"].append(offset)
                entry["send_ns"].append(send_ns)
            if len(detok_msgs) == 1:
                session.push_detok.put(detok_msgs[0])
            else:
                session.push_detok.put(BatchTokenizerMsg(data=detok_msgs))

    expected_frontend = target_streams * output_tokens
    expected_backend = long_inputs
    records = session.wait_records(expected_frontend, expected_backend, timeout_s=15.0)
    session.stop_receiver()
    raw_front, raw_back = session.decode_records(records)
    frontend_records = raw_front
    backend_records = raw_back
    session.restart_receiver()

    baseline_key = str(target_streams)
    detok_baseline_ms = float(calibration["detok_batch"][baseline_key]["median"])
    sent_payload = {
        "encode_text_sha256": [
            sha256_text(inputs["long_texts"][i]) for i in range(long_inputs)
        ],
        "detok_streams": [
            {
                "stream_index": j,
                "token_ids": arrivals["detok"][target_uids[j]]["tokens"],
                "scheduled_offsets_ms": arrivals["detok"][target_uids[j]]["offsets_ms"],
            }
            for j in range(target_streams)
        ],
    }
    sent_payload_digest = sha256_text(
        json.dumps(sent_payload, sort_keys=True, ensure_ascii=False)
    )
    finished_at_utc = utc_now()
    loadavg_after = read_loadavg()
    result = analyze_replies(
        plan=plan,
        arrivals=arrivals,
        frontend_records=frontend_records,
        backend_records=backend_records,
        config=config,
        expected_target_texts=inputs["expected_target_texts"],
        reference_long=inputs["reference_long"],
        detok_baseline_ms=detok_baseline_ms,
    )
    result["metrics"]["schedule_slip_max_ms"] = result["metrics"]["max_schedule_lag_ms"]
    return {
        "trial": repeat_idx,
        "strategy": strategy,
        "config": config["name"],
        "plan_signature": plan_signature(plan),
        "sent_payload_digest": sent_payload_digest,
        "started_at_utc": started_at_utc,
        "finished_at_utc": finished_at_utc,
        "loadavg_before": loadavg_before,
        "loadavg_after": loadavg_after,
        "t0_perf_ns": t0,
        "duration_ms": round((time.perf_counter_ns() - t0) / 1e6, 4),
        "encode_events": result["encode_rows"],
        "detok_messages": result["detok_rows"],
        "stream_outputs": result["stream_outputs"],
        "metrics": result["metrics"],
        "validation": result["validation"],
    }


def run_warmup(
    session: WorkerSession,
    strategy: str,
    config: dict[str, Any],
    inputs: dict[str, Any],
    rounds: int = 2,
) -> dict[str, Any]:
    """Warm the real worker process before recorded trials.

    The worker process loads the tokenizer before its ready ack, but its first
    TokenizeManager encode and first DetokenizeManager batch_decode still pay
    one-time initialization costs.  Production workers are long-lived, so we
    send a discarded warmup round (real messages over the same queues) and record
    its timing separately rather than mixing it into measured trials.
    """
    from minisgl.core import SamplingParams
    from minisgl.message import BatchTokenizerMsg, DetokenizeMsg, TokenizeMsg

    sampling = SamplingParams(
        temperature=0.0, top_k=1, top_p=1.0, ignore_eos=True,
        max_tokens=int(config["output_tokens"]),
    )
    n = int(config["target_streams"])
    output_tokens = int(config["output_tokens"])
    warm_tokens = min(output_tokens, 4)
    long_texts = inputs["long_texts"]
    target_tokens = inputs["target_tokens"]
    base_uid = 990000 if strategy == "shared" else 1490000
    round_records = []
    for r in range(rounds):
        session.reset_records()
        t0 = time.perf_counter_ns()
        if long_texts:
            uid_enc = base_uid + 100 + r
            session.push_encode.put(
                TokenizeMsg(uid=uid_enc, text=long_texts[0], sampling_params=sampling)
            )
        for k in range(warm_tokens):
            msgs = []
            for j in range(n):
                uid = base_uid + r * 20 + j
                msgs.append(
                    DetokenizeMsg(
                        uid=uid,
                        next_token=int(target_tokens[j][k]),
                        finished=(k == warm_tokens - 1),
                    )
                )
            if len(msgs) == 1:
                session.push_detok.put(msgs[0])
            else:
                session.push_detok.put(BatchTokenizerMsg(data=msgs))
            time.sleep(0.004)
        records = session.wait_records(
            expected_frontend=n * warm_tokens,
            expected_backend=1 if long_texts else 0,
            timeout_s=15.0,
        )
        duration_ms = round((time.perf_counter_ns() - t0) / 1e6, 4)
        frontend_items, backend_items = session.decode_records(records)
        round_records.append(
            {
                "round": r,
                "duration_ms": duration_ms,
                "frontend_replies": len(frontend_items),
                "backend_replies": len(backend_items),
                "frontend_count_ok": len(frontend_items) == n * warm_tokens,
                "backend_count_ok": len(backend_items) == (1 if long_texts else 0),
            }
        )
    session.reset_records()
    return {
        "strategy": strategy,
        "rounds": round_records,
        "all_ok": all(
            item["frontend_count_ok"] and item["backend_count_ok"]
            for item in round_records
        ),
    }


# --------------------------------------------------------------------------- suite + aggregation
def default_suite_configs() -> list[dict[str, Any]]:
    return [
        {
            "name": "pilot",
            "long_inputs": 1,
            "long_tokens": 3000,
            "target_streams": 1,
            "output_tokens": 12,
        },
        {
            "name": "pilot-batch4",
            "long_inputs": 1,
            "long_tokens": 3000,
            "target_streams": 4,
            "output_tokens": 12,
        },
        {
            "name": "half-encode",
            "long_inputs": 1,
            "long_tokens": 1500,
            "target_streams": 4,
            "output_tokens": 12,
        },
        {
            "name": "negative",
            "long_inputs": 0,
            "long_tokens": 3000,
            "target_streams": 4,
            "output_tokens": 12,
        },
    ]


def normalize_config(raw: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    long_tokens = int(raw.get("long_tokens", args.long_tokens))
    long_inputs = int(raw.get("long_inputs", args.long_inputs))
    paragraphs = int(raw.get("long_paragraphs", long_paragraphs_for_tokens(long_tokens))) if long_inputs > 0 else 0
    target_streams = int(raw.get("target_streams", args.target_streams))
    output_tokens = int(raw.get("output_tokens", args.output_tokens))
    if not (1 <= target_streams <= len(_TARGET_SENTENCES)):
        raise ValueError(f"target_streams must be 1..{len(_TARGET_SENTENCES)}")
    if not (1 <= output_tokens <= 48):
        raise ValueError("output_tokens must be 1..48")
    return {
        "name": str(raw.get("name", args.config_name)),
        "long_inputs": long_inputs,
        "long_tokens_target": long_tokens,
        "long_paragraphs": paragraphs,
        "target_streams": target_streams,
        "output_tokens": output_tokens,
        "detok_start_ms": float(args.detok_start_ms),
        "detok_interval_ms": float(args.detok_interval_ms),
        "long_spacing_ms": float(args.long_spacing_ms),
    }


def build_interleaved_order(
    repeat: int, strategies: tuple[str, str] = ("shared", "split")
) -> list[dict[str, Any]]:
    """Balanced ABBA/BAAB trial order for one configuration.

    Repeats are grouped into consecutive pairs.  In an ABBA block the first
    repeat runs shared then split and the second repeat runs split then shared;
    the next block uses BAAB, alternating so that first/second positions are
    balanced over the run.  Every repeat still contains exactly one shared and
    one split trial.
    """
    if len(strategies) != 2 or strategies[0] == strategies[1]:
        raise ValueError("interleaved order requires two distinct strategies")
    if repeat <= 0 or repeat % 2 != 0:
        raise ValueError("interleaved order requires a positive even repeat count")
    a, b = strategies
    entries: list[dict[str, Any]] = []
    block = 0
    for pair_start in range(0, repeat, 2):
        if block % 2 == 0:
            pattern = "ABBA"
            sequence = (a, b, b, a)
        else:
            pattern = "BAAB"
            sequence = (b, a, a, b)
        repeats = (pair_start, pair_start, pair_start + 1, pair_start + 1)
        for pos, (rep, strat) in enumerate(zip(repeats, sequence)):
            entries.append(
                {
                    "repeat": rep,
                    "strategy": strat,
                    "block": block,
                    "pattern": pattern,
                    "position_in_pattern": pos,
                }
            )
        block += 1
    return entries


def build_execution_schedule(
    configs: list[dict[str, Any]],
    repeat: int,
    strategy: str | None,
    order_mode: str = "grouped",
) -> list[dict[str, Any]]:
    """Flatten the full trial execution order into explicit schedule entries."""
    schedule: list[dict[str, Any]] = []
    if order_mode == "grouped":
        strategies = [strategy] if strategy else ["shared", "split"]
        for strat in strategies:
            for cfg_idx, cfg in enumerate(configs):
                for rep in range(repeat):
                    schedule.append(
                        {
                            "config_index": cfg_idx,
                            "config": cfg["name"],
                            "repeat": rep,
                            "strategy": strat,
                            "order_mode": order_mode,
                            "block": None,
                            "pattern": "grouped",
                            "position_in_pattern": None,
                        }
                    )
    elif order_mode == "interleaved":
        if strategy is not None:
            raise ValueError("interleaved order requires both strategies (no --strategy)")
        for cfg_idx, cfg in enumerate(configs):
            for item in build_interleaved_order(repeat):
                schedule.append(
                    {
                        "config_index": cfg_idx,
                        "config": cfg["name"],
                        "order_mode": order_mode,
                        **item,
                    }
                )
    else:
        raise ValueError(f"unknown order mode: {order_mode}")
    for idx, item in enumerate(schedule):
        item["order_index"] = idx
    return schedule


def summarize_order_balance(schedule: list[dict[str, Any]]) -> dict[str, Any]:
    """Per config/strategy position counts and first/second-in-repeat balance."""
    out: dict[str, Any] = {}
    for item in schedule:
        cfg = out.setdefault(
            item["config"],
            {"strategies": {}, "first_in_repeat": {}, "second_in_repeat": {}},
        )
        strat = item["strategy"]
        entry = cfg["strategies"].setdefault(
            strat, {"trials": 0, "positions": {}}
        )
        entry["trials"] += 1
        pos = item.get("position_in_pattern")
        key = "grouped" if pos is None else str(pos)
        entry["positions"][key] = entry["positions"].get(key, 0) + 1
    # First/second within each (config, repeat).
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for item in schedule:
        grouped.setdefault((item["config"], int(item["repeat"])), []).append(item)
    for (cfg_name, _repeat), items in grouped.items():
        ordered = sorted(items, key=lambda x: x["order_index"])
        if not ordered:
            continue
        cfg = out[cfg_name]
        cfg["first_in_repeat"][ordered[0]["strategy"]] = (
            cfg["first_in_repeat"].get(ordered[0]["strategy"], 0) + 1
        )
        if len(ordered) > 1:
            cfg["second_in_repeat"][ordered[1]["strategy"]] = (
                cfg["second_in_repeat"].get(ordered[1]["strategy"], 0) + 1
            )
    return out


def normalize_order_mode(value: str) -> str:
    if value in ("grouped", "sequential"):
        return "grouped"
    if value in ("interleaved", "abba"):
        return "interleaved"
    raise ValueError(f"unknown order mode: {value}")


def prepare_inputs(config: dict[str, Any], tokenizer: Any, calibration: dict[str, Any]) -> dict[str, Any]:
    n = int(config["target_streams"])
    output_tokens = int(config["output_tokens"])
    tokens_list = []
    expected_texts = []
    target_texts = []
    for j in range(n):
        ids = tokenizer.encode(target_text(j), add_special_tokens=False)[:output_tokens]
        tokens = [int(t) for t in ids]
        tokens_list.append(tokens)
        expected_texts.append(tokenizer.decode(tokens))
        target_texts.append(target_text(j))
    long_texts: list[str] = []
    reference_long: list[dict[str, Any]] = []
    for i in range(int(config["long_inputs"])):
        text = build_long_text(int(config["long_paragraphs"]), variant=i)
        long_texts.append(text)
        # Reuse calibration reference if this exact text was measured there; otherwise
        # compute via the same real tokenizer encode path.
        ids = tokenizer.encode(text, return_tensors="pt")[0].tolist()
        ids_sha = sha256_bytes(b"".join(int(t).to_bytes(4, "little", signed=True) for t in ids))
        reference_long.append(
            {
                "long_index": i,
                "chars": len(text),
                "token_count": len(ids),
                "token_ids_sha256": ids_sha,
                "text_sha256": sha256_text(text),
            }
        )
    plan = build_trial_plan(config, tokens_list)
    return {
        "long_texts": long_texts,
        "reference_long": reference_long,
        "target_tokens": tokens_list,
        "target_texts": target_texts,
        "expected_target_texts": expected_texts,
        "plan": plan,
        "plan_signature": plan_signature(plan),
    }


def summarize_trials(trials: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for name in SUMMARY_METRIC_NAMES:
        values = [float(t["metrics"][name]) for t in trials if t["metrics"].get(name) is not None]
        summary[name] = {**describe(values), "raw": [round(v, 4) for v in values]}
    summary["all_validation_ok"] = all(t["validation"]["all_ok"] for t in trials)
    summary["trial_count"] = len(trials)
    return summary


def compare_strategies(shared_summary: dict[str, Any], split_summary: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in COMPARED_METRICS:
        s = shared_summary.get(name, {}).get("median")
        p = split_summary.get(name, {}).get("median")
        out[name] = {
            "shared_median": s,
            "split_median": p,
            "delta_median_ms": round(s - p, 4) if s is not None and p is not None else None,
            "ratio_shared_over_split": round(s / p, 4) if s is not None and p not in (None, 0) else None,
        }
    return out


def compare_paired_strategies(
    shared_trials: list[dict[str, Any]],
    split_trials: list[dict[str, Any]],
) -> dict[str, Any]:
    """Paired shared-vs-split comparison keyed by repeat index."""
    by_repeat_shared = {int(t["trial"]): t for t in shared_trials}
    by_repeat_split = {int(t["trial"]): t for t in split_trials}
    common = sorted(set(by_repeat_shared) & set(by_repeat_split))
    out: dict[str, Any] = {}
    for name in COMPARED_METRICS:
        pairs = []
        for rep in common:
            s = by_repeat_shared[rep]["metrics"].get(name)
            p = by_repeat_split[rep]["metrics"].get(name)
            if s is None or p is None:
                continue
            s = float(s)
            p = float(p)
            pair = {
                "repeat": rep,
                "shared": round(s, 4),
                "split": round(p, 4),
                "delta_shared_minus_split": round(s - p, 4),
                "ratio_shared_over_split": round(s / p, 4) if p != 0 else None,
                "shared_gt_split": s > p,
                "shared_lt_split": s < p,
            }
            pairs.append(pair)
        if not pairs:
            out[name] = {"count": 0, "pairs": []}
            continue
        deltas = [float(x["delta_shared_minus_split"]) for x in pairs]
        ratios = [
            float(x["ratio_shared_over_split"])
            for x in pairs
            if x["ratio_shared_over_split"] is not None
        ]
        delta_stats = describe(deltas)
        ratio_stats = describe(ratios)
        out[name] = {
            "count": len(pairs),
            "pairs": pairs,
            "shared_gt_split_count": sum(1 for x in pairs if x["shared_gt_split"]),
            "shared_lt_split_count": sum(1 for x in pairs if x["shared_lt_split"]),
            "tied_count": sum(
                1 for x in pairs if not x["shared_gt_split"] and not x["shared_lt_split"]
            ),
            "all_shared_gt_split": all(x["shared_gt_split"] for x in pairs),
            "median_delta_shared_minus_split": delta_stats["median"],
            "min_delta_shared_minus_split": delta_stats["min"],
            "max_delta_shared_minus_split": delta_stats["max"],
            "median_ratio_shared_over_split": ratio_stats["median"],
            "min_ratio_shared_over_split": ratio_stats["min"],
            "max_ratio_shared_over_split": ratio_stats["max"],
        }
    return out


def write_csvs(result: dict[str, Any], out_dir: Path) -> None:
    raw_fields = [
        "config", "strategy", "repeat", "order_mode", "order_index",
        "order_block", "order_pattern", "position_in_pattern",
        "started_at_utc", "finished_at_utc", "loadavg_before", "loadavg_after",
        "first_content_ms", "first_reply_ms",
        "first_content_max_ms",
        "max_delivery_gap_ms", "max_latency_ms", "mean_latency_ms",
        "total_detok_latency_ms", "total_blocking_ms", "encode_reply_ms",
        "encode_total_ms",
        "tail_overrun_vs_scheduled_ms", "tail_overrun_vs_sent_ms",
        "excess_over_baseline_ms", "max_schedule_lag_ms",
        "arrivals_during_encode", "detok_messages",
        "encode_messages", "all_validation_ok",
    ]
    meta_fields = {
        "config", "strategy", "repeat", "order_mode", "order_index",
        "order_block", "order_pattern", "position_in_pattern",
        "started_at_utc", "finished_at_utc", "loadavg_before", "loadavg_after",
        "all_validation_ok",
    }
    with (out_dir / "raw_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=raw_fields)
        writer.writeheader()
        for cfg in result["configs"]:
            for strategy in ("shared", "split"):
                block = cfg["strategies"].get(strategy)
                if not block:
                    continue
                for trial in block["trials"]:
                    m = trial["metrics"]
                    order = trial.get("order", {})
                    row = {
                        "config": cfg["name"],
                        "strategy": strategy,
                        "repeat": trial["trial"],
                        "all_validation_ok": trial["validation"]["all_ok"],
                        "order_mode": order.get("order_mode", trial.get("order_mode")),
                        "order_index": order.get("order_index", trial.get("order_index")),
                        "order_block": order.get("order_block", trial.get("order_block")),
                        "order_pattern": order.get("order_pattern", trial.get("order_pattern")),
                        "position_in_pattern": order.get(
                            "position_in_pattern", trial.get("position_in_pattern")
                        ),
                        "started_at_utc": trial.get("started_at_utc"),
                        "finished_at_utc": trial.get("finished_at_utc"),
                        "loadavg_before": (
                            ";".join(str(v) for v in trial["loadavg_before"])
                            if trial.get("loadavg_before")
                            else ""
                        ),
                        "loadavg_after": (
                            ";".join(str(v) for v in trial["loadavg_after"])
                            if trial.get("loadavg_after")
                            else ""
                        ),
                    }
                    for key in raw_fields:
                        if key in meta_fields:
                            continue
                        row[key] = m.get(key)
                    writer.writerow(row)

    delivery_fields = [
        "config", "strategy", "repeat", "stream_index", "uid", "token_index",
        "token_id", "scheduled_ms", "sent_ms", "recv_ms", "schedule_lag_ms",
        "service_latency_ms", "incremental_output", "incremental_output_len",
        "is_empty", "finished",
    ]
    with (out_dir / "delivery_raw.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=delivery_fields)
        writer.writeheader()
        for cfg in result["configs"]:
            for strategy in ("shared", "split"):
                block = cfg["strategies"].get(strategy)
                if not block:
                    continue
                for trial in block["trials"]:
                    for row in trial["detok_messages"]:
                        writer.writerow(
                            {
                                "config": cfg["name"],
                                "strategy": strategy,
                                "repeat": trial["trial"],
                                **{k: row.get(k) for k in delivery_fields if k not in ("config", "strategy", "repeat")},
                            }
                        )

    encode_fields = [
        "config", "strategy", "repeat", "long_index", "uid", "scheduled_ms",
        "sent_ms", "recv_ms", "latency_ms", "schedule_lag_ms", "input_tokens",
        "input_dtype", "input_ids_sha256", "matches_reference",
    ]
    with (out_dir / "encode_events.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=encode_fields)
        writer.writeheader()
        for cfg in result["configs"]:
            for strategy in ("shared", "split"):
                block = cfg["strategies"].get(strategy)
                if not block:
                    continue
                for trial in block["trials"]:
                    for row in trial["encode_events"]:
                        writer.writerow(
                            {
                                "config": cfg["name"],
                                "strategy": strategy,
                                "repeat": trial["trial"],
                                **{k: row.get(k) for k in encode_fields if k not in ("config", "strategy", "repeat")},
                            }
                        )

    summary_fields = ["config", "strategy", "metric", "count", "min", "median", "mean", "max"]
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        for cfg in result["configs"]:
            for strategy in ("shared", "split"):
                block = cfg["strategies"].get(strategy)
                if not block:
                    continue
                for metric, stats in block["summary"].items():
                    if not isinstance(stats, dict):
                        continue
                    writer.writerow(
                        {
                            "config": cfg["name"],
                            "strategy": strategy,
                            "metric": metric,
                            **{k: stats.get(k) for k in ("count", "min", "median", "mean", "max")},
                        }
                    )

    order_schedule = result.get("meta", {}).get("order_schedule")
    if order_schedule:
        schedule_fields = [
            "order_index", "config", "config_index", "repeat", "strategy",
            "order_mode", "block", "pattern", "position_in_pattern",
        ]
        with (out_dir / "order_schedule.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=schedule_fields)
            writer.writeheader()
            for item in order_schedule:
                writer.writerow({k: item.get(k) for k in schedule_fields})

    paired_configs = [
        (cfg, cfg["paired_comparison"])
        for cfg in result["configs"]
        if cfg.get("paired_comparison")
    ]
    if paired_configs:
        paired_fields = [
            "config", "metric", "count", "shared_gt_split_count",
            "shared_lt_split_count", "tied_count", "all_shared_gt_split",
            "median_delta_shared_minus_split", "min_delta_shared_minus_split",
            "max_delta_shared_minus_split", "median_ratio_shared_over_split",
            "min_ratio_shared_over_split", "max_ratio_shared_over_split",
        ]
        with (out_dir / "paired_comparison.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=paired_fields)
            writer.writeheader()
            for cfg, paired in paired_configs:
                for metric in COMPARED_METRICS:
                    stats = paired.get(metric, {})
                    writer.writerow(
                        {
                            "config": cfg["name"],
                            "metric": metric,
                            **{k: stats.get(k) for k in paired_fields if k not in ("config", "metric")},
                        }
                    )


def write_results(result: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    env_path = out_dir / "env.json"
    env_path.write_text(json.dumps(result["env"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    bench_path = out_dir / "bench.json"
    bench_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csvs(result, out_dir)
    readme = f"""# V0.4 tokenizer CPU experiment results

This directory contains real CPU measurements of long-input tokenizer encoding and
streaming detokenization delivery, using the fixed Qwen3-0.6B tokenizer revision
`{TOKENIZER_REVISION}` and the real mini-sglang tokenizer worker code path.

Files:
- `bench.json`: full structured result (per-repeat raw messages and summarized statistics).
- `env.json`: environment, package versions, CPU model, tokenizer file SHA256, source SHA256.
- `raw_metrics.csv`: one row per (config, strategy, repeat) trial.
- `delivery_raw.csv`: one row per real detok message (arrival, reply, latency, incremental output).
- `encode_events.csv`: one row per real long-input encode reply (input tokens, digest, latency).
- `summary.csv`: per config/strategy/metric count/min/median/mean/max.
- `paired_comparison.csv`: per config/metric paired shared-vs-split deltas, ratios and direction counts
  (written when both strategies are present).
- `order_schedule.csv`: explicit execution order with config, repeat, strategy, block/pattern and
  position (written when `--order interleaved` is used).
- `SHA256SUMS`: SHA256 of every other file in this directory.

In the default `grouped` order each strategy starts a fresh real worker session,
runs two discarded warmup rounds (recorded under `warmup.<strategy>`) over the
same real ZMQ queues, and only then records the measured trials.  With
`--order interleaved` (`abba`) both strategies keep their own independent real
worker session (shared: one worker serving both queues; split: two workers), each
with two discarded warmup rounds, while trials are interleaved in a balanced
ABBA/BAAB pattern recorded per trial under `order`.  Each trial records its UTC
start/finish and the host loadavg before/after the trial.

Reproduce (on a CPU-only host with the fixed tokenizer files and mini-sglang available):

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
TOKENIZERS_PARALLELISM=false ~/projects/AgentServe/.venv-v01/bin/python v04_tokenizer_bench.py \\
  --suite --model-path <fixed-tokenizer-dir> --minisgl-python <mini-sglang/python> \\
  --repeat 5 --out <result-dir>
```

Interleaved balanced-order replication (new in script v1.1):

```bash
... v04_tokenizer_bench.py --suite --order interleaved --repeat 10 --out <result-dir>
```

Single configuration (also tested):

```bash
... v04_tokenizer_bench.py --strategy shared --long-inputs 0 --target-streams 1 \\
  --output-tokens 4 --repeat 1 --out <result-dir>
```
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    # SHA256SUMS over all generated files except itself.
    lines = []
    for path in sorted(p for p in out_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS"):
        lines.append(f"{sha256_file(path)}  {path.name}")
    (out_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- main
def run_benchmark(
    *,
    strategy: str | None,
    configs: list[dict[str, Any]],
    model_path: Path,
    minisgl_python: Path,
    out_dir: Path,
    repeat: int,
    args_dict: dict[str, Any],
    encode_repeats: int = 20,
    detok_repeats: int = 20,
    order_mode: str = "grouped",
) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    _ensure_minisgl_path(minisgl_python)
    order_mode = normalize_order_mode(order_mode)
    if order_mode == "interleaved":
        if strategy is not None:
            raise ValueError("interleaved order runs both shared and split (omit --strategy)")
        if repeat <= 0 or repeat % 2 != 0:
            raise ValueError("interleaved order requires a positive even --repeat (e.g. 10)")
    schedule = build_execution_schedule(configs, repeat, strategy, order_mode)
    order_balance = summarize_order_balance(schedule)

    started_utc = utc_now()
    env_meta = collect_env(model_path, minisgl_python, started_utc, args_dict)
    if not env_meta["tokenizer"]["fixed_revision_verified"]:
        raise RuntimeError(
            "tokenizer files do not match the fixed c1899de2 revision hashes: "
            f"{env_meta['tokenizer']['files']}"
        )

    from minisgl.utils import load_tokenizer

    tokenizer = load_tokenizer(str(model_path))
    calibration = run_calibration(
        tokenizer, configs, repeat_encode=encode_repeats, repeat_detok=detok_repeats
    )

    prepared: dict[str, dict[str, Any]] = {}
    for cfg in configs:
        prepared[cfg["name"]] = prepare_inputs(cfg, tokenizer, calibration)

    result: dict[str, Any] = {
        "meta": {
            "experiment": EXPERIMENT_NAME,
            "script_version": SCRIPT_VERSION,
            "started_at_utc": started_utc,
            "finished_at_utc": None,
            "strategies_run": [strategy] if strategy else ["shared", "split"],
            "strategy_order": (
                ["shared", "split"] if strategy is None else [strategy]
            ),
            "order_mode": order_mode,
            "trials_interleaved": order_mode == "interleaved",
            "abba_patterns": ["ABBA", "BAAB"] if order_mode == "interleaved" else [],
            "order_balance": order_balance,
            "order_schedule": schedule,
            "strategy_order_note": (
                "each strategy uses its own long-lived real worker session (shared: one "
                "worker serving both queues; split: two workers) with two discarded warmup "
                "rounds before its first trial; configs run in suite order, and within "
                "each config repeats alternate balanced ABBA/BAAB shared-vs-split blocks, "
                "so the two strategy sessions are exercised in interleaved order"
                if order_mode == "interleaved"
                else (
                    "each strategy uses its own real worker session; all configs/repeats "
                    "for one strategy run before the next strategy starts (grouped order)"
                )
            ),
            "warmup_scope": "per_strategy_session",
            "repeat": repeat,
        },
        "env": env_meta,
        "calibration": calibration,
        "configs": [],
        "warmup": {},
    }

    # Pre-create config entries in suite order so trial ordering never reorders
    # the result configs list.
    input_digests: dict[str, str] = {}
    for cfg in configs:
        inputs = prepared[cfg["name"]]
        input_digest = sha256_text(
            json.dumps(
                {
                    "plan_signature": inputs["plan_signature"],
                    "long_texts": inputs["long_texts"],
                    "target_tokens": inputs["target_tokens"],
                    "expected_target_texts": inputs["expected_target_texts"],
                },
                sort_keys=True,
                ensure_ascii=False,
            )
        )
        input_digests[cfg["name"]] = input_digest
        result["configs"].append(
            {
                "name": cfg["name"],
                "params": {k: v for k, v in cfg.items() if k != "name"},
                "inputs": {
                    "long_texts": inputs["long_texts"],
                    "long_reference": inputs["reference_long"],
                    "target_texts": inputs["target_texts"],
                    "target_tokens": inputs["target_tokens"],
                    "expected_target_texts": inputs["expected_target_texts"],
                },
                "plan": inputs["plan"],
                "plan_signature": inputs["plan_signature"],
                "input_digest": input_digest,
                "strategies": {},
            }
        )
    cfg_by_name = {cfg["name"]: cfg for cfg in result["configs"]}
    raw_cfg_by_name = {cfg["name"]: cfg for cfg in configs}

    strategies_to_run = [strategy] if strategy else ["shared", "split"]
    ipc_dir = _make_ipc_dir()
    try:
        warmup_cfg = configs[0]
        warmup_inputs = prepared[warmup_cfg["name"]]
        if order_mode == "grouped":
            # Legacy grouped order: one real worker session per strategy serves
            # all configs/repeats; shared runs before split.
            for strat in ["shared", "split"]:
                if strat not in strategies_to_run:
                    continue
                session = WorkerSession(strat, str(model_path), minisgl_python, ipc_dir)
                try:
                    session.start()
                    warmup = run_warmup(
                        session, strat, warmup_cfg, warmup_inputs, rounds=2
                    )
                    if not warmup["all_ok"]:
                        raise RuntimeError(f"warmup failed for strategy {strat}: {warmup}")
                    result["warmup"][strat] = warmup
                    for cfg_item in (i for i in schedule if i["strategy"] == strat):
                        cfg = raw_cfg_by_name[cfg_item["config"]]
                        target = cfg_by_name[cfg["name"]]
                        inputs = prepared[cfg["name"]]
                        trial = run_trial(
                            session=session,
                            strategy=strat,
                            config=cfg,
                            plan=inputs["plan"],
                            repeat_idx=cfg_item["repeat"],
                            cfg_idx=cfg_item["config_index"],
                            inputs=inputs,
                            calibration=calibration,
                        )
                        trial["order"] = {
                            "order_mode": order_mode,
                            "order_index": cfg_item["order_index"],
                            "order_block": cfg_item["block"],
                            "order_pattern": cfg_item["pattern"],
                            "position_in_pattern": cfg_item["position_in_pattern"],
                            "config_index": cfg_item["config_index"],
                            "repeat": cfg_item["repeat"],
                            "strategy": strat,
                        }
                        target["strategies"].setdefault(
                            strat,
                            {
                                "input_digest": input_digests[cfg["name"]],
                                "plan_signature": inputs["plan_signature"],
                                "trials": [],
                                "summary": None,
                            },
                        )["trials"].append(trial)
                finally:
                    session.close()
        else:
            # Interleaved order: the two strategies keep their own independent
            # worker sessions (shared: one worker; split: two workers), each
            # warmed up with two discarded rounds, while measured trials are
            # interleaved in balanced ABBA/BAAB order per configuration.  No
            # process state is ever shared between shared and split.
            sessions: dict[str, WorkerSession] = {}
            warming_inputs = prepared[warmup_cfg["name"]]
            try:
                for strat in strategies_to_run:
                    session = WorkerSession(
                        strat, str(model_path), minisgl_python, ipc_dir
                    )
                    sessions[strat] = session
                    session.start()
                    warmup = run_warmup(
                        session, strat, warmup_cfg, warming_inputs, rounds=2
                    )
                    if not warmup["all_ok"]:
                        raise RuntimeError(
                            f"warmup failed for strategy {strat}: {warmup}"
                        )
                    result["warmup"][strat] = warmup
                for cfg_item in schedule:
                    strat = cfg_item["strategy"]
                    cfg = raw_cfg_by_name[cfg_item["config"]]
                    target = cfg_by_name[cfg["name"]]
                    inputs = prepared[cfg["name"]]
                    trial = run_trial(
                        session=sessions[strat],
                        strategy=strat,
                        config=cfg,
                        plan=inputs["plan"],
                        repeat_idx=cfg_item["repeat"],
                        cfg_idx=cfg_item["config_index"],
                        inputs=inputs,
                        calibration=calibration,
                    )
                    trial["order"] = {
                        "order_mode": order_mode,
                        "order_index": cfg_item["order_index"],
                        "order_block": cfg_item["block"],
                        "order_pattern": cfg_item["pattern"],
                        "position_in_pattern": cfg_item["position_in_pattern"],
                        "config_index": cfg_item["config_index"],
                        "repeat": cfg_item["repeat"],
                        "strategy": strat,
                    }
                    target["strategies"].setdefault(
                        strat,
                        {
                            "input_digest": input_digests[cfg["name"]],
                            "plan_signature": inputs["plan_signature"],
                            "trials": [],
                            "summary": None,
                        },
                    )["trials"].append(trial)
            finally:
                for session in sessions.values():
                    session.close()
    finally:
        shutil.rmtree(ipc_dir, ignore_errors=True)

    for cfg in result["configs"]:
        for strat, block in cfg["strategies"].items():
            block["trials"].sort(key=lambda t: int(t["trial"]))
            block["summary"] = summarize_trials(block["trials"])
        if "shared" in cfg["strategies"] and "split" in cfg["strategies"]:
            shared_block = cfg["strategies"]["shared"]
            split_block = cfg["strategies"]["split"]
            shared_payloads = sorted({t["sent_payload_digest"] for t in shared_block["trials"]})
            split_payloads = sorted({t["sent_payload_digest"] for t in split_block["trials"]})
            cfg["input_consistency"] = {
                "plan_signature_equal": shared_block["plan_signature"] == split_block["plan_signature"],
                "input_digest_equal": shared_block["input_digest"] == split_block["input_digest"],
                "sent_payload_digests_equal": shared_payloads == split_payloads,
                "shared_plan_signature": shared_block["plan_signature"],
                "split_plan_signature": split_block["plan_signature"],
                "shared_input_digest": shared_block["input_digest"],
                "split_input_digest": split_block["input_digest"],
                "shared_sent_payload_digests": shared_payloads,
                "split_sent_payload_digests": split_payloads,
            }
            cfg["comparison"] = compare_strategies(
                shared_block["summary"],
                split_block["summary"],
            )
            if all("order" in t for t in shared_block["trials"] + split_block["trials"]):
                cfg["paired_comparison"] = compare_paired_strategies(
                    shared_block["trials"],
                    split_block["trials"],
                )
    result["meta"]["finished_at_utc"] = utc_now()
    write_results(result, out_dir)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=["shared", "split"], default=None,
                        help="Run one strategy for one configuration; omit with --suite.")
    parser.add_argument("--suite", action="store_true",
                        help="Run the built-in 4-config suite for both shared and split.")
    parser.add_argument("--long-inputs", type=int, default=1,
                        help="Number of long TokenizeMsg inputs arriving during the trial.")
    parser.add_argument("--long-tokens", type=int, default=3000,
                        help="Approximate real token count of each long input (50.1 tokens/paragraph).")
    parser.add_argument("--long-paragraphs", type=int, default=None,
                        help="Explicit paragraph count (overrides --long-tokens).")
    parser.add_argument("--target-streams", type=int, default=1,
                        help="Number of target streaming detok streams (1..8).")
    parser.add_argument("--output-tokens", type=int, default=12,
                        help="Detok output tokens per target stream (1..48).")
    parser.add_argument("--repeat", type=int, default=5, help="Repeats per configuration/strategy.")
    parser.add_argument(
        "--order",
        choices=["grouped", "sequential", "interleaved", "abba"],
        default="grouped",
        help=(
            "grouped (legacy per-strategy session, all configs/repeats before the other "
            "strategy) or interleaved/abba (balanced ABBA/BAAB per config, fresh worker "
            "session per trial; requires an even --repeat and both strategies)."
        ),
    )
    parser.add_argument("--out", required=True, help="Output directory for JSON/CSV/env/SHA256SUMS.")
    parser.add_argument("--config-name", default="pilot", help="Name for single-configuration run.")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH, help="Fixed tokenizer snapshot directory.")
    parser.add_argument("--minisgl-python", default=os.environ.get("MINISGL_PYTHON", DEFAULT_MINISGL_PYTHON),
                        help="Path to mini-sglang/python on sys.path.")
    parser.add_argument("--detok-start-ms", type=float, default=2.0,
                        help="First detok tick arrival offset after trial start.")
    parser.add_argument("--detok-interval-ms", type=float, default=4.0,
                        help="Interval between detok ticks (one decode step cadence).")
    parser.add_argument("--long-spacing-ms", type=float, default=1.0,
                        help="Spacing between multiple long input arrivals.")
    parser.add_argument("--encode-repeats", type=int, default=20,
                        help="Calibration repeats for real tokenizer encode timing.")
    parser.add_argument("--detok-repeats", type=int, default=20,
                        help="Calibration repeats for detok batch timing.")
    parser.add_argument("--emit-args-json", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.suite and args.strategy is not None:
        raise SystemExit("choose either --suite or --strategy, not both")
    if not args.suite and args.strategy is None:
        raise SystemExit("either --suite or --strategy shared|split is required")
    if args.repeat <= 0:
        raise SystemExit("--repeat must be positive")
    order_mode = normalize_order_mode(args.order)
    if order_mode == "interleaved":
        if args.strategy is not None or not args.suite:
            raise SystemExit("--order interleaved requires --suite (both strategies, all 4 configs)")
        if args.repeat <= 0 or args.repeat % 2 != 0:
            raise SystemExit("--order interleaved requires a positive even --repeat (e.g. 10)")
    model_path = Path(args.model_path).expanduser()
    minisgl_python = Path(args.minisgl_python).expanduser()
    if args.suite:
        configs = [normalize_config(raw, args) for raw in default_suite_configs()]
    else:
        raw = {
            "name": args.config_name,
            "long_inputs": args.long_inputs,
            "long_tokens": args.long_tokens,
            "target_streams": args.target_streams,
            "output_tokens": args.output_tokens,
        }
        if args.long_paragraphs is not None:
            raw["long_paragraphs"] = args.long_paragraphs
        configs = [normalize_config(raw, args)]
    out_dir = Path(args.out).expanduser()
    args_dict = vars(args).copy()
    # Remove the full model path from args JSON? Keep path; it is not secret on the lab server.
    result = run_benchmark(
        strategy=args.strategy,
        configs=configs,
        model_path=model_path,
        minisgl_python=minisgl_python,
        out_dir=out_dir,
        repeat=args.repeat,
        args_dict=args_dict,
        encode_repeats=args.encode_repeats,
        detok_repeats=args.detok_repeats,
        order_mode=order_mode,
    )
    if args.emit_args_json:
        print(json.dumps(vars(args), ensure_ascii=False))
    print(f"wrote results to {out_dir}")
    for cfg in result["configs"]:
        for strat in ("shared", "split"):
            block = cfg["strategies"].get(strat)
            if block:
                print(f"{cfg['name']} {strat}: ", json.dumps({
                    k: block["summary"][k]["median"]
                    for k in ("first_content_ms", "max_delivery_gap_ms", "total_detok_latency_ms", "total_blocking_ms")
                }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
