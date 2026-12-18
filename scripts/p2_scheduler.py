"""P2/P3 runtime scheduling policies for Mini-SGLang.

The upstream scheduler stays untouched.  ``install()`` builds a subclass with
one of two policies:

- ``round_robin``: the exact PR #197 ``_prefer_decode`` policy.  It is the
  fixed-turn baseline and must not be mixed with the Slack Stealing logic.
- ``slack_stealing``: a time-budget scheduler driven by an ITL SLO, using
  estimated GPU work rather than CPU launch latency.

The module has no torch/minisgl imports at import time so the policy helpers
can be unit-tested on the Windows workstation.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Sequence


POLICY_ENV = "AGENTSERVE_SCHEDULER_POLICY"
POLICY_PREFILL_FIRST = "prefill_first"
POLICY_ROUND_ROBIN = "round_robin"
POLICY_SLACK = "slack_stealing"
POLICIES = (POLICY_PREFILL_FIRST, POLICY_ROUND_ROBIN, POLICY_SLACK)

SLO_ENV = "AGENTSERVE_SLACK_SLO_MS"
MARGIN_ENV = "AGENTSERVE_SLACK_MARGIN_MS"
HEADS_ENV = "AGENTSERVE_SLACK_HANDOFF_MS"
CANDIDATES_ENV = "AGENTSERVE_SLACK_CANDIDATES"
MAX_DECODE_STREAK_ENV = "AGENTSERVE_SLACK_MAX_DECODE_STREAK"
INIT_OVERHEAD_ENV = "AGENTSERVE_SLACK_INIT_PREFILL_OVERHEAD_MS"
INIT_PREFILL_RATE_ENV = "AGENTSERVE_SLACK_INIT_PREFILL_MS_PER_TOKEN"
INIT_DECODE_ENV = "AGENTSERVE_SLACK_INIT_DECODE_MS"
ALPHA_ENV = "AGENTSERVE_SLACK_EWMA_ALPHA"
CALIBRATION_ENV = "AGENTSERVE_SLACK_CALIBRATION"
COST_CONTROL_ENV = "AGENTSERVE_COST_CONTROL"
COST_RETENTION_ENV = "AGENTSERVE_COST_RETENTION"
P3_REPEAT_ENV = "AGENTSERVE_P3_REPEAT_ID"
GPU_CORRECTION_ENV = "AGENTSERVE_SLACK_GPU_CORRECTION"

DEFAULT_CANDIDATES = (64, 128, 256, 512, 1024, 2048)


def policy_from_env(env: dict[str, str] | None = None) -> str:
    source = os.environ if env is None else env
    policy = source.get(POLICY_ENV, POLICY_PREFILL_FIRST).strip().lower()
    if policy not in POLICIES:
        raise ValueError(
            f"未知 {POLICY_ENV}={policy!r}，允许：{', '.join(POLICIES)}")
    return policy


def _env_float(env: dict[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or not str(raw).strip():
        return float(default)
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"{name} 必须是有限数值")
    return value


def _env_int(env: dict[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or not str(raw).strip():
        return int(default)
    value = int(raw)
    if value < 0:
        raise ValueError(f"{name} 必须是非负整数")
    return value


def _env_bool(env: dict[str, str], name: str, default: bool = False) -> bool:
    raw = env.get(name)
    if raw is None or not str(raw).strip():
        return bool(default)
    value = str(raw).strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} 只允许 true/false/1/0/on/off")


def _env_candidates(env: dict[str, str]) -> tuple[int, ...]:
    raw = env.get(CANDIDATES_ENV)
    if raw is None or not str(raw).strip():
        return DEFAULT_CANDIDATES
    values: list[int] = []
    for item in str(raw).split(","):
        item = item.strip()
        if not item:
            continue
        value = int(item)
        if value <= 0:
            raise ValueError(f"{CANDIDATES_ENV} 只允许正整数")
        values.append(value)
    if not values:
        raise ValueError(f"{CANDIDATES_ENV} 不能为空")
    return tuple(sorted(set(values)))


@dataclass(frozen=True)
class PolicyConfig:
    policy: str
    slo_ms: float = 50.0
    margin_ms: float = 5.0
    handoff_ms: float = 2.0
    candidates: tuple[int, ...] = DEFAULT_CANDIDATES
    max_decode_streak: int = 8
    init_prefill_overhead_ms: float = 0.0
    init_prefill_ms_per_token: float = 0.05
    init_decode_ms: float = 15.0
    ewma_alpha: float = 0.2
    calibration_path: str | None = None
    gpu_correction: bool = False

def config_from_env(env: dict[str, str] | None = None) -> PolicyConfig:
    source = os.environ if env is None else env
    return PolicyConfig(
        policy=policy_from_env(source),
        slo_ms=_env_float(source, SLO_ENV, 50.0),
        margin_ms=_env_float(source, MARGIN_ENV, 5.0),
        handoff_ms=_env_float(source, HEADS_ENV, 2.0),
        candidates=_env_candidates(source),
        max_decode_streak=_env_int(source, MAX_DECODE_STREAK_ENV, 8),
        init_prefill_overhead_ms=_env_float(source, INIT_OVERHEAD_ENV, 0.0),
        init_prefill_ms_per_token=_env_float(source, INIT_PREFILL_RATE_ENV, 0.05),
        init_decode_ms=_env_float(source, INIT_DECODE_ENV, 15.0),
        ewma_alpha=_env_float(source, ALPHA_ENV, 0.2),
        calibration_path=(source.get(CALIBRATION_ENV) or None),
        gpu_correction=_env_bool(source, GPU_CORRECTION_ENV, False),
    )


def prefill_bucket(tokens: int) -> int:
    """Round a token count up to a power-of-two bucket (minimum 64)."""
    if tokens <= 0:
        return 0
    return 1 << max(6, (int(tokens) - 1).bit_length())


def context_bucket(tokens: int) -> int:
    """Round a context length up to a power-of-two bucket (0 maps to 0)."""
    if tokens <= 0:
        return 0
    return 1 << (int(tokens) - 1).bit_length()


@dataclass
class CostModel:
    """Small, explainable prefill/decode cost table.

    Values are wall-clock milliseconds.  Prefill is bucketed by token count,
    context length and whether the P1 skip path applies.  Decode is bucketed by
    active batch size and context length.  An unseen context bucket uses the
    nearest observed lower-context entry for the same token/batch bucket (a
    conservative extrapolation) before falling back to the calibration
    formula.  Every accepted observation updates one entry with an EWMA.
    """

    alpha: float = 0.2
    initial_prefill_overhead_ms: float = 0.0
    initial_prefill_ms_per_token: float = 0.05
    initial_decode_ms: float = 15.0
    outlier_factor: float = 8.0
    prefill: dict[tuple[bool, int, int], float] = field(default_factory=dict)
    decode: dict[tuple[int, int], float] = field(default_factory=dict)
    prefill_updates: dict[tuple[bool, int, int], int] = field(
        default_factory=dict)
    decode_updates: dict[tuple[int, int], int] = field(
        default_factory=dict)

    def _lookup_prefill_info(
        self, skip: bool, token_bucket: int, ctx_bucket: int,
    ) -> tuple[float | None, str, int | None, dict[str, Any]]:
        table_entries = len(self.prefill)
        table_updates = sum(self.prefill_updates.values())
        bucket_entries = sum(
            1 for (key_skip, key_tokens, _) in self.prefill
            if key_skip == skip and key_tokens == token_bucket)
        bucket_updates = sum(
            count for (key_skip, key_tokens, _), count
            in self.prefill_updates.items()
            if key_skip == skip and key_tokens == token_bucket)
        exact = self.prefill.get((skip, token_bucket, ctx_bucket))
        if exact is not None:
            key = (skip, token_bucket, ctx_bucket)
            return exact, "exact", ctx_bucket, {
                "table_entries": table_entries,
                "table_updates": table_updates,
                "bucket_entries": bucket_entries,
                "available_history": bucket_updates,
                "entry_updates": int(self.prefill_updates.get(key, 0)),
            }
        best_ctx: int | None = None
        best: float | None = None
        for (key_skip, key_tokens, key_ctx), value in self.prefill.items():
            if key_skip != skip or key_tokens != token_bucket or key_ctx > ctx_bucket:
                continue
            if best_ctx is None or key_ctx > best_ctx:
                best_ctx, best = key_ctx, value
        if best is not None:
            key = (skip, token_bucket, int(best_ctx))
            return best, "borrow_lower_context", int(best_ctx), {
                "table_entries": table_entries,
                "table_updates": table_updates,
                "bucket_entries": bucket_entries,
                "available_history": bucket_updates,
                "entry_updates": int(self.prefill_updates.get(key, 0)),
            }
        return None, "initial", None, {
            "table_entries": table_entries,
            "table_updates": table_updates,
            "bucket_entries": bucket_entries,
            "available_history": bucket_updates,
            "entry_updates": 0,
        }

    def _lookup_decode_info(
        self, batch_size: int, ctx_bucket: int,
    ) -> tuple[float | None, str, int | None, dict[str, Any]]:
        table_entries = len(self.decode)
        table_updates = sum(self.decode_updates.values())
        bucket_entries = sum(
            1 for (key_batch, _) in self.decode if key_batch == batch_size)
        bucket_updates = sum(
            count for (key_batch, _), count in self.decode_updates.items()
            if key_batch == batch_size)
        exact = self.decode.get((batch_size, ctx_bucket))
        if exact is not None:
            key = (batch_size, ctx_bucket)
            return exact, "exact", ctx_bucket, {
                "table_entries": table_entries,
                "table_updates": table_updates,
                "bucket_entries": bucket_entries,
                "available_history": bucket_updates,
                "entry_updates": int(self.decode_updates.get(key, 0)),
            }
        best_ctx: int | None = None
        best: float | None = None
        for (key_batch, key_ctx), value in self.decode.items():
            if key_batch != batch_size or key_ctx > ctx_bucket:
                continue
            if best_ctx is None or key_ctx > best_ctx:
                best_ctx, best = key_ctx, value
        if best is not None:
            key = (batch_size, int(best_ctx))
            return best, "borrow_lower_context", int(best_ctx), {
                "table_entries": table_entries,
                "table_updates": table_updates,
                "bucket_entries": bucket_entries,
                "available_history": bucket_updates,
                "entry_updates": int(self.decode_updates.get(key, 0)),
            }
        return None, "initial", None, {
            "table_entries": table_entries,
            "table_updates": table_updates,
            "bucket_entries": bucket_entries,
            "available_history": bucket_updates,
            "entry_updates": 0,
        }

    def _empty_prediction_info(self) -> dict[str, Any]:
        return {
            "table_entries": len(self.prefill),
            "table_updates": sum(self.prefill_updates.values()),
            "bucket_entries": 0,
            "available_history": 0,
            "entry_updates": 0,
        }

    def predict_prefill_detail(
        self, tokens: int, p1_skip: bool, context_tokens: int = 0,
    ) -> tuple[float, dict[str, Any]]:
        tokens = max(0, int(tokens))
        if tokens == 0:
            return 0.0, {
                "source": "empty", "table_entries": len(self.prefill),
                "table_updates": sum(self.prefill_updates.values()),
                "bucket_entries": 0, "available_history": 0,
                "entry_updates": 0,
            }
        value, source, used_ctx, info = self._lookup_prefill_info(
            bool(p1_skip), prefill_bucket(tokens),
            context_bucket(context_tokens))
        if value is not None:
            return value, {"source": source,
                           "source_context_bucket": used_ctx, **info}
        fallback = self.initial_prefill_overhead_ms + (
            self.initial_prefill_ms_per_token * tokens)
        return fallback, {"source": "initial",
                          "source_context_bucket": None, **info}

    def predict_prefill(
        self, tokens: int, p1_skip: bool, context_tokens: int = 0,
    ) -> float:
        return self.predict_prefill_detail(tokens, p1_skip, context_tokens)[0]

    def predict_decode_detail(
        self, batch_size: int, context_tokens: int = 0,
    ) -> tuple[float, dict[str, Any]]:
        batch_size = max(1, int(batch_size))
        value, source, used_ctx, info = self._lookup_decode_info(
            batch_size, context_bucket(context_tokens))
        if value is not None:
            return value, {"source": source,
                           "source_context_bucket": used_ctx, **info}
        # Conservative until the first observation for this batch size.
        return self.initial_decode_ms * batch_size, {
            "source": "initial", "source_context_bucket": None, **info}

    def predict_decode(self, batch_size: int, context_tokens: int = 0) -> float:
        return self.predict_decode_detail(batch_size, context_tokens)[0]

    def observe_prefill(
        self, tokens: int, p1_skip: bool, ms: float,
        context_tokens: int = 0,
    ) -> bool:
        tokens = int(tokens)
        if tokens <= 0 or not math.isfinite(ms) or ms < 0:
            return False
        skip = bool(p1_skip)
        token_bucket = prefill_bucket(tokens)
        ctx_bucket = context_bucket(context_tokens)
        key = (skip, token_bucket, ctx_bucket)
        old = self.prefill.get(key)
        baseline, _, _, _ = self._lookup_prefill_info(
            skip, token_bucket, ctx_bucket)
        if old is not None:
            baseline = old
        if baseline is None:
            baseline = self.initial_prefill_overhead_ms + (
                self.initial_prefill_ms_per_token * tokens)
        # First-use JIT/compilation can be orders of magnitude above steady
        # state.  Keep the observation in the event log, but do not let it
        # poison the model used for real scheduling decisions.
        if self.outlier_factor > 0 and baseline > 0 and \
                ms > baseline * self.outlier_factor:
            return False
        self.prefill[key] = ms if old is None else (
            self.alpha * ms + (1.0 - self.alpha) * old)
        self.prefill_updates[key] = self.prefill_updates.get(key, 0) + 1
        return True

    def observe_decode(
        self, batch_size: int, ms: float, context_tokens: int = 0,
    ) -> bool:
        batch_size = max(1, int(batch_size))
        if not math.isfinite(ms) or ms < 0:
            return False
        ctx_bucket = context_bucket(context_tokens)
        key = (batch_size, ctx_bucket)
        old = self.decode.get(key)
        baseline, _, _, _ = self._lookup_decode_info(batch_size, ctx_bucket)
        if old is not None:
            baseline = old
        if baseline is None:
            baseline = self.initial_decode_ms * batch_size
        if self.outlier_factor > 0 and baseline > 0 and \
                ms > baseline * self.outlier_factor:
            return False
        self.decode[key] = ms if old is None else (
            self.alpha * ms + (1.0 - self.alpha) * old)
        self.decode_updates[key] = self.decode_updates.get(key, 0) + 1
        return True

    def snapshot(self) -> dict[str, Any]:
        """Deep copy the tables and update counts for later restoration."""
        return {
            "prefill": dict(self.prefill),
            "decode": dict(self.decode),
            "prefill_updates": dict(self.prefill_updates),
            "decode_updates": dict(self.decode_updates),
        }

    def restore(self, snapshot: dict[str, Any], *,
                prefill: bool = True, decode: bool = True) -> None:
        if prefill:
            self.prefill = dict(snapshot.get("prefill") or {})
            self.prefill_updates = dict(
                snapshot.get("prefill_updates") or {})
        if decode:
            self.decode = dict(snapshot.get("decode") or {})
            self.decode_updates = dict(
                snapshot.get("decode_updates") or {})

    def table_sizes(self) -> dict[str, int]:
        return {
            "prefill_entries": len(self.prefill),
            "decode_entries": len(self.decode),
            "prefill_updates": sum(self.prefill_updates.values()),
            "decode_updates": sum(self.decode_updates.values()),
        }

    def describe(self) -> dict[str, Any]:
        """JSON-serializable full table/update snapshot for episode logs."""
        return {
            **self.table_sizes(),
            "prefill_table": [
                {
                    "skip": bool(skip),
                    "token_bucket": int(tokens),
                    "context_bucket": int(ctx),
                    "ms": round(float(value), 4),
                    "updates": int(self.prefill_updates.get(
                        (skip, tokens, ctx), 0)),
                }
                for (skip, tokens, ctx), value in sorted(self.prefill.items())
            ],
            "decode_table": [
                {
                    "batch_size": int(batch),
                    "context_bucket": int(ctx),
                    "ms": round(float(value), 4),
                    "updates": int(self.decode_updates.get(
                        (batch, ctx), 0)),
                }
                for (batch, ctx), value in sorted(self.decode.items())
            ],
        }

    def load_calibration(self, path: str | None) -> None:
        if not path:
            return
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        for skip_key, buckets in (payload.get("prefill") or {}).items():
            skip = str(skip_key).lower() in ("1", "true", "yes")
            for bucket, value in (buckets or {}).items():
                if isinstance(value, dict):
                    for ctx_bucket, ctx_value in value.items():
                        key = (skip, int(bucket), int(ctx_bucket))
                        self.prefill[key] = float(ctx_value)
                else:
                    # Compact legacy format: no context dimension.
                    self.prefill[(skip, int(bucket), 0)] = float(value)
        for batch_size, value in (payload.get("decode") or {}).items():
            if isinstance(value, dict):
                for ctx_bucket, ctx_value in value.items():
                    self.decode[(int(batch_size), int(ctx_bucket))] = float(ctx_value)
            else:
                self.decode[(int(batch_size), 0)] = float(value)


def expected_prefill_tokens(pending_list: Sequence[Any], budget: int) -> int:
    """Approximate the token total a PrefillManager will take from ``budget``.

    This is only a cost-model estimate; the real manager remains authoritative
    and is called exactly once after the decision.  Prefix-cache matching for a
    not-yet-scheduled request is deliberately not performed here because it has
    side effects.
    """
    remaining = max(0, int(budget))
    total = 0
    for pending in pending_list:
        if remaining <= 0:
            break
        chunked = getattr(pending, "chunked_req", None)
        cached = int(getattr(chunked, "cached_len", 0)) if chunked is not None else 0
        remain = max(0, int(pending.input_len) - cached)
        if remain <= 0:
            continue
        take = min(remaining, remain)
        total += take
        remaining -= take
        if take < remain:
            break
    return total


def _pending_first_remaining(pending: Any) -> int | None:
    chunked = getattr(pending, "chunked_req", None)
    cached = int(getattr(chunked, "cached_len", 0)) if chunked is not None else 0
    return max(0, int(pending.input_len) - cached)


def pending_context_tokens(pending_list: Sequence[Any]) -> int:
    """Maximum already-cached prompt context among pending prefill requests."""
    contexts = []
    for pending in pending_list:
        chunked = getattr(pending, "chunked_req", None)
        contexts.append(int(getattr(chunked, "cached_len", 0))
                        if chunked is not None else 0)
    return max(contexts) if contexts else 0


def predict_p1_skip(
    pending_list: Sequence[Any],
    budget: int,
    *,
    p1_mode: str,
    p1_overlap: bool,
    supports_hidden_only: bool,
) -> bool:
    """Predict whether the next prefill budget would be a P1 skipped batch."""
    if p1_mode == "off" or not p1_overlap or not supports_hidden_only:
        return False
    if not pending_list:
        return False
    pending = pending_list[0]
    # A partial chunk consumes the whole budget, so only the head request is in
    # the batch.  If the head finishes, the batch contains a normal Req and P1
    # must fall back for the whole mixed batch.
    if budget < (_pending_first_remaining(pending) or 0):
        params = getattr(pending, "sampling_params", None)
        return bool(getattr(params, "is_greedy", False))
    return False


@dataclass
class SlackPlan:
    decision: str
    chunk_budget: int | None
    reason: str
    forced: bool
    fields: dict[str, Any]


@dataclass
class InflightBatch:
    batch: Any
    predicted_gpu_finish: float
    token_eta: dict[int, float]


@dataclass
class GpuWorkItem:
    """One submitted engine-stream batch and its completion observation."""

    batch_seq: int
    phase: str
    submit_begin_perf: float
    predicted_ms: float
    start_event: Any = None
    end_event: Any = None
    request_uids: tuple[int, ...] = ()
    token_uids: tuple[int, ...] = ()
    predicted_finish_at_submit: float = 0.0
    submit_end_perf: float | None = None
    completion_state: str = "unqueried"
    actual_ms: float | None = None
    completion_observed_perf: float | None = None
    query_errors: int = 0
    last_query_error: str | None = None


class GpuWorkTracker:
    """Track all outstanding GPU batches in submission order.

    The old P2 code only kept ``_p2_inflight`` for the newest batch and used
    its predicted finish.  This tracker keeps the full unfinished suffix and
    remembers the last confirmed completion lower bound.  It is intentionally
    independent of torch: unit tests use fake clocks/events.
    """

    def __init__(self) -> None:
        self.unfinished: list[GpuWorkItem] = []
        self._lower_finish: float | None = None
        self._old_tail_finish: float | None = None
        self._event_ready_last_poll = 0
        self._event_not_ready_last_poll = 0
        self._event_query_error_last_poll = 0
        self._total_completions = 0
        self._total_completed_generations = 0

    def add(
        self,
        *,
        batch_seq: int,
        phase: str,
        submit_begin_perf: float,
        predicted_ms: float,
        start_event: Any = None,
        end_event: Any = None,
        request_uids: Sequence[int] = (),
        token_uids: Sequence[int] = (),
    ) -> GpuWorkItem:
        predicted_finish = (
            submit_begin_perf + predicted_ms / 1000.0
            if self._old_tail_finish is None
            else max(submit_begin_perf, self._old_tail_finish)
            + predicted_ms / 1000.0
        )
        item = GpuWorkItem(
            batch_seq=int(batch_seq),
            phase=str(phase),
            submit_begin_perf=float(submit_begin_perf),
            predicted_ms=float(predicted_ms),
            start_event=start_event,
            end_event=end_event,
            request_uids=tuple(int(uid) for uid in request_uids),
            token_uids=tuple(int(uid) for uid in token_uids),
            predicted_finish_at_submit=predicted_finish,
        )
        self._old_tail_finish = predicted_finish
        self.unfinished.append(item)
        return item

    def set_poll_counts(
        self, *, ready: int, not_ready: int, query_error: int,
    ) -> None:
        self._event_ready_last_poll = int(ready)
        self._event_not_ready_last_poll = int(not_ready)
        self._event_query_error_last_poll = int(query_error)

    def mark_not_ready(self, batch_seq: int, observed_perf: float) -> None:
        item = self._find(batch_seq)
        if item is None:
            return
        item.completion_state = "not_ready"
        item.completion_observed_perf = float(observed_perf)

    def set_submit_end(self, batch_seq: int,
                       submit_end_perf: float | None) -> None:
        item = self._find(batch_seq)
        if item is not None:
            item.submit_end_perf = (
                float(submit_end_perf)
                if submit_end_perf is not None else None)

    def query_errors_for(self, batch_seq: int) -> int:
        item = self._find(batch_seq)
        return int(item.query_errors) if item is not None else 0

    def mark_query_error(
        self, batch_seq: int, error: str, observed_perf: float,
    ) -> None:
        item = self._find(batch_seq)
        if item is None:
            return
        item.completion_state = "query_error"
        item.query_errors += 1
        item.last_query_error = str(error)
        item.completion_observed_perf = float(observed_perf)

    def mark_elapsed_error(
        self, batch_seq: int, error: str, observed_perf: float,
    ) -> None:
        item = self._find(batch_seq)
        if item is None:
            return
        item.completion_state = "elapsed_error"
        item.query_errors += 1
        item.last_query_error = str(error)
        item.completion_observed_perf = float(observed_perf)

    def complete(
        self, batch_seq: int, actual_ms: float, observed_perf: float,
    ) -> bool:
        item = self._find(batch_seq)
        if item is None:
            return False
        item.completion_state = "done"
        item.actual_ms = float(actual_ms)
        item.completion_observed_perf = float(observed_perf)
        self._total_completions += 1
        self._process_completed_prefix()
        return True

    def _find(self, batch_seq: int) -> GpuWorkItem | None:
        for item in self.unfinished:
            if item.batch_seq == int(batch_seq):
                return item
        return None

    def _process_completed_prefix(self) -> None:
        while self.unfinished and self.unfinished[0].completion_state == "done":
            item = self.unfinished[0]
            if item.actual_ms is None:
                break
            self.unfinished.pop(0)
            if self._lower_finish is None:
                base = item.submit_begin_perf
            else:
                base = max(item.submit_begin_perf, self._lower_finish)
            self._lower_finish = base + float(item.actual_ms) / 1000.0
        if not self.unfinished:
            # A new generation starts from a clean anchor.  In particular,
            # a future-looking predicted finish from a completed queue must
            # not be carried into the next submission (the 5385 case).
            self._lower_finish = None
            self._old_tail_finish = None
            self._total_completed_generations += 1

    def has_unfinished(self) -> bool:
        return bool(self.unfinished)

    def snapshot(self, now: float) -> dict[str, Any]:
        unfinished = self.unfinished
        if not unfinished:
            return {
                "inflight_count": 0,
                "oldest_inflight_seq": None,
                "newest_inflight_seq": None,
                "event_ready_last_poll": self._event_ready_last_poll,
                "event_not_ready_last_poll": self._event_not_ready_last_poll,
                "event_query_error_last_poll":
                    self._event_query_error_last_poll,
                "event_not_ready_count": 0,
                "event_query_error_count": 0,
                "raw_predicted_finish": None,
                "corrected_predicted_finish": None,
                "remaining_gpu_old_ms": 0.0,
                "remaining_gpu_corrected_ms": 0.0,
                "remaining_gpu_used_ms": 0.0,
                "overdue_unfinished": False,
                "all_gpu_complete": True,
                "correction_reason": "all_completed_reset",
                "gpu_completion_observed_count": 0,
            }
        old_tail = float(self._old_tail_finish)
        if self._lower_finish is None:
            corrected_tail = old_tail
        else:
            prev = float(self._lower_finish)
            for item in unfinished:
                prev = max(item.submit_begin_perf, prev) \
                    + item.predicted_ms / 1000.0
            corrected_tail = prev
        rem_old = max(0.0, (old_tail - now) * 1000.0)
        rem_corr = max(0.0, (corrected_tail - now) * 1000.0)
        used = max(rem_old, rem_corr)
        tail = unfinished[-1]
        overdue = bool(
            tail.completion_state != "done"
            and old_tail <= now
            and corrected_tail <= now
        )
        not_ready = sum(
            1 for item in unfinished
            if item.completion_state == "not_ready")
        query_errors = sum(
            item.query_errors for item in unfinished)
        if overdue:
            reason = "overdue_unfinished"
        elif query_errors:
            reason = "query_error"
        elif self._lower_finish is None:
            reason = "no_completion_history"
        elif rem_corr > rem_old:
            reason = "completion_history_raises"
        elif rem_old > rem_corr:
            reason = "old_prediction_protects"
        else:
            reason = "equal"
        return {
            "inflight_count": len(unfinished),
            "oldest_inflight_seq": unfinished[0].batch_seq,
            "newest_inflight_seq": tail.batch_seq,
            "event_ready_last_poll": self._event_ready_last_poll,
            "event_not_ready_last_poll": self._event_not_ready_last_poll,
            "event_query_error_last_poll":
                self._event_query_error_last_poll,
            "event_not_ready_count": not_ready,
            "event_query_error_count": query_errors,
            "raw_predicted_finish": old_tail,
            "corrected_predicted_finish": corrected_tail,
            "remaining_gpu_old_ms": rem_old,
            "remaining_gpu_corrected_ms": rem_corr,
            "remaining_gpu_used_ms": used,
            "overdue_unfinished": overdue,
            "all_gpu_complete": False,
            "correction_reason": reason,
            "gpu_completion_observed_count": self._total_completions,
        }


@dataclass
class PendingToken:
    batch_seq: int
    uid: int
    eta_perf: float
    gpu_done: bool = False
    gpu_done_observed_perf: float | None = None


class TokenDeliveryTracker:
    """Track host-visible token delivery independently from GPU completion."""

    def __init__(self) -> None:
        self._tokens: list[PendingToken] = []

    def add(self, batch_seq: int, token_uids: Sequence[int],
            eta_perf: float) -> None:
        for uid in token_uids:
            self._tokens.append(PendingToken(
                batch_seq=int(batch_seq), uid=int(uid),
                eta_perf=float(eta_perf)))

    def mark_gpu_done(self, batch_seq: int, observed_perf: float) -> None:
        for token in self._tokens:
            if token.batch_seq == int(batch_seq):
                token.gpu_done = True
                token.gpu_done_observed_perf = float(observed_perf)

    def remove_batch(self, batch_seq: int) -> None:
        self._tokens = [
            token for token in self._tokens
            if token.batch_seq != int(batch_seq)]

    def latest_eta_by_uid(
        self, now: float, handoff_s: float,
    ) -> tuple[dict[int, float], dict[int, str]]:
        latest: dict[int, PendingToken] = {}
        for token in self._tokens:
            latest[token.uid] = token
        etas: dict[int, float] = {}
        sources: dict[int, str] = {}
        for uid, token in latest.items():
            eta = token.eta_perf
            if token.gpu_done:
                cap = float(now) + float(handoff_s)
                if eta > cap:
                    eta = cap
                    sources[uid] = "gpu_done_capped"
                else:
                    sources[uid] = "gpu_done_eta"
            else:
                sources[uid] = "inflight_eta"
            etas[uid] = eta
        return etas, sources

    def pending_count(self) -> int:
        return len(self._tokens)

    def has_pending(self) -> bool:
        return bool(self._tokens)


def plan_slack(
    now: float,
    *,
    prefill_runnable: bool,
    decode_runnable: bool,
    decode_uids: Sequence[int],
    last_token_times: dict[int, float],
    inflight_token_eta: dict[int, float],
    inflight_gpu_finish: float | None,
    pending_list: Sequence[Any],
    prefill_budget: int,
    config: PolicyConfig,
    cost_model: CostModel,
    decode_streak: int,
    decode_context_tokens: int = 0,
    p1_mode: str,
    p1_overlap: bool,
    supports_hidden_only: bool,
    remaining_gpu_ms: float | None = None,
    overdue_unfinished: bool = False,
    deadline_sources: dict[int, str] | None = None,
    gpu_observations: dict[str, Any] | None = None,
) -> SlackPlan:
    """Pure decision logic for ``slack_stealing``.

    Absolute times are ``time.perf_counter`` seconds.  ``effective_now`` is the
    earliest instant the next chosen batch could start on the GPU (including
    already-submitted work).  For an active request whose previous decode token
    is still in flight, that in-flight token's estimated host time plus SLO is
    the deadline for the *next* token; this avoids both double-counting one
    in-flight interval and confusing CPU launch latency with GPU execution.
    """
    gpu_fields = dict(gpu_observations or {})
    if remaining_gpu_ms is None:
        legacy_finish = (
            inflight_gpu_finish if inflight_gpu_finish is not None else now)
        remaining_ms = max(0.0, (float(legacy_finish) - now) * 1000.0)
    else:
        remaining_ms = max(0.0, float(remaining_gpu_ms))
    effective_now = now + remaining_ms / 1000.0
    deadline_sources = deadline_sources or {}

    def base_fields() -> dict[str, Any]:
        fields = {
            "policy": POLICY_SLACK,
            "slo_ms": config.slo_ms,
            "margin_ms": config.margin_ms,
            "decode_streak": int(decode_streak),
            "max_decode_streak": int(config.max_decode_streak),
            "active_decode": len(decode_uids),
            "pending": len(pending_list),
            "prefill_budget": int(prefill_budget),
            "prefill_context_tokens": int(pending_context_tokens(pending_list)),
            "decode_context_tokens": int(decode_context_tokens),
        }
        fields.update(gpu_fields)
        fields["remaining_gpu_used_ms"] = round(remaining_ms, 4)
        fields["overdue_unfinished"] = bool(overdue_unfinished)
        return fields

    if not decode_runnable:
        if prefill_runnable:
            fields = base_fields()
            fields.update({"decision": "prefill", "reason": "no_decode",
                           "chunk_budget": int(prefill_budget), "forced": False})
            return SlackPlan(
                decision="prefill", chunk_budget=int(prefill_budget),
                reason="no_decode", forced=False, fields=fields)
        fields = base_fields()
        fields.update({"decision": "idle", "reason": "nothing_runnable",
                       "chunk_budget": None, "forced": False})
        return SlackPlan("idle", None, "nothing_runnable", False, fields)

    if not prefill_runnable:
        fields = base_fields()
        fields.update({"decision": "decode", "reason": "no_prefill",
                       "chunk_budget": None, "forced": False})
        return SlackPlan("decode", None, "no_prefill", False, fields)

    deadlines: list[float] = []
    deadline_meta: list[tuple[float, int, str]] = []
    for uid in decode_uids:
        eta = inflight_token_eta.get(int(uid))
        last = last_token_times.get(int(uid))
        if eta is not None:
            base = eta
            source = deadline_sources.get(int(uid), "inflight_token_eta")
        elif last is not None:
            base = last
            source = "last_token_time"
        else:
            base = now
            source = "now"
        deadline = base + config.slo_ms / 1000.0
        deadlines.append(deadline)
        deadline_meta.append((deadline, int(uid), source))
    if deadline_meta:
        earliest, deadline_uid, deadline_source = min(
            deadline_meta, key=lambda row: row[0])
    else:
        earliest = now + config.slo_ms / 1000.0
        deadline_uid = None
        deadline_source = "fallback"
    decode_ms, decode_info = cost_model.predict_decode_detail(
        len(decode_uids), int(decode_context_tokens))
    prefill_context = pending_context_tokens(pending_list)
    slack_ms = ((earliest - now) * 1000.0
                - remaining_ms - decode_ms - config.margin_ms)

    budget_limit = max(0, int(prefill_budget))
    eligible = sorted(c for c in config.candidates if 0 < c <= budget_limit)
    candidate_rows: list[dict[str, Any]] = []
    chosen: dict[str, Any] | None = None
    for candidate in eligible:
        tokens = expected_prefill_tokens(pending_list, candidate)
        if tokens <= 0:
            continue
        skip = predict_p1_skip(
            pending_list, candidate, p1_mode=p1_mode,
            p1_overlap=p1_overlap,
            supports_hidden_only=supports_hidden_only)
        predicted_ms, pred_info = cost_model.predict_prefill_detail(
            tokens, skip, prefill_context)
        row = {
            "budget": int(candidate), "tokens": int(tokens),
            "predicted_skip": bool(skip),
            "predicted_ms": round(likely_float(predicted_ms), 4),
            "prediction_source": pred_info.get("source"),
            "source_context_bucket": pred_info.get("source_context_bucket"),
            "available_history": pred_info.get("available_history"),
            "table_entries": pred_info.get("table_entries"),
            "bucket_entries": pred_info.get("bucket_entries"),
            "entry_updates": pred_info.get("entry_updates"),
        }
        candidate_rows.append(row)
        if predicted_ms <= slack_ms:
            chosen = row
    forced = False
    reason = "slack_fits"
    overdue_guard = False
    if overdue_unfinished:
        chosen = None
        if (config.max_decode_streak > 0
                and decode_streak >= config.max_decode_streak
                and candidate_rows):
            chosen = candidate_rows[0]
            forced = True
            overdue_guard = True
            reason = "starvation_guard"
    if chosen is None:
        if overdue_unfinished:
            fields = base_fields()
            fields.update({
                "decision": "decode",
                "reason": "gpu_overdue_unfinished",
                "chunk_budget": None,
                "selected_chunk": None,
                "forced": False,
                "slack_ms": round(likely_float(slack_ms), 4),
                "earliest_deadline_rel_ms": round(
                    (earliest - now) * 1000.0, 4),
                "deadline_rel_ms": round((earliest - now) * 1000.0, 4),
                "deadline_uid": deadline_uid,
                "deadline_source": deadline_source,
                "effective_now_rel_ms": round(
                    (effective_now - now) * 1000.0, 4),
                "predicted_decode_ms": round(likely_float(decode_ms), 4),
                "predicted_decode_source": decode_info.get("source"),
                "predicted_decode_available_history": decode_info.get(
                    "available_history"),
                "predicted_decode_table_entries": decode_info.get(
                    "table_entries"),
                "predicted_decode_entry_updates": decode_info.get(
                    "entry_updates"),
                "candidates": candidate_rows,
            })
            return SlackPlan(
                "decode", None, "gpu_overdue_unfinished", False, fields)
        if (config.max_decode_streak > 0
                and decode_streak >= config.max_decode_streak
                and candidate_rows):
            chosen = candidate_rows[0]
            forced = True
            reason = "starvation_guard"
        else:
            fields = base_fields()
            fields.update({
                "decision": "decode",
                "reason": "no_slack",
                "chunk_budget": None,
                "selected_chunk": None,
                "forced": False,
                "slack_ms": round(likely_float(slack_ms), 4),
                "earliest_deadline_rel_ms": round(
                    (earliest - now) * 1000.0, 4),
                "deadline_rel_ms": round((earliest - now) * 1000.0, 4),
                "deadline_uid": deadline_uid,
                "deadline_source": deadline_source,
                "effective_now_rel_ms": round(
                    (effective_now - now) * 1000.0, 4),
                "predicted_decode_ms": round(likely_float(decode_ms), 4),
                "predicted_decode_source": decode_info.get("source"),
                "predicted_decode_available_history": decode_info.get(
                    "available_history"),
                "predicted_decode_table_entries": decode_info.get(
                    "table_entries"),
                "predicted_decode_entry_updates": decode_info.get(
                    "entry_updates"),
                "candidates": candidate_rows,
            })
            return SlackPlan("decode", None, "no_slack", False, fields)

    fields = base_fields()
    fields.update({
        "decision": "prefill",
        "reason": reason,
        "chunk_budget": int(chosen["budget"]),
        "selected_chunk": int(chosen["budget"]),
        "forced": bool(forced),
        "overdue_starvation_guard": bool(overdue_guard),
        "slack_ms": round(likely_float(slack_ms), 4),
        "earliest_deadline_rel_ms": round((earliest - now) * 1000.0, 4),
        "deadline_rel_ms": round((earliest - now) * 1000.0, 4),
        "deadline_uid": deadline_uid,
        "deadline_source": deadline_source,
        "effective_now_rel_ms": round((effective_now - now) * 1000.0, 4),
        "predicted_decode_ms": round(likely_float(decode_ms), 4),
        "predicted_decode_source": decode_info.get("source"),
        "predicted_decode_available_history": decode_info.get(
            "available_history"),
        "predicted_decode_table_entries": decode_info.get("table_entries"),
        "predicted_decode_entry_updates": decode_info.get("entry_updates"),
        "candidates": candidate_rows,
        "expected_tokens": int(chosen["tokens"]),
        "predicted_skip": bool(chosen["predicted_skip"]),
        "predicted_prefill_ms": float(chosen["predicted_ms"]),
        "predicted_source": chosen.get("prediction_source"),
        "predicted_source_context_bucket": chosen.get("source_context_bucket"),
        "predicted_available_history": chosen.get("available_history"),
        "predicted_table_entries": chosen.get("table_entries"),
        "predicted_bucket_entries": chosen.get("bucket_entries"),
        "predicted_entry_updates": chosen.get("entry_updates"),
    })
    return SlackPlan(
        "prefill", int(chosen["budget"]), reason, bool(forced), fields)


def likely_float(value: Any) -> float:
    return float(value) if isinstance(value, (int, float)) else 0.0


class RoundRobinMixin:
    """PR #197's exact batch selector, with a record of its turn state."""

    p2_policy_name = POLICY_ROUND_ROBIN

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self._p2_prefer_decode = False
        self.p2_last_decision: dict[str, Any] | None = None

    def _select_next_batch(self) -> Any:
        before = bool(self._p2_prefer_decode)
        started = time.perf_counter()
        if self._p2_prefer_decode and self.decode_manager.runnable:
            batch = self.decode_manager.schedule_next_batch()
        else:
            batch = (
                self.prefill_manager.schedule_next_batch(self.prefill_budget)
                or self.decode_manager.schedule_next_batch()
            )
        if batch is None:
            self.p2_last_decision = {
                "policy": POLICY_ROUND_ROBIN,
                "prefer_decode_before": before,
                "decision": None,
                "policy_ms": round((time.perf_counter() - started) * 1000.0, 4),
            }
            return None
        self._p2_prefer_decode = batch.is_prefill
        self.p2_last_decision = {
            "policy": POLICY_ROUND_ROBIN,
            "prefer_decode_before": before,
            "prefer_decode_after": bool(self._p2_prefer_decode),
            "decision": batch.phase,
            "policy_ms": round((time.perf_counter() - started) * 1000.0, 4),
        }
        return self._prepare_batch(batch)


class SlackStealingMixin:
    """Runtime wrapper for the time-budget scheduler and its timing state."""

    p2_policy_name = POLICY_SLACK
    _p2_torch: Any = None
    _p2_is_chunked: Any = None

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self.p2_config = config_from_env()
        self.p2_last_decision = None
        self._p2_cost_model = CostModel(
            alpha=self.p2_config.ewma_alpha,
            initial_prefill_overhead_ms=self.p2_config.init_prefill_overhead_ms,
            initial_prefill_ms_per_token=self.p2_config.init_prefill_ms_per_token,
            initial_decode_ms=self.p2_config.init_decode_ms,
        )
        self._p2_cost_model.load_calibration(self.p2_config.calibration_path)
        self._p2_last_token_times: dict[int, float] = {}
        self._p2_inflight: Any = None
        self._p2_pending_timing: list[dict[str, Any]] = []
        self._p2_gpu_tracker = GpuWorkTracker()
        self._p2_token_tracker = TokenDeliveryTracker()
        self._p2_decode_streak = 0
        self._p2_batch_seq = 0
        self._p2_repeat_id = os.environ.get(P3_REPEAT_ENV)
        self._p2_retention = (
            os.environ.get(COST_RETENTION_ENV, "none").strip().lower())
        self._p2_control_path = os.environ.get(COST_CONTROL_ENV) or None
        self._p2_control_stat: tuple[int, int] | None = None
        self._p2_control_cmd: int | None = None
        self._p2_control_data: dict[str, Any] | None = None
        self._p2_control_stop = threading.Event()
        self._p2_control_thread: threading.Thread | None = None
        self._p2_control_error: str | None = None
        self._p2_episode_id: int | None = None
        self._p2_baseline: dict[str, Any] | None = None
        self._p2_batch_decisions: dict[int, dict[str, Any]] = {}
        # The control thread is an out-of-band experiment controller.  It
        # must not add a mutex to the normal scheduler hot path: the driver
        # writes a command only after both requests complete and waits for
        # its acknowledgement before the next Episode is submitted.  The
        # controller therefore polls/applies only when no batch, request or
        # pending timing observation is active, and the scheduler entry
        # points remain lock-free.
        self._p2_lock = None

    def _p2_emit(self, event: str, **fields: Any) -> None:
        recorder = getattr(self, "v02_recorder", None)
        if recorder is not None:
            recorder.emit(event, **fields)

    def _p2_get_gpu_tracker(self) -> GpuWorkTracker:
        tracker = getattr(self, "_p2_gpu_tracker", None)
        if tracker is None:
            tracker = GpuWorkTracker()
            self._p2_gpu_tracker = tracker
        return tracker

    def _p2_get_token_tracker(self) -> TokenDeliveryTracker:
        tracker = getattr(self, "_p2_token_tracker", None)
        if tracker is None:
            tracker = TokenDeliveryTracker()
            self._p2_token_tracker = tracker
        return tracker

    def _p2_ensure_control_thread(self) -> None:
        if (not getattr(self, "_p2_control_path", None)
                or getattr(self, "_p2_control_thread", None) is not None):
            return
        thread = threading.Thread(
            target=self._p2_control_loop,
            name="p2-cost-control",
            daemon=True,
        )
        self._p2_control_thread = thread
        thread.start()

    def _p2_has_scheduler_work(self) -> bool:
        token_tracker = getattr(self, "_p2_token_tracker", None)
        return bool(
            getattr(self.prefill_manager, "runnable", False)
            or getattr(self.decode_manager, "runnable", False)
            or self._p2_inflight is not None
            or (token_tracker is not None and token_tracker.has_pending())
        )

    def _p2_has_active_work(self) -> bool:
        gpu_tracker = getattr(self, "_p2_gpu_tracker", None)
        return bool(
            self._p2_has_scheduler_work()
            or (gpu_tracker is not None and gpu_tracker.has_unfinished())
        )

    def _p2_try_apply_control(self) -> bool:
        if self._p2_control_data is None:
            return False
        if self._p2_has_scheduler_work():
            return False
        # The scheduler is idle; polling the remaining completion events is
        # safe and non-blocking.  Do not require the event to have been
        # observed before the last result was processed (tail Event race).
        self._p2_poll_timings()
        if self._p2_pending_timing:
            return False
        if self._p2_get_gpu_tracker().has_unfinished():
            return False
        self._p2_apply_control(self._p2_control_data)
        self._p2_control_data = None
        return True

    def _p2_control_loop(self) -> None:
        path = Path(self._p2_control_path or "")
        while not self._p2_control_stop.is_set():
            try:
                if not self._p2_control_path:
                    return
                try:
                    stat = os.stat(path)
                except FileNotFoundError:
                    self._p2_control_stop.wait(0.01)
                    continue
                signature = (int(stat.st_mtime_ns), int(stat.st_size))
                payload: dict[str, Any] | None = None
                if signature != self._p2_control_stat:
                    text = path.read_text(encoding="utf-8")
                    data = json.loads(text)
                    self._p2_control_stat = signature
                    if int(data.get("cmd", -1)) != self._p2_control_cmd:
                        payload = data
                if payload is not None:
                    self._p2_control_data = payload
                if self._p2_control_data is not None:
                    # Never touch the cost table while the scheduler owns an
                    # active request or an unprocessed CPU result.  When only
                    # a tail GPU Event remains unconfirmed, the scheduler is
                    # idle and this controller may refresh it non-blockingly.
                    # The driver's episode protocol keeps the next request
                    # on the wire until the command is acknowledged.
                    self._p2_try_apply_control()
            except Exception as exc:  # noqa: BLE001
                self._p2_control_error = f"{type(exc).__name__}: {exc}"
                self._p2_emit("p2_cost_control_error",
                              error=self._p2_control_error,
                              repeat_id=self._p2_repeat_id)
                self._p2_control_stop.wait(0.05)
                continue
            self._p2_control_stop.wait(0.005)

    def _p2_apply_control(self, data: dict[str, Any]) -> None:
        cmd = int(data.get("cmd", -1))
        action = str(data.get("action", "unknown"))
        episode_id = data.get("episode_id")
        next_episode_id = data.get("next_episode_id")
        repeat_id = data.get("repeat_id", self._p2_repeat_id)
        restored: list[str] = []
        state: dict[str, Any] | None = None
        after: dict[str, Any] | None = None
        if action == "baseline":
            self._p2_baseline = self._p2_cost_model.snapshot()
            state = self._p2_cost_model.describe()
            after = self._p2_cost_model.table_sizes()
        elif action == "episode_end":
            state = self._p2_cost_model.describe()
            if self._p2_baseline is None:
                restored = []
            elif self._p2_retention == "reset_all":
                self._p2_cost_model.restore(
                    self._p2_baseline, prefill=True, decode=True)
                restored = ["prefill", "decode"]
            elif self._p2_retention == "reset_decode":
                self._p2_cost_model.restore(
                    self._p2_baseline, prefill=False, decode=True)
                restored = ["decode"]
            # retain_all / none deliberately keep the learned tables.
            after = self._p2_cost_model.table_sizes()
        else:
            state = self._p2_cost_model.describe()
            after = self._p2_cost_model.table_sizes()
        self._p2_episode_id = (
            int(next_episode_id) if next_episode_id is not None else None)
        self._p2_control_cmd = cmd
        self._p2_emit(
            "p2_cost_control", cmd=cmd, action=action,
            repeat_id=repeat_id, policy=POLICY_SLACK,
            episode_id=episode_id, next_episode_id=next_episode_id,
            retention=self._p2_retention,
            restored=restored, state=state, after=after,
            baseline_present=self._p2_baseline is not None,
            current_episode_id=self._p2_episode_id,
        )

    def _p2_poll_timings(self) -> None:
        if self._p2_torch is None:
            return
        tracker = self._p2_get_gpu_tracker()
        token_tracker = self._p2_get_token_tracker()
        remaining: list[dict[str, Any]] = []
        ready_count = 0
        not_ready_count = 0
        query_error_count = 0
        for item in self._p2_pending_timing:
            observed = time.perf_counter()
            batch_seq = item.get("batch_seq")
            if batch_seq is None:
                remaining.append(item)
                continue
            batch_seq = int(batch_seq)
            try:
                done = bool(item["end"].query())
            except Exception as exc:
                query_error_count += 1
                tracker.mark_query_error(
                    batch_seq, f"{type(exc).__name__}: {exc}", observed)
                if not item.get("query_error_emitted"):
                    item["query_error_emitted"] = True
                    self._p2_emit(
                        "p2_gpu_query_error", batch_seq=batch_seq,
                        phase=item.get("phase"), stage="query",
                        error=f"{type(exc).__name__}: {exc}",
                        observed_perf=observed,
                        repeat_id=item.get("repeat_id"),
                        episode_id=item.get("episode_id"))
                remaining.append(item)
                continue
            if not done:
                not_ready_count += 1
                tracker.mark_not_ready(batch_seq, observed)
                remaining.append(item)
                continue
            try:
                actual_ms = float(item["start"].elapsed_time(item["end"]))
            except Exception as exc:
                query_error_count += 1
                tracker.mark_elapsed_error(
                    batch_seq, f"{type(exc).__name__}: {exc}", observed)
                if not item.get("elapsed_error_emitted"):
                    item["elapsed_error_emitted"] = True
                    self._p2_emit(
                        "p2_gpu_query_error", batch_seq=batch_seq,
                        phase=item.get("phase"), stage="elapsed_time",
                        error=f"{type(exc).__name__}: {exc}",
                        observed_perf=observed,
                        repeat_id=item.get("repeat_id"),
                        episode_id=item.get("episode_id"))
                remaining.append(item)
                continue
            item_query_errors = tracker.query_errors_for(batch_seq)
            tracker.complete(batch_seq, actual_ms, observed)
            token_tracker.mark_gpu_done(batch_seq, observed)
            ready_count += 1
            predicted_ms = float(item["predicted_ms"])
            if item["phase"] == "prefill":
                updated = self._p2_cost_model.observe_prefill(
                    item["tokens"], item["p1_skip"], actual_ms,
                    item["context_tokens"])
            else:
                updated = self._p2_cost_model.observe_decode(
                    item["batch_size"], actual_ms,
                    item["context_tokens"])
            decision_pred = item.get("decision_predicted_ms")
            decision_error = (
                actual_ms - float(decision_pred)
                if decision_pred is not None else None)
            observed_state = tracker.snapshot(time.perf_counter())
            self._p2_emit(
                "p2_timing", batch_seq=item["batch_seq"],
                repeat_id=item.get("repeat_id"),
                episode_id=item.get("episode_id"),
                policy=POLICY_SLACK,
                request_uids=list(item.get("request_uids") or []),
                phase=item["phase"], tokens=item["tokens"],
                batch_size=item["batch_size"], p1_skip=item["p1_skip"],
                context_tokens=item["context_tokens"],
                predicted_ms=round(predicted_ms, 4),
                actual_ms=round(actual_ms, 4),
                error_ms=round(actual_ms - predicted_ms, 4),
                decision_predicted_ms=(
                    round(float(decision_pred), 4)
                    if decision_pred is not None else None),
                decision_prediction_source=item.get(
                    "decision_prediction_source"),
                decision_available_history=item.get(
                    "decision_available_history"),
                decision_table_entries=item.get(
                    "decision_table_entries"),
                decision_entry_updates=item.get(
                    "decision_entry_updates"),
                decision_error_ms=(
                    round(float(decision_error), 4)
                    if decision_error is not None else None),
                decision_actual=item.get("decision_actual"),
                prediction_source=item.get("prediction_source"),
                prediction_available_history=item.get(
                    "prediction_available_history"),
                prediction_table_entries=item.get(
                    "prediction_table_entries"),
                prediction_bucket_entries=item.get(
                    "prediction_bucket_entries"),
                prediction_entry_updates=item.get(
                    "prediction_entry_updates"),
                prediction_source_context_bucket=item.get(
                    "prediction_source_context_bucket"),
                model_updated=bool(updated),
                event_ready=True,
                completion_observed_perf=observed,
                query_errors=item_query_errors,
                submit_begin_perf=item.get("submit_begin_perf"),
                submit_end_perf=item.get("submit_end_perf"),
                predicted_finish_at_submit=item.get(
                    "predicted_finish_at_submit"),
                legacy_predicted_finish_at_submit=item.get(
                    "legacy_predicted_finish_at_submit"),
                raw_predicted_finish=observed_state.get(
                    "raw_predicted_finish"),
                corrected_predicted_finish=observed_state.get(
                    "corrected_predicted_finish"),
                remaining_gpu_old_ms=observed_state.get(
                    "remaining_gpu_old_ms"),
                remaining_gpu_corrected_ms=observed_state.get(
                    "remaining_gpu_corrected_ms"),
                remaining_gpu_used_ms=observed_state.get(
                    "remaining_gpu_used_ms"),
                overdue_unfinished=observed_state.get(
                    "overdue_unfinished"),
                inflight_count=observed_state.get("inflight_count"),
                correction_reason=observed_state.get("correction_reason"))
        self._p2_pending_timing = remaining
        tracker.set_poll_counts(
            ready=ready_count, not_ready=not_ready_count,
            query_error=query_error_count)

    def _p2_observe_timing(self, item: dict[str, Any]) -> None:
        self._p2_pending_timing.append(item)

    def _select_next_batch(self) -> Any:
        self._p2_ensure_control_thread()
        return self._p2_select_next_batch_impl()

    def _p2_select_next_batch_impl(self) -> Any:
        policy_ms_start = time.perf_counter()
        self._p2_poll_timings()
        now = time.perf_counter()
        prefill_runnable = bool(self.prefill_manager.runnable)
        decode_runnable = bool(self.decode_manager.runnable)
        decode_uids = [int(req.uid) for req in self.decode_manager.running_reqs]
        decode_context = max(
            (int(getattr(req, "device_len", getattr(req, "cached_len", 0)))
             for req in self.decode_manager.running_reqs),
            default=0,
        )
        pending = list(getattr(self.prefill_manager, "pending_list", ()))
        tracker = self._p2_get_gpu_tracker()
        token_tracker = self._p2_get_token_tracker()
        correction = bool(getattr(self.p2_config, "gpu_correction", False))
        gpu_state = tracker.snapshot(now)
        legacy_inflight = self._p2_inflight
        legacy_token_eta = (
            dict(getattr(legacy_inflight, "token_eta", {}))
            if legacy_inflight else {})
        legacy_finish = (
            getattr(legacy_inflight, "predicted_gpu_finish", None)
            if legacy_inflight else None)
        legacy_remaining_ms = max(
            0.0,
            ((legacy_finish if legacy_finish is not None else now) - now)
            * 1000.0)
        if correction:
            inflight_token_eta, deadline_sources = (
                token_tracker.latest_eta_by_uid(
                    now, self.p2_config.handoff_ms / 1000.0))
            plan_inflight_token_eta = inflight_token_eta
            inflight_gpu_finish = None
            remaining_gpu_ms = gpu_state["remaining_gpu_used_ms"]
            plan_overdue = bool(gpu_state["overdue_unfinished"])
        else:
            plan_inflight_token_eta = legacy_token_eta
            deadline_sources = {}
            inflight_gpu_finish = legacy_finish
            remaining_gpu_ms = None
            plan_overdue = False
        gpu_fields = dict(gpu_state)
        gpu_fields.update({
            "decision_now_perf": now,
            "gpu_correction": correction,
            "overdue_unfinished_detected": bool(
                gpu_state["overdue_unfinished"]),
            "legacy_remaining_gpu_ms": legacy_remaining_ms,
            "token_pending_count": token_tracker.pending_count(),
            "remaining_gpu_used_ms": (
                remaining_gpu_ms
                if remaining_gpu_ms is not None
                else legacy_remaining_ms),
        })
        p1_mode = getattr(self, "p1_mode", "off")
        p1_overlap = bool(getattr(self, "p1_overlap_scheduling", True))
        supports = bool(getattr(self.engine, "supports_hidden_only", False))
        plan = plan_slack(
            now,
            prefill_runnable=prefill_runnable,
            decode_runnable=decode_runnable,
            decode_uids=decode_uids,
            last_token_times=self._p2_last_token_times,
            inflight_token_eta=plan_inflight_token_eta,
            inflight_gpu_finish=inflight_gpu_finish,
            pending_list=pending,
            prefill_budget=int(self.prefill_budget),
            config=self.p2_config,
            cost_model=self._p2_cost_model,
            decode_streak=self._p2_decode_streak,
            decode_context_tokens=decode_context,
            p1_mode=p1_mode,
            p1_overlap=p1_overlap,
            supports_hidden_only=supports,
            remaining_gpu_ms=remaining_gpu_ms,
            overdue_unfinished=plan_overdue,
            deadline_sources=deadline_sources,
            gpu_observations=gpu_fields,
        )
        fields = dict(plan.fields)
        batch = None
        actual_decision = plan.decision
        if plan.decision == "prefill":
            batch = self.prefill_manager.schedule_next_batch(plan.chunk_budget)
            if batch is None and decode_runnable:
                batch = self.decode_manager.schedule_next_batch()
                actual_decision = "decode_fallback"
                fields["decision"] = "decode_fallback"
                fields["reason"] = "prefill_schedule_returned_none"
                fields["fallback"] = True
        elif plan.decision == "decode":
            if decode_runnable:
                batch = self.decode_manager.schedule_next_batch()
        if batch is not None:
            self._p2_batch_seq += 1
            batch.p2_batch_seq = self._p2_batch_seq
            fields["batch_seq"] = self._p2_batch_seq
            fields["actual_decision"] = actual_decision
            decisions = getattr(self, "_p2_batch_decisions", None)
            if decisions is None:
                decisions = {}
                self._p2_batch_decisions = decisions
            decision_info: dict[str, Any] = {
                "decision": actual_decision,
                "episode_id": getattr(self, "_p2_episode_id", None),
                "repeat_id": getattr(self, "_p2_repeat_id", None),
                "predicted_ms": None,
                "source": None,
                "available_history": None,
                "table_entries": None,
                "entry_updates": None,
            }
            if actual_decision == "prefill":
                decision_info.update({
                    "predicted_ms": fields.get("predicted_prefill_ms"),
                    "source": fields.get("predicted_source"),
                    "available_history": fields.get(
                        "predicted_available_history"),
                    "table_entries": fields.get("predicted_table_entries"),
                    "entry_updates": fields.get("predicted_entry_updates"),
                })
            elif actual_decision.startswith("decode"):
                decision_info.update({
                    "predicted_ms": fields.get("predicted_decode_ms"),
                    "source": fields.get("predicted_decode_source"),
                    "available_history": fields.get(
                        "predicted_decode_available_history"),
                    "table_entries": fields.get(
                        "predicted_decode_table_entries"),
                    "entry_updates": fields.get(
                        "predicted_decode_entry_updates"),
                })
            decisions[int(self._p2_batch_seq)] = decision_info
            if actual_decision == "prefill":
                self._p2_decode_streak = 0
            elif actual_decision.startswith("decode"):
                if prefill_runnable:
                    self._p2_decode_streak += 1
                else:
                    self._p2_decode_streak = 0
        else:
            fields["actual_decision"] = "idle_or_none"
        fields["repeat_id"] = getattr(self, "_p2_repeat_id", None)
        fields["episode_id"] = getattr(self, "_p2_episode_id", None)
        fields["policy_ms"] = round(
            (time.perf_counter() - policy_ms_start) * 1000.0, 4)
        self.p2_last_decision = fields
        if batch is None:
            return None
        return self._prepare_batch(batch)

    def _forward(self, forward_input: Any) -> Any:
        return self._p2_forward_impl(forward_input)

    def _p2_forward_impl(self, forward_input: Any) -> Any:
        batch = forward_input.batch
        is_prefill = bool(batch.is_prefill)
        p1_skip = bool(getattr(batch, "p1_skip_output", False))
        tokens = (sum(int(req.extend_len) for req in batch.reqs)
                  if is_prefill else 0)
        batch_size = 0 if is_prefill else len(batch.reqs)
        if is_prefill:
            context_tokens = max(
                (int(getattr(req, "cached_len", 0)) for req in batch.reqs),
                default=0,
            )
        else:
            context_tokens = max(
                (int(getattr(req, "device_len", getattr(req, "cached_len", 0)))
                 for req in batch.reqs),
                default=0,
            )
        if p1_skip:
            token_uids: list[int] = []
        elif is_prefill:
            checker = self._p2_is_chunked or (lambda req: False)
            token_uids = [int(req.uid) for req in batch.reqs
                          if not checker(req)]
        else:
            token_uids = [int(req.uid) for req in batch.reqs]
        batch.p2_token_uids = token_uids
        if is_prefill:
            predicted_ms, pred_info = (
                self._p2_cost_model.predict_prefill_detail(
                    tokens, p1_skip, context_tokens))
        else:
            predicted_ms, pred_info = (
                self._p2_cost_model.predict_decode_detail(
                    batch_size, context_tokens))
        tracker = self._p2_get_gpu_tracker()
        token_tracker = self._p2_get_token_tracker()
        correction = bool(getattr(self.p2_config, "gpu_correction", False))
        previous = self._p2_inflight
        legacy_now = time.perf_counter()
        previous_finish = (
            getattr(previous, "predicted_gpu_finish", None) if previous else None)
        legacy_gpu_start = max(
            legacy_now,
            previous_finish if previous_finish is not None else legacy_now)
        legacy_predicted_finish = legacy_gpu_start + predicted_ms / 1000.0
        batch_seq = int(getattr(batch, "p2_batch_seq", -1))
        request_uids = [int(req.uid) for req in batch.reqs]
        torch_module = self._p2_torch
        start_event = None
        end_event = None
        if torch_module is not None:
            start_event = torch_module.cuda.Event(enable_timing=True)
            end_event = torch_module.cuda.Event(enable_timing=True)
        submit_begin = time.perf_counter()
        gpu_item = tracker.add(
            batch_seq=batch_seq,
            phase="prefill" if is_prefill else "decode",
            submit_begin_perf=submit_begin,
            predicted_ms=predicted_ms,
            start_event=start_event,
            end_event=end_event,
            request_uids=request_uids,
            token_uids=token_uids,
        )
        predicted_finish = (
            gpu_item.predicted_finish_at_submit
            if correction else legacy_predicted_finish)
        token_eta = {
            uid: predicted_finish + self.p2_config.handoff_ms / 1000.0
            for uid in token_uids
        }
        token_tracker.add(
            batch_seq, token_uids,
            predicted_finish + self.p2_config.handoff_ms / 1000.0)
        if start_event is not None:
            start_event.record(self.engine.stream)
        output = super()._forward(forward_input)
        if end_event is not None:
            end_event.record(self.engine.stream)
        submit_end = time.perf_counter()
        tracker.set_submit_end(batch_seq, submit_end)
        if end_event is not None:
            batch_seq = getattr(batch, "p2_batch_seq", None)
            decisions = getattr(self, "_p2_batch_decisions", {}) or {}
            decision = (decisions.get(int(batch_seq), {})
                        if batch_seq is not None else {})
            self._p2_observe_timing({
                "batch_seq": batch_seq,
                "repeat_id": getattr(self, "_p2_repeat_id", None),
                "episode_id": getattr(self, "_p2_episode_id", None),
                "request_uids": [int(req.uid) for req in batch.reqs],
                "phase": "prefill" if is_prefill else "decode",
                "tokens": tokens,
                "batch_size": batch_size,
                "p1_skip": p1_skip,
                "context_tokens": context_tokens,
                "predicted_ms": predicted_ms,
                "prediction_source": pred_info.get("source"),
                "prediction_source_context_bucket": pred_info.get(
                    "source_context_bucket"),
                "prediction_available_history": pred_info.get(
                    "available_history"),
                "prediction_table_entries": pred_info.get("table_entries"),
                "prediction_bucket_entries": pred_info.get(
                    "bucket_entries"),
                "prediction_entry_updates": pred_info.get("entry_updates"),
                "decision_actual": decision.get("decision"),
                "decision_predicted_ms": decision.get("predicted_ms"),
                "decision_prediction_source": decision.get("source"),
                "decision_available_history": decision.get(
                    "available_history"),
                "decision_table_entries": decision.get("table_entries"),
                "decision_entry_updates": decision.get("entry_updates"),
                "start": start_event,
                "end": end_event,
                "submit_begin_perf": submit_begin,
                "submit_end_perf": submit_end,
                "predicted_finish_at_submit":
                    gpu_item.predicted_finish_at_submit,
                "legacy_predicted_finish_at_submit":
                    legacy_predicted_finish,
                "gpu_correction": correction,
            })
        self._p2_inflight = InflightBatch(
            batch=batch, predicted_gpu_finish=predicted_finish,
            token_eta=token_eta)
        return output

    def _process_last_data(self, last_data: Any) -> Any:
        return self._p2_process_last_data_impl(last_data)

    def _p2_process_last_data_impl(self, last_data: Any) -> Any:
        if last_data is None:
            return super()._process_last_data(last_data)
        batch = last_data[0].batch
        process_begin = time.perf_counter()
        batch_seq = int(getattr(batch, "p2_batch_seq", -1))
        token_uids = [int(uid) for uid in getattr(batch, "p2_token_uids", ())]
        self._p2_poll_timings()
        result = super()._process_last_data(last_data)
        emitted_at = time.perf_counter()
        for uid in token_uids:
            self._p2_last_token_times[int(uid)] = emitted_at
        token_tracker = self._p2_get_token_tracker()
        token_tracker.remove_batch(batch_seq)
        self._p2_emit(
            "p2_result", batch_seq=batch_seq,
            phase=("prefill" if bool(getattr(batch, "is_prefill", False))
                   else "decode"),
            request_uids=[int(req.uid) for req in batch.reqs],
            token_uids=token_uids,
            p1_skip=bool(getattr(batch, "p1_skip_output", False)),
            process_begin_perf=process_begin,
            process_end_perf=emitted_at,
            token_pending_after=token_tracker.pending_count())
        inflight = self._p2_inflight
        if inflight is not None and getattr(inflight, "batch", None) is batch:
            self._p2_inflight = None
        return result


def install(base: Any, *, policy: str, p1_enabled: bool) -> Any:
    """Return a scheduler class with the requested policy installed."""
    if policy == POLICY_PREFILL_FIRST:
        return base
    if policy == POLICY_ROUND_ROBIN:
        mixin: Any = RoundRobinMixin
    elif policy == POLICY_SLACK:
        mixin = SlackStealingMixin
    else:
        raise ValueError(f"未知调度策略：{policy!r}")

    if p1_enabled:
        class Installed(mixin, base):
            pass
    else:
        class Installed(mixin, base):
            def _schedule_next_batch(self) -> Any:
                return self._select_next_batch()

    Installed.__name__ = f"P2{policy.title().replace('_', '')}Scheduler"
    Installed.p2_policy_name = policy
    if policy == POLICY_SLACK:
        import torch
        from minisgl.scheduler.prefill import ChunkedReq

        def _is_chunked(req: Any) -> bool:
            return isinstance(req, ChunkedReq)

        Installed._p2_torch = torch
        Installed._p2_is_chunked = staticmethod(_is_chunked)
    return Installed


__all__ = [
    "CALIBRATION_ENV",
    "CANDIDATES_ENV",
    "CostModel",
    "DEFAULT_CANDIDATES",
    "GPU_CORRECTION_ENV",
    "GpuWorkItem",
    "GpuWorkTracker",
    "InflightBatch",
    "PolicyConfig",
    "POLICIES",
    "POLICY_ENV",
    "POLICY_PREFILL_FIRST",
    "POLICY_ROUND_ROBIN",
    "POLICY_SLACK",
    "RoundRobinMixin",
    "SlackPlan",
    "SlackStealingMixin",
    "TokenDeliveryTracker",
    "context_bucket",
    "config_from_env",
    "expected_prefill_tokens",
    "install",
    "pending_context_tokens",
    "plan_slack",
    "policy_from_env",
    "predict_p1_skip",
]
