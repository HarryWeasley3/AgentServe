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
) -> SlackPlan:
    """Pure decision logic for ``slack_stealing``.

    Absolute times are ``time.perf_counter`` seconds.  ``effective_now`` is the
    earliest instant the next chosen batch could start on the GPU (including
    already-submitted work).  For an active request whose previous decode token
    is still in flight, that in-flight token's estimated host time plus SLO is
    the deadline for the *next* token; this avoids both double-counting one
    in-flight interval and confusing CPU launch latency with GPU execution.
    """
    def base_fields() -> dict[str, Any]:
        return {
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

    effective_now = max(now, inflight_gpu_finish or now)
    deadlines: list[float] = []
    for uid in decode_uids:
        eta = inflight_token_eta.get(int(uid))
        last = last_token_times.get(int(uid))
        base = eta if eta is not None else (last if last is not None else now)
        deadlines.append(base + config.slo_ms / 1000.0)
    earliest = min(deadlines) if deadlines else now + config.slo_ms / 1000.0
    decode_ms, decode_info = cost_model.predict_decode_detail(
        len(decode_uids), int(decode_context_tokens))
    prefill_context = pending_context_tokens(pending_list)
    slack_ms = ((earliest - effective_now) * 1000.0
                - decode_ms - config.margin_ms)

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
    if chosen is None:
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
                "forced": False,
                "slack_ms": round(likely_float(slack_ms), 4),
                "earliest_deadline_rel_ms": round(
                    (earliest - now) * 1000.0, 4),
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
        "forced": bool(forced),
        "slack_ms": round(likely_float(slack_ms), 4),
        "earliest_deadline_rel_ms": round((earliest - now) * 1000.0, 4),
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

    def _p2_has_active_work(self) -> bool:
        return bool(
            getattr(self.prefill_manager, "runnable", False)
            or getattr(self.decode_manager, "runnable", False)
            or self._p2_inflight is not None
        )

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
                    # Never touch the cost table or the timing deque while
                    # the scheduler owns an active batch.  The driver's
                    # episode protocol keeps the next request on the wire
                    # until this controller has acknowledged the command.
                    if not self._p2_has_active_work():
                        # Flush all completed CUDA-event observations from
                        # the previous episode before changing table state.
                        self._p2_poll_timings()
                        if not self._p2_pending_timing:
                            self._p2_apply_control(self._p2_control_data)
                            self._p2_control_data = None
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
        remaining: list[dict[str, Any]] = []
        for item in self._p2_pending_timing:
            try:
                done = bool(item["end"].query())
            except Exception:
                done = False
            if not done:
                remaining.append(item)
                continue
            try:
                actual_ms = float(item["start"].elapsed_time(item["end"]))
            except Exception:
                remaining.append(item)
                continue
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
                model_updated=bool(updated))
        self._p2_pending_timing = remaining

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
        inflight = self._p2_inflight
        inflight_token_eta = dict(getattr(inflight, "token_eta", {})) if inflight else {}
        inflight_gpu_finish = (
            getattr(inflight, "predicted_gpu_finish", None) if inflight else None)
        p1_mode = getattr(self, "p1_mode", "off")
        p1_overlap = bool(getattr(self, "p1_overlap_scheduling", True))
        supports = bool(getattr(self.engine, "supports_hidden_only", False))
        plan = plan_slack(
            now,
            prefill_runnable=prefill_runnable,
            decode_runnable=decode_runnable,
            decode_uids=decode_uids,
            last_token_times=self._p2_last_token_times,
            inflight_token_eta=inflight_token_eta,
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
        previous = self._p2_inflight
        now = time.perf_counter()
        previous_finish = (
            getattr(previous, "predicted_gpu_finish", None) if previous else None)
        gpu_start = max(now, previous_finish if previous_finish is not None else now)
        predicted_finish = gpu_start + predicted_ms / 1000.0
        token_eta = {
            uid: predicted_finish + self.p2_config.handoff_ms / 1000.0
            for uid in token_uids
        }
        torch_module = self._p2_torch
        start_event = None
        end_event = None
        if torch_module is not None:
            start_event = torch_module.cuda.Event(enable_timing=True)
            end_event = torch_module.cuda.Event(enable_timing=True)
            start_event.record(self.engine.stream)
        output = super()._forward(forward_input)
        if end_event is not None:
            end_event.record(self.engine.stream)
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
        self._p2_poll_timings()
        result = super()._process_last_data(last_data)
        emitted_at = time.perf_counter()
        for uid in getattr(batch, "p2_token_uids", ()):
            self._p2_last_token_times[int(uid)] = emitted_at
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
    "context_bucket",
    "config_from_env",
    "expected_prefill_tokens",
    "install",
    "pending_context_tokens",
    "plan_slack",
    "policy_from_env",
    "predict_p1_skip",
]
