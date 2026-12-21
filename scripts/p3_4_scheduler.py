"""P3.4 Adaptive Round Robin (ARR) and optional decode-priority delivery.

Two independent mechanisms are installed on top of the pinned Mini-SGLang
scheduler without editing upstream:

- ``adaptive_round_robin``: keep the Prefill <-> Decode turn structure and the
  starvation guard, but pick the largest Prefill chunk whose predicted complete
  round-trip wall time fits the remaining SLO budget.
- ``AGENTSERVE_DECODE_PRIORITY=1``: at a Decode -> Prefill transition, deliver
  the previous Decode batch through the original ``_process_last_data`` path
  before submitting the next Prefill.  Other paths keep the original overlap.

The prediction treats a whole round trip (decision -> next token delivery) as
one measured quantity.  CPU launch time and GPU Event time overlap and are
never added together.  Pure helpers have no torch/minisgl imports and can be
unit-tested on Windows.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Any, Sequence

import p2_scheduler

POLICY_ARR = "adaptive_round_robin"
DECODE_PRIORITY_ENV = "AGENTSERVE_DECODE_PRIORITY"
ARR_SLO_ENV = "AGENTSERVE_ARR_SLO_MS"
ARR_MARGIN_ENV = "AGENTSERVE_ARR_MARGIN_MS"
ARR_CANDIDATES_ENV = "AGENTSERVE_ARR_CANDIDATES"
ARR_MAX_DECODE_STREAK_ENV = "AGENTSERVE_ARR_MAX_DECODE_STREAK"
ARR_ALPHA_ENV = "AGENTSERVE_ARR_EWMA_ALPHA"
ARR_INIT_CYCLE_ENV = "AGENTSERVE_ARR_INIT_CYCLE_MS"
ARR_INIT_CYCLE_RATE_ENV = "AGENTSERVE_ARR_INIT_CYCLE_MS_PER_TOKEN"
ARR_INIT_PENDING_ENV = "AGENTSERVE_ARR_INIT_PENDING_MS"
ARR_INIT_PENDING_RATE_ENV = "AGENTSERVE_ARR_INIT_PENDING_MS_PER_TOKEN"
ARR_EXPLORE_ENV = "AGENTSERVE_ARR_EXPLORE_AFTER_TURNS"
ARR_OUTLIER_ENV = "AGENTSERVE_ARR_OUTLIER_FACTOR"
P35_ENV = "AGENTSERVE_P35"
P34_PROFILE_ENV = "AGENTSERVE_P34_PROFILE"


def decode_priority_from_env(env: dict[str, str] | None = None) -> bool:
    """Read the independent decode-priority switch (default off)."""
    source = os.environ if env is None else env
    return p2_scheduler._env_bool(source, DECODE_PRIORITY_ENV, False)


@dataclass(frozen=True)
class ArrConfig:
    slo_ms: float = 50.0
    margin_ms: float = 5.0
    candidates: tuple[int, ...] = p2_scheduler.DEFAULT_CANDIDATES
    max_decode_streak: int = 8
    alpha: float = 0.2
    init_cycle_ms: float = 20.0
    init_cycle_ms_per_token: float = 0.04
    init_pending_ms: float = 10.0
    init_pending_ms_per_token: float = 0.02
    explore_after_turns: int = 8
    outlier_factor: float = 8.0
    p35: bool = False


def config_from_env(env: dict[str, str] | None = None) -> ArrConfig:
    source = os.environ if env is None else env
    values: list[int] = []
    raw_candidates = source.get(ARR_CANDIDATES_ENV)
    if raw_candidates is not None and str(raw_candidates).strip():
        for item in str(raw_candidates).split(","):
            item = item.strip()
            if not item:
                continue
            value = int(item)
            if value <= 0:
                raise ValueError(f"{ARR_CANDIDATES_ENV} 只允许正整数")
            values.append(value)
        if not values:
            raise ValueError(f"{ARR_CANDIDATES_ENV} 不能为空")
    candidates = tuple(sorted(set(values))) if values else p2_scheduler.DEFAULT_CANDIDATES
    slo_ms = p2_scheduler._env_float(source, ARR_SLO_ENV, 50.0)
    margin_ms = p2_scheduler._env_float(source, ARR_MARGIN_ENV, 5.0)
    alpha = p2_scheduler._env_float(source, ARR_ALPHA_ENV, 0.2)
    explore_after_turns = p2_scheduler._env_int(
        source, ARR_EXPLORE_ENV, 8)
    outlier_factor = p2_scheduler._env_float(
        source, ARR_OUTLIER_ENV, 8.0)
    if slo_ms <= 0:
        raise ValueError(f"{ARR_SLO_ENV} 必须为正数")
    if margin_ms < 0:
        raise ValueError(f"{ARR_MARGIN_ENV} 不能为负")
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"{ARR_ALPHA_ENV} 必须在 (0, 1] 内")
    if outlier_factor < 0:
        raise ValueError(f"{ARR_OUTLIER_ENV} 不能为负")
    return ArrConfig(
        slo_ms=slo_ms,
        margin_ms=margin_ms,
        candidates=candidates,
        max_decode_streak=p2_scheduler._env_int(
            source, ARR_MAX_DECODE_STREAK_ENV, 8),
        alpha=alpha,
        init_cycle_ms=p2_scheduler._env_float(source, ARR_INIT_CYCLE_ENV, 20.0),
        init_cycle_ms_per_token=p2_scheduler._env_float(
            source, ARR_INIT_CYCLE_RATE_ENV, 0.04),
        init_pending_ms=p2_scheduler._env_float(
            source, ARR_INIT_PENDING_ENV, 10.0),
        init_pending_ms_per_token=p2_scheduler._env_float(
            source, ARR_INIT_PENDING_RATE_ENV, 0.02),
        explore_after_turns=explore_after_turns,
        outlier_factor=outlier_factor,
        p35=p2_scheduler._env_bool(source, P35_ENV, False),
    )


def validate_decode_priority(policy: str, enabled: bool) -> None:
    """Decode-first delivery is only defined for the two turn-based policies."""
    policy = str(policy).strip().lower()
    if enabled and policy not in (p2_scheduler.POLICY_ROUND_ROBIN, POLICY_ARR):
        raise ValueError(
            f"{DECODE_PRIORITY_ENV}=true 只支持 round_robin 与 "
            f"{POLICY_ARR}，当前策略为 {policy!r}")


class CycleModel:
    """Direct EWMA table for complete round-trip wall time.

    A key describes the Prefill batch that starts the round trip:
    ``(p1_skip, token_bucket, context_bucket)``.  The measured target is the
    wall time from the Prefill decision to delivery of the next token for the
    requests that were decoding when the decision was made.
    """

    def __init__(self, config: ArrConfig) -> None:
        self.config = config
        self.cycle: dict[tuple[bool, int, int], float] = {}
        self.pending: dict[tuple[bool, int, int], float] = {}
        self.cycle_updates: dict[tuple[bool, int, int], int] = {}
        self.pending_updates: dict[tuple[bool, int, int], int] = {}

        # Age in completed samples, separately for pending/cycle and for
        # intermediate/final Prefills. A long decode-only stretch is no sample.
        self._clock: dict[tuple[bool, bool], int] = {}
        self._speed: dict[tuple[bool, bool], float] = {}
        self._stamp: dict[tuple[bool, tuple[bool, int, int]], int] = {}

    @staticmethod
    def key(tokens: int, p1_skip: bool, context_tokens: int) -> tuple[bool, int, int]:
        return (
            bool(p1_skip),
            p2_scheduler.prefill_bucket(int(tokens)),
            p2_scheduler.context_bucket(int(context_tokens)),
        )

    def _lookup(
        self, table: dict[tuple[bool, int, int], float],
        skip: bool, token_bucket: int, ctx_bucket: int,
    ) -> tuple[float | None, str, int | None]:
        value = table.get((skip, token_bucket, ctx_bucket))
        if value is not None:
            return value, "exact", ctx_bucket
        best_ctx: int | None = None
        best: float | None = None
        for (key_skip, key_tokens, key_ctx), candidate in table.items():
            if key_skip != skip or key_tokens != token_bucket or key_ctx > ctx_bucket:
                continue
            if best_ctx is None or key_ctx > best_ctx:
                best_ctx, best = key_ctx, candidate
        if best is not None:
            return best, "borrow_lower_context", int(best_ctx)
        return None, "initial", None

    def predict_detail(
        self, tokens: int, p1_skip: bool, context_tokens: int,
        *, pending: bool = False,
    ) -> tuple[float, dict[str, Any]]:
        key = self.key(tokens, p1_skip, context_tokens)
        table = self.pending if pending else self.cycle
        updates = self.pending_updates if pending else self.cycle_updates
        value, source, used_ctx = self._lookup(
            table, key[0], key[1], key[2])
        prior = self._initial_value(max(0, int(tokens)), pending=pending)
        predicted = prior if value is None else value
        detail = {}
        if self.config.p35:
            pool = (pending, key[0])
            speed = self._speed.get(pool, 1.0)
            age = None
            predicted = prior * speed
            if value is not None:
                source_key = (key[0], key[1], used_ctx)
                age = self._clock[pool] - self._stamp[pending, source_key]
                # After eight other samples the local estimate has half weight.
                predicted += (value - predicted) * 0.5 ** (age / 8)
            detail = {"age": age, "cost_ratio": round(speed, 5)}
        return predicted, {
            **detail,
            "source": source,
            "source_context_bucket": used_ctx,
            "table_entries": len(table),
            "available_history": sum(
                count for count_key, count in updates.items()
                if count_key[0] == key[0] and count_key[1] == key[1]),
            "entry_updates": int(updates.get(key, 0)),
        }

    def _observe(
        self, table: dict[tuple[bool, int, int], float],
        updates: dict[tuple[bool, int, int], int],
        key: tuple[bool, int, int], ms: float, *, pending: bool,
        tokens: int | None = None,
    ) -> tuple[bool, bool, float]:
        if not math.isfinite(ms) or ms < 0:
            return False, False, ms
        old = table.get(key)
        n = int(key[1] if tokens is None else tokens)
        prior = self._initial_value(n, pending=pending)
        baseline = old if old is not None else prior
        if self.config.p35:
            # Smooth even the first sample. A stale key must not resurrect
            # its original value when it finally becomes affordable again.
            baseline, _ = self.predict_detail(n, key[0], key[2], pending=pending)
            old = baseline
        clipped = False
        if self.config.outlier_factor > 0 and baseline > 0:
            cap = baseline * self.config.outlier_factor
            if ms > cap:
                ms = cap
                clipped = True
        table[key] = ms if old is None else (
            self.config.alpha * ms + (1.0 - self.config.alpha) * old)
        if self.config.p35:
            pool = (pending, key[0])
            self._clock[pool] = self._clock.get(pool, 0) + 1
            self._stamp[pending, key] = self._clock[pool]
            if prior > 0:
                # Bound spillover of a single outlier into other token sizes.
                ratio = min(2.0, max(0.5, ms / prior))
                speed = self._speed.get(pool, 1.0)
                self._speed[pool] = speed + self.config.alpha * (ratio - speed)
        updates[key] = updates.get(key, 0) + 1
        return True, clipped, ms

    def _initial_value(self, tokens: int, *, pending: bool) -> float:
        if pending:
            return (self.config.init_pending_ms
                    + self.config.init_pending_ms_per_token * tokens)
        return (self.config.init_cycle_ms
                + self.config.init_cycle_ms_per_token * tokens)

    def observe_cycle(
        self, tokens: int, p1_skip: bool, context_tokens: int, ms: float,
    ) -> tuple[bool, bool, float]:
        key = self.key(tokens, p1_skip, context_tokens)
        return self.observe_cycle_key(key, ms, tokens=tokens)

    def observe_pending(
        self, tokens: int, p1_skip: bool, context_tokens: int, ms: float,
    ) -> tuple[bool, bool, float]:
        key = self.key(tokens, p1_skip, context_tokens)
        return self.observe_pending_key(key, ms, tokens=tokens)

    def observe_cycle_key(
        self, key: tuple[bool, int, int], ms: float,
        *, tokens: int | None = None,
    ) -> tuple[bool, bool, float]:
        return self._observe(
            self.cycle, self.cycle_updates, tuple(key), ms, pending=False,
            tokens=tokens)

    def observe_pending_key(
        self, key: tuple[bool, int, int], ms: float,
        *, tokens: int | None = None,
    ) -> tuple[bool, bool, float]:
        return self._observe(
            self.pending, self.pending_updates, tuple(key), ms, pending=True,
            tokens=tokens)

    def snapshot(self) -> dict[str, Any]:
        return {
            "cycle": {
                f"{skip}:{tokens}:{ctx}": value
                for (skip, tokens, ctx), value in self.cycle.items()
            },
            "pending": {
                f"{skip}:{tokens}:{ctx}": value
                for (skip, tokens, ctx), value in self.pending.items()
            },
        }

    def token_bucket_observed(self, tokens: int, p1_skip: bool) -> bool:
        """Whether any context was ever measured for this token bucket."""
        key = self.key(tokens, p1_skip, 0)
        return any(
            existing[0] == key[0] and existing[1] == key[1]
            for existing in self.cycle
        )


@dataclass
class ArrPlan:
    decision: str
    chunk_budget: int | None
    reason: str
    forced: bool
    fields: dict[str, Any]


def plan_adaptive(
    now: float,
    *,
    prefill_runnable: bool,
    decode_runnable: bool,
    decode_uids: Sequence[int],
    last_token_times: dict[int, float],
    pending_list: Sequence[Any],
    prefill_budget: int,
    config: ArrConfig,
    model: CycleModel,
    must_decode: bool,
    decode_streak: int,
    p1_mode: str,
    p1_overlap: bool,
    supports_hidden_only: bool,
    pending_token_wait: bool = False,
    turns_since_explore: int = 0,
    attempted_buckets: set[tuple[bool, int]] | None = None,
    pending_token_uids: Sequence[int] | None = None,
) -> ArrPlan:
    """Pure ARR decision logic.

    ``must_decode`` enforces the fixed Prefill -> Decode turn.  If a Prefill
    is allowed, the largest candidate whose predicted cycle fits the earliest
    decode-token deadline is chosen.  When no candidate fits, the policy
    continues Decode; a starvation guard eventually forces the smallest
    candidate so a long Prefill cannot be postponed forever.
    """
    base: dict[str, Any] = {
        "policy": POLICY_ARR,
        "slo_ms": config.slo_ms,
        "margin_ms": config.margin_ms,
        "decode_streak": int(decode_streak),
        "max_decode_streak": int(config.max_decode_streak),
        "active_decode": len(decode_uids),
        "pending": len(pending_list),
        "prefill_budget": int(prefill_budget),
        "must_decode": bool(must_decode),
        "pending_token_wait": bool(pending_token_wait),
        "pending_token_uids": sorted(
            int(uid) for uid in (pending_token_uids or ())),
        "prefill_context_tokens": p2_scheduler.pending_context_tokens(pending_list),
        "prefill_runnable": bool(prefill_runnable),
        "decode_runnable": bool(decode_runnable),
        "turns_since_explore": int(turns_since_explore),
        "explore_after_turns": int(config.explore_after_turns),
    }
    attempted = attempted_buckets or set()
    if not decode_runnable:
        if not prefill_runnable:
            return ArrPlan("idle", None, "nothing_runnable", False,
                           {**base, "decision": "idle",
                            "reason": "nothing_runnable",
                            "forced": False, "explore": False})
        return ArrPlan("prefill", int(prefill_budget), "no_decode", False,
                       {**base, "decision": "prefill",
                        "chunk_budget": int(prefill_budget),
                        "reason": "no_decode",
                        "forced": False, "explore": False})
    if not prefill_runnable:
        return ArrPlan("decode", None, "no_prefill", False,
                       {**base, "decision": "decode",
                        "reason": "no_prefill",
                        "forced": False, "explore": False})
    if must_decode:
        return ArrPlan("decode", None, "prefill_turn_complete", False,
                       {**base, "decision": "decode",
                        "reason": "prefill_turn_complete",
                        "forced": False, "explore": False})

    deadlines: list[tuple[float, int]] = []
    for uid in decode_uids:
        last = last_token_times.get(int(uid))
        deadlines.append((
            (float(last) if last is not None else now) + config.slo_ms / 1000.0,
            int(uid),
        ))
    if deadlines:
        earliest, deadline_uid = min(deadlines)
    else:
        earliest, deadline_uid = now + config.slo_ms / 1000.0, None
    slack_ms = (earliest - now) * 1000.0
    prefill_context = p2_scheduler.pending_context_tokens(pending_list)
    pending_set: set[int] = set()
    if pending_token_wait:
        pending_set = {
            int(uid) for uid in (pending_token_uids or ())
            if int(uid) in {int(value) for value in decode_uids}
        }

    budget_limit = max(0, int(prefill_budget))
    eligible = sorted(c for c in config.candidates if 0 < c <= budget_limit)
    rows: list[dict[str, Any]] = []
    chosen: dict[str, Any] | None = None
    unobserved: list[dict[str, Any]] = []
    for candidate in eligible:
        tokens = p2_scheduler.expected_prefill_tokens(pending_list, candidate)
        if tokens <= 0:
            continue
        skip = p2_scheduler.predict_p1_skip(
            pending_list, candidate, p1_mode=p1_mode, p1_overlap=p1_overlap,
            supports_hidden_only=supports_hidden_only)
        cycle_ms, cycle_info = model.predict_detail(
            tokens, skip, prefill_context)
        pending_ms, pending_info = model.predict_detail(
            tokens, skip, prefill_context, pending=True)
        row = {
            "budget": int(candidate),
            "tokens": int(tokens),
            "predicted_skip": bool(skip),
            "predicted_cycle_ms": round(cycle_ms, 4),
            "cycle_source": cycle_info.get("source"),
            "predicted_pending_ms": round(pending_ms, 4),
            "pending_source": pending_info.get("source"),
            "cycle_available_history": cycle_info.get("available_history"),
            "pending_available_history": pending_info.get("available_history"),
            "observed_key": list(model.key(tokens, skip, prefill_context)),
            "attempt_bucket": [bool(skip), p2_scheduler.prefill_bucket(int(tokens))],
            "observed": bool(model.token_bucket_observed(tokens, skip)),
        }
        if config.p35:
            row.update(cycle_age=cycle_info["age"],
                       cycle_cost_ratio=cycle_info["cost_ratio"],
                       pending_age=pending_info["age"],
                       pending_cost_ratio=pending_info["cost_ratio"])
        fits_single = cycle_ms + config.margin_ms <= slack_ms
        fits_current = True
        fits_next = True
        for uid in decode_uids:
            last = last_token_times.get(int(uid))
            slack_u_ms = (
                ((float(last) if last is not None else now)
                 + config.slo_ms / 1000.0 - now) * 1000.0)
            if int(uid) in pending_set:
                # D keeps the original overlap.  The pending token and the
                # next token each have their own deadline; do not also force
                # the next cycle to fit the older, already shrinking slack.
                fits_current &= (
                    pending_ms + config.margin_ms <= slack_u_ms)
                fits_next &= (
                    cycle_ms + config.margin_ms <= pending_ms + config.slo_ms)
            else:
                fits_current &= (
                    cycle_ms + config.margin_ms <= slack_u_ms)
        fits = fits_current and fits_next
        row["fits"] = bool(fits)
        row["fits_single"] = bool(fits_single)
        row["fits_current"] = bool(fits_current)
        row["fits_next"] = bool(fits_next)
        rows.append(row)
        if ((fits or not config.p35) and not row["observed"]
                and tuple(row["attempt_bucket"]) not in attempted):
            unobserved.append(row)
        if fits:
            chosen = row
    explore_due = bool(
        config.explore_after_turns > 0
        and int(turns_since_explore) + 1 >= int(config.explore_after_turns))
    reason = "deadlines_fit"
    forced = False
    explore = False
    if (chosen is None and config.max_decode_streak > 0
            and decode_streak >= config.max_decode_streak and rows):
        chosen = rows[0]
        forced = True
        reason = "starvation_guard"
    if not forced and chosen is not None and explore_due and unobserved:
        if config.p35:
            # The list contains only candidates satisfying all deadlines.
            chosen = unobserved[-1]
            explore = True
        else:
            larger = [row for row in unobserved
                      if int(row["budget"]) > int(chosen["budget"])]
            if larger:
                chosen = larger[0]
                forced = explore = True
        if explore:
            reason = "cold_start_explore"
    if chosen is None:
        no_fit_reason = "no_candidates" if not rows else "no_slack"
        return ArrPlan("decode", None, no_fit_reason, False, {
            **base, "decision": "decode", "slack_ms": round(slack_ms, 4),
            "deadline_uid": deadline_uid, "candidates": rows,
            "reason": no_fit_reason, "forced": False, "explore": False,
            "pending_token_wait": bool(pending_set),
            "evaluated": bool(rows),
            "explore_due": bool(explore_due),
            "unobserved_candidates": len(unobserved),
            "turns_since_explore": int(turns_since_explore),
        })
    return ArrPlan("prefill", int(chosen["budget"]), reason, forced, {
        **base, "decision": "prefill",
        "chunk_budget": int(chosen["budget"]),
        "selected_chunk": int(chosen["budget"]),
        "slack_ms": round(slack_ms, 4),
        "reason": reason,
        "deadline_uid": deadline_uid,
        "candidates": rows,
        "forced": bool(forced),
        "explore": bool(explore),
        "evaluated": bool(rows),
        "explore_due": bool(explore_due),
        "unobserved_candidates": len(unobserved),
        "pending_token_wait": bool(pending_set),
        "turns_since_explore": int(turns_since_explore),
        "expected_tokens": int(chosen["tokens"]),
        "predicted_skip": bool(chosen["predicted_skip"]),
        "predicted_cycle_ms": chosen["predicted_cycle_ms"],
        "predicted_pending_ms": chosen["predicted_pending_ms"],
        "predicted_cycle_source": chosen.get("cycle_source"),
        "cycle_available_history": chosen.get("cycle_available_history"),
        "predicted_pending_source": chosen.get("pending_source"),
        "pending_available_history": chosen.get("pending_available_history"),
        "selected_observed_key": chosen.get("observed_key"),
        "explore_attempted_key": (chosen.get("observed_key")
                                  if explore else None),
        "explore_attempted_bucket": (chosen.get("attempt_bucket")
                                     if explore else None),
    })


def _emit(scheduler: Any, event: str, **fields: Any) -> None:
    recorder = getattr(scheduler, "v02_recorder", None)
    if recorder is not None:
        recorder.emit(event, **fields)


def _ensure_batch_seq(scheduler: Any, batch: Any) -> int:
    value = getattr(batch, "p34_batch_seq", None)
    if value is not None:
        return int(value)
    value = int(getattr(scheduler, "_p34_batch_seq_counter", 0)) + 1
    scheduler._p34_batch_seq_counter = value
    batch.p34_batch_seq = value
    return value


def _is_chunked_req(scheduler: Any, req: Any) -> bool:
    checker = getattr(scheduler, "_p34_is_chunked", None)
    if checker is not None:
        return bool(checker(req))
    return type(req).__name__ == "ChunkedReq"


def _batch_meta(scheduler: Any, batch: Any) -> dict[str, Any]:
    reqs = list(getattr(batch, "reqs", ()) or ())
    is_prefill = bool(getattr(batch, "is_prefill", False))
    p1_skip = bool(getattr(batch, "p1_skip_output", False))
    if p1_skip:
        token_uids: list[int] = []
    elif is_prefill:
        token_uids = [
            int(req.uid) for req in reqs
            if not _is_chunked_req(scheduler, req)]
    else:
        token_uids = [int(req.uid) for req in reqs]
    if is_prefill:
        tokens = sum(int(getattr(req, "extend_len", 0)) for req in reqs)
        context_tokens = max(
            (int(getattr(req, "cached_len", 0)) for req in reqs),
            default=0,
        )
    else:
        tokens = 0
        context_tokens = max(
            (int(getattr(req, "device_len", getattr(req, "cached_len", 0)))
             for req in reqs),
            default=0,
        )
    return {
        "phase": "prefill" if is_prefill else "decode",
        "is_prefill": is_prefill,
        "p1_skip": p1_skip,
        "request_uids": [int(req.uid) for req in reqs],
        "token_uids": token_uids,
        "tokens": int(tokens),
        "batch_size": len(reqs),
        "context_tokens": int(context_tokens),
    }


class P34ObservationMixin:
    """Record CPU forward submission and GPU Event duration separately.

    CUDA Events are only recorded and queried.  Not being ready is a valid
    observation state; this mixin never synchronizes to obtain a duration.
    """

    _p34_torch: Any = None

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self._p34_gpu_pending: list[dict[str, Any]] = []
        self._p34_repeat_id = os.environ.get("AGENTSERVE_P3_REPEAT_ID")
        self._p34_cuda_error: str | None = None

    def _p34_poll_gpu(self) -> None:
        remaining: list[dict[str, Any]] = []
        for item in self._p34_gpu_pending:
            end_event = item["end_event"]
            attempted_at = time.perf_counter()
            item["poll_attempts"] = int(item["poll_attempts"]) + 1
            try:
                ready = bool(end_event.query())
            except Exception as exc:  # noqa: BLE001
                item.update({
                    "query_status": "query_error",
                    "query_error": f"{type(exc).__name__}: {exc}",
                    "poll_observed_perf": attempted_at,
                    "gpu_ms": None,
                })
                self._p34_emit_gpu(item)
                continue
            if not ready:
                item["query_status"] = "not_ready"
                item["poll_observed_perf"] = attempted_at
                remaining.append(item)
                continue
            try:
                gpu_ms = float(item["start_event"].elapsed_time(end_event))
            except Exception as exc:  # noqa: BLE001
                item.update({
                    "query_status": "elapsed_error",
                    "query_error": f"{type(exc).__name__}: {exc}",
                    "poll_observed_perf": attempted_at,
                    "gpu_ms": None,
                })
                self._p34_emit_gpu(item)
                continue
            item.update({
                "query_status": "ready",
                "gpu_ms": round(gpu_ms, 4),
                "poll_observed_perf": attempted_at,
            })
            self._p34_emit_gpu(item)
        self._p34_gpu_pending = remaining

    def _p34_emit_gpu(self, item: dict[str, Any]) -> None:
        payload = {key: value for key, value in item.items()
                   if key not in ("start_event", "end_event")}
        payload["repeat_id"] = self._p34_repeat_id
        _emit(self, "p34_gpu", **payload)

    def _forward(self, forward_input: Any) -> Any:
        batch = forward_input.batch
        batch_seq = _ensure_batch_seq(self, batch)
        meta = _batch_meta(self, batch)
        self._p34_poll_gpu()
        torch_module = getattr(self, "_p34_torch", None)
        start_event = None
        end_event = None
        cuda_error = None
        if torch_module is not None:
            try:
                start_event = torch_module.cuda.Event(enable_timing=True)
                end_event = torch_module.cuda.Event(enable_timing=True)
                start_event.record(self.engine.stream)
            except Exception as exc:  # noqa: BLE001
                start_event = None
                end_event = None
                cuda_error = f"{type(exc).__name__}: {exc}"
        cpu_start = time.perf_counter()
        output = super()._forward(forward_input)
        cpu_end = time.perf_counter()
        if end_event is not None:
            try:
                end_event.record(self.engine.stream)
            except Exception as exc:  # noqa: BLE001
                cuda_error = f"{type(exc).__name__}: {exc}"
                end_event = None
                start_event = None
        item = {
            "batch_seq": int(batch_seq),
            **meta,
            "cpu_start_perf": cpu_start,
            "cpu_end_perf": cpu_end,
            "cpu_ms": round((cpu_end - cpu_start) * 1000.0, 4),
            "forward_returned_perf": time.perf_counter(),
            "poll_attempts": 0,
            "query_status": (
                "no_cuda" if torch_module is None else
                "event_error" if cuda_error is not None else "unqueried"),
            "cuda_error": cuda_error,
            "gpu_ms": None,
            "start_event": start_event,
            "end_event": end_event,
        }
        if end_event is None:
            self._p34_emit_gpu(item)
        else:
            self._p34_gpu_pending.append(item)
            self._p34_poll_gpu()
        return output

    def _process_last_data(self, last_data: Any) -> Any:
        self._p34_poll_gpu()
        result = super()._process_last_data(last_data)
        self._p34_poll_gpu()
        return result

    def shutdown(self) -> Any:
        self._p34_poll_gpu()
        for item in self._p34_gpu_pending:
            item.update({
                "query_status": "not_ready_at_shutdown",
                "gpu_ms": None,
            })
            self._p34_emit_gpu(item)
        self._p34_gpu_pending = []
        return super().shutdown()


class P34ScheduleMixin:
    """Annotate the existing decision with batch identity and timing."""

    def _schedule_next_batch(self) -> Any:
        started = time.perf_counter()
        forward_input = super()._schedule_next_batch()
        ended = time.perf_counter()
        decision = getattr(self, "p2_last_decision", None)
        if forward_input is not None:
            batch = forward_input.batch
            batch_seq = _ensure_batch_seq(self, batch)
            if isinstance(decision, dict):
                decision["batch_seq"] = batch_seq
        if isinstance(decision, dict):
            decision["decision_start_perf"] = started
            decision["decision_end_perf"] = ended
            decision["decision_schedule_ms"] = round(
                (ended - started) * 1000.0, 4)
            eager = getattr(self, "_p34_last_eager", None)
            if eager is not None:
                decision["decode_priority_eager"] = eager
                self._p34_last_eager = None
        return forward_input


class AdaptiveRoundRobinMixin:
    """Runtime state for the ARR policy and its completed-observation model."""

    p2_policy_name = POLICY_ARR
    _p34_is_chunked: Any = None

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self.arr_config = config_from_env()
        self._arr_model = CycleModel(self.arr_config)
        self._arr_decode_priority = bool(getattr(
            self, "_p34_decode_priority", decode_priority_from_env()))
        validate_decode_priority(POLICY_ARR, self._arr_decode_priority)
        self.p2_last_decision: dict[str, Any] | None = None
        self._arr_last_token_times: dict[int, float] = {}
        self._arr_decode_streak = 0
        self._arr_must_decode = False
        self._arr_turns_since_explore = 0
        self._arr_attempted_buckets: set[tuple[bool, int]] = set()
        self._arr_unprocessed: dict[str, Any] | None = None
        self._arr_cycle_waits: list[dict[str, Any]] = []
        self._arr_pending_obs: dict[str, Any] | None = None
        self._arr_decision_inflight: dict[str, Any] | None = None
        self._arr_repeat_id = os.environ.get("AGENTSERVE_P3_REPEAT_ID")
        # Episode boundaries in P3 are defined by the driver's trigger control
        # flow, not by a scheduler-side control message.  Keep the field so
        # events have a stable schema, but leave it unset rather than infer
        # boundaries from uid or batch order.
        self._arr_episode_id: int | None = None

    def _arr_emit(self, event: str, **fields: Any) -> None:
        _emit(self, event, **fields)

    def _arr_pending_decode(
        self, decode_uids: Sequence[int],
    ) -> dict[str, Any] | None:
        record = self._arr_unprocessed
        if record is None or record.get("phase") != "decode":
            return None
        decode_set = {int(uid) for uid in decode_uids}
        uids = [
            int(uid) for uid in record.get("token_uids") or ()
            if int(uid) in decode_set
        ]
        if not uids:
            return None
        return {
            "batch_seq": int(record["batch_seq"]),
            "uids": uids,
        }

    def _select_next_batch(self) -> Any:
        started = time.perf_counter()
        t0 = started
        prefill_runnable = bool(self.prefill_manager.runnable)
        decode_runnable = bool(self.decode_manager.runnable)
        decode_uids = sorted({
            int(req.uid) for req in self.decode_manager.running_reqs
        })
        pending_list = list(
            getattr(self.prefill_manager, "pending_list", ()))
        pending_info = self._arr_pending_decode(decode_uids)
        pending_uids = (
            list(pending_info["uids"])
            if pending_info is not None and not self._arr_decode_priority
            else []
        )
        p1_mode = getattr(self, "p1_mode", "off")
        p1_overlap = bool(getattr(self, "p1_overlap_scheduling", True))
        supports = bool(
            getattr(self.engine, "supports_hidden_only", False))
        plan = plan_adaptive(
            t0,
            prefill_runnable=prefill_runnable,
            decode_runnable=decode_runnable,
            decode_uids=decode_uids,
            last_token_times=self._arr_last_token_times,
            pending_list=pending_list,
            prefill_budget=int(self.prefill_budget),
            config=self.arr_config,
            model=self._arr_model,
            must_decode=self._arr_must_decode,
            decode_streak=self._arr_decode_streak,
            p1_mode=p1_mode,
            p1_overlap=p1_overlap,
            supports_hidden_only=supports,
            pending_token_wait=bool(pending_uids),
            turns_since_explore=self._arr_turns_since_explore,
            attempted_buckets=self._arr_attempted_buckets,
            pending_token_uids=pending_uids,
        )
        fields = dict(plan.fields)
        fields["policy"] = POLICY_ARR
        fields["planned_decision"] = plan.decision
        fields["decode_priority"] = self._arr_decode_priority
        fields["decision_now_perf"] = t0
        fields["pending_decode_batch_seq"] = (
            None if pending_info is None else pending_info["batch_seq"])
        fields["pending_decode_uids"] = sorted(pending_uids)
        fields["decode_streak_before"] = int(self._arr_decode_streak)
        fields["must_decode_before"] = bool(self._arr_must_decode)
        fields["turns_since_explore_before"] = int(
            self._arr_turns_since_explore)
        eager_info = getattr(self, "_p34_last_eager", None)
        if eager_info is not None:
            fields["decode_priority_eager"] = eager_info
            self._p34_last_eager = None

        batch = None
        actual = plan.decision
        if plan.decision == "prefill":
            batch = self.prefill_manager.schedule_next_batch(
                int(plan.chunk_budget))
            if batch is not None:
                actual = "prefill"
            elif decode_runnable:
                batch = self.decode_manager.schedule_next_batch()
                if batch is not None:
                    actual = "decode_fallback"
                    fields["decision"] = "decode_fallback"
                    fields["reason"] = "prefill_schedule_returned_none"
                    fields["fallback"] = True
                else:
                    actual = "idle_or_none"
            else:
                actual = "idle_or_none"
        elif plan.decision == "decode":
            if decode_runnable:
                batch = self.decode_manager.schedule_next_batch()
                actual = "decode" if batch is not None else "idle_or_none"
            else:
                actual = "idle_or_none"
        else:
            actual = "idle_or_none"

        batch_seq = None
        if batch is not None:
            batch_seq = _ensure_batch_seq(self, batch)
            fields["batch_seq"] = batch_seq
        else:
            fields["batch_seq"] = None
        fields["actual_decision"] = actual
        fields["repeat_id"] = self._arr_repeat_id
        fields["episode_id"] = self._arr_episode_id

        if actual == "prefill":
            self._arr_decode_streak = 0
            self._arr_must_decode = bool(decode_runnable)
        elif actual.startswith("decode"):
            self._arr_must_decode = False
            if prefill_runnable:
                self._arr_decode_streak += 1
            else:
                self._arr_decode_streak = 0
        if bool(fields.get("evaluated")):
            self._arr_turns_since_explore += 1
        if bool(fields.get("explore")) and actual == "prefill":
            bucket = fields.get("explore_attempted_bucket")
            if bucket is not None:
                self._arr_attempted_buckets.add(
                    (bool(bucket[0]), int(bucket[1])))
        if bool(fields.get("explore")) and actual == "prefill":
            self._arr_turns_since_explore = 0
        fields["decode_streak_after"] = int(self._arr_decode_streak)
        fields["must_decode_after"] = bool(self._arr_must_decode)
        fields["turns_since_explore_after"] = int(
            self._arr_turns_since_explore)

        self._arr_decision_inflight = None
        if (actual == "prefill" and plan.decision == "prefill"
                and bool(fields.get("evaluated"))):
            self._arr_decision_inflight = {
                "t0": t0,
                "decode_uids": list(decode_uids),
                "decision_fields": dict(fields),
            }

        if (not self._arr_decode_priority
                and prefill_runnable and decode_runnable
                and not bool(plan.fields.get("must_decode"))
                and pending_info is not None):
            if self._arr_pending_obs is not None:
                self._arr_invalidate_pending_observation(
                    "pending_observation_replaced")
            predicted_pending = (
                fields.get("predicted_pending_ms")
                if plan.decision == "prefill" else None)
            self._arr_pending_obs = {
                "t0": t0,
                "pending_batch_seq": int(pending_info["batch_seq"]),
                "pending_uids": list(pending_info["uids"]),
                "planned_decision": plan.decision,
                "actual_decision": actual,
                "predicted_pending_ms": predicted_pending,
                "predicted_cycle_ms": (
                    fields.get("predicted_cycle_ms")
                    if plan.decision == "prefill" else None),
                "predicted_pending_source": fields.get(
                    "predicted_pending_source"),
                "predicted_cycle_source": fields.get(
                    "predicted_cycle_source"),
                "predicted_skip": fields.get("predicted_skip"),
                "expected_tokens": fields.get("expected_tokens"),
                "predicted_context_tokens": fields.get(
                    "prefill_context_tokens"),
                "slack_ms": fields.get("slack_ms"),
                "deadline_uid": fields.get("deadline_uid"),
                "reason": fields.get("reason"),
                "actual_prefill": None,
                "prefill_executed": False,
            }

        if batch is None and self._arr_cycle_waits:
            self._arr_invalidate_cycle_waits(
                "no_next_batch", target_unset_only=True)

        fields["policy_ms"] = round(
            (time.perf_counter() - started) * 1000.0, 4)
        self.p2_last_decision = fields
        if batch is None:
            return None
        return self._prepare_batch(batch)

    def _forward(self, forward_input: Any) -> Any:
        batch = forward_input.batch
        batch_seq = _ensure_batch_seq(self, batch)
        # Capture extend_len/context before engine.forward_batch calls
        # req.complete_one(), which advances cached_len/device_len.
        meta = _batch_meta(self, batch)
        output = super()._forward(forward_input)
        record = {
            "batch_seq": int(batch_seq),
            **meta,
            "forward_returned_perf": time.perf_counter(),
        }
        self._arr_unprocessed = record
        decision = self._arr_decision_inflight
        self._arr_decision_inflight = None
        if bool(meta["is_prefill"]):
            self._arr_invalidate_cycle_waits(
                "prefill_before_target_decode", target_unset_only=True)
            actual_prefill = {**meta, "batch_seq": int(batch_seq)}
            if decision is not None:
                fields = decision["decision_fields"]
                self._arr_cycle_waits.append({
                    "t0": decision["t0"],
                    "prefill_batch_seq": int(batch_seq),
                    "target_batch_seq": None,
                    "decode_uids": list(decision["decode_uids"]),
                    "predicted_cycle_ms": fields.get("predicted_cycle_ms"),
                    "predicted_pending_ms": fields.get(
                        "predicted_pending_ms"),
                    "predicted_cycle_source": fields.get(
                        "predicted_cycle_source"),
                    "predicted_pending_source": fields.get(
                        "predicted_pending_source"),
                    "predicted_skip": fields.get("predicted_skip"),
                    "expected_tokens": fields.get("expected_tokens"),
                    "predicted_context_tokens": fields.get(
                        "prefill_context_tokens"),
                    "selected_key": fields.get("selected_observed_key"),
                    "reason": fields.get("reason"),
                    "forced": fields.get("forced"),
                    "explore": fields.get("explore"),
                    "slack_ms": fields.get("slack_ms"),
                    "deadline_uid": fields.get("deadline_uid"),
                    "pending_token_wait": fields.get(
                        "pending_token_wait"),
                    "actual_prefill": dict(actual_prefill),
                })
            pending_obs = self._arr_pending_obs
            if pending_obs is not None:
                pending_obs["actual_prefill"] = dict(actual_prefill)
                pending_obs["prefill_executed"] = True
        else:
            for wait in self._arr_cycle_waits:
                if wait.get("target_batch_seq") is None:
                    wait["target_batch_seq"] = int(batch_seq)
                    wait["target_forward_returned_perf"] = (
                        record["forward_returned_perf"])
        return output

    def _process_last_data(self, last_data: Any) -> Any:
        if last_data is None:
            return super()._process_last_data(last_data)
        batch = last_data[0].batch
        batch_seq = int(getattr(batch, "p34_batch_seq", -1))
        meta = _batch_meta(self, batch)
        result = super()._process_last_data(last_data)
        delivered = time.perf_counter()
        for uid in meta["token_uids"]:
            self._arr_last_token_times[int(uid)] = delivered
        if (self._arr_unprocessed is not None
                and int(self._arr_unprocessed.get("batch_seq", -1))
                == batch_seq):
            self._arr_unprocessed = None
        remaining: list[dict[str, Any]] = []
        for wait in self._arr_cycle_waits:
            if wait.get("target_batch_seq") == batch_seq:
                self._arr_finish_cycle(wait, meta, delivered)
            else:
                remaining.append(wait)
        self._arr_cycle_waits = remaining
        pending_obs = self._arr_pending_obs
        if (pending_obs is not None
                and int(pending_obs.get("pending_batch_seq", -1))
                == batch_seq):
            self._arr_finish_pending(pending_obs, meta, delivered)
            self._arr_pending_obs = None
        return result

    def _arr_finish_cycle(
        self, wait: dict[str, Any], meta: dict[str, Any],
        delivered: float,
    ) -> None:
        actual_ms = max(0.0, (delivered - float(wait["t0"])) * 1000.0)
        target = {int(uid) for uid in wait.get("decode_uids") or ()}
        delivered_uids = sorted(
            target & {int(uid) for uid in meta["token_uids"]})
        pred = wait.get("predicted_cycle_ms")
        prefill = wait.get("actual_prefill") or {}
        updated = False
        clipped = False
        clipped_value = None
        if delivered_uids and prefill:
            updated, clipped, clipped_value = self._arr_model.observe_cycle(
                int(prefill.get("tokens", 0)),
                bool(prefill.get("p1_skip", False)),
                int(prefill.get("context_tokens", 0)),
                actual_ms,
            )
        fields = {
            "policy": POLICY_ARR,
            "valid": bool(delivered_uids),
            "reason": wait.get("reason"),
            "decision_perf": wait.get("t0"),
            "delivery_perf": delivered,
            "actual_ms": round(actual_ms, 4),
            "predicted_ms": (
                round(float(pred), 4) if isinstance(pred, (int, float))
                else None),
            "error_ms": (
                round(actual_ms - float(pred), 4)
                if isinstance(pred, (int, float)) else None),
            "active_decode_uids": sorted(target),
            "delivered_uids": delivered_uids,
            "prefill_batch_seq": wait.get("prefill_batch_seq"),
            "target_batch_seq": wait.get("target_batch_seq"),
            "actual_tokens": int(prefill.get("tokens", 0)),
            "actual_p1_skip": bool(prefill.get("p1_skip", False)),
            "actual_context_tokens": int(
                prefill.get("context_tokens", 0)),
            "actual_key": list(self._arr_model.key(
                int(prefill.get("tokens", 0)),
                bool(prefill.get("p1_skip", False)),
                int(prefill.get("context_tokens", 0)))),
            "predicted_expected_tokens": wait.get("expected_tokens"),
            "predicted_skip": wait.get("predicted_skip"),
            "predicted_context_tokens": wait.get(
                "predicted_context_tokens"),
            "predicted_key": wait.get("selected_key"),
            "predicted_source": wait.get("predicted_cycle_source"),
            "predicted_pending_ms": wait.get("predicted_pending_ms"),
            "predicted_pending_source": wait.get(
                "predicted_pending_source"),
            "forced": wait.get("forced"),
            "explore": wait.get("explore"),
            "slack_ms": wait.get("slack_ms"),
            "deadline_uid": wait.get("deadline_uid"),
            "pending_token_wait": wait.get("pending_token_wait"),
            "model_updated": bool(updated),
            "outlier_clipped": bool(clipped),
            "clipped_ms": (
                round(float(clipped_value), 4)
                if clipped_value is not None else None),
            "repeat_id": self._arr_repeat_id,
            "episode_id": self._arr_episode_id,
        }
        self._arr_emit("arr_cycle_observation", **fields)

    def _arr_finish_pending(
        self, obs: dict[str, Any], meta: dict[str, Any],
        delivered: float,
    ) -> None:
        actual_ms = max(0.0, (delivered - float(obs["t0"])) * 1000.0)
        targets = {int(uid) for uid in obs.get("pending_uids") or ()}
        delivered_uids = sorted(
            targets & {int(uid) for uid in meta["token_uids"]})
        pred = obs.get("predicted_pending_ms")
        prefill = obs.get("actual_prefill")
        updated = False
        clipped = False
        clipped_value = None
        if (pred is not None and prefill and delivered_uids
                and bool(obs.get("prefill_executed"))):
            updated, clipped, clipped_value = self._arr_model.observe_pending(
                int(prefill.get("tokens", 0)),
                bool(prefill.get("p1_skip", False)),
                int(prefill.get("context_tokens", 0)),
                actual_ms,
            )
        fields = {
            "policy": POLICY_ARR,
            "valid": bool(delivered_uids),
            "reason": obs.get("reason"),
            "planned_decision": obs.get("planned_decision"),
            "actual_decision": obs.get("actual_decision"),
            "prefill_executed": bool(obs.get("prefill_executed")),
            "decision_perf": obs.get("t0"),
            "delivery_perf": delivered,
            "actual_ms": round(actual_ms, 4),
            "predicted_ms": (
                round(float(pred), 4) if isinstance(pred, (int, float))
                else None),
            "error_ms": (
                round(actual_ms - float(pred), 4)
                if isinstance(pred, (int, float)) else None),
            "pending_batch_seq": obs.get("pending_batch_seq"),
            "pending_uids": sorted(targets),
            "delivered_uids": delivered_uids,
            "predicted_cycle_ms": obs.get("predicted_cycle_ms"),
            "predicted_skip": obs.get("predicted_skip"),
            "predicted_context_tokens": obs.get(
                "predicted_context_tokens"),
            "predicted_pending_source": obs.get(
                "predicted_pending_source"),
            "predicted_cycle_source": obs.get(
                "predicted_cycle_source"),
            "expected_tokens": obs.get("expected_tokens"),
            "actual_tokens": (
                int(prefill.get("tokens", 0)) if prefill else None),
            "actual_p1_skip": (
                bool(prefill.get("p1_skip", False)) if prefill else None),
            "actual_context_tokens": (
                int(prefill.get("context_tokens", 0)) if prefill else None),
            "actual_prefill_batch_seq": (
                prefill.get("batch_seq") if prefill else None),
            "slack_ms": obs.get("slack_ms"),
            "deadline_uid": obs.get("deadline_uid"),
            "model_updated": bool(updated),
            "outlier_clipped": bool(clipped),
            "clipped_ms": (
                round(float(clipped_value), 4)
                if clipped_value is not None else None),
            "repeat_id": self._arr_repeat_id,
            "episode_id": self._arr_episode_id,
        }
        self._arr_emit("arr_pending_observation", **fields)

    def _arr_invalidate_cycle_waits(
        self, reason: str, *, target_unset_only: bool = False,
    ) -> None:
        kept: list[dict[str, Any]] = []
        for wait in self._arr_cycle_waits:
            unset = wait.get("target_batch_seq") is None
            if not unset and target_unset_only:
                kept.append(wait)
                continue
            self._arr_emit(
                "arr_cycle_observation",
                policy=POLICY_ARR,
                valid=False,
                invalid_reason=reason,
                reason=wait.get("reason"),
                decision_perf=wait.get("t0"),
                delivery_perf=None,
                actual_ms=None,
                predicted_ms=wait.get("predicted_cycle_ms"),
                error_ms=None,
                active_decode_uids=sorted(wait.get("decode_uids") or ()),
                delivered_uids=[],
                prefill_batch_seq=wait.get("prefill_batch_seq"),
                target_batch_seq=wait.get("target_batch_seq"),
                actual_tokens=(
                    (wait.get("actual_prefill") or {}).get("tokens")),
                actual_p1_skip=(
                    (wait.get("actual_prefill") or {}).get("p1_skip")),
                actual_context_tokens=(
                    (wait.get("actual_prefill") or {}).get(
                        "context_tokens")),
                model_updated=False,
                repeat_id=self._arr_repeat_id,
                episode_id=self._arr_episode_id,
            )
        self._arr_cycle_waits = kept

    def _arr_invalidate_pending_observation(self, reason: str) -> None:
        obs = self._arr_pending_obs
        if obs is None:
            return
        self._arr_pending_obs = None
        self._arr_emit(
            "arr_pending_observation",
            policy=POLICY_ARR,
            valid=False,
            invalid_reason=reason,
            planned_decision=obs.get("planned_decision"),
            pending_batch_seq=obs.get("pending_batch_seq"),
            pending_uids=sorted(obs.get("pending_uids") or ()),
            delivered_uids=[],
            decision_perf=obs.get("t0"),
            delivery_perf=None,
            actual_ms=None,
            predicted_ms=obs.get("predicted_pending_ms"),
            error_ms=None,
            model_updated=False,
            repeat_id=self._arr_repeat_id,
            episode_id=self._arr_episode_id,
        )

    def shutdown(self) -> Any:
        self._arr_invalidate_cycle_waits("shutdown")
        self._arr_invalidate_pending_observation("shutdown")
        return super().shutdown()


class DecodePriorityMixin:
    """Deliver the previous Decode batch before submitting a permitted Prefill."""

    def _p34_turn_allows_prefill(self) -> bool:
        if getattr(self, "p3_4_policy", None) == POLICY_ARR:
            return not bool(getattr(self, "_arr_must_decode", True))
        return not bool(getattr(self, "_p2_prefer_decode", True))

    def _p34_should_eager(self, last_data: Any) -> bool:
        if last_data is None:
            return False
        batch = last_data[0].batch
        if bool(getattr(batch, "is_prefill", False)):
            return False
        if getattr(batch, "p35_closes_prefill", None) is not None:
            return True
        if not bool(self.prefill_manager.runnable):
            return False
        if not bool(self.decode_manager.runnable):
            return False
        return self._p34_turn_allows_prefill()

    def overlap_loop(self, last_data: Any) -> Any:
        blocking = not (
            last_data is not None
            or self.prefill_manager.runnable
            or self.decode_manager.runnable
        )
        for msg in self.receive_msg(blocking=blocking):
            self._process_one_msg(msg)
        if self._p34_should_eager(last_data):
            batch = last_data[0].batch
            meta = _batch_meta(self, batch)
            started = time.perf_counter()
            result = self._process_last_data(last_data)
            ended = time.perf_counter()
            info = {
                "policy": getattr(self, "p3_4_policy", None),
                "batch_seq": int(getattr(batch, "p34_batch_seq", -1)),
                "phase": "decode",
                "closes_prefill_seq": getattr(batch, "p35_closes_prefill", None),
                "request_uids": meta["request_uids"],
                "token_uids": meta["token_uids"],
                "start_perf": started,
                "end_perf": ended,
                "duration_ms": round((ended - started) * 1000.0, 4),
                "prefill_runnable": bool(self.prefill_manager.runnable),
                "decode_runnable": bool(self.decode_manager.runnable),
                "repeat_id": os.environ.get("AGENTSERVE_P3_REPEAT_ID"),
            }
            self._p34_last_eager = info
            _emit(self, "decode_priority_eager", **info)
            last_data = None
        # Carry protection on the actual batches, never a sticky queue flag.
        # Cancellation, a failed selection or an unrelated Decode cannot
        # transfer the previous turn's protection to a later request.
        competing = ()
        if (getattr(self, "_p35", False) and self.prefill_manager.runnable
                and self.decode_manager.runnable):
            competing = tuple(int(r.uid) for r in self.decode_manager.running_reqs)
        forward_input = self._schedule_next_batch()
        ongoing = None
        if forward_input is not None:
            batch = forward_input.batch
            if getattr(self, "_p35", False):
                if batch.is_prefill and competing:
                    batch.p35_competing = competing
                elif not batch.is_prefill and last_data is not None:
                    previous = last_data[0].batch
                    waiting = getattr(previous, "p35_competing", ())
                    if waiting and any(int(r.uid) in waiting for r in batch.reqs):
                        batch.p35_closes_prefill = previous.p34_batch_seq
            with self.engine_stream_ctx:
                self.engine.stream.wait_stream(self.stream)
                ongoing = (forward_input, self._forward(forward_input))
        self._process_last_data(last_data)
        return ongoing


def _profile_from_env() -> bool:
    return p2_scheduler._env_bool(
        dict(os.environ), P34_PROFILE_ENV, False)


def install(
    base: Any, *, policy: str, p1_enabled: bool,
    decode_priority: bool | None = None,
    profile: bool | None = None,
) -> Any:
    """Install ARR, decode-priority Overlap, and/or p34 GPU observation.

    ``round_robin`` is expected to arrive with P2's RoundRobinMixin already
    installed; this function only adds the independent delivery switch and
    observation.  ``adaptive_round_robin`` is installed here and does not use
    the P2 policy registry.
    """
    policy = str(policy).strip().lower()
    if decode_priority is None:
        decode_priority = decode_priority_from_env()
    decode_priority = bool(decode_priority)
    if profile is None:
        profile = _profile_from_env()
    profile = bool(profile)
    validate_decode_priority(policy, decode_priority)
    if policy not in (POLICY_ARR, p2_scheduler.POLICY_ROUND_ROBIN):
        if decode_priority:
            raise ValueError(
                f"{DECODE_PRIORITY_ENV}=true 只支持 round_robin 与 "
                f"{POLICY_ARR}")
    need_arr = policy == POLICY_ARR
    if not need_arr and not decode_priority and not profile:
        return base

    if need_arr and not p1_enabled:
        # Without the P1 hook there is no ``_select_next_batch`` entry point in
        # the upstream scheduler.  Put the same small hook at the bottom of the
        # MRO so the mixins above still wrap exactly one selection.
        class ArrScheduleBase(base):
            def _schedule_next_batch(self) -> Any:
                return self._select_next_batch()

        ArrScheduleBase.__name__ = "P34ArrScheduleBase"
        base = ArrScheduleBase

    mixins: list[type] = []
    if decode_priority:
        mixins.append(DecodePriorityMixin)
    if need_arr:
        mixins.append(AdaptiveRoundRobinMixin)
    mixins.append(P34ScheduleMixin)
    if profile:
        mixins.append(P34ObservationMixin)

    namespace: dict[str, Any] = {}
    name = "P34"
    if decode_priority:
        name += "DecodePriority"
    if need_arr:
        name += "AdaptiveRoundRobin"
    if profile:
        name += "Observed"
    namespace["__name__"] = name + "Scheduler"
    installed = type(name + "Scheduler", tuple(mixins) + (base,), namespace)
    installed.p3_4_policy = policy
    installed.p34_profile = profile
    installed._p34_decode_priority = decode_priority
    installed._p35 = p2_scheduler._env_bool(dict(os.environ), P35_ENV, False)
    if need_arr:
        installed.p2_policy_name = POLICY_ARR
    try:
        from minisgl.scheduler.prefill import ChunkedReq

        installed._p34_is_chunked = staticmethod(
            lambda req: isinstance(req, ChunkedReq))
    except Exception:  # pragma: no cover - CPU-only unit-test hosts
        installed._p34_is_chunked = None
    if profile:
        try:
            import torch
        except Exception:  # pragma: no cover - CPU-only unit-test hosts
            torch = None
        installed._p34_torch = torch
    return installed


__all__ = [
    "ArrConfig", "ArrPlan", "CycleModel", "DECODE_PRIORITY_ENV",
    "P34_PROFILE_ENV", "POLICY_ARR", "AdaptiveRoundRobinMixin",
    "DecodePriorityMixin", "P34ObservationMixin", "config_from_env",
    "decode_priority_from_env", "install", "plan_adaptive",
    "P34ScheduleMixin", "validate_decode_priority",
]
