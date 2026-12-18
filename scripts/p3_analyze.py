"""Per-episode analysis for the P3.1 persistent-service experiments.

The raw scheduler log contains a single continuous service.  This module maps
requests to episodes through the rows/episode manifest and never lets one
episode's predictions or timing windows leak into another.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any, Iterable

import p1_3060 as p1
import p2_analyze as p2


DEFINITIONS = {
    "target_client_itl": "seconds between consecutive client content chunks",
    "target_engine_itl": "time between consecutive scheduler token events "
                         "for the target uid",
    "long_window": "target intervals overlapping the long request's client "
                   "start-to-end window",
    "request_level_slo_goodput_tps": (
        "over the stated window, target content tokens from episodes with zero "
        "client-content ITL > SLO divided by the sum of all target client E2E "
        "seconds in that window; failing requests contribute zero tokens but "
        "their service time remains in the denominator"),
    "token_level_goodput_tps": (
        "target content tokens not following an SLO-violating interval divided "
        "by the sum of target client E2E seconds"),
    "aggregate_output_tps": (
        "(target scheduler output tokens + long output tokens) divided by the "
        "episode wall time from target request start to the later of the two "
        "client completions"),
    "prefill_prediction": (
        "decision prediction when the scheduling decision recorded one, "
        "otherwise the pre-execution batch prediction; source and available "
        "history are recorded at that moment"),
    "decode_prediction": (
        "pre-execution batch prediction; decode batches generally do not have "
        "a separate plan prediction"),
    "residual": "actual_ms - predicted_ms; positive means underestimation",
    "low_estimate": "residual > 5 ms",
}


def _median(values: Iterable[float]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return statistics.median(clean) if clean else None


def _mean(values: Iterable[float]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return statistics.fmean(clean) if clean else None


def _range(values: Iterable[float]) -> dict[str, Any]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {"count": 0, "min": None, "median": None, "max": None}
    return {
        "count": len(clean),
        "min": min(clean),
        "median": statistics.median(clean),
        "max": max(clean),
    }


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_rows(path: Path) -> list[dict[str, Any]]:
    return p1._read_jsonl(path)["items"]


def _read_events(path: Path) -> list[dict[str, Any]]:
    return p1._read_jsonl(path)["items"]


def _primary_prediction(event: dict[str, Any]) -> dict[str, Any]:
    """Pick the prediction that was available before GPU execution.

    Prefill normally has the plan-level decision prediction; decode mostly has
    only the batch-level prediction made for the in-flight ETA.  The origin is
    explicit so the report cannot confuse a plan decision with a later
    re-prediction.
    """
    decision = event.get("decision_predicted_ms")
    if decision is not None:
        return {
            "predicted_ms": float(decision),
            "source": event.get("decision_prediction_source"),
            "origin": "decision",
            "available_history": event.get("decision_available_history"),
            "table_entries": event.get("decision_table_entries"),
            "entry_updates": event.get("decision_entry_updates"),
        }
    return {
        "predicted_ms": float(event["predicted_ms"]),
        "source": event.get("prediction_source"),
        "origin": "forward",
        "available_history": event.get("prediction_available_history"),
        "table_entries": event.get("prediction_table_entries"),
        "entry_updates": event.get("prediction_entry_updates"),
    }


def _prediction_block(events: list[dict[str, Any]]) -> dict[str, Any]:
    records = []
    for event in events:
        if event.get("actual_ms") is None:
            continue
        primary = _primary_prediction(event)
        predicted = float(primary["predicted_ms"])
        actual = float(event["actual_ms"])
        residual = actual - predicted
        records.append({
            "phase": event.get("phase"),
            "actual_ms": actual,
            "predicted_ms": predicted,
            "residual_ms": residual,
            "abs_error_ms": abs(residual),
            "source": primary.get("source"),
            "origin": primary.get("origin"),
            "available_history": primary.get("available_history"),
            "table_entries": primary.get("table_entries"),
            "entry_updates": primary.get("entry_updates"),
            "model_updated": event.get("model_updated"),
        })
    return {"records": records, "summary": _prediction_summary(records)}


def _prediction_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"count": 0}
    residuals = [r["residual_ms"] for r in records]
    abs_errors = [r["abs_error_ms"] for r in records]
    sources: dict[str, int] = {}
    origins: dict[str, int] = {}
    for record in records:
        source = str(record.get("source"))
        origins[str(record.get("origin"))] = (
            origins.get(str(record.get("origin")), 0) + 1)
        sources[source] = sources.get(source, 0) + 1
    low = sum(1 for r in residuals if r > 5.0)
    return {
        "count": len(records),
        "mae_ms": statistics.fmean(abs_errors),
        "bias_ms": statistics.fmean(residuals),
        "residual": p2._stats(residuals),
        "low_estimate_gt5_count": low,
        "low_estimate_gt5_rate": low / len(records),
        "sources": sources,
        "source_rates": {
            key: value / len(records) for key, value in sources.items()},
        "origins": origins,
        "available_history": p2._stats([
            r["available_history"] for r in records
            if r.get("available_history") is not None]),
        "table_entries": p2._stats([
            r["table_entries"] for r in records
            if r.get("table_entries") is not None]),
        "entry_updates": p2._stats([
            r["entry_updates"] for r in records
            if r.get("entry_updates") is not None]),
        "model_updated_false": sum(
            1 for r in records if r.get("model_updated") is False),
    }


def _phase_prediction(events: list[dict[str, Any]]) -> dict[str, Any]:
    by_phase = {
        phase: _prediction_block([
            e for e in events if e.get("phase") == phase])
        for phase in ("prefill", "decode")
    }
    overall = _prediction_block(events)
    return {
        "prefill": by_phase["prefill"]["summary"],
        "decode": by_phase["decode"]["summary"],
        "overall": overall["summary"],
    }


def _episode_metrics(
    *, target: dict[str, Any], long: dict[str, Any],
    events: list[dict[str, Any]], slo_ms: float,
    target_stats: dict[str, Any], long_stats: dict[str, Any],
    timings: list[dict[str, Any]], control_state: dict[str, Any] | None,
) -> dict[str, Any]:
    target_uid = int(target["uid"])
    long_uid = int(long["uid"])
    target_c0 = float(target["c0_perf"])
    long_c0_rel = (float(long["c0_perf"]) - target_c0) * 1000.0
    trigger = long.get("trigger") or target.get("trigger") or {}
    trigger_perf = trigger.get("trigger_perf")
    trigger_event_t = trigger.get("trigger_event_t")
    trigger_observation_delay_ms = (
        (float(trigger_perf) - float(trigger_event_t)) * 1000.0
        if trigger_perf is not None and trigger_event_t is not None else None)
    trigger_to_long_start_ms = (
        (float(long["c0_perf"]) - float(trigger_perf)) * 1000.0
        if trigger_perf is not None else None)
    target_token_times = [
        float(event["t"]) for event in events
        if event.get("e") == "token"
        and int(event.get("uid", -1)) == target_uid]
    target_tokens_at_long_start = sum(
        1 for timestamp in target_token_times
        if timestamp <= float(long["c0_perf"]))
    target_tokens_at_trigger_observation = (
        sum(1 for timestamp in target_token_times
            if timestamp <= float(trigger_perf))
        if trigger_perf is not None else None)
    target_content_chunks_at_long_start = sum(
        1 for chunk in target.get("chunks") or []
        if chunk.get("has_content") and chunk.get("t_ms") is not None
        and float(chunk["t_ms"]) <= long_c0_rel)
    long_window = (long_c0_rel, long_c0_rel + float(long.get("e2e_ms") or 0.0))
    content_tokens, content_gaps = p2._content_gaps(target)
    engine_tokens, engine_gaps = p2._engine_gaps(events, target_uid, target_c0)
    content_all = p2._gap_metrics(content_gaps, slo_ms)
    content_window = p2._gap_metrics(
        p2._overlapping(content_gaps, long_window), slo_ms)
    engine_all = p2._gap_metrics(engine_gaps, slo_ms)
    engine_window = p2._gap_metrics(
        p2._overlapping(engine_gaps, long_window), slo_ms)

    client_gaps = content_gaps
    overrun_ms = sum(
        max(0.0, float(g["gap_ms"]) - slo_ms) for g in client_gaps)

    target_e2e_s = float(target.get("e2e_ms") or 0.0) / 1000.0
    pass_all = bool(content_all.get("request_pass"))
    pass_window = bool(content_window.get("request_pass"))
    content_violations = int(content_all.get("violation_count") or 0)
    token_good_tokens = max(0, content_tokens - content_violations)
    request_good_tokens = content_tokens if pass_all else 0
    wall_ms = max(
        float(target.get("e2e_ms") or 0.0),
        long_c0_rel + float(long.get("e2e_ms") or 0.0),
    )
    output_tokens = (
        int(target_stats.get("token_count") or 0)
        + int(long_stats.get("token_count") or 0)
    )
    aggregate_tps = output_tokens / (wall_ms / 1000.0) if wall_ms > 0 else None

    schedule = [e for e in events if e.get("e") == "schedule"]
    timing_by_seq = {
        int(e["batch_seq"]): e for e in timings
        if e.get("batch_seq") is not None
    }
    trace, long_prefill_indices = p2._prefill_trace(
        schedule, long_uid, timing_by_seq)
    span = p2._schedule_span(schedule, long_prefill_indices)
    chunk_tokens = [int(item["chunk_tokens"]) for item in trace]
    p2_schedules = [
        e for e in schedule
        if isinstance(e.get("p2"), dict)
        and e["p2"].get("episode_id") == target.get("episode_id")
    ]
    p2_decisions = [e.get("p2") or {} for e in p2_schedules]
    p2_chunk_choices: dict[str, int] = {}
    for decision in p2_decisions:
        chosen = decision.get("chunk_budget")
        if chosen is not None:
            p2_chunk_choices[str(chosen)] = (
                p2_chunk_choices.get(str(chosen), 0) + 1)
    forced = sum(
        1 for e in p2_schedules if (e.get("p2") or {}).get("forced"))
    policy_ms = [
        float((e.get("p2") or {})["policy_ms"])
        for e in p2_schedules
        if (e.get("p2") or {}).get("policy_ms") is not None
    ]
    overrun_prefill = 0
    for event in p2_schedules:
        if event.get("phase") != "prefill":
            continue
        p2_fields = event.get("p2") or {}
        slack = p2_fields.get("slack_ms")
        seq = p2_fields.get("batch_seq")
        if slack is None or seq is None:
            continue
        timing = timing_by_seq.get(int(seq))
        if timing and timing.get("actual_ms") is not None \
                and float(timing["actual_ms"]) > float(slack):
            overrun_prefill += 1

    return {
        "target_uid": target_uid,
        "long_uid": long_uid,
        "long_window_ms": list(long_window),
        "trigger_token_count": trigger.get("token_count"),
        "trigger_observation_delay_ms": trigger_observation_delay_ms,
        "trigger_to_long_start_ms": trigger_to_long_start_ms,
        "target_tokens_at_trigger_observation": (
            target_tokens_at_trigger_observation),
        "target_tokens_at_long_start": target_tokens_at_long_start,
        "target_content_chunks_at_long_start": (
            target_content_chunks_at_long_start),
        "target_client_content_tokens": content_tokens,
        "target_scheduler_tokens": int(target_stats.get("token_count") or 0),
        "target_client_ntokens": target.get("ntokens"),
        "target_client_text_sha256": target.get("text_sha256"),
        "target_client_text_chars": target.get("text_chars"),
        "target_content_pass_all": pass_all,
        "target_content_pass_window": pass_window,
        "target_content_violations_all": content_violations,
        "target_content_violations_window": int(
            content_window.get("violation_count") or 0),
        "target_content_max_gap_all_ms": content_all["stats"].get("max"),
        "target_content_max_gap_window_ms": content_window["stats"].get("max"),
        "target_content_itl_all": content_all,
        "target_content_itl_window": content_window,
        "target_engine_itl_all": engine_all,
        "target_engine_itl_window": engine_window,
        "target_content_slo_overrun_ms": overrun_ms,
        "target_token_good_tokens": token_good_tokens,
        "target_request_good_tokens": request_good_tokens,
        "target_token_goodput_tps": (
            token_good_tokens / target_e2e_s if target_e2e_s > 0 else None),
        "target_e2e_s": target_e2e_s,
        "episode_wall_s": wall_ms / 1000.0,
        "target_aggregate_output_tps": aggregate_tps,
        "long_client_ttft_ms": long.get("first_content_ms"),
        "long_server_prefill_ms": long_stats.get("arrive_to_first_token_ms"),
        "long_prefill_batches": long_stats.get("prefill_batches"),
        "long_skipped_prefill_batches": long_stats.get(
            "skipped_prefill_batches"),
        "long_client_text_sha256": long.get("text_sha256"),
        "long_client_text_chars": long.get("text_chars"),
        "long_scheduler_tokens": int(long_stats.get("token_count") or 0),
        "long_prefill_chunks": chunk_tokens,
        "long_prefill_chunk_count": len(chunk_tokens),
        "long_prefill_chunk_avg_tokens": (
            statistics.fmean(chunk_tokens) if chunk_tokens else None),
        "long_prefill_span": span,
        "forced_prefill_count": forced,
        "p2_decision_count": len(p2_decisions),
        "p2_prefill_decision_count": sum(
            1 for decision in p2_decisions
            if decision.get("decision") == "prefill"),
        "p2_decode_decision_count": sum(
            1 for decision in p2_decisions
            if str(decision.get("decision", "")).startswith("decode")),
        "p2_candidate_row_count": sum(
            len(decision.get("candidates") or [])
            for decision in p2_decisions),
        "p2_chunk_budget_choices": p2_chunk_choices,
        "p2_no_slack_count": sum(
            1 for decision in p2_decisions
            if decision.get("reason") == "no_slack"),
        "p2_actual_decision_mismatch_count": sum(
            1 for decision in p2_decisions
            if decision.get("actual_decision") is not None
            and decision.get("actual_decision") != decision.get("decision")),
        "p2_prefill_slack_ms_median": _median(
            decision.get("slack_ms") for decision in p2_decisions
            if decision.get("decision") == "prefill"),
        "actual_prefill_exceeds_slack_count": overrun_prefill,
        "policy_ms_median": _median(policy_ms),
        "predictions": _phase_prediction(
            [e for e in timings if e.get("episode_id") == target.get("episode_id")]),
        "cost_state": control_state,
        "target_prefix_matched": target_stats.get("prefix_matched"),
        "long_prefix_matched": long_stats.get("prefix_matched"),
        "target_skipped_tokens": target_stats.get("skipped_tokens"),
        "long_skipped_tokens": long_stats.get("skipped_tokens"),
        "target_input_len": target_stats.get("arrive_input_len"),
        "long_input_len": long_stats.get("arrive_input_len"),
        "target_scheduler_token_ids_sha256": _token_hash(
            target_stats.get("token_ids")),
        "long_scheduler_token_ids_sha256": _token_hash(
            long_stats.get("token_ids")),
    }


def _token_hash(ids: Any) -> str | None:
    if not ids:
        return None
    payload = ",".join(str(int(item)) for item in ids)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _control_summary(event: dict[str, Any] | None) -> dict[str, Any] | None:
    if not event:
        return None
    state = event.get("state") or {}
    return {
        "cmd": event.get("cmd"),
        "action": event.get("action"),
        "episode_id": event.get("episode_id"),
        "next_episode_id": event.get("next_episode_id"),
        "restored": event.get("restored") or [],
        "prefill_entries": state.get("prefill_entries"),
        "prefill_updates": state.get("prefill_updates"),
        "decode_entries": state.get("decode_entries"),
        "decode_updates": state.get("decode_updates"),
        "after": event.get("after"),
    }


def _period_system(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    if not episodes:
        return {}
    e2e = [e["target_e2e_s"] for e in episodes]
    walls = [e["episode_wall_s"] for e in episodes]
    good_request = sum(e["target_request_good_tokens"] for e in episodes)
    good_token = sum(e["target_token_good_tokens"] for e in episodes)
    output = sum(
        e["target_scheduler_tokens"] + e["long_scheduler_tokens"]
        for e in episodes)
    return {
        "episode_count": len(episodes),
        "target_max_gap_ms": _median(
            e["target_content_max_gap_all_ms"] for e in episodes),
        "target_max_gap_window_ms": _median(
            e["target_content_max_gap_window_ms"] for e in episodes),
        "target_content_p95_ms": _median(
            (e["target_content_itl_all"].get("stats") or {}).get("p95")
            for e in episodes),
        "long_client_ttft_ms": _median(
            e["long_client_ttft_ms"] for e in episodes),
        "long_server_prefill_ms": _median(
            e["long_server_prefill_ms"] for e in episodes),
        "long_prefill_chunk_avg_tokens": _median(
            e["long_prefill_chunk_avg_tokens"] for e in episodes),
        "long_prefill_chunk_count": _median(
            e["long_prefill_chunk_count"] for e in episodes),
        "request_pass_rate": _mean(
            1.0 if e["target_content_pass_all"] else 0.0 for e in episodes),
        "request_level_slo_goodput_tps": (
            good_request / sum(e2e) if sum(e2e) > 0 else None),
        "token_level_goodput_tps": (
            good_token / sum(e2e) if sum(e2e) > 0 else None),
        "aggregate_output_tps": (
            output / sum(walls) if sum(walls) > 0 else None),
        "forced_prefill_count": sum(
            int(e.get("forced_prefill_count") or 0) for e in episodes),
        "target_engine_max_gap_ms": _median(
            (e["target_engine_itl_all"].get("stats") or {}).get("max")
            for e in episodes),
        "target_engine_p95_ms": _median(
            (e["target_engine_itl_all"].get("stats") or {}).get("p95")
            for e in episodes),
        "target_content_violation_count": sum(
            int(e["target_content_violations_all"]) for e in episodes),
        "target_engine_violation_count": sum(
            int(e["target_engine_itl_all"].get("violation_count") or 0)
            for e in episodes),
        "trigger_observation_delay_ms": _median(
            e.get("trigger_observation_delay_ms") for e in episodes),
        "trigger_to_long_start_ms": _median(
            e.get("trigger_to_long_start_ms") for e in episodes),
        "target_tokens_at_long_start": _median(
            e.get("target_tokens_at_long_start") for e in episodes),
        "target_content_chunks_at_long_start": _median(
            e.get("target_content_chunks_at_long_start") for e in episodes),
    }


def _run_summary(run_dir: Path) -> dict[str, Any]:
    run = _read_json(run_dir / "run.json")
    rows = _read_rows(run_dir / "rows.jsonl")
    events = _read_events(run_dir / "scheduler.jsonl")
    item = run.get("item") or {}
    slo_ms = float(item.get("slo_ms") or run.get("slo_ms") or 50.0)
    target_rows = {
        int(row["episode_id"]): row for row in rows
        if row.get("request_role") == "target"
        and row.get("episode_id") is not None
    }
    long_rows = {
        int(row["episode_id"]): row for row in rows
        if row.get("request_role") == "long"
        and row.get("episode_id") is not None
    }
    timings = [e for e in events if e.get("e") == "p2_timing"]
    print_timings = [s for s in events if s.get("e") == "schedule"]
    controls = [e for e in events if e.get("e") == "p2_cost_control"]
    baseline_control = next(
        (e for e in controls if e.get("action") == "baseline"), None)
    end_controls = {
        int(e["episode_id"]): e for e in controls
        if e.get("action") == "episode_end"
        and e.get("episode_id") is not None
    }
    schedule_by_uid: dict[int, list[dict[str, Any]]] = {}
    stats_cache: dict[int, dict[str, Any]] = {}
    for event in print_timings:
        for row in event.get("reqs") or []:
            if row:
                schedule_by_uid.setdefault(int(row[0]), []).append(event)

    def stats_for(uid: int) -> dict[str, Any]:
        if uid not in stats_cache:
            stats_cache[uid] = p1.parse_scheduler_events(events, uid)
        return stats_cache[uid]

    episodes: list[dict[str, Any]] = []
    timings_by_episode: dict[int, list[dict[str, Any]]] = {}
    for manifest in run.get("episodes") or []:
        episode_id = int(manifest["episode_id"])
        target = target_rows.get(episode_id)
        long = long_rows.get(episode_id)
        if target is None or long is None:
            continue
        target_stats = stats_for(int(target["uid"]))
        long_stats = stats_for(int(long["uid"]))
        episode_timings = [
            e for e in timings if e.get("episode_id") == episode_id]
        timings_by_episode[episode_id] = episode_timings
        metrics = _episode_metrics(
            target=target, long=long, events=events, slo_ms=slo_ms,
            target_stats=target_stats, long_stats=long_stats,
            timings=episode_timings,
            control_state=_control_summary(end_controls.get(episode_id)),
        )
        metrics.update({
            "episode_id": episode_id,
            "repeat_id": run.get("repeat_id"),
            "group": run.get("group"),
            "target_scheduler_token_shortfall": (
                manifest.get("target_scheduler_token_shortfall")),
            "validation_errors": manifest.get("validation_errors") or [],
            "target_client_ntokens": target.get("ntokens"),
        })
        episodes.append(metrics)

    periods: dict[str, Any] = {}
    for name, lo, hi in (
            ("initial", 1, 5), ("learning", 6, 15), ("late", 16, 30)):
        period_episodes = [
            e for e in episodes if lo <= e["episode_id"] <= hi]
        period_ids = {e["episode_id"] for e in period_episodes}
        period_timings = [
            timing for episode_id in period_ids
            for timing in timings_by_episode.get(episode_id, [])]
        last = period_episodes[-1] if period_episodes else None
        periods[name] = {
            "episode_window": [lo, hi],
            "episode_ids": sorted(period_ids),
            "prediction": _phase_prediction(period_timings),
            "system": _period_system(period_episodes),
            "cost": last.get("cost_state") if last else None,
        }

    boot = next((e for e in events if e.get("e") == "boot"), {}) or {}
    evictions = [e for e in events if e.get("e") == "evict"]
    cache_events = [e for e in events if e.get("e") == "cache"]
    free_pages = [
        int(e["free_pages"]) for e in cache_events
        if e.get("free_pages") is not None
    ]
    evicted_tokens = [
        int(e["evicted_tokens"]) for e in evictions
        if e.get("evicted_tokens") is not None
    ]
    schedule_dts = [
        float(e["dt"]) * 1000.0 for e in print_timings
        if e.get("dt") is not None
    ]
    policy_ms = [
        float(e["p2"]["policy_ms"]) for e in print_timings
        if isinstance(e.get("p2"), dict)
        and e["p2"].get("policy_ms") is not None
    ]
    chunks: dict[int, int] = {}
    for event in print_timings:
        p2fields = event.get("p2") or {}
        if p2fields.get("chunk_budget") is not None:
            key = int(p2fields["chunk_budget"])
            chunks[key] = chunks.get(key, 0) + 1
    p2_schedules = [
        e for e in print_timings if isinstance(e.get("p2"), dict)]
    p2_decisions: dict[str, int] = {}
    for event in p2_schedules:
        decision = str((event.get("p2") or {}).get("decision"))
        p2_decisions[decision] = p2_decisions.get(decision, 0) + 1
    run_level = _period_system(episodes)
    target_prefixes = [
        e.get("target_prefix_matched") for e in episodes
        if e.get("target_prefix_matched") is not None]
    long_prefixes = [
        e.get("long_prefix_matched") for e in episodes
        if e.get("long_prefix_matched") is not None]
    input_tokens = sum(
        int(e.get("target_input_len") or 0)
        + int(e.get("long_input_len") or 0) for e in episodes)
    skipped_tokens = sum(
        int(e.get("target_skipped_tokens") or 0)
        + int(e.get("long_skipped_tokens") or 0) for e in episodes)

    summary = {
        "run_name": run.get("run_name"),
        "run_dir": str(run_dir),
        "group": run.get("group"),
        "repeat_id": run.get("repeat_id"),
        "policy": run.get("policy"),
        "mode": run.get("mode"),
        "retention": run.get("retention"),
        "budget": run.get("budget"),
        "slo_ms": slo_ms,
        "status": run.get("status"),
        "errors": run.get("errors") or [],
        "warnings": run.get("warnings") or [],
        "server_config": run.get("server_config"),
        "gpu_summary": run.get("gpu_summary"),
        "cleanup": run.get("cleanup"),
        "episodes": episodes,
        "periods": periods,
        "run_level": run_level,
        "cost": {
            "baseline": _control_summary(baseline_control),
            "baseline_tables": (baseline_control or {}).get("state"),
            "final_control": _control_summary(
                end_controls.get(max(end_controls) if end_controls else -1)),
            "final_tables": (
                end_controls[max(end_controls)].get("state")
                if end_controls else None),
            "episode_controls": {
                str(key): _control_summary(value)
                for key, value in sorted(end_controls.items())
            },
        },
        "cache": {
            "boot": {
                key: boot.get(key) for key in (
                    "num_pages", "page_size", "cache_type", "max_seq_len",
                    "free_pages", "total_pages", "evictable_pages",
                    "protected_pages", "max_running_requests",
                    "model", "dtype")
                if key in boot
            },
            "evict_event_count": len(evictions),
            "evicted_tokens_sum": sum(evicted_tokens) if evicted_tokens else 0,
            "min_free_pages": min(free_pages) if free_pages else None,
            "prefix_matched_target": target_prefixes,
            "prefix_matched_long": long_prefixes,
            "prefix_matched_nonzero": (
                sum(1 for x in target_prefixes + long_prefixes if x not in (0, None))),
            "input_tokens": input_tokens,
            "skipped_tokens": skipped_tokens,
        },
        "scheduler_overhead": {
            "schedule_count": len(print_timings),
            "schedule_dt_ms": p2._stats(schedule_dts),
            "p2_policy_ms": p2._stats(policy_ms),
            "p2_decision_counts": p2_decisions,
            "p2_candidate_chunk_budget_choices": {
                str(key): value for key, value in sorted(chunks.items())},
            "forced_prefill_count": sum(
                int(e.get("forced_prefill_count") or 0) for e in episodes),
        },
        "correctness": {
            "target_scheduler_token_shortfall_total": sum(
                int(e.get("target_scheduler_token_shortfall") or 0)
                for e in episodes),
            "target_text_sha256": {
                str(e["episode_id"]): e.get("target_client_text_sha256")
                for e in episodes},
            "long_text_sha256": {
                str(e["episode_id"]): e.get("long_client_text_sha256")
                for e in episodes},
            "target_scheduler_token_ids_sha256": {
                str(e["episode_id"]):
                    e.get("target_scheduler_token_ids_sha256")
                for e in episodes},
            "long_scheduler_token_ids_sha256": {
                str(e["episode_id"]):
                    e.get("long_scheduler_token_ids_sha256")
                for e in episodes},
        },
    }
    return summary


def _episode_curve(episode: dict[str, Any]) -> dict[str, Any]:
    prediction = episode.get("predictions") or {}
    prefill = prediction.get("prefill") or {}
    decode = prediction.get("decode") or {}
    overall = prediction.get("overall") or {}
    cost_state = episode.get("cost_state") or {}
    return {
        "prefill_mae_ms": prefill.get("mae_ms"),
        "decode_mae_ms": decode.get("mae_ms"),
        "prefill_exact_rate": (prefill.get("source_rates") or {}).get("exact"),
        "decode_exact_rate": (decode.get("source_rates") or {}).get("exact"),
        "exact_rate": (overall.get("source_rates") or {}).get("exact"),
        "prefill_initial_rate": (
            prefill.get("source_rates") or {}).get("initial"),
        "prefill_borrow_rate": (
            prefill.get("source_rates") or {}).get("borrow_lower_context"),
        "prefill_low5_rate": prefill.get("low_estimate_gt5_rate"),
        "decode_low5_rate": decode.get("low_estimate_gt5_rate"),
        "low5_rate": overall.get("low_estimate_gt5_rate"),
        "prefill_available_history_median": (
            prefill.get("available_history") or {}).get("median"),
        "decode_available_history_median": (
            decode.get("available_history") or {}).get("median"),
        "prefill_available_history_p95": (
            prefill.get("available_history") or {}).get("p95"),
        "prefill_table_entries_median": (
            prefill.get("table_entries") or {}).get("median"),
        "decode_table_entries_median": (
            decode.get("table_entries") or {}).get("median"),
        "prefill_entry_updates_median": (
            prefill.get("entry_updates") or {}).get("median"),
        "decode_entry_updates_median": (
            decode.get("entry_updates") or {}).get("median"),
        "target_max_gap_ms": episode.get("target_content_max_gap_all_ms"),
        "target_max_gap_window_ms": episode.get(
            "target_content_max_gap_window_ms"),
        "target_content_p95_ms": (
            episode.get("target_content_itl_all") or {}).get(
                "stats", {}).get("p95"),
        "target_content_pass_rate": (
            1.0 if episode.get("target_content_pass_all") else 0.0),
        "target_request_goodput_tps": (
            episode.get("target_request_good_tokens", 0)
            / episode["target_e2e_s"] if episode.get("target_e2e_s") else None),
        "target_token_goodput_tps": episode.get("target_token_goodput_tps"),
        "target_aggregate_output_tps": episode.get(
            "target_aggregate_output_tps"),
        "long_ttft_ms": episode.get("long_client_ttft_ms"),
        "long_server_prefill_ms": episode.get("long_server_prefill_ms"),
        "long_prefill_chunk_avg_tokens": episode.get(
            "long_prefill_chunk_avg_tokens"),
        "long_prefill_chunk_count": episode.get("long_prefill_chunk_count"),
        "forced_prefill_count": episode.get("forced_prefill_count"),
        "prefill_entries": cost_state.get("prefill_entries"),
        "prefill_updates": cost_state.get("prefill_updates"),
        "decode_entries": cost_state.get("decode_entries"),
        "decode_updates": cost_state.get("decode_updates"),
        "target_scheduler_tokens": episode.get("target_scheduler_tokens"),
        "target_client_content_tokens": episode.get(
            "target_client_content_tokens"),
        "trigger_observation_delay_ms": episode.get(
            "trigger_observation_delay_ms"),
        "target_tokens_at_long_start": episode.get(
            "target_tokens_at_long_start"),
    }


def _period_curve(run_summary: dict[str, Any], period: str) -> dict[str, Any]:
    period_data = run_summary["periods"][period]
    prediction = period_data.get("prediction") or {}
    overall = prediction.get("overall") or {}
    prefill = prediction.get("prefill") or {}
    decode = prediction.get("decode") or {}
    system = period_data.get("system") or {}
    cost = period_data.get("cost") or {}
    return {
        "prefill_mae_ms": prefill.get("mae_ms"),
        "decode_mae_ms": decode.get("mae_ms"),
        "exact_rate": (overall.get("source_rates") or {}).get("exact"),
        "prefill_exact_rate": (prefill.get("source_rates") or {}).get("exact"),
        "decode_exact_rate": (decode.get("source_rates") or {}).get("exact"),
        "prefill_initial_rate": (
            prefill.get("source_rates") or {}).get("initial"),
        "prefill_borrow_rate": (
            prefill.get("source_rates") or {}).get("borrow_lower_context"),
        "low5_rate": overall.get("low_estimate_gt5_rate"),
        "prefill_low5_rate": prefill.get("low_estimate_gt5_rate"),
        "decode_low5_rate": decode.get("low_estimate_gt5_rate"),
        "prefill_available_history_median": (
            prefill.get("available_history") or {}).get("median"),
        "prefill_table_entries_median": (
            prefill.get("table_entries") or {}).get("median"),
        "target_max_gap_ms": system.get("target_max_gap_ms"),
        "target_max_gap_window_ms": system.get("target_max_gap_window_ms"),
        "target_content_p95_ms": system.get("target_content_p95_ms"),
        "long_ttft_ms": system.get("long_client_ttft_ms"),
        "long_server_prefill_ms": system.get("long_server_prefill_ms"),
        "long_prefill_chunk_avg_tokens": system.get(
            "long_prefill_chunk_avg_tokens"),
        "long_prefill_chunk_count": system.get(
            "long_prefill_chunk_count"),
        "request_pass_rate": system.get("request_pass_rate"),
        "request_level_slo_goodput_tps": system.get(
            "request_level_slo_goodput_tps"),
        "token_level_goodput_tps": system.get("token_level_goodput_tps"),
        "aggregate_output_tps": system.get("aggregate_output_tps"),
        "forced_prefill_count": system.get("forced_prefill_count"),
        "prefill_entries": cost.get("prefill_entries"),
        "prefill_updates": cost.get("prefill_updates"),
        "decode_entries": cost.get("decode_entries"),
        "decode_updates": cost.get("decode_updates"),
        "target_engine_p95_ms": system.get("target_engine_p95_ms"),
        "trigger_observation_delay_ms": system.get(
            "trigger_observation_delay_ms"),
        "trigger_to_long_start_ms": system.get("trigger_to_long_start_ms"),
        "target_tokens_at_long_start": system.get(
            "target_tokens_at_long_start"),
        "target_content_chunks_at_long_start": system.get(
            "target_content_chunks_at_long_start"),
    }


def _group_summaries(
    runs: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        groups.setdefault(str(run["group"]), []).append(run)
    curve_metrics = [
        "prefill_mae_ms", "decode_mae_ms", "prefill_exact_rate",
        "decode_exact_rate", "exact_rate", "prefill_initial_rate",
        "prefill_borrow_rate", "prefill_low5_rate", "decode_low5_rate",
        "low5_rate", "prefill_available_history_median",
        "decode_available_history_median", "prefill_table_entries_median",
        "decode_table_entries_median", "prefill_entry_updates_median",
        "prefill_available_history_p95",
        "target_max_gap_ms", "target_max_gap_window_ms",
        "target_content_p95_ms", "target_content_pass_rate",
        "request_pass_rate", "request_level_slo_goodput_tps",
        "token_level_goodput_tps", "aggregate_output_tps",
        "target_request_goodput_tps", "target_token_goodput_tps",
        "target_aggregate_output_tps", "long_ttft_ms",
        "long_server_prefill_ms", "long_prefill_chunk_avg_tokens",
        "long_prefill_chunk_count", "forced_prefill_count",
        "prefill_entries", "prefill_updates", "decode_entries",
        "decode_updates", "target_scheduler_tokens",
        "target_client_content_tokens", "target_engine_p95_ms",
        "trigger_observation_delay_ms", "trigger_to_long_start_ms",
        "target_tokens_at_long_start",
        "target_content_chunks_at_long_start",
    ]
    curves: dict[str, Any] = {}
    for group, group_runs in groups.items():
        episodes: dict[int, list[dict[str, Any]]] = {}
        for run in group_runs:
            for episode in run["episodes"]:
                episodes.setdefault(int(episode["episode_id"]), []).append(
                    _episode_curve(episode))
        curves[group] = {
            str(episode_id): {
                metric: _median(
                    item.get(metric) for item in episode_values)
                for metric in curve_metrics
            }
            for episode_id, episode_values in sorted(episodes.items())
        }
    period_curves: dict[str, Any] = {}
    run_period_values: dict[tuple[str, int], dict[str, Any]] = {}
    for group, group_runs in groups.items():
        period_curves[group] = {}
        for run in group_runs:
            repeat_id = int(run["repeat_id"])
            run_period_values[(group, repeat_id)] = {
                period: _period_curve(run, period)
                for period in ("initial", "learning", "late")
            }
        for period in ("initial", "learning", "late"):
            values = [
                _period_curve(run, period) for run in group_runs]
            period_curves[group][period] = {
                metric: _range(item.get(metric) for item in values)
                for metric in curve_metrics
            }
    pair_metrics = [
        "prefill_mae_ms", "decode_mae_ms", "exact_rate", "low5_rate",
        "prefill_initial_rate", "prefill_borrow_rate",
        "prefill_available_history_median",
        "target_max_gap_ms", "target_max_gap_window_ms",
        "long_ttft_ms", "long_server_prefill_ms",
        "long_prefill_chunk_avg_tokens", "long_prefill_chunk_count",
        "request_pass_rate", "request_level_slo_goodput_tps",
        "token_level_goodput_tps", "aggregate_output_tps",
        "prefill_entries", "prefill_updates", "decode_entries",
        "decode_updates",
    ]
    pairs: dict[str, Any] = {}
    for left, right in (("A", "B"), ("B", "C"), ("C", "D")):
        if left not in groups or right not in groups:
            continue
        pair_name = f"{left}-{right}"
        pairs[pair_name] = {}
        for period in ("initial", "learning", "late"):
            differences: dict[str, Any] = {}
            for metric in pair_metrics:
                values = []
                for repeat_id in sorted({
                        int(run["repeat_id"]) for run in groups[left]}):
                    left_value = run_period_values.get(
                        (left, repeat_id), {}).get(period, {}).get(metric)
                    right_value = run_period_values.get(
                        (right, repeat_id), {}).get(period, {}).get(metric)
                    if left_value is not None and right_value is not None:
                        values.append(float(left_value) - float(right_value))
                differences[metric] = _range(values)
            pairs[pair_name][period] = differences
    group_level = {
        group: _range(
            run["run_level"].get("request_level_slo_goodput_tps")
            for run in group_runs)
        for group, group_runs in groups.items()
    }
    return curves, period_curves, pairs, {
        "group_request_goodput": group_level,
        "run_period_values": {
            f"{group}:{repeat_id}": value
            for (group, repeat_id), value in run_period_values.items()
        },
    }


def _global_correctness(runs: list[dict[str, Any]]) -> dict[str, Any]:
    by_episode: dict[int, dict[str, list[Any]]] = {}
    validation_errors: list[str] = []
    warnings: list[str] = []
    control_summary: dict[str, Any] = {}
    cleanup_ok = 0
    cleanup_total = 0
    for run in runs:
        group = str(run["group"])
        control = control_summary.setdefault(group, {
            "runs": 0,
            "baseline_runs": 0,
            "episode_end_events": 0,
            "restored_vectors": {},
        })
        control["runs"] += 1
        if run.get("cost", {}).get("baseline"):
            control["baseline_runs"] += 1
        control["episode_end_events"] += len(
            run.get("cost", {}).get("episode_controls") or {})
        for control_value in (
                run.get("cost", {}).get("episode_controls") or {}).values():
            restored = ",".join(control_value.get("restored") or [])
            control["restored_vectors"][restored] = (
                control["restored_vectors"].get(restored, 0) + 1)
        cleanup_total += 1
        if (run.get("cleanup") or {}).get("released"):
            cleanup_ok += 1
        validation_errors.extend(
            f"{run['run_name']}: {err}"
            for err in (run.get("errors") or []))
        warnings.extend(
            f"{run['run_name']}: {warning}"
            for warning in (run.get("warnings") or []))
        for episode in run["episodes"]:
            episode_id = int(episode["episode_id"])
            bucket = by_episode.setdefault(episode_id, {
                "target_text": [], "long_text": [],
                "target_tokens": [], "long_tokens": [],
                "target_scheduler_tokens": [],
                "target_content_chunks": [],
                "target_client_ntokens": [],
                "shortfalls": [],
                "target_prefix": [], "long_prefix": [],
            })
            bucket["target_text"].append(
                episode.get("target_client_text_sha256"))
            bucket["long_text"].append(
                episode.get("long_client_text_sha256"))
            bucket["target_tokens"].append(
                episode.get("target_scheduler_token_ids_sha256"))
            bucket["long_tokens"].append(
                episode.get("long_scheduler_token_ids_sha256"))
            bucket["target_scheduler_tokens"].append(
                episode.get("target_scheduler_tokens"))
            bucket["target_content_chunks"].append(
                episode.get("target_client_content_tokens"))
            bucket["target_client_ntokens"].append(
                episode.get("target_client_ntokens"))
            bucket["shortfalls"].append(
                episode.get("target_scheduler_token_shortfall"))
            bucket["target_prefix"].append(
                episode.get("target_prefix_matched"))
            bucket["long_prefix"].append(
                episode.get("long_prefix_matched"))
    episode_checks = {}
    for episode_id, bucket in sorted(by_episode.items()):
        episode_checks[str(episode_id)] = {
            "target_client_text_unique": len(set(bucket["target_text"])),
            "long_client_text_unique": len(set(bucket["long_text"])),
            "target_scheduler_token_ids_unique": len(
                set(bucket["target_tokens"])),
            "long_scheduler_token_ids_unique": len(
                set(bucket["long_tokens"])),
            "target_scheduler_token_counts": sorted(set(
                x for x in bucket["target_scheduler_tokens"]
                if x is not None)),
            "target_content_chunk_counts": sorted(set(
                x for x in bucket["target_content_chunks"]
                if x is not None)),
            "target_client_ntokens": sorted(set(
                x for x in bucket["target_client_ntokens"]
                if x is not None)),
            "shortfall_occurrences": sum(
                int(x or 0) for x in bucket["shortfalls"]),
            "target_prefix_nonzero": sum(
                1 for x in bucket["target_prefix"] if x not in (0, None)),
            "long_prefix_nonzero": sum(
                1 for x in bucket["long_prefix"] if x not in (0, None)),
        }
    target_text_mismatch = [
        key for key, value in episode_checks.items()
        if value["target_client_text_unique"] != 1]
    target_scheduler_mismatch = [
        key for key, value in episode_checks.items()
        if value["target_scheduler_token_ids_unique"] != 1]
    target_shortfall = [
        key for key, value in episode_checks.items()
        if value["shortfall_occurrences"] > 0]
    target_prefix_nonzero = [
        key for key, value in episode_checks.items()
        if value["target_prefix_nonzero"] > 0]
    target_correctness_pass = (
        not target_text_mismatch
        and not target_scheduler_mismatch
        and not target_shortfall
        and not target_prefix_nonzero
        and not validation_errors
    )
    return {
        "episodes": episode_checks,
        "target_correctness_pass": target_correctness_pass,
        "target_client_text_mismatch_episodes": target_text_mismatch,
        "long_client_text_mismatch_episodes": [
            key for key, value in episode_checks.items()
            if value["long_client_text_unique"] != 1],
        "target_scheduler_token_mismatch_episodes": target_scheduler_mismatch,
        "target_scheduler_shortfall_episodes": target_shortfall,
        "target_prefix_nonzero_episodes": target_prefix_nonzero,
        "validation_errors": validation_errors,
        "warnings": warnings,
        "control_summary": control_summary,
        "cleanup_released": {"released": cleanup_ok, "total": cleanup_total},
    }


_CHART_COLORS = {
    "A": "#d62728",
    "B": "#ff7f0e",
    "C": "#2ca02c",
    "D": "#1f77b4",
    "D_off": "#9467bd",
}


def _svg_line_chart(path: Path, title: str, ylabel: str,
                    series: list[tuple[str, list[tuple[int, float]]]],
                    *, slo: float | None = None) -> None:
    width, height = 980, 430
    left, right, top, bottom = 78, 170, 48, 48
    plot_w = width - left - right
    plot_h = height - top - bottom
    x_min, x_max = 1, 30
    values = [y for _, points in series for _, y in points]
    if not values:
        path.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}"><text x="20" y="40" font-size="18">'
            f'{title}: no data</text></svg>', encoding="utf-8")
        return
    y_min, y_max = min(values), max(values)
    if slo is not None:
        y_min = min(y_min, slo)
        y_max = max(y_max, slo)
    if y_max == y_min:
        y_max = y_min + 1.0
    pad = (y_max - y_min) * 0.08
    y_min -= pad
    y_max += pad
    x_ticks = [1, 5, 10, 15, 20, 25, 30]
    y_ticks = [y_min + (y_max - y_min) * i / 5 for i in range(6)]

    def sx(x: float) -> float:
        return left + (x - x_min) / (x_max - x_min) * plot_w

    def sy(y: float) -> float:
        return top + (y_max - y) / (y_max - y_min) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Segoe UI,Microsoft YaHei,Arial,sans-serif;'
        'fill:#222} .grid{stroke:#e3e3e3} .axis{stroke:#777} '
        '.phase{stroke:#bbb;stroke-dasharray:5 5}</style>',
        f'<text x="{left}" y="28" font-size="18" font-weight="600">{title}</text>',
        f'<text x="16" y="{top + plot_h / 2}" font-size="13" '
        f'transform="rotate(-90 16 {top + plot_h / 2})" '
        f'text-anchor="middle">{ylabel}</text>',
    ]
    for y in y_ticks:
        iso = sy(y)
        parts.append(
            f'<line class="grid" x1="{left}" y1="{iso:.1f}" '
            f'x2="{left + plot_w}" y2="{iso:.1f}"/>')
        parts.append(
            f'<text x="{left - 8}" y="{iso + 4:.1f}" font-size="11" '
            f'text-anchor="end">{y:.2f}</text>')
    for x in x_ticks:
        iso = sx(x)
        parts.append(
            f'<line class="axis" x1="{iso:.1f}" y1="{top}" '
            f'x2="{iso:.1f}" y2="{top + plot_h}"/>')
        parts.append(
            f'<text x="{iso:.1f}" y="{top + plot_h + 20}" font-size="11" '
            f'text-anchor="middle">{x}</text>')
    parts.extend([
        f'<line class="axis" x1="{left}" y1="{top + plot_h}" '
        f'x2="{left + plot_w}" y2="{top + plot_h}"/>',
        f'<line class="axis" x1="{left}" y1="{top}" '
        f'x2="{left}" y2="{top + plot_h}"/>',
    ])
    for boundary, label in ((5.5, "initial"), (15.5, "learning/late")):
        x = sx(boundary)
        parts.append(
            f'<line class="phase" x1="{x:.1f}" y1="{top}" x2="{x:.1f}" '
            f'y2="{top + plot_h}"/>')
        parts.append(
            f'<text x="{x + 4:.1f}" y="{top + 14}" font-size="10" '
            f'fill="#777">{label}</text>')
    if slo is not None:
        y = sy(slo)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" '
            f'y2="{y:.1f}" stroke="#555" stroke-dasharray="3 3"/>')
        parts.append(
            f'<text x="{left + plot_w - 4}" y="{y - 5:.1f}" font-size="11" '
            f'text-anchor="end">SLO {slo:g} ms</text>')
    legend_y = top + 4
    for label, points in series:
        color = _CHART_COLORS.get(label, "#444")
        chunks = [f"{sx(x):.1f},{sy(y):.1f}" for x, y in points]
        if chunks:
            parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2" '
                f'points="{" ".join(chunks)}"/>')
            for x, y in points:
                parts.append(
                    f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="2" '
                    f'fill="{color}"/>')
        parts.append(
            f'<rect x="{left + plot_w + 14}" y="{legend_y - 8}" width="12" '
            f'height="12" fill="{color}"/>')
        parts.append(
            f'<text x="{left + plot_w + 32}" y="{legend_y + 2}" '
            f'font-size="12">{label}</text>')
        legend_y += 22
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def _chart_series(
    curves: dict[str, Any], metric: str, groups: list[str],
) -> list[tuple[str, list[tuple[int, float]]]]:
    series = []
    for group in groups:
        points = []
        for episode_id, values in sorted(
                curves.get(group, {}).items(), key=lambda item: int(item[0])):
            value = values.get(metric)
            if value is not None:
                points.append((int(episode_id), float(value)))
        if points:
            series.append((group, points))
    return series


def _write_charts(activity_dir: Path, curves: dict[str, Any]) -> dict[str, str]:
    charts = {
        "prefill_mae.svg": (
            "每 Episode 的 Prefill MAE（重复中位数）",
            "Prefill prediction MAE (ms)", "prefill_mae_ms", ["A", "B", "C"],
            None),
        "decode_mae.svg": (
            "每 Episode 的 Decode MAE（重复中位数）",
            "Decode prediction MAE (ms)", "decode_mae_ms", ["A", "B", "C"],
            None),
        "exact_rate.svg": (
            "每 Episode 的历史完全匹配率（重复中位数）",
            "Exact-match rate", "exact_rate", ["A", "B", "C"], None),
        "low5_rate.svg": (
            "每 Episode 的低估超过 5 ms 比例（重复中位数）",
            "Underestimate > 5 ms rate", "low5_rate", ["A", "B", "C"],
            None),
        "target_max_gap.svg": (
            "每 Episode 的目标最大输出间隔（重复中位数）",
            "Target max content gap (ms)", "target_max_gap_ms",
            ["A", "B", "C", "D"], 50.0),
        "long_ttft.svg": (
            "每 Episode 的长请求客户端 TTFT（重复中位数）",
            "Long request client TTFT (ms)", "long_ttft_ms",
            ["A", "B", "C", "D"], None),
        "avg_chunk_tokens.svg": (
            "每 Episode 的长请求平均 Prefill 分片大小（重复中位数）",
            "Average chunk tokens", "long_prefill_chunk_avg_tokens",
            ["A", "B", "C", "D"], None),
        "chunk_count.svg": (
            "每 Episode 的长请求 Decode 期间分片数量（重复中位数）",
            "Prefill chunks", "long_prefill_chunk_count",
            ["A", "B", "C", "D"], None),
        "request_goodput.svg": (
            "每 Episode 的请求级 SLO Goodput（重复中位数）",
            "Request-level SLO goodput (tok/s)",
            "target_request_goodput_tps", ["A", "B", "C", "D"], None),
        "trigger_delay.svg": (
            "长请求触发观察延迟（trigger_perf − trigger_event_t，重复中位数）",
            "Trigger observation delay (ms)",
            "trigger_observation_delay_ms", ["A", "B", "C", "D"], None),
        "target_progress.svg": (
            "长请求到达时目标已输出的 scheduler Token 数（重复中位数）",
            "Target scheduler tokens at long start",
            "target_tokens_at_long_start", ["A", "B", "C", "D"], None),
    }
    curves_dir = activity_dir / "curves"
    curves_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    for filename, (title, ylabel, metric, groups, slo) in charts.items():
        path = curves_dir / filename
        _svg_line_chart(
            path, title, ylabel,
            _chart_series(curves, metric, groups), slo=slo)
        written[metric] = str(path)
    csv_path = curves_dir / "curves.csv"
    metrics = sorted({
        key for group in curves.values() for row in group.values()
        for key in row})
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "episode", *metrics])
        for group, rows in sorted(curves.items()):
            for episode_id, row in sorted(
                    rows.items(), key=lambda item: int(item[0])):
                writer.writerow([
                    group, episode_id,
                    *[_fmt(row.get(metric)) for metric in metrics]])
    written["curves_csv"] = str(csv_path)
    return written


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _triple(value: Any) -> str:
    if not value:
        return ""
    if isinstance(value, dict):
        if value.get("median") is None:
            return ""
        return (f"{_fmt(value.get('median'))} "
                f"({_fmt(value.get('min'))}..{_fmt(value.get('max'))})")
    return _fmt(value)


def _write_markdown(
    path: Path, *, phase: str, runs: list[dict[str, Any]],
    period_curves: dict[str, Any], pairs: dict[str, Any],
    correctness: dict[str, Any], charts: dict[str, str],
    groups: list[str],
) -> None:
    lines = [
        "# P3.1 连续服务在线成本学习分析摘要",
        "",
        f"- phase: `{phase}`",
        f"- runs: {len(runs)}",
        f"- 每重复 Episode 数: "
        f"{sorted({len(run['episodes']) for run in runs})}",
        "",
        "## 正确性摘要",
        "",
        f"- target correctness pass: "
        f"{correctness['target_correctness_pass']}",
        f"- target client text mismatch episodes: "
        f"{correctness['target_client_text_mismatch_episodes']}",
        f"- long client text mismatch episodes: "
        f"{correctness['long_client_text_mismatch_episodes']}",
        f"- target scheduler token-ID mismatch episodes: "
        f"{correctness['target_scheduler_token_mismatch_episodes']}",
        f"- target scheduler token-shortfall episodes: "
        f"{correctness['target_scheduler_shortfall_episodes']}",
        f"- cleanup released: {correctness['cleanup_released']}",
        f"- validation errors: {len(correctness['validation_errors'])}",
        f"- warnings: {len(correctness['warnings'])}",
        "",
        "目标 scheduler token shortfall / target scheduler token 序列 mismatch "
        "是正确性失败，不再用目标客户端文本相同来放行；第一次 Pilot 的 B 组在"
        "第二个 token 位置缺少 `2326`，原因未确定，保留为失败。最终正式运行"
        "目标 token/文本一致。长请求 1 Token 的客户端文本差异单列，"
        "可能与 BF16 数值路径有关，现有证据不能独立确认。",
        "",
        "## Phase 窗口汇总（每个 Repeat 内求值，再跨 Repeat 取中位数/范围）",
        "",
        "| group | period | prefill MAE | decode MAE | exact | low5 | target max | long TTFT | request goodput | aggregate TPS | prefill entries |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    metrics = [
        "prefill_mae_ms", "decode_mae_ms", "exact_rate", "low5_rate",
        "target_max_gap_ms", "long_ttft_ms",
        "request_level_slo_goodput_tps", "aggregate_output_tps",
        "prefill_entries",
    ]
    for group in groups:
        for period in ("initial", "learning", "late"):
            values = period_curves.get(group, {}).get(period, {})
            lines.append(
                f"| {group} | {period} | " + " | ".join(
                    _triple(values.get(metric)) for metric in metrics) + " |")
    lines.extend([
        "",
        "## 配对差异（left - right；每个周期按 repeat 配对后取中位数/范围）",
        "",
        "| pair | period | prefill MAE | decode MAE | target max | long TTFT | request goodput | aggregate TPS |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    pair_metrics = [
        "prefill_mae_ms", "decode_mae_ms", "target_max_gap_ms",
        "long_ttft_ms", "request_level_slo_goodput_tps",
        "aggregate_output_tps",
    ]
    for pair, periods in pairs.items():
        for period in ("initial", "learning", "late"):
            values = periods.get(period, {})
            lines.append(
                f"| {pair} | {period} | " + " | ".join(
                    _triple(values.get(metric)) for metric in pair_metrics)
                + " |")
    lines.extend([
        "",
        "## 每个 Repeat 的请求级 Goodput",
        "",
        "| group | repeat | request goodput | token goodput | request pass | aggregate TPS |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for run in runs:
        level = run["run_level"]
        lines.append(
            f"| {run['group']} | {run['repeat_id']} | "
            f"{_fmt(level.get('request_level_slo_goodput_tps'))} | "
            f"{_fmt(level.get('token_level_goodput_tps'))} | "
            f"{_fmt(level.get('request_pass_rate'))} | "
            f"{_fmt(level.get('aggregate_output_tps'))} |")
    lines.extend([
        "",
        "## 图表",
        "",
        *[
            f"- [{filename}](curves/{filename})"
            for filename, metric in (
                ("prefill_mae.svg", "prefill_mae_ms"),
                ("decode_mae.svg", "decode_mae_ms"),
                ("exact_rate.svg", "exact_rate"),
                ("low5_rate.svg", "low5_rate"),
                ("target_max_gap.svg", "target_max_gap_ms"),
                ("long_ttft.svg", "long_ttft_ms"),
                ("avg_chunk_tokens.svg", "long_prefill_chunk_avg_tokens"),
                ("chunk_count.svg", "long_prefill_chunk_count"),
                ("request_goodput.svg", "target_request_goodput_tps"),
                ("trigger_delay.svg", "trigger_observation_delay_ms"),
                ("target_progress.svg", "target_tokens_at_long_start"),
            )
            if metric in charts
        ],
        "",
        "## 定义",
        "",
        *[f"- `{key}`: {value}" for key, value in DEFINITIONS.items()],
        "",
        "成本表、每 Episode 原始指标、每决策候选和 reset 证据均在 "
        "`analysis.json` 与原始 `scheduler.jsonl` / `episodes.jsonl` 中。",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _resolve_phase(root: Path) -> Path:
    if any((child / "run.json").exists()
           for child in root.iterdir() if child.is_dir()):
        return root
    for name in ("formal", "pilot"):
        candidate = root / name
        if candidate.is_dir() and any(
                (child / "run.json").exists()
                for child in candidate.iterdir() if child.is_dir()):
            return candidate
    raise RuntimeError(f"未找到包含 run.json 的 phase 目录：{root}")


def analyze(root: Path) -> int:
    root = Path(root).resolve()
    phase_dir = _resolve_phase(root)
    run_dirs = sorted(
        child for child in phase_dir.iterdir()
        if child.is_dir() and (child / "run.json").exists())
    if not run_dirs:
        raise RuntimeError(f"没有 run 目录：{phase_dir}")
    runs = [_run_summary(run_dir) for run_dir in run_dirs]
    groups = sorted({str(run["group"]) for run in runs})
    curves, period_curves, pairs, group_info = _group_summaries(runs)
    correctness = _global_correctness(runs)
    charts = _write_charts(phase_dir, curves)
    analysis = {
        "phase": phase_dir.name,
        "phase_dir": str(phase_dir),
        "definitions": DEFINITIONS,
        "groups": groups,
        "runs": runs,
        "curves": curves,
        "periods": period_curves,
        "pairs": pairs,
        "group_info": group_info,
        "correctness": correctness,
        "charts": charts,
    }
    (phase_dir / "analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2),
        encoding="utf-8")
    _write_markdown(
        phase_dir / "analysis.md", phase=phase_dir.name, runs=runs,
        period_curves=period_curves, pairs=pairs,
        correctness=correctness, charts=charts, groups=groups)
    print(json.dumps({
        "phase": phase_dir.name,
        "runs": len(runs),
        "groups": groups,
        "charts": len(charts),
        "correctness": {
            "target_correctness_pass": correctness["target_correctness_pass"],
            "target_text_mismatch": correctness[
                "target_client_text_mismatch_episodes"],
            "scheduler_token_mismatch": correctness[
                "target_scheduler_token_mismatch_episodes"],
            "shortfall": correctness[
                "target_scheduler_shortfall_episodes"],
            "long_bf16_text_mismatch": correctness[
                "long_client_text_mismatch_episodes"],
        },
        "analysis_json": str(phase_dir / "analysis.json"),
        "analysis_md": str(phase_dir / "analysis.md"),
    }, ensure_ascii=False))
    return 0 if correctness["target_correctness_pass"] else 1


def _main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="input", required=True)
    args = parser.parse_args()
    return analyze(Path(args.input))


if __name__ == "__main__":
    raise SystemExit(_main())
