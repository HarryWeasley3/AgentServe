"""P3.4 analysis: ARR, decode-priority delivery and the 2x2 comparison.

The generic P3 analyzer already computes client-visible gaps, SLO goodput,
long-request TTFT and per-episode prefill traces.  This module keeps those
definitions and adds the mechanisms introduced in P3.4:

- ARR decisions, candidate fits, forced/exploration guards and invariant
  violations reconstructed from ``schedule.p2``;
- prediction residuals for the completed round-trip table and the D pending
  token table;
- decode-priority eager delivery duration and its distance to the next
  scheduling decision;
- the optional CPU-forward / CUDA-Event observation records.

All inputs are the raw JSONL artifacts plus ``run.json``.  The module has no
torch/minisgl dependency and runs on the Windows CPU workstation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import p1_3060 as p1
import p2_analyze as p2
import p3_analyze as p3a

POLICY_ARR = "adaptive_round_robin"
POLICY_RR = "round_robin"

PRIMARY_METRICS = (
    "target_max_gap_ms",
    "target_max_gap_worst_ms",
    "request_pass_rate",
    "long_client_ttft_ms",
    "long_server_prefill_ms",
    "request_level_slo_goodput_tps",
    "token_level_goodput_tps",
    "aggregate_output_tps",
    "target_engine_p95_ms",
    "long_prefill_chunk_avg_tokens",
    "long_prefill_chunk_count",
)

ERROR_METRICS = (
    "target_max_gap_ms",
    "target_max_gap_worst_ms",
    "request_pass_rate",
    "long_client_ttft_ms",
    "long_server_prefill_ms",
    "request_level_slo_goodput_tps",
    "token_level_goodput_tps",
    "aggregate_output_tps",
    "target_engine_p95_ms",
)

PAIRS = (
    ("B", "A", "decode_priority_at_rr"),
    ("C", "D", "decode_priority_at_arr"),
    ("D", "A", "arr_without_decode_priority"),
    ("C", "B", "arr_with_decode_priority"),
    ("F", "E", "decode_priority_at_fixed_64"),
    ("H", "G", "decode_priority_at_fixed_2048"),
    ("E", "A", "fixed_64_vs_512"),
    ("A", "G", "fixed_512_vs_2048"),
    ("D", "E", "arr_vs_fixed_64_without_decode_priority"),
    ("G", "D", "fixed_2048_vs_arr_without_decode_priority"),
    ("C", "F", "arr_vs_fixed_64_with_decode_priority"),
    ("H", "C", "fixed_2048_vs_arr_with_decode_priority"),
)

CHART_METRICS = {
    "target_max_gap.svg": (
        "每 Episode 的目标最大内容输出间隔（重复中位数）",
        "Target max content gap (ms)",
        "target_content_max_gap_all_ms",
    ),
    "long_ttft.svg": (
        "每 Episode 的长请求客户端 TTFT（重复中位数）",
        "Long request client TTFT (ms)",
        "long_client_ttft_ms",
    ),
    "long_chunk_avg.svg": (
        "每 Episode 的长请求平均 Prefill 分片大小（重复中位数）",
        "Average chunk tokens",
        "long_prefill_chunk_avg_tokens",
    ),
    "long_chunk_count.svg": (
        "每 Episode 的长请求 Prefill 分片数量（重复中位数）",
        "Prefill chunks",
        "long_prefill_chunk_count",
    ),
    "request_goodput.svg": (
        "每 Episode 的目标请求级 Goodput（重复中位数）",
        "Target request goodput (tok/s)",
        "target_request_goodput_tps",
    ),
    "aggregate_tps.svg": (
        "每 Episode 的 Episode 级聚合输出吞吐（重复中位数）",
        "Aggregate output tok/s",
        "target_aggregate_output_tps",
    ),
}

DEFINITIONS = {
    "target_max_gap_ms": (
        "per-run median across episodes of each target request's maximum "
        "client content gap"),
    "target_max_gap_worst_ms": "maximum client content gap in any episode",
    "request_pass_rate": (
        "fraction of target requests whose every client content gap is <= SLO"),
    "long_client_ttft_ms": "long request client time to first content",
    "long_server_prefill_ms": (
        "time from scheduler arrival to the first scheduler token"),
    "request_level_slo_goodput_tps": (
        "target content tokens from requests with no SLO violation divided by "
        "the sum of all target request E2E seconds"),
    "token_level_goodput_tps": (
        "target content tokens not following a violating interval divided by "
        "target E2E seconds"),
    "aggregate_output_tps": (
        "(target + long scheduler output tokens) / episode wall time"),
    "arr_cycle_observation": (
        "complete round-trip wall time from a Prefill decision to delivery of "
        "the next token for requests that were decoding at the decision"),
    "arr_pending_observation": (
        "D-only interval from a Prefill decision to delivery of the already "
        "submitted pending decode token under the original overlap order"),
    "decode_priority_eager": (
        "time spent inside the original result-processing path when the "
        "previous decode batch is delivered before the next permitted Prefill"),
    "p34_gpu": (
        "per-batch CPU forward wall time and engine-stream CUDA Event duration; "
        "the two are separate measurements and are never added"),
}


def _range(values: Iterable[Any]) -> dict[str, Any]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {"count": 0, "min": None, "median": None, "max": None}
    return {
        "count": len(clean),
        "min": min(clean),
        "median": statistics.median(clean),
        "max": max(clean),
    }


def _value_stats(values: Iterable[Any]) -> dict[str, Any]:
    stats = p2._stats(values)
    return stats


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _normalize_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off", ""):
        return False
    return None


def _error_summary(records: list[dict[str, Any]]) -> tuple[dict[str, Any], list[float]]:
    """Summarize actual - predicted residuals for one observation table."""
    valid = [
        record for record in records
        if record.get("valid")
        and record.get("actual_ms") is not None
        and record.get("predicted_ms") is not None
    ]
    errors = [
        float(record["actual_ms"]) - float(record["predicted_ms"])
        for record in valid
    ]
    abs_errors = [abs(value) for value in errors]
    sources = Counter(str(record.get("source")) for record in valid)
    invalid_reasons = Counter(
        str(record.get("invalid_reason"))
        for record in records
        if not record.get("valid")
    )
    explore = [record for record in valid if record.get("explore")]
    normal = [record for record in valid if not record.get("explore")]
    forced = [record for record in valid if record.get("forced")]

    def block(items: list[dict[str, Any]]) -> dict[str, Any]:
        residuals = [
            float(item["actual_ms"]) - float(item["predicted_ms"])
            for item in items
        ]
        return {
            "count": len(items),
            "mae_ms": (statistics.fmean(abs(v) for v in residuals)
                       if residuals else None),
            "bias_ms": statistics.fmean(residuals) if residuals else None,
        }

    summary = {
        "records": len(records),
        "valid": len(valid),
        "mae_ms": statistics.fmean(abs_errors) if abs_errors else None,
        "bias_ms": statistics.fmean(errors) if errors else None,
        "residual_ms": _value_stats(errors),
        "abs_error_ms": _value_stats(abs_errors),
        "actual_ms": _value_stats(
            float(record["actual_ms"]) for record in valid),
        "predicted_ms": _value_stats(
            float(record["predicted_ms"]) for record in valid),
        "underestimate_gt5_count": sum(1 for value in errors if value > 5.0),
        "underestimate_gt5_rate": _rate(
            sum(1 for value in errors if value > 5.0), len(errors)),
        "sources": dict(sorted(sources.items())),
        "source_rates": {
            key: count / len(valid) for key, count in sorted(sources.items())
        } if valid else {},
        "invalid_reasons": dict(sorted(invalid_reasons.items())),
        "model_updated_false": sum(
            1 for record in valid if record.get("model_updated") is False),
        "outlier_clipped": sum(
            1 for record in valid if record.get("outlier_clipped")),
        "explore": block(explore),
        "non_explore": block(normal),
        "forced": block(forced),
    }
    return summary, errors


def _cycle_records(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records = []
    for event in events:
        if event.get("e") != "arr_cycle_observation":
            continue
        records.append({
            "valid": bool(event.get("valid")),
            "actual_ms": event.get("actual_ms"),
            "predicted_ms": event.get("predicted_ms"),
            "source": event.get("predicted_source"),
            "reason": event.get("reason"),
            "forced": event.get("forced"),
            "explore": event.get("explore"),
            "model_updated": event.get("model_updated"),
            "outlier_clipped": event.get("outlier_clipped"),
            "invalid_reason": event.get("invalid_reason"),
            "actual_tokens": event.get("actual_tokens"),
            "actual_p1_skip": event.get("actual_p1_skip"),
            "actual_context_tokens": event.get("actual_context_tokens"),
            "pending_token_wait": event.get("pending_token_wait"),
            "episode_id": event.get("episode_id"),
        })
    return records


def _pending_records(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records = []
    for event in events:
        if event.get("e") != "arr_pending_observation":
            continue
        records.append({
            "valid": bool(event.get("valid")),
            "actual_ms": event.get("actual_ms"),
            "predicted_ms": event.get("predicted_ms"),
            "source": event.get("predicted_pending_source"),
            "cycle_source": event.get("predicted_cycle_source"),
            "reason": event.get("reason"),
            "forced": False,
            "explore": False,
            "model_updated": event.get("model_updated"),
            "outlier_clipped": event.get("outlier_clipped"),
            "invalid_reason": event.get("invalid_reason"),
            "planned_decision": event.get("planned_decision"),
            "actual_decision": event.get("actual_decision"),
            "prefill_executed": event.get("prefill_executed"),
            "actual_tokens": event.get("actual_tokens"),
            "episode_id": event.get("episode_id"),
        })
    return records


def _eager_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    eager_positions = []
    records = []
    for index, event in enumerate(events):
        if event.get("e") != "decode_priority_eager":
            continue
        eager_positions.append((index, event))
        records.append(event)
    durations = [
        float(record["duration_ms"]) for record in records
        if record.get("duration_ms") is not None
    ]
    gaps = []
    schedule_indexes = [
        (index, event.get("p2") or {})
        for index, event in enumerate(events)
        if event.get("e") == "schedule"
        and isinstance(event.get("p2"), dict)
    ]
    for index, record in eager_positions:
        end = record.get("end_perf")
        if end is None:
            continue
        next_decision = None
        for schedule_index, decision in schedule_indexes:
            if schedule_index <= index:
                continue
            start = decision.get("decision_start_perf")
            if start is not None:
                next_decision = float(start)
                break
        if next_decision is not None:
            gaps.append((next_decision - float(end)) * 1000.0)
    batch_seqs = [
        int(record["batch_seq"]) for record in records
        if record.get("batch_seq") is not None
    ]
    duplicate_batch_seqs = sorted(
        {seq for seq, count in Counter(batch_seqs).items() if count > 1})
    violations = []
    scheduled = {decision.get("batch_seq"): event
                 for event in events if event.get("e") == "schedule"
                 and (decision := event.get("p2"))}
    p35 = any(e.get("e") == "boot" and _normalize_bool(e.get("p35"))
              for e in events)
    closed = set()
    for record in records:
        if record.get("phase") != "decode":
            violations.append({
                "batch_seq": record.get("batch_seq"),
                "reason": "eager_non_decode_phase",
            })
        seq = record.get("batch_seq")
        previous = record.get("closes_prefill_seq")
        if previous is not None:
            prefill = scheduled.get(previous, {})
            decode = scheduled.get(seq, {})
            if (not p35 or prefill.get("phase") != "prefill"
                    or not prefill.get("decoding") or seq != previous + 1
                    or decode.get("phase") != "decode"
                    or not set(record.get("token_uids", ())).intersection(
                        r[0] for r in decode.get("reqs", ()))):
                violations.append({"batch_seq": seq, "reason": "invalid_turn_close"})
            else:
                closed.add(previous)
        elif not (record.get("prefill_runnable")
                  and record.get("decode_runnable")):
            violations.append({
                "batch_seq": record.get("batch_seq"),
                "reason": "eager_without_both_runnable",
            })
    if p35 and any(e.get("e") == "boot" and _normalize_bool(e.get("decode_priority"))
                   for e in events):
        for seq, event in scheduled.items():
            if (event.get("phase") == "prefill" and event.get("decoding")
                    and seq not in closed):
                violations.append({"batch_seq": seq, "reason": "missing_turn_close"})
    return {
        "closed_turns": len(closed),
        "count": len(records),
        "duration_ms": _value_stats(durations),
        "next_decision_gap_ms": _value_stats(gaps),
        "policies": dict(Counter(str(r.get("policy")) for r in records)),
        "duplicate_batch_seqs": duplicate_batch_seqs,
        "violations": violations,
        "batch_seq_count": len(set(batch_seqs)),
        "_durations": durations,
        "_gaps": gaps,
    }


def _gpu_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    categories: dict[str, dict[str, list[float]]] = {}
    status_counts = Counter()
    cuda_errors = 0
    query_errors = 0
    elapsed_errors = 0
    batch_seqs: list[int] = []
    for event in events:
        if event.get("e") != "p34_gpu":
            continue
        phase = str(event.get("phase"))
        if phase == "decode":
            category = "decode"
        elif event.get("p1_skip"):
            category = "prefill_skip"
        else:
            category = "prefill"
        bucket = categories.setdefault(
            category, {"cpu_ms": [], "gpu_ms": []})
        if event.get("cpu_ms") is not None:
            bucket["cpu_ms"].append(float(event["cpu_ms"]))
        if event.get("gpu_ms") is not None:
            bucket["gpu_ms"].append(float(event["gpu_ms"]))
        status_counts[str(event.get("query_status"))] += 1
        if event.get("cuda_error"):
            cuda_errors += 1
        if event.get("query_status") == "query_error":
            query_errors += 1
        if event.get("query_status") == "elapsed_error":
            elapsed_errors += 1
        if event.get("batch_seq") is not None:
            batch_seqs.append(int(event["batch_seq"]))
    summary_categories = {}
    for category, bucket in sorted(categories.items()):
        summary_categories[category] = {
            "cpu_ms": _value_stats(bucket["cpu_ms"]),
            "gpu_ms": _value_stats(bucket["gpu_ms"]),
            "cpu_count": len(bucket["cpu_ms"]),
            "gpu_count": len(bucket["gpu_ms"]),
            "_cpu": bucket["cpu_ms"],
            "_gpu": bucket["gpu_ms"],
        }
    return {
        "records": sum(status_counts.values()),
        "query_status": dict(sorted(status_counts.items())),
        "cuda_error_count": cuda_errors,
        "query_error_count": query_errors,
        "elapsed_error_count": elapsed_errors,
        "duplicate_batch_seqs": sorted(
            {seq for seq, count in Counter(batch_seqs).items() if count > 1}),
        "categories": summary_categories,
    }


def _arr_decision_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    decisions = []
    for event in events:
        if event.get("e") != "schedule":
            continue
        p2_fields = event.get("p2")
        if not isinstance(p2_fields, dict):
            continue
        if p2_fields.get("policy") != POLICY_ARR:
            continue
        decisions.append(p2_fields)
    planned = Counter()
    actual = Counter()
    reasons = Counter()
    chunk_budgets = Counter()
    candidate_fits: dict[str, dict[str, int]] = {}
    candidate_evaluations = 0
    observed_candidates = 0
    unobserved_candidates = 0
    prediction_sources = Counter()
    must_decode_violations: list[Any] = []
    must_decode_flag_missing: list[Any] = []
    consecutive_prefill: list[Any] = []
    must_decode_actual_violations: list[Any] = []
    previous: dict[str, Any] | None = None
    max_decode_streak = 0
    pending_token_wait_count = 0
    evaluated_count = 0
    fallback_count = 0
    for decision in decisions:
        planned_decision = decision.get("planned_decision") or decision.get("decision")
        actual_decision = decision.get("actual_decision") or planned_decision
        planned[str(planned_decision)] += 1
        actual[str(actual_decision)] += 1
        reasons[str(decision.get("reason"))] += 1
        if decision.get("chunk_budget") is not None:
            chunk_budgets[str(int(decision["chunk_budget"]))] += 1
        if decision.get("decode_streak_before") is not None:
            max_decode_streak = max(
                max_decode_streak, int(decision["decode_streak_before"]))
        if decision.get("pending_token_wait"):
            pending_token_wait_count += 1
        if decision.get("evaluated"):
            evaluated_count += 1
        if decision.get("fallback"):
            fallback_count += 1
        for candidate in decision.get("candidates") or []:
            candidate_evaluations += 1
            if candidate.get("observed"):
                observed_candidates += 1
            else:
                unobserved_candidates += 1
            prediction_sources[str(candidate.get("cycle_source"))] += 1
            budget_key = str(candidate.get("budget"))
            bucket = candidate_fits.setdefault(
                budget_key, {"evaluations": 0, "fits": 0})
            bucket["evaluations"] += 1
            if candidate.get("fits"):
                bucket["fits"] += 1
        both_runnable = bool(
            decision.get("prefill_runnable") and decision.get("decode_runnable"))
        if (decision.get("must_decode_before")
                and both_runnable
                and planned_decision != "decode"):
            must_decode_violations.append(decision.get("batch_seq"))
        if (decision.get("must_decode_before")
                and both_runnable
                and actual_decision == "prefill"):
            must_decode_actual_violations.append(decision.get("batch_seq"))
        if previous is not None:
            prev_both = bool(
                previous.get("prefill_runnable")
                and previous.get("decode_runnable"))
            if (previous.get("actual_decision") == "prefill"
                    and prev_both and both_runnable
                    and decision.get("must_decode_before") is not True):
                must_decode_flag_missing.append(decision.get("batch_seq"))
            if (previous.get("actual_decision") == "prefill"
                    and prev_both and actual_decision == "prefill"
                    and decision.get("decode_runnable")):
                consecutive_prefill.append(decision.get("batch_seq"))
        previous = decision
    return {
        "decisions": len(decisions),
        "planned": dict(sorted(planned.items())),
        "actual": dict(sorted(actual.items())),
        "reasons": dict(sorted(reasons.items())),
        "chunk_budgets": dict(sorted(
            chunk_budgets.items(), key=lambda item: int(item[0]))),
        "forced_count": sum(
            1 for decision in decisions if decision.get("forced")),
        "explore_count": sum(
            1 for decision in decisions if decision.get("explore")),
        "explore_actual_count": sum(
            1 for decision in decisions
            if decision.get("explore") and decision.get("actual_decision") == "prefill"),
        "starvation_guard_count": sum(
            1 for decision in decisions
            if decision.get("reason") == "starvation_guard"),
        "no_slack_count": sum(
            1 for decision in decisions
            if decision.get("reason") == "no_slack"),
        "must_decode_count": sum(
            1 for decision in decisions if decision.get("must_decode_before")),
        "decode_priority_count": sum(
            1 for decision in decisions if decision.get("decode_priority")),
        "pending_token_wait_count": pending_token_wait_count,
        "evaluated_count": evaluated_count,
        "fallback_count": fallback_count,
        "candidate_evaluations": candidate_evaluations,
        "observed_candidates": observed_candidates,
        "unobserved_candidates": unobserved_candidates,
        "prediction_sources": dict(sorted(prediction_sources.items())),
        "candidate_fits": dict(sorted(
            candidate_fits.items(), key=lambda item: int(item[0]))),
        "must_decode_violations": must_decode_violations[:10],
        "must_decode_actual_violations": must_decode_actual_violations[:10],
        "must_decode_flag_missing": must_decode_flag_missing[:10],
        "consecutive_prefill": consecutive_prefill[:10],
        "max_decode_streak_before": max_decode_streak,
        "slack_ms": _value_stats(
            decision.get("slack_ms") for decision in decisions
            if decision.get("slack_ms") is not None),
    }


def _boot_checks(
    run: dict[str, Any], boot: dict[str, Any],
) -> list[dict[str, Any]]:
    item = run.get("item") or {}
    expected_policy = item.get("policy") or run.get("policy")
    expected_mode = item.get("mode") or run.get("mode")
    expected_dp = bool(item.get("decode_priority", False))
    expected_budget = int(item.get("budget") or run.get("budget") or 0)
    checks = [
        ("scheduler_policy", boot.get("scheduler_policy"), expected_policy),
        ("p1_mode", boot.get("p1_mode"), expected_mode),
        ("max_extend_tokens", boot.get("max_extend_tokens"), expected_budget),
    ]
    # A P3.4 run always records the observation layer in boot, even when the
    # switch is off.  P3.2 items also carry decode_priority=False now (the
    # driver records it for every profile), so presence of the item field
    # alone must not turn a p3.2 run into a P3.4 configuration check.
    p34_item = (
        expected_policy == POLICY_ARR
        or boot.get("p34_profile") is not None
    )
    if item.get("p35"):
        checks.append(("p35", _normalize_bool(boot.get("p35")), True))
        if expected_policy == POLICY_ARR:
            checks.extend([
                ("arr_init_cycle_ms", boot.get("arr_init_cycle_ms"),
                 28.0 if expected_dp else 44.0),
                ("arr_init_cycle_ms_per_token", boot.get("arr_init_cycle_ms_per_token"), 0.03),
                ("arr_init_pending_ms", boot.get("arr_init_pending_ms"), 16.0),
                ("arr_init_pending_ms_per_token", boot.get("arr_init_pending_ms_per_token"), 0.0),
            ])
    if p34_item:
        checks.append((
            "decode_priority", _normalize_bool(boot.get("decode_priority")),
            expected_dp))
    if p34_item or boot.get("p34_profile") is not None:
        checks.append((
            "p34_profile", _normalize_bool(boot.get("p34_profile")), True))
    if expected_policy == POLICY_ARR:
        checks.extend([
            ("arr_slo_ms", boot.get("arr_slo_ms"), float(run.get("slo_ms") or 50.0)),
            ("arr_margin_ms", boot.get("arr_margin_ms"), 5.0),
            ("arr_candidates", boot.get("arr_candidates"),
             "64,128,256,512,1024,2048"),
            ("arr_max_decode_streak", boot.get("arr_max_decode_streak"), 8),
        ])
    mismatches = []
    for name, observed, expected in checks:
        if isinstance(observed, str) and isinstance(expected, str):
            same = observed.strip() == expected.strip()
        elif isinstance(expected, float):
            try:
                same = observed is not None and math.isclose(
                    float(observed), expected, rel_tol=1e-9, abs_tol=1e-9)
            except (TypeError, ValueError):
                same = False
        elif isinstance(expected, int) and not isinstance(expected, bool):
            try:
                same = observed is not None and int(observed) == expected
            except (TypeError, ValueError):
                same = False
        else:
            same = observed == expected
        if not same:
            mismatches.append({
                "field": name, "observed": observed, "expected": expected})
    return mismatches


def _episode_compact(episode: dict[str, Any]) -> dict[str, Any]:
    return {
        "episode_id": episode.get("episode_id"),
        "target_content_max_gap_all_ms": episode.get(
            "target_content_max_gap_all_ms"),
        "target_content_pass_all": episode.get("target_content_pass_all"),
        "long_client_ttft_ms": episode.get("long_client_ttft_ms"),
        "long_server_prefill_ms": episode.get("long_server_prefill_ms"),
        "long_prefill_chunks": episode.get("long_prefill_chunks") or [],
        "long_prefill_chunk_count": episode.get("long_prefill_chunk_count"),
        "long_prefill_chunk_avg_tokens": episode.get(
            "long_prefill_chunk_avg_tokens"),
        "target_request_good_tokens": episode.get(
            "target_request_good_tokens"),
        "target_token_good_tokens": episode.get("target_token_good_tokens"),
        "target_request_goodput_tps": (
            episode.get("target_request_good_tokens", 0)
            / episode["target_e2e_s"]
            if episode.get("target_e2e_s") else None),
        "target_token_goodput_tps": episode.get("target_token_goodput_tps"),
        "target_e2e_s": episode.get("target_e2e_s"),
        "episode_wall_s": episode.get("episode_wall_s"),
        "target_aggregate_output_tps": episode.get(
            "target_aggregate_output_tps"),
        "target_content_violations_all": episode.get(
            "target_content_violations_all"),
        "target_engine_itl_all": episode.get("target_engine_itl_all"),
        "target_prefix_matched": episode.get("target_prefix_matched"),
        "long_prefix_matched": episode.get("long_prefix_matched"),
        "validation_errors": episode.get("validation_errors") or [],
    }


def _run_p34(run_dir: Path) -> dict[str, Any]:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    events_payload = p1._read_jsonl(run_dir / "scheduler.jsonl")
    events = list(events_payload.get("items") or [])
    base = p3a._run_summary(run_dir)
    item = run.get("item") or {}
    episodes = base.get("episodes") or []
    run_level = base.get("run_level") or {}
    boot = next((e for e in events if e.get("e") == "boot"), {}) or {}
    cycle_records = _cycle_records(events)
    pending_records = _pending_records(events)
    cycle_summary, cycle_errors = _error_summary(cycle_records)
    pending_summary, pending_errors = _error_summary(pending_records)
    eager = _eager_summary(events)
    gpu = _gpu_summary(events)
    arr = _arr_decision_summary(events)
    if item.get("p35"):
        arr["budget_violations"] = []
        for event in events:
            decision = event.get("p2") or {}
            if event.get("e") != "schedule" or not decision.get("evaluated"):
                continue
            if decision.get("planned_decision") != "prefill":
                continue
            candidates = decision["candidates"]
            selected = next((r for r in candidates
                             if r["budget"] == decision.get("chunk_budget")), {})
            if decision.get("reason") == "starvation_guard":
                valid = (decision.get("forced") and not decision.get("explore")
                         and decision["decode_streak"] >= decision["max_decode_streak"]
                         and not any(r["fits"] for r in candidates)
                         and selected == candidates[0])
            else:
                valid = (not decision.get("forced") and selected.get("fits")
                         and selected.get("fits_current") and selected.get("fits_next"))
            if not valid:
                arr["budget_violations"].append(decision.get("batch_seq"))
    boot_mismatches = _boot_checks(run, boot)
    long_chunks = [
        int(chunk) for episode in episodes
        for chunk in (episode.get("long_prefill_chunks") or [])
    ]
    gaps = [
        float(ep["target_content_max_gap_all_ms"]) for ep in episodes
        if ep.get("target_content_max_gap_all_ms") is not None
    ]
    passes = [
        1.0 if ep.get("target_content_pass_all") else 0.0
        for ep in episodes
    ]
    long_ttft = [
        float(ep["long_client_ttft_ms"]) for ep in episodes
        if ep.get("long_client_ttft_ms") is not None
    ]
    record = {
        "run_name": run.get("run_name"),
        "group": run.get("group"),
        "repeat_id": run.get("repeat_id"),
        "policy": run.get("policy"),
        "decode_priority": bool(item.get("decode_priority", False)),
        "mode": run.get("mode"),
        "budget": run.get("budget"),
        "slo_ms": run.get("slo_ms"),
        "status": run.get("status"),
        "errors": run.get("errors") or [],
        "cleanup": run.get("cleanup"),
        "episode_count": len(episodes),
        "target_max_gap_ms": run_level.get("target_max_gap_ms"),
        "target_max_gap_worst_ms": max(gaps) if gaps else None,
        "target_content_violation_count": run_level.get(
            "target_content_violation_count"),
        "request_pass_rate": run_level.get("request_pass_rate"),
        "long_client_ttft_ms": run_level.get("long_client_ttft_ms"),
        "long_server_prefill_ms": run_level.get("long_server_prefill_ms"),
        "request_level_slo_goodput_tps": run_level.get(
            "request_level_slo_goodput_tps"),
        "token_level_goodput_tps": run_level.get("token_level_goodput_tps"),
        "aggregate_output_tps": run_level.get("aggregate_output_tps"),
        "target_engine_p95_ms": run_level.get("target_engine_p95_ms"),
        "target_engine_max_gap_ms": run_level.get("target_engine_max_gap_ms"),
        "long_prefill_chunk_avg_tokens": run_level.get(
            "long_prefill_chunk_avg_tokens"),
        "long_prefill_chunk_count": run_level.get(
            "long_prefill_chunk_count"),
        "target_content_max_gap_median_ms": (
            statistics.median(gaps) if gaps else None),
        "target_content_max_gap_episode_max_ms": max(gaps) if gaps else None,
        "target_content_pass_rate_episode_mean": (
            statistics.fmean(passes) if passes else None),
        "long_client_ttft_episode_median_ms": (
            statistics.median(long_ttft) if long_ttft else None),
        "long_chunk_tokens": {
            "count": len(long_chunks),
            "stats": _value_stats(long_chunks),
            "distribution": dict(sorted(Counter(long_chunks).items())),
        },
        "boot_checks": boot_mismatches,
        "p34_profile": _normalize_bool(boot.get("p34_profile")),
        "episodes_requested": run.get("episodes_requested"),
        "event_integrity": {
            "missing": events_payload.get("missing"),
            "bad_lines": events_payload.get("bad_lines"),
            "bad_detail": (events_payload.get("bad_detail") or [])[:3],
        },
        "episodes": [_episode_compact(episode) for episode in episodes],
        "arr": arr,
        "predictions": {
            "cycle": cycle_summary,
            "pending": pending_summary,
        },
        "eager": {
            key: value for key, value in eager.items()
            if not key.startswith("_")
        },
        "gpu": {
            key: value for key, value in gpu.items()
            if key != "categories"
        } | {
            "categories": {
                name: {key: value for key, value in category.items()
                       if not key.startswith("_")}
                for name, category in gpu["categories"].items()
            },
        },
        "scheduler_overhead": _scheduler_overhead(base, arr),
        # Private pools used only while aggregating groups.
        "_base": base,
        "_cycle_errors": cycle_errors,
        "_pending_errors": pending_errors,
        "_eager_durations": eager.get("_durations") or [],
        "_eager_gaps": eager.get("_gaps") or [],
        "_gpu_cpu": {
            category: list(bucket.get("_cpu") or [])
            for category, bucket in gpu["categories"].items()
        },
        "_gpu_gpu": {
            category: list(bucket.get("_gpu") or [])
            for category, bucket in gpu["categories"].items()
        },
    }
    return record


def _scheduler_overhead(
    base: dict[str, Any], arr: dict[str, Any],
) -> dict[str, Any] | None:
    """Keep the generic overhead block, but fix its episode-scoped count.

    ``p3_analyze`` attributes a decision to an episode through
    ``schedule.p2.episode_id``.  ARR (like Round Robin) has no episode control
    message and leaves that field unset, so the generic
    ``forced_prefill_count`` would silently be zero even when ARR did force.
    The run-level ARR mechanism summary is authoritative here.
    """
    payload = base.get("scheduler_overhead")
    if not isinstance(payload, dict):
        return payload
    if not arr.get("decisions"):
        return payload
    return {
        **payload,
        "forced_prefill_count": int(arr.get("forced_count") or 0),
        "forced_prefill_source": "arr_run_aggregate",
    }


def _merge_counts(counter_values: Iterable[dict[str, int]]) -> dict[str, int]:
    merged: Counter[str] = Counter()
    for value in counter_values:
        merged.update({str(key): int(count) for key, count in value.items()})
    return dict(sorted(merged.items()))


def _merge_arr(runs: list[dict[str, Any]]) -> dict[str, Any]:
    arrs = [run.get("arr") or {} for run in runs]
    candidate_fits: dict[str, dict[str, int]] = {}
    for arr in arrs:
        for budget, values in (arr.get("candidate_fits") or {}).items():
            bucket = candidate_fits.setdefault(
                budget, {"evaluations": 0, "fits": 0})
            bucket["evaluations"] += int(values.get("evaluations", 0))
            bucket["fits"] += int(values.get("fits", 0))
    return {
        "decisions": sum(int(arr.get("decisions") or 0) for arr in arrs),
        "planned": _merge_counts(arr.get("planned") or {} for arr in arrs),
        "actual": _merge_counts(arr.get("actual") or {} for arr in arrs),
        "reasons": _merge_counts(arr.get("reasons") or {} for arr in arrs),
        "chunk_budgets": _merge_counts(
            arr.get("chunk_budgets") or {} for arr in arrs),
        "forced_count": sum(int(arr.get("forced_count") or 0) for arr in arrs),
        "explore_count": sum(
            int(arr.get("explore_count") or 0) for arr in arrs),
        "explore_actual_count": sum(
            int(arr.get("explore_actual_count") or 0) for arr in arrs),
        "starvation_guard_count": sum(
            int(arr.get("starvation_guard_count") or 0) for arr in arrs),
        "no_slack_count": sum(
            int(arr.get("no_slack_count") or 0) for arr in arrs),
        "must_decode_count": sum(
            int(arr.get("must_decode_count") or 0) for arr in arrs),
        "decode_priority_count": sum(
            int(arr.get("decode_priority_count") or 0) for arr in arrs),
        "pending_token_wait_count": sum(
            int(arr.get("pending_token_wait_count") or 0) for arr in arrs),
        "evaluated_count": sum(
            int(arr.get("evaluated_count") or 0) for arr in arrs),
        "fallback_count": sum(
            int(arr.get("fallback_count") or 0) for arr in arrs),
        "candidate_evaluations": sum(
            int(arr.get("candidate_evaluations") or 0) for arr in arrs),
        "observed_candidates": sum(
            int(arr.get("observed_candidates") or 0) for arr in arrs),
        "unobserved_candidates": sum(
            int(arr.get("unobserved_candidates") or 0) for arr in arrs),
        "prediction_sources": _merge_counts(
            arr.get("prediction_sources") or {} for arr in arrs),
        "candidate_fits": dict(sorted(
            candidate_fits.items(), key=lambda item: int(item[0]))),
        "must_decode_violations": [
            item for arr in arrs for item in arr.get("must_decode_violations") or []],
        "must_decode_actual_violations": [
            item for arr in arrs
            for item in arr.get("must_decode_actual_violations") or []],
        "must_decode_flag_missing": [
            item for arr in arrs
            for item in arr.get("must_decode_flag_missing") or []],
        "consecutive_prefill": [
            item for arr in arrs for item in arr.get("consecutive_prefill") or []],
        "max_decode_streak_before": max(
            [int(arr.get("max_decode_streak_before") or 0) for arr in arrs]
            or [0]),
    }


def _group_summary(runs: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = {
        metric: _range(run.get(metric) for run in runs)
        for metric in PRIMARY_METRICS
    }
    episodes = [
        episode for run in runs for episode in (run.get("episodes") or [])
    ]
    episode_gaps = [
        float(ep["target_content_max_gap_all_ms"]) for ep in episodes
        if ep.get("target_content_max_gap_all_ms") is not None
    ]
    episode_passes = [
        1.0 if ep.get("target_content_pass_all") else 0.0
        for ep in episodes
    ]
    long_ttft = [
        float(ep["long_client_ttft_ms"]) for ep in episodes
        if ep.get("long_client_ttft_ms") is not None
    ]
    long_prefill = [
        float(ep["long_server_prefill_ms"]) for ep in episodes
        if ep.get("long_server_prefill_ms") is not None
    ]
    long_chunks = [
        int(chunk) for run in runs
        for chunk in (run.get("long_chunk_tokens") or {}).get("distribution", {})
        for _ in range(int((run.get("long_chunk_tokens") or {}).get(
            "distribution", {}).get(chunk, 0)))
    ]
    cycle_errors = [
        value for run in runs for value in run.get("_cycle_errors") or []
    ]
    pending_errors = [
        value for run in runs for value in run.get("_pending_errors") or []
    ]

    def error_block(errors: list[float], records: int,
                    valid_count: int) -> dict[str, Any]:
        abs_errors = [abs(value) for value in errors]
        return {
            "records": records,
            "valid": valid_count,
            "mae_ms": (statistics.fmean(abs_errors) if abs_errors else None),
            "bias_ms": (statistics.fmean(errors) if errors else None),
            "abs_error_ms": _value_stats(abs_errors),
            "residual_ms": _value_stats(errors),
            "underestimate_gt5_count": sum(1 for value in errors if value > 5.0),
            "underestimate_gt5_rate": _rate(
                sum(1 for value in errors if value > 5.0), len(errors)),
        }

    cycle_summary, pending_summary = (
        error_block(
            cycle_errors,
            sum(int(run["predictions"]["cycle"]["records"]) for run in runs),
            sum(int(run["predictions"]["cycle"]["valid"]) for run in runs),
        ),
        error_block(
            pending_errors,
            sum(int(run["predictions"]["pending"]["records"]) for run in runs),
            sum(int(run["predictions"]["pending"]["valid"]) for run in runs),
        ),
    )
    eager_durations = [
        value for run in runs for value in run.get("_eager_durations") or []
    ]
    eager_gaps = [
        value for run in runs for value in run.get("_eager_gaps") or []
    ]
    gpu_categories: dict[str, dict[str, Any]] = {}
    categories = sorted({
        category for run in runs
        for category in (run.get("gpu", {}).get("categories") or {})
    })
    for category in categories:
        cpu = [
            value for run in runs
            for value in (run.get("_gpu_cpu") or {}).get(category, [])
        ]
        gpu = [
            value for run in runs
            for value in (run.get("_gpu_gpu") or {}).get(category, [])
        ]
        gpu_categories[category] = {
            "cpu_ms": _value_stats(cpu),
            "gpu_ms": _value_stats(gpu),
            "cpu_count": len(cpu),
            "gpu_count": len(gpu),
        }
    return {
        "run_count": len(runs),
        "metrics": metrics,
        "episode_pooled": {
            "count": len(episodes),
            "target_max_gap_ms": _value_stats(episode_gaps),
            "request_pass_rate": (
                statistics.fmean(episode_passes) if episode_passes else None),
            "long_client_ttft_ms": _value_stats(long_ttft),
            "long_server_prefill_ms": _value_stats(long_prefill),
        },
        "long_chunk_tokens": {
            "count": len(long_chunks),
            "stats": _value_stats(long_chunks),
            "distribution": dict(sorted(Counter(long_chunks).items())),
        },
        "arr": _merge_arr(runs),
        "prediction_pooled": {
            "cycle": cycle_summary,
            "pending": pending_summary,
            "cycle_sources": _merge_counts(
                run["predictions"]["cycle"].get("sources") or {}
                for run in runs),
            "pending_sources": _merge_counts(
                run["predictions"]["pending"].get("sources") or {}
                for run in runs),
            "cycle_outlier_clipped": sum(
                int(run["predictions"]["cycle"].get("outlier_clipped") or 0)
                for run in runs),
            "pending_outlier_clipped": sum(
                int(run["predictions"]["pending"].get("outlier_clipped") or 0)
                for run in runs),
            "cycle_model_updated_false": sum(
                int(run["predictions"]["cycle"].get("model_updated_false") or 0)
                for run in runs),
        },
        "eager": {
            "count": sum(
                int((run.get("eager") or {}).get("count") or 0)
                for run in runs),
            "duration_ms": _value_stats(eager_durations),
            "next_decision_gap_ms": _value_stats(eager_gaps),
            "duplicate_batch_seqs": [
                item for run in runs
                for item in (run.get("eager") or {}).get(
                    "duplicate_batch_seqs") or []],
            "violations": [
                item for run in runs
                for item in (run.get("eager") or {}).get("violations") or []],
        },
        "gpu": {
            "query_status": _merge_counts(
                (run.get("gpu") or {}).get("query_status") or {}
                for run in runs),
            "cuda_error_count": sum(
                int((run.get("gpu") or {}).get("cuda_error_count") or 0)
                for run in runs),
            "duplicate_batch_seqs": [
                item for run in runs
                for item in (run.get("gpu") or {}).get(
                    "duplicate_batch_seqs") or []],
            "categories": gpu_categories,
        },
    }


def _paired_differences(
    runs: list[dict[str, Any]], pairs: tuple[tuple[str, str, str], ...] = PAIRS,
) -> dict[str, Any]:
    by_group: dict[str, dict[int, dict[str, Any]]] = {}
    for run in runs:
        group = str(run["group"])
        repeat = int(run["repeat_id"])
        by_group.setdefault(group, {})[repeat] = run
    result = {}
    for left, right, label in pairs:
        if left not in by_group or right not in by_group:
            continue
        repeats = sorted(set(by_group[left]) & set(by_group[right]))
        differences = {}
        for metric in ERROR_METRICS:
            values = []
            for repeat in repeats:
                left_value = by_group[left][repeat].get(metric)
                right_value = by_group[right][repeat].get(metric)
                if left_value is not None and right_value is not None:
                    values.append(float(left_value) - float(right_value))
            differences[metric] = _range(values)
        result[f"{left}-{right}"] = {
            "label": label,
            "repeats": repeats,
            "differences": differences,
        }
    return result


def _global_checks(runs: list[dict[str, Any]]) -> dict[str, Any]:
    base_correctness = p3a._global_correctness(
        [run["_base"] for run in runs])
    boot_mismatches = [
        {"run": run["run_name"], "field": check["field"],
         "observed": check["observed"], "expected": check["expected"]}
        for run in runs for check in (run.get("boot_checks") or [])
    ]
    arr_violations = [
        {"run": run["run_name"], "kind": kind,
         "items": (run.get("arr") or {}).get(kind) or []}
        for run in runs
        for kind in (
            "must_decode_violations", "must_decode_actual_violations",
            "must_decode_flag_missing", "consecutive_prefill", "budget_violations")
        if (run.get("arr") or {}).get(kind)
    ]
    eager_violations = [
        {"run": run["run_name"], "duplicate_batch_seqs": run["eager"].get(
            "duplicate_batch_seqs"), "violations": run["eager"].get(
                "violations")}
        for run in runs
        if (run.get("eager") or {}).get("duplicate_batch_seqs")
        or (run.get("eager") or {}).get("violations")
    ]
    decode_priority_cover = []
    arr_cover = []
    arr_observation_cover = []
    observation_cover = []
    gpu_violations = []
    p34_phase = any(
        run.get("p34_profile") is True or run.get("policy") == POLICY_ARR
        for run in runs)
    for run in runs:
        expected_dp = bool(run.get("decode_priority"))
        eager_count = int((run.get("eager") or {}).get("count") or 0)
        if expected_dp and eager_count == 0:
            decode_priority_cover.append({
                "run": run["run_name"], "expected": True,
                "observed": eager_count})
        if not expected_dp and eager_count:
            decode_priority_cover.append({
                "run": run["run_name"], "expected": False,
                "observed": eager_count})
        arr_count = int((run.get("arr") or {}).get("decisions") or 0)
        if run.get("policy") == POLICY_ARR and arr_count == 0:
            arr_cover.append({
                "run": run["run_name"], "expected": POLICY_ARR,
                "observed": arr_count})
        if run.get("policy") != POLICY_ARR and arr_count:
            arr_cover.append({
                "run": run["run_name"], "expected": run.get("policy"),
                "observed": arr_count})
        if run.get("policy") == POLICY_ARR:
            cycle_records = int(
                (run.get("predictions") or {}).get("cycle", {}).get(
                    "records") or 0)
            if cycle_records == 0:
                arr_observation_cover.append({
                    "run": run["run_name"], "expected": ">0 cycle records",
                    "observed": cycle_records})
        gpu_summary = run.get("gpu") or {}
        if (gpu_summary.get("duplicate_batch_seqs")
                or gpu_summary.get("cuda_error_count")
                or gpu_summary.get("query_error_count")
                or gpu_summary.get("elapsed_error_count")):
            gpu_violations.append({
                "run": run["run_name"],
                "duplicate_batch_seqs": gpu_summary.get(
                    "duplicate_batch_seqs"),
                "cuda_error_count": gpu_summary.get("cuda_error_count"),
                "query_error_count": gpu_summary.get(
                    "query_error_count"),
                "elapsed_error_count": gpu_summary.get(
                    "elapsed_error_count"),
            })
        if p34_phase and run.get("p34_profile") is not True:
            observation_cover.append({
                "run": run["run_name"],
                "kind": "missing_p34_profile",
                "observed": run.get("p34_profile"),
            })
        if run.get("p34_profile") is True:
            if int(gpu_summary.get("records") or 0) == 0:
                observation_cover.append({
                    "run": run["run_name"],
                    "kind": "missing_p34_gpu_events",
                    "records": 0,
                })
            if run.get("policy") == POLICY_ARR:
                cycle = (run.get("predictions") or {}).get("cycle") or {}
                if not int(cycle.get("valid") or 0):
                    observation_cover.append({
                        "run": run["run_name"],
                        "kind": "arr_cycle_observation",
                        "records": cycle.get("records"),
                        "valid": cycle.get("valid"),
                    })
                if (not bool(run.get("decode_priority"))
                        and int(
                            (run.get("arr") or {}).get(
                                "pending_token_wait_count") or 0) > 0):
                    pending = (
                        (run.get("predictions") or {}).get("pending") or {})
                    if not int(pending.get("valid") or 0):
                        observation_cover.append({
                            "run": run["run_name"],
                            "kind": "arr_pending_observation",
                            "records": pending.get("records"),
                            "valid": pending.get("valid"),
                        })
    event_integrity = [
        {"run": run["run_name"], **run["event_integrity"]}
        for run in runs if (run.get("event_integrity") or {}).get("bad_lines")
        or (run.get("event_integrity") or {}).get("missing")
    ]
    cleanup = base_correctness.get("cleanup_released") or {}
    status_ok = all(
        run.get("status") == "done" and not run.get("errors") for run in runs)
    cleanup_ok = (
        cleanup.get("total", 0) == len(runs)
        and cleanup.get("released", 0) == len(runs))
    checks = {
        "base": base_correctness,
        "boot_mismatches": boot_mismatches,
        "arr_invariant_violations": arr_violations,
        "eager_violations": eager_violations,
        "decode_priority_cover": decode_priority_cover,
        "arr_cover": arr_cover,
        "arr_observation_cover": arr_observation_cover,
        "observation_cover": observation_cover,
        "gpu_violations": gpu_violations,
        "event_integrity": event_integrity,
        "status_ok": status_ok,
        "cleanup_ok": cleanup_ok,
    }
    checks["pass"] = bool(
        base_correctness.get("target_correctness_pass")
        and not boot_mismatches
        and not arr_violations
        and not eager_violations
        and not decode_priority_cover
        and not arr_cover
        and not arr_observation_cover
        and not observation_cover
        and not gpu_violations
        and status_ok and cleanup_ok
    )
    return checks


COMPARISON_FIELDS = (
    "target_scheduler_token_ids_sha256",
    "long_scheduler_token_ids_sha256",
    "target_scheduler_tokens",
    "long_scheduler_tokens",
    "target_client_text_sha256",
    "long_client_text_sha256",
    "target_client_ntokens",
    "target_client_content_tokens",
    "target_prefix_matched",
    "long_prefix_matched",
)

_BASELINE_HASH_MAPS = {
    "target_scheduler_token_ids_sha256": "target_scheduler_token_ids_sha256",
    "long_scheduler_token_ids_sha256": "long_scheduler_token_ids_sha256",
    "target_client_text_sha256": "target_text_sha256",
    "long_client_text_sha256": "long_text_sha256",
}


def _same_value(expected: Any, observed: Any) -> bool:
    if (isinstance(expected, (int, float))
            and not isinstance(expected, bool)
            and isinstance(observed, (int, float))
            and not isinstance(observed, bool)):
        return float(expected) == float(observed)
    return expected == observed


def _current_episode_value(
    episode: dict[str, Any], field: str,
) -> Any:
    return episode.get(field)


def _baseline_episode_value(
    run: dict[str, Any], episode: dict[str, Any], episode_id: str, field: str,
) -> Any:
    correctness = run.get("correctness") or {}
    map_name = _BASELINE_HASH_MAPS.get(field)
    if map_name is not None:
        mapped = correctness.get(map_name)
        # Older analysis.json stores the hash only in the correctness maps.
        if isinstance(mapped, dict) and episode_id in mapped:
            return mapped.get(episode_id)
    return episode.get(field)


def _planned_episode_ids(
    episodes_requested: Any, observed_ids: list[int],
) -> tuple[list[int], str]:
    try:
        requested = int(episodes_requested)
    except (TypeError, ValueError):
        requested = 0
    if requested > 0:
        return list(range(1, requested + 1)), "episodes_requested"
    return sorted(observed_ids), "observed_fallback"


def _baseline_comparison(
    runs: list[dict[str, Any]], baseline_path: Path, group: str | None,
) -> dict[str, Any]:
    """Compare every run with the fixed-RR baseline of the same repeat.

    Only the episode range this experiment planned is compared, so a short
    GPU Pilot is not failed for the suffix that it never scheduled.  A Run
    missing a planned episode is a mismatch in itself, and values are compared
    per Run rather than merged across repeats.  A field that is absent on
    either or both sides is reported as ``unavailable`` and never counts as a
    match.
    """
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    groups = baseline.get("groups") or []
    chosen = group
    if chosen is None:
        chosen = "C" if "C" in groups else (str(groups[0]) if groups else None)
    baseline_runs: dict[int, dict[str, Any]] = {}
    for run in baseline.get("runs") or []:
        if chosen is not None and str(run.get("group")) != chosen:
            continue
        repeat_id = run.get("repeat_id")
        if repeat_id is None:
            continue
        baseline_runs[int(repeat_id)] = run
    baseline_episodes: dict[int, dict[int, dict[str, Any]]] = {}
    for repeat_id, run in baseline_runs.items():
        baseline_episodes[repeat_id] = {
            int(episode["episode_id"]): episode
            for episode in run.get("episodes") or []
            if episode.get("episode_id") is not None
        }

    mismatches: list[dict[str, Any]] = []
    run_results: dict[str, Any] = {}
    scope: dict[str, list[int]] = {}
    for run in runs:
        run_name = str(run.get("run_name"))
        repeat_id = run.get("repeat_id")
        repeat_key = int(repeat_id) if repeat_id is not None else None
        episodes = {
            int(episode["episode_id"]): episode
            for episode in (run.get("_base") or {}).get("episodes") or []
            if episode.get("episode_id") is not None
        }
        planned, planned_source = _planned_episode_ids(
            run.get("episodes_requested"), sorted(episodes))
        scope[run_name] = planned
        run_mismatches: list[dict[str, Any]] = []
        missing_episodes = [
            episode_id for episode_id in planned if episode_id not in episodes]
        unexpected_episodes = sorted(set(episodes) - set(planned))
        for episode_id in missing_episodes:
            run_mismatches.append({
                "run": run_name, "repeat_id": repeat_key,
                "episode_id": episode_id, "field": None,
                "kind": "missing_observed_episode",
                "baseline": None, "observed": None,
            })
        for episode_id in unexpected_episodes:
            run_mismatches.append({
                "run": run_name, "repeat_id": repeat_key,
                "episode_id": episode_id, "field": None,
                "kind": "unexpected_observed_episode",
                "baseline": None, "observed": True,
            })
        baseline_run = (baseline_runs.get(repeat_key)
                        if repeat_key is not None else None)
        if baseline_run is None:
            run_mismatches.append({
                "run": run_name, "repeat_id": repeat_key,
                "episode_id": None, "field": None,
                "kind": "missing_baseline_repeat",
                "baseline": None, "observed": repeat_key,
            })
        episode_results: dict[str, Any] = {}
        for episode_id in planned:
            if episode_id not in episodes:
                continue
            if baseline_run is None:
                continue
            expected_episode = baseline_episodes[repeat_key].get(episode_id)
            if expected_episode is None:
                run_mismatches.append({
                    "run": run_name, "repeat_id": repeat_key,
                    "episode_id": episode_id, "field": None,
                    "kind": "missing_baseline_episode",
                    "baseline": None, "observed": episode_id,
                })
                continue
            episode_result: dict[str, Any] = {}
            for field in COMPARISON_FIELDS:
                expected = _baseline_episode_value(
                    baseline_run, expected_episode, str(episode_id), field)
                observed = _current_episode_value(
                    episodes[episode_id], field)
                if expected is None or observed is None:
                    status = "unavailable"
                    match = False
                elif _same_value(expected, observed):
                    status = "match"
                    match = True
                else:
                    status = "mismatch"
                    match = False
                episode_result[field] = {
                    "baseline": expected,
                    "observed": observed,
                    "status": status,
                    "match": match,
                }
                if not match:
                    run_mismatches.append({
                        "run": run_name, "repeat_id": repeat_key,
                        "episode_id": episode_id, "field": field,
                        "kind": status,
                        "baseline": expected, "observed": observed,
                    })
            episode_results[str(episode_id)] = episode_result
        mismatches.extend(run_mismatches)
        run_results[run_name] = {
            "group": run.get("group"),
            "repeat_id": repeat_key,
            "decode_priority": bool(run.get("decode_priority")),
            "planned_episode_ids": planned,
            "planned_scope_source": planned_source,
            "observed_episode_ids": sorted(episodes),
            "missing_planned_episodes": missing_episodes,
            "unexpected_episode_ids": unexpected_episodes,
            "episodes": episode_results,
            "mismatches": run_mismatches,
        }
    return {
        "path": str(baseline_path),
        "group": chosen,
        "planned_scope": scope,
        "runs": run_results,
        "mismatches": mismatches,
        "pass": not mismatches,
    }


def _strip_private(record: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items()
            if not key.startswith("_")}


def _episode_curves(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Median across repeats for each group/episode, for per-episode charts."""
    curves: dict[str, Any] = {}
    for run in runs:
        group = str(run["group"])
        group_curves = curves.setdefault(group, {})
        for episode in run.get("episodes") or []:
            episode_id = episode.get("episode_id")
            if episode_id is None:
                continue
            bucket = group_curves.setdefault(str(episode_id), {})
            for _, (_, _, metric) in CHART_METRICS.items():
                value = episode.get(metric)
                if value is not None:
                    bucket.setdefault(metric, []).append(float(value))
    result: dict[str, Any] = {}
    for group, episodes in curves.items():
        result[group] = {
            episode_id: {
                metric: (statistics.median(values) if values else None)
                for metric, values in bucket.items()
            }
            for episode_id, bucket in sorted(
                episodes.items(), key=lambda item: int(item[0]))
        }
    return result


def _write_charts(phase_dir: Path, runs: list[dict[str, Any]]) -> dict[str, str]:
    curves = _episode_curves(runs)
    groups = sorted(curves)
    curves_dir = phase_dir / "curves"
    curves_dir.mkdir(parents=True, exist_ok=True)
    charts: dict[str, str] = {}
    for filename, (title, ylabel, metric) in CHART_METRICS.items():
        series = []
        for group in groups:
            points = []
            for episode_id, row in sorted(
                    curves[group].items(), key=lambda item: int(item[0])):
                value = row.get(metric)
                if value is not None:
                    points.append((int(episode_id), float(value)))
            if points:
                series.append((group, points))
        path = curves_dir / filename
        p3a._svg_line_chart(
            path, title, ylabel, series,
            slo=50.0 if metric == "target_content_max_gap_all_ms" else None)
        charts[metric] = str(path)
    return charts


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.3f}"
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
    path: Path, *, analysis: dict[str, Any], charts: dict[str, str],
) -> None:
    groups = analysis["groups"]
    group_data = analysis["group_summaries"]
    checks = analysis["correctness"]
    base = checks["base"]
    lines = [
        "# P3.4 Adaptive Round Robin 与 Decode 优先交付分析",
        "",
        f"- phase: `{analysis['phase']}`",
        f"- runs: {len(analysis['runs'])}",
        f"- groups: {', '.join(groups)}",
        f"- target correctness pass: {base.get('target_correctness_pass')}",
        f"- status/cleanup: {checks['status_ok']} / {checks['cleanup_ok']}",
        f"- boot config mismatches: {len(checks['boot_mismatches'])}",
        f"- ARR invariant violation records: {len(checks['arr_invariant_violations'])}",
        f"- eager violation records: {len(checks['eager_violations'])}",
        f"- decode-priority cover mismatches: {len(checks['decode_priority_cover'])}",
        f"- ARR decision cover mismatches: {len(checks['arr_cover'])}",
        f"- event integrity issues: {len(checks['event_integrity'])}",
        "",
        "## 分组主指标",
        "",
        "每组以重复为样本先求中位数，再给出范围；目标最大输出间隔越低越好。",
        "",
        "| group | policy | decode priority | target max gap (ms) | pass rate | request goodput (tok/s) | long client TTFT (ms) | long server prefill (ms) | aggregate TPS |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for group in groups:
        metrics = group_data[group]["metrics"]
        runs = [run for run in analysis["runs"] if run["group"] == group]
        policy = runs[0].get("policy") if runs else None
        dp = runs[0].get("decode_priority") if runs else None
        lines.append(
            f"| {group} | {policy} | {dp} | "
            f"{_triple(metrics['target_max_gap_ms'])} | "
            f"{_triple(metrics['request_pass_rate'])} | "
            f"{_triple(metrics['request_level_slo_goodput_tps'])} | "
            f"{_triple(metrics['long_client_ttft_ms'])} | "
            f"{_triple(metrics['long_server_prefill_ms'])} | "
            f"{_triple(metrics['aggregate_output_tps'])} |")
    lines.extend([
        "",
        "## 每 Repeat 的请求级表现",
        "",
        "| group | repeat | target max gap median (ms) | target max gap worst (ms) | pass rate | request goodput | long TTFT (ms) | aggregate TPS |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for run in sorted(analysis["runs"], key=lambda item: (
            str(item["group"]), int(item["repeat_id"] or 0))):
        lines.append(
            f"| {run['group']} | {run['repeat_id']} | "
            f"{_fmt(run.get('target_max_gap_ms'))} | "
            f"{_fmt(run.get('target_max_gap_worst_ms'))} | "
            f"{_fmt(run.get('request_pass_rate'))} | "
            f"{_fmt(run.get('request_level_slo_goodput_tps'))} | "
            f"{_fmt(run.get('long_client_ttft_ms'))} | "
            f"{_fmt(run.get('aggregate_output_tps'))} |")
    lines.extend([
        "",
        "## 配对差异（left - right；按 Repeat 配对后取中位数/范围）",
        "",
        "| pair | label | target max gap | pass rate | request goodput | long TTFT | aggregate TPS |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for pair, payload in analysis["paired"].items():
        values = payload["differences"]
        lines.append(
            f"| {pair} | {payload['label']} | "
            f"{_triple(values['target_max_gap_ms'])} | "
            f"{_triple(values['request_pass_rate'])} | "
            f"{_triple(values['request_level_slo_goodput_tps'])} | "
            f"{_triple(values['long_client_ttft_ms'])} | "
            f"{_triple(values['aggregate_output_tps'])} |")
    lines.extend([
        "",
        "## ARR 决策机制",
        "",
        "| group | decisions | planned prefill/decode | reasons | chunk budgets | forced | explore | starvation | max streak | violations |",
        "| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for group in groups:
        arr = group_data[group]["arr"]
        violations = (
            len(arr["must_decode_violations"])
            + len(arr["must_decode_actual_violations"])
            + len(arr["must_decode_flag_missing"])
            + len(arr["consecutive_prefill"])
        )
        lines.append(
            f"| {group} | {arr['decisions']} | "
            f"{arr['planned']} | {arr['reasons']} | {arr['chunk_budgets']} | "
            f"{arr['forced_count']} | {arr['explore_count']} | "
            f"{arr['starvation_guard_count']} | "
            f"{arr['max_decode_streak_before']} | {violations} |")
    lines.extend([
        "",
        "探索实际执行次数、候选观测来源与已观测/未观测候选数：",
        "",
        "| group | explore actual | observed candidates | unobserved candidates | prediction sources |",
        "| --- | ---: | ---: | ---: | --- |",
    ])
    for group in groups:
        arr = group_data[group]["arr"]
        lines.append(
            f"| {group} | {arr['explore_actual_count']} | "
            f"{arr['observed_candidates']} | {arr['unobserved_candidates']} | "
            f"{arr['prediction_sources']} |")
    lines.extend([
        "",
        "| group | evaluated decisions | pending-token deadlines | fallbacks |",
        "| --- | ---: | ---: | ---: |",
    ])
    for group in groups:
        arr = group_data[group]["arr"]
        lines.append(
            f"| {group} | {arr['evaluated_count']} | "
            f"{arr['pending_token_wait_count']} | {arr['fallback_count']} |")
    lines.extend([
        "",
        "## 预测误差与观测",
        "",
        "| group | cycle valid/records | cycle MAE (ms) | cycle bias (ms) | cycle >5ms | pending valid/records | pending MAE (ms) | pending bias (ms) | eager count | eager p50 (ms) | eager→decision p50 (ms) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |",
    ])
    for group in groups:
        data = group_data[group]
        cycle = data["prediction_pooled"]["cycle"]
        pending = data["prediction_pooled"]["pending"]
        eager = data["eager"]
        lines.append(
            f"| {group} | {cycle['valid']}/{cycle['records']} | "
            f"{_fmt(cycle['mae_ms'])} | {_fmt(cycle['bias_ms'])} | "
            f"{_fmt(cycle['underestimate_gt5_rate'])} | "
            f"{pending['valid']}/{pending['records']} | "
            f"{_fmt(pending['mae_ms'])} | {_fmt(pending['bias_ms'])} | "
            f"{eager['count']} | "
            f"{_fmt((eager['duration_ms'] or {}).get('median'))} | "
            f"{_fmt((eager['next_decision_gap_ms'] or {}).get('median'))} |")
    lines.extend([
        "",
        "## CPU Forward 与 CUDA Event（分开统计，不能相加）",
        "",
        "| group | category | CPU count | CPU p50 (ms) | CPU p95 (ms) | GPU count | GPU p50 (ms) | GPU p95 (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for group in groups:
        categories = group_data[group]["gpu"]["categories"]
        for category, data in categories.items():
            lines.append(
                f"| {group} | {category} | "
                f"{data['cpu_count']} | "
                f"{_fmt((data['cpu_ms'] or {}).get('median'))} | "
                f"{_fmt((data['cpu_ms'] or {}).get('p95'))} | "
                f"{data['gpu_count']} | "
                f"{_fmt((data['gpu_ms'] or {}).get('median'))} | "
                f"{_fmt((data['gpu_ms'] or {}).get('p95'))} |")
    lines.extend([
        "",
        "## 正确性、缓存与配置",
        "",
        f"- base target correctness pass: {base.get('target_correctness_pass')}",
        f"- target client text mismatch episodes: "
        f"{base.get('target_client_text_mismatch_episodes')}",
        f"- long client text mismatch episodes: "
        f"{base.get('long_client_text_mismatch_episodes')}",
        f"- target scheduler token-ID mismatch episodes: "
        f"{base.get('target_scheduler_token_mismatch_episodes')}",
        f"- target scheduler token-shortfall episodes: "
        f"{base.get('target_scheduler_shortfall_episodes')}",
        f"- target prefix nonzero episodes: "
        f"{base.get('target_prefix_nonzero_episodes')}",
        f"- validation errors: {len(base.get('validation_errors') or [])}",
        f"- warnings: {len(base.get('warnings') or [])}",
        f"- cleanup released: {base.get('cleanup_released')}",
        f"- boot mismatches: {checks['boot_mismatches']}",
        f"- ARR invariants: {checks['arr_invariant_violations']}",
        f"- eager violations: {checks['eager_violations']}",
        f"- decode-priority cover: {checks['decode_priority_cover']}",
        f"- ARR cover: {checks['arr_cover']}",
        f"- ARR observation cover: {checks['arr_observation_cover']}",
        f"- observation cover: {checks['observation_cover']}",
        f"- GPU event violations: {checks['gpu_violations']}",
        f"- event integrity issues: {checks['event_integrity']}",
        f"- baseline comparison: "
        f"{(checks.get('baseline') or {}).get('pass')} "
        f"({len((checks.get('baseline') or {}).get('mismatches') or [])} "
        "mismatches)",
        "",
        "长请求 1 Token 客户端文本差异如存在，单独列出，不等同于 target 调度器 token 序列错误；"
        "目标序列、token shortfall、前缀命中与 validation errors 才决定本轮主要正确性。",
        "",
        "## 定义",
        "",
        *[f"- `{key}`: {value}" for key, value in DEFINITIONS.items()],
        "",
        "原始事件、逐 Episode 指标、每组机制汇总与配对差异均在 "
        "`p34_analysis.json`；每 Episode 的紧凑表在 `p34_episodes.csv`。",
        "",
        "## 图表",
        "",
        *[
            f"- [{title}](curves/{filename})"
            for filename, (title, _, metric) in CHART_METRICS.items()
            if metric in charts
        ],
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_episodes_csv(path: Path, runs: list[dict[str, Any]]) -> None:
    columns = [
        "group", "repeat_id", "run_name", "episode_id",
        "target_content_max_gap_all_ms", "target_content_pass_all",
        "long_client_ttft_ms", "long_server_prefill_ms",
        "long_prefill_chunk_count", "long_prefill_chunk_avg_tokens",
        "target_token_goodput_tps", "target_aggregate_output_tps",
        "target_content_violations_all",
        "target_prefix_matched", "long_prefix_matched",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for run in runs:
            for episode in run.get("episodes") or []:
                row = {
                    "group": run.get("group"),
                    "repeat_id": run.get("repeat_id"),
                    "run_name": run.get("run_name"),
                    **episode,
                }
                writer.writerow([_fmt(row.get(column)) for column in columns])


def analyze(
    root: Path, *, baseline: Path | None = None,
    baseline_group: str | None = None,
) -> int:
    root = Path(root).resolve()
    phase_dir = p3a._resolve_phase(root)
    run_dirs = sorted(
        child for child in phase_dir.iterdir()
        if child.is_dir() and (child / "run.json").exists())
    if not run_dirs:
        raise RuntimeError(f"没有 run 目录：{phase_dir}")
    runs = [_run_p34(run_dir) for run_dir in run_dirs]
    groups = sorted({str(run["group"]) for run in runs})
    group_summaries = {
        group: _group_summary(
            [run for run in runs if str(run["group"]) == group])
        for group in groups
    }
    paired = _paired_differences(runs)
    correctness = _global_checks(runs)
    if baseline is not None:
        try:
            comparison = _baseline_comparison(
                runs, Path(baseline), baseline_group)
        except Exception as exc:
            correctness["baseline"] = {
                "path": str(baseline),
                "error": f"{type(exc).__name__}: {exc}",
                "pass": False,
            }
            correctness["pass"] = False
        else:
            correctness["baseline"] = comparison
            if not comparison["pass"]:
                correctness["pass"] = False
    charts = _write_charts(phase_dir, runs)
    analysis = {
        "phase": phase_dir.name,
        "phase_dir": str(phase_dir),
        "definitions": DEFINITIONS,
        "groups": groups,
        "runs": [_strip_private(run) for run in runs],
        "group_summaries": group_summaries,
        "paired": paired,
        "correctness": correctness,
        "charts": charts,
    }
    (phase_dir / "p34_analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    _write_episodes_csv(phase_dir / "p34_episodes.csv", runs)
    _write_markdown(
        phase_dir / "p34_analysis.md", analysis=analysis, charts=charts)
    print(json.dumps({
        "phase": phase_dir.name,
        "runs": len(runs),
        "groups": groups,
        "pass": correctness["pass"],
        "base_target_correctness_pass": correctness["base"].get(
            "target_correctness_pass"),
        "boot_mismatches": len(correctness["boot_mismatches"]),
        "arr_invariant_violations": len(
            correctness["arr_invariant_violations"]),
        "eager_violations": len(correctness["eager_violations"]),
        "p34_analysis_json": str(phase_dir / "p34_analysis.json"),
        "p34_analysis_md": str(phase_dir / "p34_analysis.md"),
    }, ensure_ascii=False))
    return 0 if correctness["pass"] else 1


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="input", required=True)
    parser.add_argument("--baseline", default=None,
                        help="固定 RR 基线 analysis.json，用于逐 Episode 对照")
    parser.add_argument("--baseline-group", default=None,
                        help="基线 analysis.json 中用于对照的组，默认 C")
    args = parser.parse_args()
    return analyze(
        Path(args.input), baseline=args.baseline,
        baseline_group=args.baseline_group)


if __name__ == "__main__":
    raise SystemExit(_main())
