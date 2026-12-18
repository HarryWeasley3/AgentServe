"""Performance/SLO analysis for the P2/P3 3060 scheduling experiments.

The analyzer is deliberately independent of the experiment driver: it reads
the raw per-run artifacts (``run.json``, ``rows.jsonl``, ``scheduler.jsonl``)
and computes client-visible content ITL, engine token-event ITL, SLO
violations/goodput, actual Prefill chunk sizes, scheduling interleaving,
prediction errors and scheduler overhead.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

import p1_3060 as p1


def _load_rows(run_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = p1._read_jsonl(run_dir / "rows.jsonl")
    return list(payload.get("items") or []), {
        "missing": payload.get("missing"),
        "bad_lines": payload.get("bad_lines"),
        "bad_detail": (payload.get("bad_detail") or [])[:3],
    }


def _load_events(run_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = p1._read_jsonl(run_dir / "scheduler.jsonl")
    return list(payload.get("items") or []), {
        "missing": payload.get("missing"),
        "bad_lines": payload.get("bad_lines"),
        "bad_detail": (payload.get("bad_detail") or [])[:3],
    }


def _percentile(sorted_values: list[float], q: float) -> float | None:
    if not sorted_values:
        return None
    rank = max(0, min(len(sorted_values) - 1, math.ceil(q * len(sorted_values)) - 1))
    return sorted_values[rank]


def _stats(values: Any) -> dict[str, Any]:
    clean = sorted(float(v) for v in values
                   if v is not None and math.isfinite(float(v)))
    if not clean:
        return {"count": 0, "min": None, "median": None, "mean": None,
                "p95": None, "p99": None, "max": None}
    return {
        "count": len(clean),
        "min": clean[0],
        "median": statistics.median(clean),
        "mean": statistics.fmean(clean),
        "p95": _percentile(clean, 0.95),
        "p99": _percentile(clean, 0.99),
        "max": clean[-1],
    }


def _find_measured_row(rows: list[dict[str, Any]], kind: str,
                       *, need_trigger: bool | None = None) -> dict[str, Any] | None:
    for row in rows:
        if not row.get("counted"):
            continue
        if row.get("request_kind") != kind:
            continue
        if need_trigger is True and "trigger" not in row:
            continue
        if need_trigger is False and "trigger" in row:
            continue
        return row
    return None


def _content_gaps(row: dict[str, Any]) -> tuple[int, list[dict[str, float]]]:
    chunks = row.get("chunks") or []
    content = [c for c in chunks if c.get("has_content")]
    times = [float(c["t_ms"]) for c in content if c.get("t_ms") is not None]
    gaps = [
        {"start_ms": a, "end_ms": b, "gap_ms": b - a}
        for a, b in zip(times, times[1:])
    ]
    return len(content), gaps


def _engine_gaps(
    events: list[dict[str, Any]], uid: int, target_c0_perf: float,
) -> tuple[int, list[dict[str, float]]]:
    tokens = sorted(
        (e for e in events if e.get("e") == "token" and e.get("uid") == uid),
        key=lambda e: float(e["t"]),
    )
    times = [float(e["t"]) for e in tokens]
    gaps = [
        {
            "start_ms": (a - target_c0_perf) * 1000.0,
            "end_ms": (b - target_c0_perf) * 1000.0,
            "gap_ms": (b - a) * 1000.0,
        }
        for a, b in zip(times, times[1:])
    ]
    return len(tokens), gaps


def _gap_metrics(
    gaps: list[dict[str, float]], slo_ms: float | None,
) -> dict[str, Any]:
    values = [g["gap_ms"] for g in gaps]
    stats = _stats(values)
    if slo_ms is None:
        return {"stats": stats, "slo_ms": None}
    violations = sum(1 for value in values if value > slo_ms)
    return {
        "stats": stats,
        "slo_ms": slo_ms,
        "violation_count": violations,
        "violation_rate": (violations / len(values)) if values else 0.0,
        "request_pass": violations == 0,
    }


def _overlapping(
    gaps: list[dict[str, float]], window: tuple[float, float] | None,
) -> list[dict[str, float]]:
    if window is None:
        return []
    start, end = window
    return [g for g in gaps if g["start_ms"] <= end and g["end_ms"] >= start]


def _consecutive(phases: list[str]) -> tuple[int, int]:
    max_prefill = 0
    max_decode = 0
    current = 0
    previous = None
    for phase in phases:
        if phase == previous:
            current += 1
        else:
            previous = phase
            current = 1
        if phase == "prefill":
            max_prefill = max(max_prefill, current)
        elif phase == "decode":
            max_decode = max(max_decode, current)
    return max_prefill, max_decode


def _prefill_trace(
    schedule_events: list[dict[str, Any]], uid: int,
    timing_by_seq: dict[int, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[int]]:
    trace: list[dict[str, Any]] = []
    indices: list[int] = []
    for index, event in enumerate(schedule_events):
        if event.get("phase") != "prefill":
            continue
        rows = event.get("reqs") or []
        row = next((r for r in rows if r and int(r[0]) == uid), None)
        if row is None:
            continue
        p2 = event.get("p2") or {}
        batch_seq = p2.get("batch_seq")
        timing = timing_by_seq.get(int(batch_seq)) if batch_seq is not None else None
        trace.append({
            "batch_seq": batch_seq,
            "chunk_tokens": int(row[1]),
            "cached_len": int(row[2]),
            "device_len": int(row[3]),
            "context_tokens": p2.get(
                "prefill_context_tokens", int(row[2])),
            "chunk_budget": p2.get("chunk_budget"),
            "predicted_prefill_ms": p2.get("predicted_prefill_ms"),
            "timing_predicted_ms": (
                timing.get("predicted_ms") if timing else None),
            "actual_ms": timing.get("actual_ms") if timing else None,
            "p1_skip": event.get("p1_skip"),
            "reason": p2.get("reason"),
            "forced": p2.get("forced"),
        })
        indices.append(index)
    return trace, indices


def _schedule_span(
    schedule_events: list[dict[str, Any]], indices: list[int],
) -> dict[str, Any]:
    if not indices:
        return {"span_events": 0, "decode_insertions": 0,
                "max_consecutive_prefill": 0, "max_consecutive_decode": 0,
                "phase_sequence": []}
    span = schedule_events[indices[0]:indices[-1] + 1]
    phases = [e.get("phase") for e in span
              if e.get("phase") in ("prefill", "decode")]
    max_prefill, max_decode = _consecutive(phases)
    return {
        "span_events": len(span),
        "prefill_batches_in_span": phases.count("prefill"),
        "decode_insertions": phases.count("decode"),
        "max_consecutive_prefill": max_prefill,
        "max_consecutive_decode": max_decode,
        "phase_sequence": phases,
    }


def _prediction_stats(timings: list[dict[str, Any]]) -> dict[str, Any]:
    def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        errors = [float(e["error_ms"]) for e in items
                  if e.get("error_ms") is not None]
        abs_errors = [abs(v) for v in errors]
        return {
            "count": len(items),
            "mean_error_ms": statistics.fmean(errors) if errors else None,
            "mae_ms": statistics.fmean(abs_errors) if abs_errors else None,
            "abs_error": _stats(abs_errors),
        }

    updated = [e for e in timings if e.get("model_updated") is True]
    skipped = [e for e in timings if e.get("model_updated") is False]
    return {
        "all": summarize(timings),
        "updated": summarize(updated),
        "outlier_count": len(skipped),
        "by_phase": {
            phase: summarize([e for e in timings if e.get("phase") == phase])
            for phase in ("prefill", "decode")
        },
        "updated_by_phase": {
            phase: summarize([
                e for e in updated if e.get("phase") == phase])
            for phase in ("prefill", "decode")
        },
    }


def _decision_counts(schedule_events: list[dict[str, Any]]) -> dict[str, Any]:
    reasons: dict[str, int] = {}
    decisions: dict[str, int] = {}
    forced = 0
    policy_ms: list[float] = []
    p2_present = 0
    for event in schedule_events:
        p2 = event.get("p2")
        if not isinstance(p2, dict):
            continue
        p2_present += 1
        decision = p2.get("decision")
        if decision is not None:
            decisions[str(decision)] = decisions.get(str(decision), 0) + 1
        reason = p2.get("reason")
        if reason is not None:
            reasons[str(reason)] = reasons.get(str(reason), 0) + 1
        if p2.get("forced"):
            forced += 1
        value = p2.get("policy_ms")
        if value is not None:
            policy_ms.append(float(value))
    return {
        "events_with_p2": p2_present,
        "decisions": decisions,
        "reasons": reasons,
        "forced_prefill_count": forced,
        "policy_ms": _stats(policy_ms),
    }


def _duration_values(trace: list[dict[str, Any]]) -> dict[str, Any]:
    decision_errors = [
        float(item["actual_ms"]) - float(item["predicted_prefill_ms"])
        for item in trace
        if item.get("actual_ms") is not None
        and item.get("predicted_prefill_ms") is not None
    ]
    timing_errors = [
        float(item["actual_ms"]) - float(item["timing_predicted_ms"])
        for item in trace
        if item.get("actual_ms") is not None
        and item.get("timing_predicted_ms") is not None
    ]
    return {
        "decision_error_ms": _stats(decision_errors),
        "timing_error_ms": _stats(timing_errors),
        "decision_mae_ms": (
            statistics.fmean(abs(v) for v in decision_errors)
            if decision_errors else None),
        "timing_mae_ms": (
            statistics.fmean(abs(v) for v in timing_errors)
            if timing_errors else None),
    }


def summarize_run(run_dir: Path) -> dict[str, Any]:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    rows, row_meta = _load_rows(run_dir)
    events, event_meta = _load_events(run_dir)
    schedule = [e for e in events if e.get("e") == "schedule"]
    timings = [e for e in events if e.get("e") == "p2_timing"]
    timing_by_seq = {
        int(e["batch_seq"]): e for e in timings
        if e.get("batch_seq") is not None
    }
    target = _find_measured_row(rows, "target")
    concurrent_long = _find_measured_row(rows, "long", need_trigger=True)
    single_long = _find_measured_row(rows, "long", need_trigger=False)
    slo_ms = run.get("slo_ms")
    slo_value = float(slo_ms) if slo_ms is not None else None

    measurements = run.get("measurements") or {}
    single_metrics = (
        ((measurements.get("single_long") or {}).get("long") or {})
        .get("metrics") or {})
    concurrent_metrics = (
        ((measurements.get("concurrent_stream") or {}).get("long") or {})
        .get("metrics") or {})
    target_metrics = (
        ((measurements.get("concurrent_stream") or {}).get("target") or {})
        .get("metrics") or {})

    window = None
    if target and concurrent_long:
        long_start = (float(concurrent_long["c0_perf"])
                      - float(target["c0_perf"])) * 1000.0
        window = (
            long_start,
            long_start + float(concurrent_long.get("e2e_ms") or 0.0),
        )

    content_count = 0
    content_gaps: list[dict[str, float]] = []
    engine_count = 0
    engine_gaps: list[dict[str, float]] = []
    if target:
        content_count, content_gaps = _content_gaps(target)
        engine_count, engine_gaps = _engine_gaps(
            events, int(target["uid"]), float(target["c0_perf"]))

    client_all = _gap_metrics(content_gaps, slo_value)
    client_window = _gap_metrics(
        _overlapping(content_gaps, window), slo_value)
    engine_all = _gap_metrics(engine_gaps, slo_value)
    engine_window = _gap_metrics(
        _overlapping(engine_gaps, window), slo_value)

    target_e2e_s = (
        float(target.get("e2e_ms")) / 1000.0
        if target and target.get("e2e_ms") is not None else 0.0)
    client_violations = client_all.get("violation_count")
    good_content_tokens = (
        max(0, content_count - int(client_violations))
        if client_violations is not None else None)
    engine_violations = engine_all.get("violation_count")
    good_engine_tokens = (
        max(0, engine_count - int(engine_violations))
        if engine_violations is not None else None)
    target_goodput = (
        good_content_tokens / target_e2e_s
        if good_content_tokens is not None and target_e2e_s > 0 else None)
    engine_goodput = (
        good_engine_tokens / target_e2e_s
        if good_engine_tokens is not None and target_e2e_s > 0 else None)

    concurrent_trace, concurrent_long_indices = (
        _prefill_trace(schedule, int(concurrent_long["uid"]), timing_by_seq)
        if concurrent_long else ([], []))
    single_trace, _ = (
        _prefill_trace(schedule, int(single_long["uid"]), timing_by_seq)
        if single_long else ([], []))
    concurrent_span = _schedule_span(schedule, concurrent_long_indices)
    schedule_dt = _stats([
        float(e["dt"]) * 1000.0 for e in schedule if e.get("dt") is not None])
    span_start = (
        concurrent_long_indices[0] if concurrent_long_indices else None)
    span_end = (
        concurrent_long_indices[-1] if concurrent_long_indices else None)
    span_dt = _stats([
        float(e["dt"]) * 1000.0
        for e in schedule[span_start:span_end + 1]
        if span_start is not None and span_end is not None
        and e.get("dt") is not None])

    return {
        "run_name": run.get("run_name"),
        "phase": run.get("phase"),
        "scheduler_policy": run.get("scheduler_policy", "prefill_first"),
        "mode": run.get("mode"),
        "budget": run.get("budget"),
        "slo_ms": slo_value,
        "repeat": run.get("repeat"),
        "slack_margin_ms": (run.get("boot") or {}).get("slack_margin_ms"),
        "status": run.get("status"),
        "errors": run.get("errors") or [],
        "cleanup_released": (run.get("cleanup") or {}).get("released"),
        "valid": (
            run.get("status") == "done" and not run.get("errors")
            and bool((run.get("cleanup") or {}).get("released"))),
        "row_meta": row_meta,
        "event_meta": event_meta,
        "single_long": {
            "long_client_ttft_ms": single_metrics.get("client_ttft_ms"),
            "long_server_prefill_ms": single_metrics.get("server_prefill_ms"),
            "long_prefill_batches": single_metrics.get("prefill_batches"),
            "long_skipped_prefill_batches": single_metrics.get(
                "skipped_prefill_batches"),
            "long_prefix_matched": single_metrics.get("prefix_matched"),
            "long_prefill_chunks": [item["chunk_tokens"] for item in single_trace],
            "long_prefill_trace": single_trace,
        },
        "concurrent_stream": {
            "long_client_ttft_ms": concurrent_metrics.get("client_ttft_ms"),
            "long_server_prefill_ms": concurrent_metrics.get(
                "server_prefill_ms"),
            "long_prefill_batches": concurrent_metrics.get("prefill_batches"),
            "long_skipped_prefill_batches": concurrent_metrics.get(
                "skipped_prefill_batches"),
            "long_prefix_matched": concurrent_metrics.get("prefix_matched"),
            "long_prefill_chunks": [
                item["chunk_tokens"] for item in concurrent_trace],
            "long_prefill_trace": concurrent_trace,
            "long_prefill_span": concurrent_span,
            "target_client_ttft_ms": target_metrics.get("client_ttft_ms"),
            "target_client_e2e_ms": target.get("e2e_ms") if target else None,
            "target_content_tokens": content_count,
            "target_engine_tokens": engine_count,
            "target_max_output_gap_ms": target_metrics.get(
                "max_output_gap_ms"),
            "target_aggregate_output_tps": target_metrics.get(
                "aggregate_output_tps"),
            "target_client_content_itl_all": client_all,
            "target_client_content_itl_long_window": client_window,
            "target_engine_token_itl_all": engine_all,
            "target_engine_token_itl_long_window": engine_window,
            "target_content_goodput_tokens": good_content_tokens,
            "target_content_goodput_tps": target_goodput,
            "target_engine_goodput_tokens": good_engine_tokens,
            "target_engine_goodput_tps": engine_goodput,
            "client_content_slo_pass_all": client_all.get("request_pass"),
            "client_content_slo_pass_window": client_window.get("request_pass"),
            "engine_slo_pass_all": engine_all.get("request_pass"),
            "engine_slo_pass_window": engine_window.get("request_pass"),
            "long_prefill_prediction": _duration_values(concurrent_trace),
            "long_prefill_prediction_single": _duration_values(single_trace),
        },
        "scheduler": {
            "schedule_dt_ms": schedule_dt,
            "long_prefill_span_schedule_dt_ms": span_dt,
            "p2_decisions": _decision_counts(schedule),
            "prediction_error": _prediction_stats(timings),
        },
    }


def _flatten_numbers(value: Any, prefix: str = "") -> dict[str, float]:
    result: dict[str, float] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            result.update(_flatten_numbers(child, child_prefix))
    elif isinstance(value, bool):
        return result
    elif isinstance(value, (int, float)) and math.isfinite(float(value)):
        result[prefix] = float(value)
    return result


def _cell_key(policy: str, mode: str, budget: int, slo_ms: float | None) -> str:
    slo = "none" if slo_ms is None else f"{float(slo_ms):g}"
    return f"{policy}|{mode}|b{int(budget)}|s{slo}"


def summarize_performance(
    phase_dir: Path, plan_items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if plan_items is None:
        plan_path = phase_dir / "plan.json"
        if plan_path.exists():
            try:
                plan_items = list(json.loads(
                    plan_path.read_text(encoding="utf-8")).get("items") or [])
            except Exception:
                plan_items = []
        else:
            plan_items = []

    runs: dict[str, dict[str, Any]] = {}
    for path in sorted(phase_dir.glob("*/run.json")):
        try:
            summary = summarize_run(path.parent)
        except Exception as exc:
            runs[path.parent.name] = {"run_name": path.parent.name,
                                      "valid": False, "error": str(exc)}
            continue
        runs[str(summary["run_name"] or path.parent.name)] = summary

    expected: dict[str, set[int]] = {}
    metadata: dict[str, dict[str, Any]] = {}
    for item in plan_items:
        if item.get("phase") not in (None, "performance"):
            continue
        key = _cell_key(
            str(item.get("scheduler_policy", "prefill_first")),
            str(item.get("mode")), int(item.get("budget")),
            item.get("slo_ms"))
        expected.setdefault(key, set()).add(int(item.get("repeat", 0)))
        metadata[key] = {
            "scheduler_policy": item.get("scheduler_policy", "prefill_first"),
            "mode": item.get("mode"),
            "budget": item.get("budget"),
            "slo_ms": item.get("slo_ms"),
        }

    cells: dict[str, Any] = {}
    all_keys = set(expected) | {
        _cell_key(r["scheduler_policy"], r["mode"], int(r["budget"]), r["slo_ms"])
        for r in runs.values()
        if r.get("mode") is not None and r.get("budget") is not None
    }
    for key in sorted(all_keys):
        group_runs = [
            r for r in runs.values()
            if _cell_key(r.get("scheduler_policy", "prefill_first"),
                         str(r.get("mode")), int(r.get("budget")),
                         r.get("slo_ms")) == key
        ]
        valid = [r for r in group_runs if r.get("valid")]
        flat = [_flatten_numbers(r) for r in valid]
        medians: dict[str, float] = {}
        for flat_item in flat:
            for path, value in flat_item.items():
                medians.setdefault(path, None)
        for path in list(medians):
            values = [float(item[path]) for item in flat if path in item]
            medians[path] = statistics.median(values) if values else None
        metric_stats: dict[str, dict[str, Any]] = {}
        for path in medians:
            values = [float(item[path]) for item in flat if path in item]
            metric_stats[path] = _stats(values)
        pass_fractions = {}
        bool_paths = (
            "concurrent_stream.client_content_slo_pass_all",
            "concurrent_stream.client_content_slo_pass_window",
            "concurrent_stream.engine_slo_pass_all",
            "concurrent_stream.engine_slo_pass_window",
        )
        for path in bool_paths:
            values = []
            for r in valid:
                current: Any = r
                for part in path.split("."):
                    current = current.get(part) if isinstance(current, dict) else None
                if current is not None:
                    values.append(1.0 if current else 0.0)
            pass_fractions[path] = (
                statistics.fmean(values) if values else None)
        chunk_values: list[int] = []
        for r in valid:
            chunk_values.extend(
                r.get("concurrent_stream", {}).get("long_prefill_chunks") or [])
        cells[key] = {
            "metadata": metadata.get(key, {
                "scheduler_policy": group_runs[0].get("scheduler_policy")
                if group_runs else None,
                "mode": group_runs[0].get("mode") if group_runs else None,
                "budget": group_runs[0].get("budget") if group_runs else None,
                "slo_ms": group_runs[0].get("slo_ms") if group_runs else None,
            }),
            "expected_repeats": sorted(expected.get(key, set())),
            "valid_repeats": sorted(
                int(r["repeat"]) for r in valid if r.get("repeat") is not None),
            "valid_run_count": len(valid),
            "failed_run_count": len(group_runs) - len(valid),
            "medians": medians,
            "metrics": metric_stats,
            "pass_fractions": pass_fractions,
            "concurrent_long_prefill_chunks": _stats(chunk_values),
        }
    return {
        "criterion": {
            "itl": "client intervals are between consecutive content chunks; "
                   "engine intervals are between scheduler token events",
            "long_window": "target intervals overlapping the long request's "
                           "client-visible start-to-end window",
            "slo": "interval > slo_ms is a violation",
            "goodput": "content tokens not following an SLO-violating interval "
                       "divided by target client E2E",
            "prediction_error": "actual_ms - predicted_ms from CUDA Event "
                                "p2_timing events; model_updated=false marks "
                                "first-use outliers excluded from the model",
        },
        "cells": cells,
        "runs": runs,
    }


__all__ = [
    "summarize_performance",
    "summarize_run",
]
