"""Offline GPU-estimate audit for P3.2 Slack runs.

The online estimate is compared with an event-bound interval for the actual
remaining GPU work at each decision.  The lower bound uses submit-begin times
and actual event durations of already submitted batches; the upper bound uses
later event observations.  These bounds are offline validation only.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from p3_2_replay import _read_events


def _audit_run(run_dir: Path) -> dict[str, Any]:
    events = _read_events(run_dir / "scheduler.jsonl")
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    timings = {
        int(event["batch_seq"]): event for event in events
        if event.get("e") == "p2_timing"
        and event.get("batch_seq") is not None
        and event.get("submit_begin_perf") is not None
        and event.get("actual_ms") is not None
    }
    ordered = sorted(timings.values(), key=lambda event: int(event["batch_seq"]))
    rows: list[dict[str, Any]] = []
    for event in events:
        if event.get("e") != "schedule":
            continue
        p2 = event.get("p2") or {}
        if p2.get("batch_seq") is None or p2.get("episode_id") is None:
            continue
        now = p2.get("decision_now_perf")
        if now is None:
            continue
        now = float(now)
        submitted = [
            timing for timing in ordered
            if float(timing["submit_begin_perf"]) < now]
        if submitted:
            tail = submitted[-1]
            lower_finish = None
            for timing in submitted:
                start = float(timing["submit_begin_perf"])
                actual = float(timing["actual_ms"]) / 1000.0
                lower_finish = (
                    start + actual if lower_finish is None
                    else max(start, lower_finish) + actual)
            lower_remaining = max(0.0, (lower_finish - now) * 1000.0)
            tail_seq = int(tail["batch_seq"])
            tail_index = [int(t["batch_seq"]) for t in ordered].index(tail_seq)
            total = 0.0
            upper_finish = float(tail["t"])
            for later in ordered[tail_index + 1:]:
                total += float(later["actual_ms"]) / 1000.0
                upper_finish = min(
                    upper_finish, float(later["t"]) - total)
            upper_remaining = max(0.0, (upper_finish - now) * 1000.0)
        else:
            tail_seq = None
            lower_remaining = 0.0
            upper_remaining = 0.0
        online = p2.get("remaining_gpu_used_ms")
        if online is None:
            online = p2.get("effective_now_rel_ms")
        online = float(online) if online is not None else 0.0
        tolerance = 0.05
        if online < lower_remaining - tolerance:
            direction = "definite_underestimate"
        elif online > upper_remaining + tolerance:
            direction = "definite_overestimate"
        else:
            direction = "within_bounds"
        deadline_rel = p2.get("earliest_deadline_rel_ms")
        decode_ms = p2.get("predicted_decode_ms")
        margin_ms = p2.get("margin_ms")
        margin_ms = 5.0 if margin_ms is None else float(margin_ms)
        chosen_predicted = p2.get("predicted_prefill_ms")
        decision = str(p2.get("decision"))
        budget_lower = None
        budget_upper = None
        if (deadline_rel is not None and decode_ms is not None
                and decision == "prefill"):
            budget_lower = (
                float(deadline_rel) - lower_remaining
                - float(decode_ms) - margin_ms)
            budget_upper = (
                float(deadline_rel) - upper_remaining
                - float(decode_ms) - margin_ms)
        dangerous_non_forced = bool(
            decision == "prefill" and not bool(p2.get("forced"))
            and chosen_predicted is not None and budget_lower is not None
            and float(chosen_predicted) > budget_lower + tolerance)
        risky_non_forced = bool(
            decision == "prefill" and not bool(p2.get("forced"))
            and chosen_predicted is not None and budget_upper is not None
            and float(chosen_predicted) > budget_upper + tolerance)
        rows.append({
            "run": run.get("run_name"), "group": run.get("group"),
            "episode_id": p2.get("episode_id"),
            "batch_seq": int(p2["batch_seq"]),
            "now": now,
            "online_remaining_ms": online,
            "actual_lower_remaining_ms": lower_remaining,
            "actual_upper_remaining_ms": upper_remaining,
            "direction": direction,
            "old_remaining_ms": p2.get("remaining_gpu_old_ms"),
            "corrected_remaining_ms": p2.get("remaining_gpu_corrected_ms"),
            "gpu_correction": bool(p2.get("gpu_correction")),
            "received_gpu": bool(p2.get("gpu_correction")),
            "inflight_count": p2.get("inflight_count"),
            "oldest_inflight_seq": p2.get("oldest_inflight_seq"),
            "newest_inflight_seq": p2.get("newest_inflight_seq"),
            "overdue_unfinished": bool(p2.get("overdue_unfinished")),
            "overdue_detected": bool(p2.get("overdue_unfinished_detected")),
            "decision": decision,
            "forced": bool(p2.get("forced")),
            "chosen_predicted_ms": chosen_predicted,
            "budget_lower_ms": budget_lower,
            "budget_upper_ms": budget_upper,
            "dangerous_non_forced": dangerous_non_forced,
            "risky_non_forced": risky_non_forced,
        })
    def count(predicate):
        return sum(1 for row in rows if predicate(row))
    def values(key):
        return [float(row[key]) for row in rows if row.get(key) is not None]
    return {
        "run": run.get("run_name"), "group": run.get("group"),
        "policy": run.get("policy"),
        "decisions": len(rows),
        "definite_underestimate": count(
            lambda row: row["direction"] == "definite_underestimate"),
        "definite_overestimate": count(
            lambda row: row["direction"] == "definite_overestimate"),
        "within_bounds": count(
            lambda row: row["direction"] == "within_bounds"),
        "overdue_unfinished": count(
            lambda row: row["overdue_unfinished"]),
        "overdue_detected": count(
            lambda row: row["overdue_detected"]),
        "dangerous_non_forced": count(
            lambda row: row["dangerous_non_forced"]),
        "risky_non_forced": count(lambda row: row["risky_non_forced"]),
        "online_remaining_ms": {
            "count": len(values("online_remaining_ms")),
            "median": statistics.median(values("online_remaining_ms"))
            if rows else None,
        },
        "rows": rows,
    }


def analyze(root: Path) -> int:
    phase = root
    if not any((child / "scheduler.jsonl").exists()
               for child in root.iterdir() if child.is_dir()):
        for name in ("formal", "pilot"):
            candidate = root / name
            if candidate.is_dir() and any(
                    (child / "scheduler.jsonl").exists()
                    for child in candidate.iterdir() if child.is_dir()):
                phase = candidate
                break
    run_dirs = sorted(
        child for child in phase.iterdir()
        if child.is_dir() and (child / "scheduler.jsonl").exists())
    runs = []
    all_rows = []
    for run_dir in run_dirs:
        run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        if run.get("policy") != "slack_stealing":
            continue
        result = _audit_run(run_dir)
        runs.append(result)
        all_rows.extend(result["rows"])
    def count(predicate):
        return sum(1 for row in all_rows if predicate(row))
    output = {
        "phase": str(phase),
        "runs": runs,
        "aggregate": {
            "decisions": len(all_rows),
            "definite_underestimate": count(
                lambda row: row["direction"] == "definite_underestimate"),
            "definite_overestimate": count(
                lambda row: row["direction"] == "definite_overestimate"),
            "within_bounds": count(
                lambda row: row["direction"] == "within_bounds"),
            "overdue_unfinished": count(
                lambda row: row["overdue_unfinished"]),
            "overdue_detected": count(
                lambda row: row["overdue_detected"]),
            "dangerous_non_forced": count(
                lambda row: row["dangerous_non_forced"]),
            "risky_non_forced": count(
                lambda row: row["risky_non_forced"]),
        },
        "scope": (
            "Offline audit. The actual lower bound uses submit-begin times and "
            "actual event durations of already submitted batches; the upper "
            "bound uses later event observations. These are event bounds, not "
            "an exact GPU completion timestamp. No future actual is used by "
            "the online estimate."),
    }
    path = phase / "p3_2_gpu_analysis.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    print(json.dumps({
        "phase": str(phase), "aggregate": output["aggregate"],
        "out": str(path)}, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    args = parser.parse_args()
    return analyze(Path(args.input).resolve())


if __name__ == "__main__":
    raise SystemExit(main())
