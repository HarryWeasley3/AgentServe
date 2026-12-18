"""Offline P3.2 GPU-work/budget replay over existing P3.1 scheduler logs.

This is a fixed-path replay, not a closed-loop experiment.  It uses only
information that was available at each decision: prior submitted batches,
CUDA event observations already emitted before the decision, the P2 candidate
prediction rows, and the original P2 relative deadline/slack fields.  It never
uses an event's future actual_ms when choosing a new chunk.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import p2_scheduler


def _read_events(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except Exception:
                continue
            event["_line"] = index
            events.append(event)
    return events


def _choose(
    slack_ms: float,
    candidates: list[dict[str, Any]],
    *,
    decode_streak: int,
    max_decode_streak: int,
    overdue: bool,
) -> dict[str, Any]:
    ordered = sorted(candidates, key=lambda row: int(row["budget"]))
    if overdue:
        if (max_decode_streak > 0 and decode_streak >= max_decode_streak
                and ordered):
            row = ordered[0]
            return {
                "decision": "prefill", "chunk": int(row["budget"]),
                "forced": True, "reason": "starvation_guard",
                "predicted_ms": float(row["predicted_ms"]),
                "overdue_guard": True,
            }
        return {
            "decision": "decode", "chunk": None, "forced": False,
            "reason": "gpu_overdue_unfinished", "predicted_ms": None,
            "overdue_guard": False,
        }
    feasible = [
        row for row in ordered
        if row.get("predicted_ms") is not None
        and float(row["predicted_ms"]) <= slack_ms]
    if feasible:
        row = feasible[-1]
        return {
            "decision": "prefill", "chunk": int(row["budget"]),
            "forced": False, "reason": "slack_fits",
            "predicted_ms": float(row["predicted_ms"]),
            "overdue_guard": False,
        }
    if (max_decode_streak > 0 and decode_streak >= max_decode_streak
            and ordered):
        row = ordered[0]
        return {
            "decision": "prefill", "chunk": int(row["budget"]),
            "forced": True, "reason": "starvation_guard",
            "predicted_ms": float(row["predicted_ms"]),
            "overdue_guard": False,
        }
    return {
        "decision": "decode", "chunk": None, "forced": False,
        "reason": "no_slack", "predicted_ms": None,
        "overdue_guard": False,
    }


def replay_run(run_dir: Path) -> dict[str, Any]:
    events = _read_events(run_dir / "scheduler.jsonl")
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    p2_timing_by_seq = {
        int(event["batch_seq"]): event for event in events
        if event.get("e") == "p2_timing"
        and event.get("batch_seq") is not None
    }
    tracker = p2_scheduler.GpuWorkTracker()
    pending_schedule: dict[str, Any] | None = None
    decisions: list[dict[str, Any]] = []
    for event in events:
        kind = event.get("e")
        if kind == "schedule":
            p2 = event.get("p2") or {}
            if p2.get("batch_seq") is None:
                continue
            if p2.get("episode_id") is None:
                pending_schedule = {
                    "batch_seq": int(p2["batch_seq"]),
                    "schedule_event": event,
                    "p2": p2,
                }
                continue
            # The original scheduler polls every pending end event immediately
            # before this decision; represent that query result explicitly.
            decision_time = float(event["t"])
            for item in tracker.unfinished:
                if item.completion_state != "done":
                    tracker.mark_not_ready(item.batch_seq, decision_time)
            state = tracker.snapshot(decision_time)
            raw_slack = p2.get("slack_ms")
            raw_remaining = p2.get("effective_now_rel_ms")
            candidates = list(p2.get("candidates") or [])
            if (raw_slack is None or raw_remaining is None
                    or not candidates
                    or p2.get("decision") in ("no_decode", "no_prefill",
                                              "idle")):
                pending_schedule = {
                    "batch_seq": int(p2["batch_seq"]),
                    "schedule_event": event,
                    "p2": p2,
                }
                continue
            raw_slack = float(raw_slack)
            raw_remaining = float(raw_remaining)
            all_complete = bool(state["all_gpu_complete"])
            rem_corr = float(state["remaining_gpu_corrected_ms"])
            rem_old_tracker = float(state["remaining_gpu_old_ms"])
            rem_b = 0.0 if all_complete else rem_corr
            # C is the recommended queue-lifecycle protection: keep the
            # original predicted chain (tracker_old) together with the
            # completion-corrected chain, not the stale single-inflight value.
            rem_c = 0.0 if all_complete else max(
                rem_old_tracker, rem_corr)
            slack_b = raw_slack + raw_remaining - rem_b
            slack_c = raw_slack + raw_remaining - rem_c
            decode_streak = int(p2.get("decode_streak") or 0)
            max_decode_streak = int(p2.get("max_decode_streak") or 0)
            overdue = bool(state["overdue_unfinished"])
            choice_b = _choose(
                slack_b, candidates, decode_streak=decode_streak,
                max_decode_streak=max_decode_streak, overdue=overdue)
            choice_c = _choose(
                slack_c, candidates, decode_streak=decode_streak,
                max_decode_streak=max_decode_streak, overdue=overdue)
            old_decision = str(p2.get("decision"))
            old_chunk = p2.get("chunk_budget")
            old_forced = bool(p2.get("forced"))
            old_predicted = None
            if old_chunk is not None:
                for row in candidates:
                    if int(row.get("budget", -1)) == int(old_chunk):
                        old_predicted = float(row.get("predicted_ms"))
                        break
            if old_decision == "prefill":
                old_prefill_predicted = old_predicted
            else:
                old_prefill_predicted = None
            tolerance = 0.05
            if all_complete:
                relation = "all_gpu_complete"
            elif raw_remaining + tolerance < rem_corr:
                relation = "underestimate"
            elif raw_remaining > rem_corr + tolerance:
                relation = "overestimate"
            else:
                relation = "close"
            dangerous = bool(
                old_decision == "prefill"
                and old_prefill_predicted is not None
                and (old_prefill_predicted > slack_c
                     or (overdue and not old_forced)))
            dangerous_non_forced = bool(dangerous and not old_forced)
            row = {
                "run": run.get("run_name"),
                "group": run.get("group"),
                "repeat_id": run.get("repeat_id"),
                "episode_id": p2.get("episode_id"),
                "batch_seq": int(p2["batch_seq"]),
                "line": event["_line"],
                "decision_time_perf": decision_time,
                "raw_old_remaining_ms": raw_remaining,
                "tracker_old_remaining_ms": rem_old_tracker,
                "tracker_corrected_remaining_ms": rem_corr,
                "remaining_gpu_used_B_ms": rem_b,
                "remaining_gpu_used_C_ms": rem_c,
                "raw_slack_ms": raw_slack,
                "slack_B_ms": slack_b,
                "slack_C_ms": slack_c,
                "old_decision": old_decision,
                "old_chunk": old_chunk,
                "old_forced": old_forced,
                "old_predicted_ms": old_prefill_predicted,
                "B_decision": choice_b["decision"],
                "B_chunk": choice_b["chunk"],
                "B_forced": choice_b["forced"],
                "B_reason": choice_b["reason"],
                "C_decision": choice_c["decision"],
                "C_chunk": choice_c["chunk"],
                "C_forced": choice_c["forced"],
                "C_reason": choice_c["reason"],
                "all_gpu_complete": all_complete,
                "overdue_unfinished": overdue,
                "relation": relation,
                "dangerous_release": dangerous,
                "dangerous_release_non_forced": dangerous_non_forced,
                "timing_prediction_seq": int(p2["batch_seq"]),
                "inflight_count": int(state["inflight_count"]),
                "oldest_inflight_seq": state["oldest_inflight_seq"],
                "newest_inflight_seq": state["newest_inflight_seq"],
                "event_query_errors": int(state["event_query_error_count"]),
            }
            decisions.append(row)
            pending_schedule = {
                "batch_seq": int(p2["batch_seq"]),
                "schedule_event": event,
                "p2": p2,
            }
        elif kind == "forward" and pending_schedule is not None:
            seq = int(pending_schedule["batch_seq"])
            timing = p2_timing_by_seq.get(seq)
            if timing is None:
                pending_schedule = None
                continue
            submit_begin = float(event["t"]) - float(event.get("dt") or 0.0)
            tracker.add(
                batch_seq=seq,
                phase=str(event.get("phase") or "unknown"),
                submit_begin_perf=submit_begin,
                predicted_ms=float(timing["predicted_ms"]),
                request_uids=timing.get("request_uids") or (),
                token_uids=(
                    timing.get("request_uids") or ()
                    if not bool(timing.get("p1_skip"))
                    and timing.get("phase") in ("prefill", "decode")
                    else ()),
            )
            pending_schedule = None
        elif kind == "p2_timing" and event.get("batch_seq") is not None:
            seq = int(event["batch_seq"])
            actual = event.get("actual_ms")
            if actual is not None:
                tracker.complete(seq, float(actual), float(event.get("t")))
    return {
        "run": run.get("run_name"),
        "group": run.get("group"),
        "repeat_id": run.get("repeat_id"),
        "decisions": decisions,
    }


def summarize(decisions: list[dict[str, Any]]) -> dict[str, Any]:
    def count(predicate) -> int:
        return sum(1 for row in decisions if predicate(row))

    def stats(key: str) -> dict[str, Any]:
        values = [
            float(row[key]) for row in decisions if row.get(key) is not None]
        if not values:
            return {"count": 0, "min": None, "median": None, "max": None}
        return {
            "count": len(values),
            "min": min(values),
            "median": statistics.median(values),
            "max": max(values),
        }

    return {
        "decisions": len(decisions),
        "underestimate": count(lambda r: r["relation"] == "underestimate"),
        "overestimate": count(lambda r: r["relation"] == "overestimate"),
        "close": count(lambda r: r["relation"] == "close"),
        "all_gpu_complete": count(lambda r: r["all_gpu_complete"]),
        "completed_work_occupies_budget": count(
            lambda r: r["all_gpu_complete"]
            and float(r["raw_old_remaining_ms"]) > 0.05),
        "predicted_past_event_unfinished": count(
            lambda r: r["overdue_unfinished"]),
        "dangerous_release": count(lambda r: r["dangerous_release"]),
        "dangerous_release_non_forced": count(
            lambda r: r["dangerous_release_non_forced"]),
        "B_choice_differs": count(
            lambda r: (r["B_decision"], r["B_chunk"])
            != (r["old_decision"], r["old_chunk"])),
        "C_choice_differs": count(
            lambda r: (r["C_decision"], r["C_chunk"])
            != (r["old_decision"], r["old_chunk"])),
        "B_larger_chunk": count(
            lambda r: r["B_chunk"] is not None
            and r["old_chunk"] is not None
            and r["B_chunk"] > r["old_chunk"]),
        "B_smaller_or_blocked_from_prefill": count(
            lambda r: r["old_decision"] == "prefill"
            and (r["B_decision"] == "decode"
                 or (r["B_chunk"] is not None
                     and r["B_chunk"] < r["old_chunk"]))),
        "B_prefill_from_decode": count(
            lambda r: r["old_decision"] == "decode"
            and r["B_decision"] == "prefill"),
        "B_unchanged_decode": count(
            lambda r: r["old_decision"] == "decode"
            and r["B_decision"] == "decode"),
        "C_larger_chunk": count(
            lambda r: r["C_chunk"] is not None
            and r["old_chunk"] is not None
            and r["C_chunk"] > r["old_chunk"]),
        "C_smaller_or_blocked_from_prefill": count(
            lambda r: r["old_decision"] == "prefill"
            and (r["C_decision"] == "decode"
                 or (r["C_chunk"] is not None
                     and r["C_chunk"] < r["old_chunk"]))),
        "C_prefill_from_decode": count(
            lambda r: r["old_decision"] == "decode"
            and r["C_decision"] == "prefill"),
        "C_unchanged_decode": count(
            lambda r: r["old_decision"] == "decode"
            and r["C_decision"] == "decode"),
        "raw_old_remaining_ms": stats("raw_old_remaining_ms"),
        "tracker_corrected_remaining_ms": stats(
            "tracker_corrected_remaining_ms"),
        "slack_C_ms": stats("slack_C_ms"),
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
    all_decisions = []
    for run_dir in run_dirs:
        run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        if run.get("policy") != p2_scheduler.POLICY_SLACK:
            continue
        result = replay_run(run_dir)
        runs.append({
            "run": result["run"], "group": result["group"],
            "repeat_id": result["repeat_id"],
            "summary": summarize(result["decisions"]),
            "decisions": result["decisions"],
        })
        all_decisions.extend(result["decisions"])
    selected = {
        f"{row['group']}/{row['run']}/{row['batch_seq']}": row
        for row in all_decisions
        if row["batch_seq"] in (4022, 5385)
    }
    output = {
        "phase": str(phase),
        "runs": runs,
        "aggregate": summarize(all_decisions),
        "cases": selected,
        "scope": (
            "Fixed-path replay using event observations available before each "
            "decision and P2's candidate prediction rows.  P3.1 logs lack "
            "decision_now_perf; schedule.t is used, so the new slack is an "
            "upper bound on the true-decision slack.  Future actual_ms is "
            "never used to choose a new chunk.  This is not a closed-loop "
            "throughput/SLO result."),
    }
    path = phase / "p3_2_replay.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    print(json.dumps({
        "phase": str(phase),
        "runs": len(runs),
        "aggregate": output["aggregate"],
        "cases": selected,
        "out": str(path),
    }, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    args = parser.parse_args()
    return analyze(Path(args.input).resolve())


if __name__ == "__main__":
    raise SystemExit(main())
