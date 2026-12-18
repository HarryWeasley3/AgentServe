"""Independent CPU-delivery diagnostic for the P3.1 target scheduler stream.

The GPU upper bound for a batch is derived offline from a later CUDA-event
observation and the intervening GPU event durations.  This does not change
the scheduler or its online decisions; it only separates GPU execution from
host-side token delivery in existing logs.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from p3_2_replay import _read_events


def analyze_run(run_dir: Path, *, target_uid: int | None = None,
                slo_ms: float = 50.0) -> dict[str, Any]:
    events = _read_events(run_dir / "scheduler.jsonl")
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    batch_info: dict[int, dict[str, Any]] = {}
    timing_by_seq: dict[int, dict[str, Any]] = {}
    process_by_seq: dict[int, dict[str, Any]] = {}
    target_tokens: list[dict[str, Any]] = []
    pending_schedule: int | None = None
    forwarded: list[int] = []
    next_process_index = 0
    current_process_seq: int | None = None
    target_uid_by_episode: dict[int, int] = {}
    episode_by_target_uid: dict[int, int] = {}
    for event in events:
        kind = event.get("e")
        if kind == "schedule":
            p2 = event.get("p2") or {}
            seq = p2.get("batch_seq")
            if seq is not None:
                pending_schedule = int(seq)
                episode_id = p2.get("episode_id")
                if episode_id is not None:
                    for req in event.get("reqs") or []:
                        if (len(req) >= 4 and int(req[1]) == 15
                                and int(req[2]) == 0
                                and int(req[3]) == 15):
                            uid = int(req[0])
                            target_uid_by_episode[int(episode_id)] = uid
                            episode_by_target_uid[uid] = int(episode_id)
                batch_info[pending_schedule] = {
                    "batch_seq": pending_schedule,
                    "episode_id": p2.get("episode_id"),
                    "phase": event.get("phase"),
                    "schedule_t": event.get("t"),
                    "schedule": event,
                }
        elif kind == "forward":
            if pending_schedule is not None:
                seq = pending_schedule
                batch_info.setdefault(seq, {"batch_seq": seq})
                batch_info[seq].update({
                    "forward_t": event.get("t"),
                    "forward_dt": event.get("dt"),
                    "phase": event.get("phase"),
                    "p1_skip": event.get("p1_skip"),
                    "n": event.get("n"),
                })
                forwarded.append(seq)
                pending_schedule = None
        elif kind == "process":
            if next_process_index < len(forwarded):
                seq = forwarded[next_process_index]
                next_process_index += 1
                process_by_seq[seq] = event
                current_process_seq = seq
                batch_info.setdefault(seq, {"batch_seq": seq})
                batch_info[seq].update({
                    "process_start": event.get("t"),
                    "process_phase": event.get("phase"),
                    "process_n": event.get("n"),
                })
            else:
                current_process_seq = None
        elif kind == "p2_timing":
            seq = event.get("batch_seq")
            if seq is not None:
                timing_by_seq[int(seq)] = event
        elif kind == "token":
            uid = int(event.get("uid", -1))
            episode_id = episode_by_target_uid.get(uid)
            if episode_id is None:
                continue
            if target_uid is not None and uid != int(target_uid):
                continue
            if current_process_seq is None:
                continue
            batch = batch_info.get(current_process_seq, {})
            target_tokens.append({
                "run": run.get("run_name"),
                "group": run.get("group"),
                "repeat_id": run.get("repeat_id"),
                "episode_id": episode_id,
                "batch_seq": current_process_seq,
                "token_t": event.get("t"),
                "process_start": batch.get("process_start"),
                "phase": batch.get("phase"),
                "p1_skip": batch.get("p1_skip"),
            })
    # GPU upper bound: for batch i, a later observation t_k is an upper bound
    # on GPU end(k); the engine stream is serial, so
    # end(i) <= t_k - sum(actual(i+1..k)).
    ordered_timing = sorted(timing_by_seq.items())
    upper: dict[int, float] = {}
    for index, (seq, timing) in enumerate(ordered_timing):
        total = 0.0
        best = float(timing["t"])
        for later_seq, later in ordered_timing[index + 1:]:
            total += float(later["actual_ms"]) / 1000.0
            best = min(best, float(later["t"]) - total)
        upper[seq] = best
    # Attach the GPU upper bound and the event-observed completion time.
    for token in target_tokens:
        timing = timing_by_seq.get(int(token["batch_seq"]))
        if timing is not None:
            token["p2_timing_t"] = timing.get("t")
            token["p2_timing_actual_ms"] = timing.get("actual_ms")
            token["gpu_upper_t"] = upper.get(int(token["batch_seq"]))
            if token.get("episode_id") is None:
                token["episode_id"] = timing.get("episode_id")
    # Group target scheduler tokens by measured episode.
    episodes: dict[tuple[Any, Any], list[dict[str, Any]]] = {}
    for token in target_tokens:
        if token.get("episode_id") is None:
            continue
        episodes.setdefault(
            (token.get("run"), int(token["episode_id"])), []).append(token)
    intervals: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    for (_run, episode), tokens in episodes.items():
        tokens.sort(key=lambda item: float(item["token_t"]))
        for previous, current in zip(tokens, tokens[1:]):
            t_prev = float(previous["token_t"])
            t_cur = float(current["token_t"])
            interval_ms = (t_cur - t_prev) * 1000.0
            deadline = t_prev + slo_ms / 1000.0
            process_start = current.get("process_start")
            gpu_upper = current.get("gpu_upper_t")
            row = {
                "run": run.get("run_name"),
                "group": run.get("group"),
                "episode_id": episode,
                "current_batch": current.get("batch_seq"),
                "previous_batch": previous.get("batch_seq"),
                "previous_token_t": t_prev,
                "current_token_t": t_cur,
                "interval_ms": interval_ms,
                "process_start": process_start,
                "process_start_rel_ms": (
                    (float(process_start) - t_prev) * 1000.0
                    if process_start is not None else None),
                "gpu_upper_t": gpu_upper,
                "gpu_upper_rel_ms": (
                    (float(gpu_upper) - t_prev) * 1000.0
                    if gpu_upper is not None else None),
                "p2_timing_t": current.get("p2_timing_t"),
                "p2_timing_rel_ms": (
                    (float(current["p2_timing_t"]) - t_prev) * 1000.0
                    if current.get("p2_timing_t") is not None else None),
                "deadline_t": deadline,
                "gpu_upper_within_deadline": bool(
                    gpu_upper is not None and float(gpu_upper) <= deadline),
                "cpu_start_after_deadline": bool(
                    process_start is not None
                    and float(process_start) > deadline),
            }
            row["gpu_upper_ok_cpu_late"] = bool(
                row["gpu_upper_within_deadline"]
                and row["cpu_start_after_deadline"])
            intervals.append(row)
            case_name = f"{run.get('run_name')}:ep{episode}:"
            if (run.get("run_name") == "02_r00_C"
                    and int(episode) == 16
                    and int(current.get("batch_seq", -1)) == 4023):
                cases.append({**row, "case": case_name + str(
                    current.get("batch_seq"))})
    over = [row for row in intervals if row["interval_ms"] > slo_ms]
    gpu_ok_late = [row for row in over if row["gpu_upper_ok_cpu_late"]]
    return {
        "run": run.get("run_name"),
        "group": run.get("group"),
        "target_tokens": len(target_tokens),
        "measured_target_tokens": sum(
            len(tokens) for tokens in episodes.values()),
        "episodes": len(episodes),
        "intervals": len(intervals),
        "over_slo": len(over),
        "gpu_upper_ok_cpu_late": len(gpu_ok_late),
        "max_interval_ms": max(
            (row["interval_ms"] for row in intervals), default=None),
        "cases": cases,
        "gpu_ok_late_rows": gpu_ok_late,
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
    all_rows: list[dict[str, Any]] = []
    all_cases: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        run_meta = json.loads(
            (run_dir / "run.json").read_text(encoding="utf-8"))
        if run_meta.get("policy") != "slack_stealing":
            continue
        result = analyze_run(run_dir)
        all_rows.extend(result["gpu_ok_late_rows"])
        all_cases.extend(result["cases"])
        runs.append({
            "run": result["run"], "group": result["group"],
            "target_tokens": result["measured_target_tokens"],
            "all_target_tokens": result["target_tokens"],
            "episodes": result["episodes"],
            "intervals": result["intervals"],
            "over_slo": result["over_slo"],
            "gpu_upper_ok_cpu_late": result["gpu_upper_ok_cpu_late"],
            "max_interval_ms": result["max_interval_ms"],
        })
    output = {
        "phase": str(phase),
        "runs": runs,
        "aggregate": {
            "target_tokens": sum(run["target_tokens"] for run in runs),
            "all_target_tokens": sum(
                run["all_target_tokens"] for run in runs),
            "episodes": sum(run["episodes"] for run in runs),
            "intervals": sum(run["intervals"] for run in runs),
            "over_slo": sum(run["over_slo"] for run in runs),
            "gpu_upper_ok_cpu_late": sum(
                run["gpu_upper_ok_cpu_late"] for run in runs),
        },
        "cases": all_cases,
        "gpu_ok_late_rows": all_rows,
        "scope": (
            "Diagnostic only. GPU upper bounds use later event observations "
            "offline; CPU start is the probe process-start time for the batch "
            "that delivered the target token. It does not change the "
            "scheduler, does not add a sync, and is not a directly removable "
            "violation fraction."),
    }
    path = phase / "p3_2_delivery.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    print(json.dumps({
        "phase": str(phase),
        "aggregate": output["aggregate"],
        "cases": all_cases,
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
