"""P3.3 已有 P3.2 日志的只读、纯标准库离线分析。

用法：``python scripts/p3_3_offline.py --input <run根目录> --out <新目录>``。
根目录可直接含 run，也可含 ``formal/``；run 至少含 scheduler.jsonl 和
run.json。脚本只读取输入，并在显式指定的 ``--out`` 写 analysis JSON、
中文 Markdown 和输入/输出 SHA256 manifest，不导入任何 GPU 框架。

最重要的口径限制：forward.dt 是 CPU 侧调用墙钟，不是纯 CPU 计算时间；
CUDA actual_ms 是 Event 区间，不是纯 kernel 时间；inflight_count 和离线
event bounds 均不是 CUDA driver queue 的实测深度。offline prior work 会在
事后使用已有批次的 actual_ms，只用于分析，不能当作在线策略可用信息。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence


VERSION = 1
METRICS = (
    "forward_dt_ms", "pre_submit_ms", "submit_interval_ms",
    "post_submit_ms", "process_dt_ms", "actual_ms",
)


def _number(value: Any) -> float | None:
    """Only accept real finite numbers; bool is deliberately not a number."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _seq(value: Any) -> int | None:
    number = _number(value)
    if number is None or not number.is_integer():
        return None
    return int(number)


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear interpolation at (n - 1) * q, equivalent to numpy default.

    This convention makes even-sized p50 the usual median and is intentionally
    shared by every table.  Inputs need not be sorted and non-finite values are
    excluded.
    """
    clean = sorted(v for v in (_number(x) for x in values) if v is not None)
    if not clean:
        return None
    if not 0.0 <= q <= 1.0:
        raise ValueError("分位数必须在 [0, 1]")
    position = (len(clean) - 1) * q
    lower = int(position)
    fraction = position - lower
    upper = min(lower + 1, len(clean) - 1)
    return clean[lower] + fraction * (clean[upper] - clean[lower])


def stats(values: Iterable[float]) -> dict[str, Any]:
    clean = [v for v in (_number(x) for x in values) if v is not None]
    return {
        "n": len(clean),
        "p50": percentile(clean, 0.50),
        "p90": percentile(clean, 0.90),
        "p95": percentile(clean, 0.95),
        "max": max(clean) if clean else None,
    }


def metric_stats(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    materialized = list(rows)
    return {name: stats(row.get(name) for row in materialized)
            for name in METRICS}


def _grouped(
    rows: Iterable[dict[str, Any]], key: Any,
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        value = key(row) if callable(key) else row.get(key)
        if value is None:
            value = "unknown"
        if isinstance(value, bool):
            value = str(value).lower()
        groups[str(value)].append(row)
    return {name: metric_stats(groups[name]) for name in sorted(groups)}


def token_bucket(tokens: int) -> int:
    """Same power-of-two bucket convention as the scheduler, minimum 64."""
    if tokens <= 0:
        return 0
    return 1 << max(6, (int(tokens) - 1).bit_length())


def context_bucket(tokens: int) -> int:
    if tokens <= 0:
        return 0
    return 1 << (int(tokens) - 1).bit_length()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    events: list[dict[str, Any]] = []
    counters = Counter()
    details: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", errors="strict") as handle:
        for line_number, raw in enumerate(handle, 1):
            counters["lines"] += 1
            if not raw.strip():
                counters["blank_lines"] += 1
                continue
            try:
                event = json.loads(raw)
                if not isinstance(event, dict):
                    raise ValueError("JSON 行不是 object")
            except (json.JSONDecodeError, ValueError) as exc:
                counters["bad_lines"] += 1
                # Keep line numbers/errors, never raw input (which could contain
                # arbitrary text) in a small reviewable diagnostic sample.
                if len(details) < 20:
                    details.append({
                        "line": line_number,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                continue
            event = dict(event)
            event["_line"] = line_number
            events.append(event)
            counters["valid_events"] += 1
    counters["skipped_lines"] = counters["blank_lines"] + counters["bad_lines"]
    return events, {**dict(counters), "bad_detail": details,
                    "sha256": sha256(path), "bytes": path.stat().st_size}


def discover_runs(root: Path) -> tuple[Path, list[Path]]:
    if (root / "scheduler.jsonl").is_file():
        return root, [root]
    def direct(parent: Path) -> list[Path]:
        return sorted(child for child in parent.iterdir()
                      if child.is_dir() and (child / "scheduler.jsonl").is_file())
    runs = direct(root)
    if runs:
        return root, runs
    for name in ("formal", "pilot"):
        candidate = root / name
        if candidate.is_dir():
            runs = direct(candidate)
            if runs:
                return candidate, runs
    raise ValueError(f"未找到含 scheduler.jsonl 的 run：{root}")


def _metadata(run: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    item = run.get("item") if isinstance(run.get("item"), dict) else {}
    boot = run.get("boot") if isinstance(run.get("boot"), dict) else {}
    return {
        "run": run.get("run_name") or run_dir.name,
        "group": run.get("group", item.get("group")),
        "policy": run.get("policy", item.get(
            "policy", boot.get("scheduler_policy"))),
        "repeat_id": run.get("repeat_id", item.get(
            "repeat_id", boot.get("p3_repeat_id"))),
    }


def analyze_run(run_dir: Path, *, slo_ms: float = 50.0) -> dict[str, Any]:
    """Pair schedule→forward, then join timing/result strictly by batch_seq."""
    events, read_summary = read_jsonl(run_dir / "scheduler.jsonl")
    run_path = run_dir / "run.json"
    run_status: dict[str, Any] = {}
    run: dict[str, Any] = {}
    try:
        loaded = json.loads(run_path.read_text(encoding="utf-8-sig"))
        if not isinstance(loaded, dict):
            raise ValueError("run.json 顶层不是 object")
        run = loaded
        run_status = {"ok": True, "error": None}
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        run_status = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    meta = _metadata(run, run_dir)
    schedules: dict[int, dict[str, Any]] = {}
    forwards: dict[int, dict[str, Any]] = {}
    timings_all: dict[int, list[dict[str, Any]]] = defaultdict(list)
    results_all: dict[int, list[dict[str, Any]]] = defaultdict(list)
    pair_counts = Counter()
    pending: dict[str, Any] | None = None
    forwarded: list[int] = []
    process_by_seq: dict[int, dict[str, Any]] = {}
    process_index = 0
    current_process: int | None = None
    target_tokens: list[dict[str, Any]] = []
    target_episode: dict[int, int] = {}
    target_arrivals: list[tuple[float, int, int]] = []
    for episode in run.get("episodes") or []:
        if not isinstance(episode, dict):
            continue
        uid, episode_id = _seq(episode.get("target_uid")), _seq(
            episode.get("episode_id"))
        if uid is not None and episode_id is not None:
            target_episode[uid] = episode_id

    for event in events:
        kind = event.get("e")
        if kind == "schedule":
            p2 = event.get("p2")
            p2 = p2 if isinstance(p2, dict) else {}
            seq = _seq(p2.get("batch_seq"))
            pair_counts["schedule_events"] += 1
            if seq is None:
                pair_counts["schedule_without_batch_seq"] += 1
                # RoundRobin records p2 decisions but no batch_seq/CUDA timing.
                # A negative source-line key is local to this parser and never
                # presented as a real batch_seq; it still permits C forward
                # distributions and process pairing without guessing by phase.
                if p2 and (p2.get("policy") == "round_robin"
                           or meta["policy"] == "round_robin"):
                    seq = -int(event["_line"])
                    schedules[seq] = event
                    pending = event
                    pair_counts["synthetic_round_robin_pairs"] += 1
                else:
                    pending = None
                continue
            if seq in schedules:
                pair_counts["duplicate_schedule_batch_seq"] += 1
                pending = None
                continue
            schedules[seq] = event
            pending = event
        elif kind == "forward":
            pair_counts["forward_events"] += 1
            if pending is None:
                pair_counts["orphan_forward"] += 1
                continue
            seq = _seq((pending.get("p2") or {}).get("batch_seq"))
            if seq is None and ((pending.get("p2") or {}).get("policy") == "round_robin"
                                or meta["policy"] == "round_robin"):
                seq = -int(pending["_line"])
            pending = None
            if seq is None or seq in forwards:
                pair_counts["ambiguous_forward"] += 1
                continue
            forwards[seq] = event
            forwarded.append(seq)
            pair_counts["schedule_forward_pairs"] += 1
        elif kind == "p2_timing":
            seq = _seq(event.get("batch_seq"))
            if seq is None:
                pair_counts["timing_without_batch_seq"] += 1
            else:
                timings_all[seq].append(event)
        elif kind == "p2_result":
            seq = _seq(event.get("batch_seq"))
            if seq is None:
                pair_counts["result_without_batch_seq"] += 1
            else:
                results_all[seq].append(event)
        elif kind == "arrive":
            uid = _seq(event.get("uid"))
            arrived = _number(event.get("t"))
            if uid in target_episode and arrived is not None:
                target_arrivals.append((arrived, target_episode[uid], uid))
        elif kind == "process":
            if process_index < len(forwarded):
                current_process = forwarded[process_index]
                process_by_seq[current_process] = event
                process_index += 1
            else:
                current_process = None
                pair_counts["orphan_process"] += 1
        elif kind == "token":
            uid = _seq(event.get("uid"))
            if uid in target_episode:
                if current_process is None:
                    pair_counts["target_token_without_process"] += 1
                    continue
                target_tokens.append({
                    "event": event, "uid": uid,
                    "episode_id": target_episode[uid],
                    "batch_seq": current_process,
                })

    timings = {seq: values[0] for seq, values in timings_all.items()
               if len(values) == 1}
    results = {seq: values[0] for seq, values in results_all.items()
               if len(values) == 1}
    pair_counts["duplicate_timing_batch_seq"] = sum(
        1 for values in timings_all.values() if len(values) > 1)
    pair_counts["duplicate_result_batch_seq"] = sum(
        1 for values in results_all.values() if len(values) > 1)
    pair_counts["unique_timing"] = len(timings)
    pair_counts["unique_result"] = len(results)

    rows: list[dict[str, Any]] = []
    previous_phase: str | None = None
    # Source-line order is the actual scheduler chronology.  Negative local
    # keys for RoundRobin are not stream sequence numbers and must not reorder
    # batches or the target-arrival attribution.
    for seq in sorted(schedules, key=lambda key: schedules[key]["_line"]):
        schedule = schedules[seq]
        forward = forwards.get(seq)
        if forward is None:
            continue
        p2 = schedule.get("p2") if isinstance(schedule.get("p2"), dict) else {}
        timing, result = timings.get(seq), results.get(seq)
        phase = timing.get("phase") if timing else forward.get(
            "phase", schedule.get("phase"))
        tokens = _seq(timing.get("tokens")) if timing else None
        if tokens is None:
            reqs = schedule.get("reqs") or []
            tokens = (sum(_seq(req[1]) or 0 for req in reqs
                          if isinstance(req, list) and len(req) > 1)
                      if phase == "prefill" else 0)
        p1_skip = (timing.get("p1_skip") if timing else forward.get(
            "p1_skip", schedule.get("p1_skip")))
        context = _seq(timing.get("context_tokens")) if timing else None
        if context is None:
            context = _seq(p2.get(
                "prefill_context_tokens" if phase == "prefill"
                else "decode_context_tokens"))
        if context is None:
            reqs = schedule.get("reqs") or []
            context_index = 2 if phase == "prefill" else 3
            context = max((_seq(req[context_index]) or 0 for req in reqs
                           if isinstance(req, list) and len(req) > context_index),
                          default=0)
        submit_begin = _number(timing.get("submit_begin_perf")) if timing else None
        submit_end = _number(timing.get("submit_end_perf")) if timing else None
        forward_dt = _number(forward.get("dt"))
        forward_dt_ms = forward_dt * 1000.0 if forward_dt is not None else None
        submit_ms = ((submit_end - submit_begin) * 1000.0
                     if submit_begin is not None and submit_end is not None else None)
        decision_now = _number(p2.get("decision_now_perf"))
        forward_end = _number(forward.get("t"))
        process_begin = _number(result.get("process_begin_perf")) if result else None
        process_end = _number(result.get("process_end_perf")) if result else None
        episode_id = timing.get("episode_id") if timing else p2.get("episode_id")
        if episode_id is None and p2.get("policy") != "round_robin":
            episode_id = p2.get("episode_id")
        episode_source = "timing" if timing else "schedule"
        if episode_id is None:
            schedule_time = _number(schedule.get("t"))
            has_p2 = isinstance(schedule.get("p2"), dict)
            target_in_batch = any(isinstance(req, list) and req
                                  and _seq(req[0]) in target_episode
                                  for req in (schedule.get("reqs") or []))
            target_uids = [_seq(req[0]) for req in (schedule.get("reqs") or [])
                           if isinstance(req, list) and req
                           and _seq(req[0]) in target_episode]
            prior_arrivals = [item for item in target_arrivals
                              if schedule_time is not None and item[0] <= schedule_time
                              and item[2] in target_uids
                              and has_p2 and target_in_batch]
            if prior_arrivals:
                episode_id = prior_arrivals[-1][1]
                episode_source = "target_arrival"
        row = {
            **meta, "batch_seq": seq, "episode_id": (
                episode_id),
            "batch_seq_is_synthetic": seq < 0,
            "episode_id_source": episode_source,
            "schedule_line": schedule["_line"], "forward_line": forward["_line"],
            "phase": phase, "tokens": tokens, "p1_skip": p1_skip,
            "token_bucket": token_bucket(tokens or 0) if phase == "prefill" else 0,
            "context_tokens": context,
            "context_bucket": context_bucket(context or 0),
            "forward_dt_ms": forward_dt_ms, "submit_interval_ms": submit_ms,
            "pre_submit_ms": (
                (submit_begin - decision_now) * 1000.0
                if submit_begin is not None and decision_now is not None else None),
            "post_submit_ms": (
                (forward_end - submit_end) * 1000.0
                if forward_end is not None and submit_end is not None else None),
            "process_dt_ms": (
                (process_end - process_begin) * 1000.0
                if process_begin is not None and process_end is not None else None),
            "actual_ms": _number(timing.get("actual_ms")) if timing else None,
            "schedule_dt_ms": (_number(schedule.get("dt")) * 1000.0
                               if _number(schedule.get("dt")) is not None else None),
            "schedule_t": _number(schedule.get("t")),
            "forward_t": forward_end,
            "decision_now_perf": decision_now,
            "submit_begin_perf": submit_begin, "submit_end_perf": submit_end,
            "completion_observed_perf": (
                _number(timing.get("completion_observed_perf")) if timing else None),
            "inflight_count": _seq(p2.get("inflight_count")),
            "all_gpu_complete": p2.get("all_gpu_complete"),
            "previous_phase": previous_phase,
            "has_unique_timing": timing is not None,
            "has_unique_result": result is not None,
        }
        rows.append(row)
        previous_phase = phase

    # CUDA stream order is batch_seq order, not completion log order.  Compute
    # finish bounds once, then evaluate prior work at the current submit begin.
    bound_events = sorted(
        [row for row in rows if row["has_unique_timing"]
         and row["submit_begin_perf"] is not None
         and row["actual_ms"] is not None],
        key=lambda row: row["batch_seq"])
    finish_lower: dict[int, float] = {}
    finish_upper: dict[int, float] = {}
    lower = None
    for row in bound_events:
        begin = row["submit_begin_perf"]
        lower = (begin if lower is None else max(begin, lower)) + row["actual_ms"] / 1000.0
        finish_lower[row["batch_seq"]] = lower
        observed = row["completion_observed_perf"]
        row["own_lower_exceeds_observation"] = bool(
            observed is not None and lower > observed + 1e-9)
    for index, row in enumerate(bound_events):
        observed = row["completion_observed_perf"]
        upper = observed
        later_actual = 0.0
        for later in bound_events[index + 1:]:
            later_actual += later["actual_ms"] / 1000.0
            later_observed = later["completion_observed_perf"]
            if later_observed is None:
                continue
            candidate = later_observed - later_actual
            upper = candidate if upper is None else min(upper, candidate)
        if upper is not None:
            finish_upper[row["batch_seq"]] = upper
    for index, row in enumerate(rows):
        prior = [old for old in bound_events
                 if old["batch_seq"] < row["batch_seq"]
                 and old["submit_begin_perf"] is not None
                 and row["submit_begin_perf"] is not None
                 and old["submit_begin_perf"] < row["submit_begin_perf"]]
        now = row["submit_begin_perf"]
        # progress query only returns an upper bound on completion. The lower
        # bound is valid only from submit-time/duration stream recursion.
        # Missing timing (RoundRobin) remains missing rather than becoming 0.
        if now is None:
            row["offline_prior_work_lower_ms"] = None
            row["offline_prior_work_upper_ms"] = None
        elif not prior:
            row["offline_prior_work_lower_ms"] = 0.0
            row["offline_prior_work_upper_ms"] = 0.0
        else:
            tail = prior[-1]["batch_seq"]
            lower_ms = max(
                0.0, (finish_lower[tail] - row["submit_begin_perf"]) * 1000.0)
            upper_ms = (
                max(0.0, (finish_upper[tail] - row["submit_begin_perf"]) * 1000.0)
                if tail in finish_upper else None)
            row["offline_prior_work_lower_ms"] = 0.0 if lower_ms <= 1e-9 else lower_ms
            row["offline_prior_work_upper_ms"] = (
                0.0 if upper_ms is not None and upper_ms <= 1e-9 else upper_ms)
        row["offline_current_finish_lower_perf"] = finish_lower.get(row["batch_seq"])
        row["offline_current_finish_upper_perf"] = finish_upper.get(row["batch_seq"])
        low, high = row["offline_prior_work_lower_ms"], row["offline_prior_work_upper_ms"]
        row["offline_bounds_inconsistent"] = bool(
            low is not None and high is not None and low > high + 1e-6)

    formal = [row for row in rows if row["episode_id"] is not None]
    intermediate = [row for row in formal if row["phase"] == "prefill"
                    and row["p1_skip"] is True]
    layers = {
        "by_phase": _grouped(formal, "phase"),
        "by_token_bucket": _grouped(
            formal, lambda r: f"{r['phase']}/{r['token_bucket']}"),
        "by_intermediate_final": _grouped(formal, lambda r: (
            "intermediate" if r["phase"] == "prefill" and r["p1_skip"] is True
            else "final" if r["phase"] == "prefill" else r["phase"])),
        "by_policy": _grouped(formal, "policy"),
        "by_group": _grouped(formal, "group"),
        "by_policy_group": _grouped(
            formal, lambda r: f"{r['policy']}/{r['group']}"),
        "by_repeat": _grouped(formal, "repeat_id"),
        "by_previous_phase": _grouped(formal, "previous_phase"),
        "by_context_bucket": _grouped(
            formal, lambda r: f"{r['phase']}/{r['context_bucket']}"),
        "by_inflight_count": _grouped(formal, "inflight_count"),
        "by_all_gpu_complete": _grouped(formal, "all_gpu_complete"),
        "by_intermediate_token": _grouped(intermediate, "token_bucket"),
        "by_group_intermediate_token": _grouped(
            intermediate, lambda r: f"{r['group']}/{r['token_bucket']}"),
    }
    delivery = _delivery(
        meta, target_tokens, schedules, timings, results, process_by_seq,
        finish_upper, slo_ms=slo_ms)
    return {
        **meta, "run_dir": str(run_dir), "run_json": run_status,
        "input": read_summary, "pairing": dict(pair_counts), "rows": rows,
        "layers": layers, "delivery": delivery,
        "event_bound_own_lower_exceeds_observation": sum(
            bool(row.get("own_lower_exceeds_observation")) for row in rows),
        "offline_bounds_inconsistent": sum(
            bool(row.get("offline_bounds_inconsistent")) for row in rows),
    }


def _delivery(
    meta: dict[str, Any], target_tokens: list[dict[str, Any]],
    schedules: dict[int, dict[str, Any]], timings: dict[int, dict[str, Any]],
    results: dict[int, dict[str, Any]], process_by_seq: dict[int, dict[str, Any]],
    finish_upper: dict[int, float], *, slo_ms: float,
) -> dict[str, Any]:
    by_episode: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for token in target_tokens:
        # RR lacks the unique timing/result join needed by both delivery
        # diagnostics.  Keep its token count visible, but do not mix its raw
        # gaps into the P3.2 A/B 200-gap denominator.
        if token["batch_seq"] in timings and token["batch_seq"] in results:
            by_episode[token["episode_id"]].append(token)
    intervals: list[dict[str, Any]] = []
    for episode_id, tokens in sorted(by_episode.items()):
        tokens.sort(key=lambda item: (_number(item["event"].get("t")) or 0.0,
                                      item["event"]["_line"]))
        for previous, current in zip(tokens, tokens[1:]):
            previous_t = _number(previous["event"].get("t"))
            current_t = _number(current["event"].get("t"))
            if previous_t is None or current_t is None:
                continue
            seq = current["batch_seq"]
            timing = timings.get(seq)
            result = results.get(seq)
            process = process_by_seq.get(seq)
            observed = _number(timing.get("completion_observed_perf")) if timing else None
            timing_emit = _number(timing.get("t")) if timing else None
            deadline = previous_t + slo_ms / 1000.0
            next_seq = next((candidate for candidate in sorted(schedules)
                             if candidate > seq
                             and _number((schedules[candidate].get("p2") or {}).get(
                                 "decision_now_perf")) is not None), None)
            next_schedule = schedules.get(next_seq) if next_seq is not None else None
            next_p2 = (next_schedule.get("p2") or {}) if next_schedule else {}
            next_decision = _number(next_p2.get("decision_now_perf"))
            process_t = _number(process.get("t")) if process else None
            process_begin = _number(result.get("process_begin_perf")) if result else None
            upper = finish_upper.get(seq)
            gap_ms = (current_t - previous_t) * 1000.0
            row = {
                **meta, "episode_id": episode_id,
                "target_uid": current["uid"],
                "previous_batch_seq": previous["batch_seq"], "current_batch_seq": seq,
                "previous_token_perf": previous_t, "current_token_perf": current_t,
                "interval_ms": gap_ms, "deadline_perf": deadline,
                "over_slo": gap_ms > slo_ms,
                "completion_observed_perf": observed,
                "p2_timing_emit_perf": timing_emit,
                "completion_observed_rel_ms": (
                    (observed - previous_t) * 1000.0 if observed is not None else None),
                "observed_before_or_at_deadline": observed is not None and observed <= deadline,
                "next_schedule_batch_seq": next_seq,
                "next_schedule_decision_now_perf": next_decision,
                "next_schedule_after_observation": (
                    next_decision is not None and observed is not None
                    and next_decision > observed),
                "process_probe_perf": process_t,
                "process_probe_rel_ms": (
                    (process_t - previous_t) * 1000.0 if process_t is not None else None),
                "process_probe_after_deadline": process_t is not None and process_t > deadline,
                "p2_process_begin_perf": process_begin,
                "p2_process_begin_after_deadline": (
                    process_begin is not None and process_begin > deadline),
                "offline_current_finish_upper_perf": upper,
                "offline_current_finish_upper_rel_ms": (
                    (upper - previous_t) * 1000.0 if upper is not None else None),
                "gpu_upper_within_deadline": upper is not None and upper <= deadline,
            }
            row["selected_observed_before_next_schedule"] = bool(
                row["over_slo"] and row["observed_before_or_at_deadline"]
                and row["next_schedule_after_observation"]
                and row["process_probe_after_deadline"])
            row["selected_p2_timing_confirmation"] = bool(
                row["over_slo"] and timing_emit is not None
                and timing_emit <= deadline
                and next_decision is not None and timing_emit is not None
                and next_decision > timing_emit
                and row["process_probe_after_deadline"])
            # Compatibility cross-check with P3.2 delivery's *different* bound.
            row["gpu_upper_ok_cpu_late"] = bool(
                row["over_slo"] and row["gpu_upper_within_deadline"]
                and row["process_probe_after_deadline"])
            intervals.append(row)
    over = [row for row in intervals if row["over_slo"]]
    selected = [row for row in intervals if row["selected_observed_before_next_schedule"]]
    selected_later_confirmation = [
        row for row in intervals if row["selected_p2_timing_confirmation"]]
    return {
        "definition": {
            "interval": "同一 run、同一 target UID 的相邻 token.t；按 Episode 分组",
            "selected": "interval>50ms；当前 token 所属 batch 的 completion_observed_perf<=前一 token+50ms；当前 batch 之后的首个 schedule.decision_now_perf>observation；当前 batch 的 process.t>deadline",
            "selected_p2_timing_confirmation": "同一条件改为使用更保守的 p2_timing.t（成功查询后的记录时刻）作为确认时刻",
            "not_a_driver_queue_or_causal_claim": True,
            "compatibility_metric": "gpu_upper_ok_cpu_late 使用后续 actual_ms 推上界，与 selected 的实时 observation 口径不同，不应混用",
        },
        "all_target_tokens": len(target_tokens),
        "excluded_tokens_without_unique_timing_result": len(target_tokens) - sum(
            len(tokens) for tokens in by_episode.values()),
        "target_tokens": sum(len(tokens) for tokens in by_episode.values()),
        "intervals": len(intervals),
        "over_slo": len(over), "selected_count": len(selected),
        "selected_p2_timing_confirmation_count": len(selected_later_confirmation),
        "interval_stats": stats(row["interval_ms"] for row in intervals),
        "over_slo_stats": stats(row["interval_ms"] for row in over),
        "interval_rows": intervals,
    }


def spearman(rows: Iterable[dict[str, Any]], x: str, y: str) -> dict[str, Any]:
    """Spearman rho with average ranks for ties; no numpy/scipy dependency."""
    pairs = [(_number(row.get(x)), _number(row.get(y))) for row in rows]
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    n = len(pairs)
    result: dict[str, Any] = {"x": x, "y": y, "n": n,
                              "rho": None, "reason": None}
    if n < 2:
        result["reason"] = "少于两个有效样本"
        return result
    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: values[i])
        answer = [0.0] * n
        start = 0
        while start < n:
            end = start + 1
            while end < n and values[order[end]] == values[order[start]]:
                end += 1
            rank = (start + end - 1) / 2.0 + 1.0
            for index in order[start:end]:
                answer[index] = rank
            start = end
        return answer
    rx, ry = ranks([a for a, _ in pairs]), ranks([b for _, b in pairs])
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    xx = sum((v - mx) ** 2 for v in rx)
    yy = sum((v - my) ** 2 for v in ry)
    if xx == 0.0 or yy == 0.0:
        result["reason"] = "至少一个变量无变化"
        return result
    result["rho"] = sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / math.sqrt(xx * yy)
    return result


def _case_844_845(deliveries: list[dict[str, Any]]) -> dict[str, Any] | None:
    for delivery in deliveries:
        if delivery.get("run") != "01_r00_B":
            continue
        for row in delivery["interval_rows"]:
            if (row["current_batch_seq"] == 844
                    and row["next_schedule_batch_seq"] == 845):
                return row
    return None


def _delivery_timeline(case: dict[str, Any] | None,
                       runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if case is None:
        return []
    run = next(item for item in runs if item["run"] == case["run"])
    by_seq = {row["batch_seq"]: row for row in run["rows"]}
    events = [{
        "name": "previous_target_token", "batch_seq": case["previous_batch_seq"],
        "perf": case["previous_token_perf"], "rel_ms": 0.0,
        "note": "同一 target UID 的前一个 token",
    }]
    for seq, label in ((case["current_batch_seq"], "current"),
                       (case["next_schedule_batch_seq"], "next")):
        row = by_seq.get(seq)
        if row is None:
            continue
        for name, value, note in (
            ("schedule", row["schedule_t"], "调度记录"),
            ("forward", row["forward_t"], "CPU forward 返回"),
            ("completion_observed", row["completion_observed_perf"], "CUDA Event 完成观测"),
        ):
            if value is not None:
                events.append({
                    "name": f"{label}_{name}", "batch_seq": seq, "perf": value,
                    "rel_ms": (value - case["previous_token_perf"]) * 1000.0,
                    "phase": row["phase"], "tokens": row["tokens"],
                    "forward_dt_ms": row["forward_dt_ms"],
                    "actual_ms": row["actual_ms"], "note": note,
                })
    for name, value, note in (
        ("process_probe", case["process_probe_perf"], "当前目标 batch 的 process 探针开始"),
        ("current_target_token", case["current_token_perf"], "当前目标 token 发送"),
    ):
        if value is not None:
            events.append({
                "name": name, "batch_seq": case["current_batch_seq"], "perf": value,
                "rel_ms": (value - case["previous_token_perf"]) * 1000.0, "note": note,
            })
    return events


def analyze(root: Path) -> dict[str, Any]:
    phase, run_dirs = discover_runs(root)
    runs = [analyze_run(path) for path in run_dirs]
    rows = [row for run in runs for row in run["rows"] if row["episode_id"] is not None]
    intermediate_b = [row for row in rows if row["group"] == "B"
                      and row["phase"] == "prefill" and row["p1_skip"] is True]
    b_table = []
    exact_tokens = (64, 128, 256, 512)
    for bucket in exact_tokens:
        # The scheduling cost model buckets requests, but the reported table
        # is by *actual* chunk length so 33-token chunks cannot enter "64".
        selected = [row for row in intermediate_b if row["tokens"] == bucket]
        forward = stats(row["forward_dt_ms"] for row in selected)
        actual = stats(row["actual_ms"] for row in selected)
        b_table.append({
            "tokens": bucket, "n": len(selected), **metric_stats(selected),
            "forward_minus_submit_median_ms": percentile([
                row["forward_dt_ms"] - row["submit_interval_ms"] for row in selected
                if row["forward_dt_ms"] is not None and row["submit_interval_ms"] is not None
            ], 0.5),
            "forward_p50_ms": forward["p50"], "forward_p90_ms": forward["p90"],
            "cuda_actual_p50_ms": actual["p50"],
        })
    layers = {
        "by_phase": _grouped(rows, "phase"),
        "by_token_bucket": _grouped(rows, lambda r: f"{r['phase']}/{r['token_bucket']}"),
        "by_intermediate_final": _grouped(rows, lambda r: (
            "intermediate" if r["phase"] == "prefill" and r["p1_skip"] is True
            else "final" if r["phase"] == "prefill" else r["phase"])),
        "by_policy": _grouped(rows, "policy"),
        "by_group": _grouped(rows, "group"),
        "by_policy_group": _grouped(rows, lambda r: f"{r['policy']}/{r['group']}"),
        "by_repeat": _grouped(rows, "repeat_id"),
        "by_previous_phase": _grouped(rows, "previous_phase"),
        "by_context_bucket": _grouped(rows, lambda r: f"{r['phase']}/{r['context_bucket']}"),
        "by_inflight_count": _grouped(rows, "inflight_count"),
        "by_all_gpu_complete": _grouped(rows, "all_gpu_complete"),
        "by_intermediate_token": _grouped(
            [r for r in rows if r["phase"] == "prefill" and r["p1_skip"] is True],
            "token_bucket"),
        "by_group_intermediate_token": _grouped(
            [r for r in rows if r["phase"] == "prefill" and r["p1_skip"] is True],
            lambda r: f"{r['group']}/{r['token_bucket']}"),
    }
    correlations = {}
    for scope, selected in (
        ("all_formal", rows),
        ("intermediate_prefill", [r for r in rows if r["phase"] == "prefill"
                                  and r["p1_skip"] is True]),
    ):
        correlations[scope] = {
            "forward_dt_ms": [spearman(selected, x, "forward_dt_ms") for x in (
                "tokens", "context_tokens", "inflight_count",
                "offline_prior_work_lower_ms")],
            "actual_ms": [spearman(selected, x, "actual_ms") for x in (
                "tokens", "context_tokens", "inflight_count",
                "offline_prior_work_lower_ms")],
        }
    deliveries = [{**run["delivery"], **{key: run[key] for key in (
        "run", "group", "policy", "repeat_id")}} for run in runs]
    delivery_summary = {
        "target_tokens": sum(d["target_tokens"] for d in deliveries),
        "all_target_tokens": sum(d["all_target_tokens"] for d in deliveries),
        "excluded_tokens_without_unique_timing_result": sum(
            d["excluded_tokens_without_unique_timing_result"] for d in deliveries),
        "intervals": sum(d["intervals"] for d in deliveries),
        "over_slo": sum(d["over_slo"] for d in deliveries),
        "selected_count": sum(d["selected_count"] for d in deliveries),
        "selected_p2_timing_confirmation_count": sum(
            d["selected_p2_timing_confirmation_count"] for d in deliveries),
        "gpu_upper_ok_cpu_late": sum(
            row["gpu_upper_ok_cpu_late"] for d in deliveries
            for row in d["interval_rows"]),
        "by_run": [{key: d[key] for key in (
            "run", "group", "policy", "repeat_id", "target_tokens", "intervals",
            "over_slo", "selected_count", "interval_stats", "over_slo_stats")}
            for d in deliveries],
        "definition": deliveries[0]["definition"] if deliveries else None,
    }
    case = _case_844_845(deliveries)
    event_bounds = {
        "own_lower_exceeds_observation": sum(
            run["event_bound_own_lower_exceeds_observation"] for run in runs),
        "offline_bounds_inconsistent": sum(
            run["offline_bounds_inconsistent"] for run in runs),
        "prior_work_lower_ms": stats(row["offline_prior_work_lower_ms"] for row in rows),
        "prior_work_upper_ms": stats(row["offline_prior_work_upper_ms"] for row in rows),
        "definition": (
            "按 batch_seq 的同一 stream 提交顺序递推 L[i]=max(A[i],L[i-1])+actual[i]；"
            "决策前 prior work lower=max(0,L[tail]-当前submit_begin)。上界使用后续完成观测"
            "并回减后续 actual；完成观测只作上界，不作为递推下界，缺失 timing 保持 None。"
            "actual 是离线后验信息，不是真实 driver queue，也不是在线可用输入。"),
    }
    return {
        "schema": "agentserve.p3_3_offline.v1", "version": VERSION,
        "input_root": str(root.resolve()), "phase_root": str(phase.resolve()),
        "run_count": len(runs), "slo_ms": 50.0,
        "scope": {
            "read_only_offline": True, "gpu_started": False,
            "standard_library_only": True,
            "quantile": "linear interpolation at (n-1)*q; p50 is median",
            "formal_filter": "schedule→forward 按流式顺序配对，再以 batch_seq join；统计仅 episode_id 非空",
            "timing_warning": "forward.dt/submit 是墙钟，actual_ms 是 CUDA Event；均不能直接当作纯 CPU 计算或纯 kernel 时间",
        },
        "read_summary": {
            "runs": len(runs), "bad_lines": sum(r["input"].get("bad_lines", 0) for r in runs),
            "blank_lines": sum(r["input"].get("blank_lines", 0) for r in runs),
            "valid_events": sum(r["input"].get("valid_events", 0) for r in runs),
            "run_json_errors": sum(not r["run_json"]["ok"] for r in runs),
            "pairing": dict(sum((Counter(r["pairing"]) for r in runs), Counter())),
        },
        "aggregate": {"metrics": metric_stats(rows), "layers": layers},
        "b_intermediate_prefill": b_table,
        "event_bounds": event_bounds, "correlations": correlations,
        "confounding": [
            "Spearman 只是单变量秩相关，不证明因果；token、context、policy/group、repeat、P1 skip 与前序工作量相互混杂。",
            "repeat 可能包含热状态、缓存、CUDA/驱动和共享机器负载差异；不能仅凭相关把长尾归因于 driver backpressure。",
            "offline prior work 使用后验 actual_ms；不可作为在线控制输入，也不是 driver queue 深度。",
            "completion_observed_perf 是 end.query() 成功时的主机观察时刻，不是精确 GPU 完成时间戳；obs<=deadline 证明 deadline 内已观察到完成。",
            "next decision 晚于 observation 不代表存在显著等待；不能直接用下一次 forward 墙钟声称净可消除延迟或 driver 排队。",
            "process.t 是结果处理探针开始，不等于线程实际获得 CPU 的时间；selected 是可复核的延迟交付条件，不是可直接消除的违约比例。",
            "C 组 round_robin 可能没有 p2_timing/p2_result；这些 run 的 forward 可分析，但 CUDA/关联与 selected 缺失不能填成 0 成本。",
        ],
        "delivery": delivery_summary,
        "case_844_845": {
            "interval": case,
            "timeline": _delivery_timeline(case, runs),
            "note": "844→845 是相邻 batch 的 overlap 时间线，不是同一 UID 的相邻 token；同 UID token 间隔由 interval 字段单独给出。",
        } if case else None,
        "runs": runs,
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _metric_table(rows: list[dict[str, Any]], name: str,
                  metrics: Sequence[str] = ("forward_dt_ms", "actual_ms")) -> list[str]:
    lines = [f"### {name}", "", "| 分层 | 指标 | n | p50 | p90 | p95 | max |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for item in rows:
        for metric in metrics:
            value = item[metric]
            lines.append(
                f"| {item['key']} | {metric} | {value['n']} | {_fmt(value['p50'])} | "
                f"{_fmt(value['p90'])} | {_fmt(value['p95'])} | {_fmt(value['max'])} |")
    lines.append("")
    return lines


def render_markdown(result: dict[str, Any]) -> str:
    summary = result["delivery"]
    read = result["read_summary"]
    lines = [
        "# P3.3 离线分析（自动生成）", "",
        f"- 输入：`{result['phase_root']}`；{result['run_count']} 个 run。",
        f"- 有效 JSON object {read['valid_events']} 行；坏行 {read['bad_lines']}，空行 {read['blank_lines']}；run.json 错误 {read['run_json_errors']}。",
        f"- schedule→forward 配对 {read['pairing'].get('schedule_forward_pairs', 0)}；只读输入，无 GPU/第三方数值依赖。",
        f"- 目标间隔 {summary['intervals']}，其中 >50 ms 为 **{summary['over_slo']}**；明确完成观测且下一次调度前可见、process 晚于 deadline 的案例为 **{summary['selected_count']}**。",
        "- 所有分位数采用 `(n-1)q` 线性插值；时间单位均为 ms。", "",
        "## 计时口径与不可越界的解释", "",
        "`forward.dt` 是 CPU 侧 forward 调用返回的墙钟，含 Python/Dispatcher/CUDA API、可能阻塞与 OS 调度，不是纯 CPU 计算时间。`submit_end-submit_begin` 是嵌套子区间；pre/post 只补记录外围，不能和子区间重复相加。`actual_ms` 是 CUDA Event 区间，不等于纯 kernel。offline prior work 是后验 event bound，不是真实 driver queue，更不能用作在线信息。", "",
        "## B 组中间 Prefill（p1_skip=true，formal Episode）", "",
        "| tokens | n | forward p50 | forward p90 | forward p95 | forward max | submit p50 | pre p50 | post p50 | process p50 | CUDA p50 | forward-submit 中位差 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["b_intermediate_prefill"]:
        lines.append(
            f"| {row['tokens']} | {row['n']} | {_fmt(row['forward_dt_ms']['p50'])} | "
            f"{_fmt(row['forward_dt_ms']['p90'])} | {_fmt(row['forward_dt_ms']['p95'])} | "
            f"{_fmt(row['forward_dt_ms']['max'])} | {_fmt(row['submit_interval_ms']['p50'])} | "
            f"{_fmt(row['pre_submit_ms']['p50'])} | {_fmt(row['post_submit_ms']['p50'])} | "
            f"{_fmt(row['process_dt_ms']['p50'])} | {_fmt(row['actual_ms']['p50'])} | "
            f"{_fmt(row['forward_minus_submit_median_ms'])} |")
    lines.append("")
    for layer in ("by_phase", "by_intermediate_final", "by_policy_group",
                  "by_repeat", "by_previous_phase", "by_inflight_count",
                  "by_all_gpu_complete", "by_context_bucket"):
        table_rows = [{"key": key, **metrics}
                      for key, metrics in result["aggregate"]["layers"][layer].items()]
        lines.extend(_metric_table(
            table_rows, layer, metrics=("forward_dt_ms", "submit_interval_ms",
                                         "pre_submit_ms", "post_submit_ms",
                                         "process_dt_ms", "actual_ms")))
    lines.extend(["## offline event bounds", "", result["event_bounds"]["definition"], "",
                  f"当前批次 lower 超过其完成观测的异常数：{result['event_bounds']['own_lower_exceeds_observation']}。", "",
                  "## Spearman 秩相关", "",
                  "| 范围 | 因变量 | 自变量 | n | rho | 备注 |",
                  "| --- | --- | --- | ---: | ---: | --- |"])
    for scope, outcomes in result["correlations"].items():
        for outcome, entries in outcomes.items():
            for entry in entries:
                lines.append(f"| {scope} | {outcome} | {entry['x']} | {entry['n']} | "
                             f"{_fmt(entry['rho'])} | {_fmt(entry['reason'])} |")
    lines.extend(["", "### 混杂提示", ""] +
                 [f"- {text}" for text in result["confounding"]])
    lines.extend(["", "## 目标 Token 延迟交付", "",
                  summary["definition"]["selected"] if summary["definition"] else "无", "",
                  "| run | group | policy | repeat | intervals | >50ms | selected |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: |"])
    for row in summary["by_run"]:
        lines.append(f"| {row['run']} | {row['group']} | {row['policy']} | {row['repeat_id']} | "
                     f"{row['intervals']} | {row['over_slo']} | {row['selected_count']} |")
    case_wrapper = result.get("case_844_845")
    if case_wrapper:
        case = case_wrapper["interval"]
        lines.extend(["", "## 844→845 Timeline", "", case_wrapper["note"], "",
                      f"同 UID 间隔：batch {case['previous_batch_seq']}→{case['current_batch_seq']}，"
                      f"{_fmt(case['interval_ms'])} ms；deadline 相对前一 token 为 50 ms。", "",
                      "| 事件 | batch | phase | tokens | 相对前一 token ms | forward ms | CUDA actual ms |",
                      "| --- | ---: | --- | ---: | ---: | ---: | ---: |"])
        for event in case_wrapper["timeline"]:
            lines.append(f"| {event['name']} | {event['batch_seq']} | {_fmt(event.get('phase'))} | "
                         f"{_fmt(event.get('tokens'))} | {_fmt(event['rel_ms'])} | "
                         f"{_fmt(event.get('forward_dt_ms'))} | {_fmt(event.get('actual_ms'))} |")
    lines.extend(["", "## 可复核性", "",
                  "完整分层、每批连接行、全部 target interval 和 event bounds 在 `p3_3_offline.json`；"
                  "输入 SHA256 与 JSON/Markdown 输出 SHA256 见 `manifest.json`；"
                  "`SHA256SUMS` 另含 manifest 自身。", ""])
    return "\n".join(lines)


def write_outputs(result: dict[str, Any], out: Path, root: Path) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    # Refuse the most dangerous invocation even if a caller creates aliases.
    if out.resolve() == root.resolve():
        raise ValueError("--out 不得等于输入根目录")
    json_path, md_path = out / "p3_3_offline.json", out / "p3_3_offline.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(result), encoding="utf-8")
    _, run_dirs = discover_runs(root)
    inputs = []
    for run_dir in run_dirs:
        for name in ("scheduler.jsonl", "run.json"):
            path = run_dir / name
            if path.is_file():
                inputs.append({"path": str(path.resolve()), "bytes": path.stat().st_size,
                               "sha256": sha256(path)})
    manifest_path = out / "manifest.json"
    result["manifest"] = {"path": str(manifest_path.resolve()),
                          "input_files": len(inputs), "output_files": 4}
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(result), encoding="utf-8")
    manifest = {
        "algorithm": "SHA256", "input_root": str(root.resolve()),
        "inputs": inputs,
        "outputs": [{"path": str(path.resolve()), "bytes": path.stat().st_size,
                     "sha256": sha256(path)} for path in (json_path, md_path)],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    # Self hash is kept beside (not recursively inside) the JSON manifest.
    (out / "SHA256SUMS").write_text(
        "\n".join(f"{sha256(path)}  {path.name}"
                  for path in (json_path, md_path, manifest_path)) + "\n",
        encoding="ascii")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="含 9 个 run 的根目录或其上级")
    parser.add_argument("--out", required=True, help="独立输出目录，禁止等于输入根目录")
    args = parser.parse_args(argv)
    root, out = Path(args.input).resolve(), Path(args.out).resolve()
    result = analyze(root)
    write_outputs(result, out, root)
    print(json.dumps({
        "runs": result["run_count"], "out": str(out),
        "bad_lines": result["read_summary"]["bad_lines"],
        "delivery": {key: result["delivery"][key] for key in (
            "intervals", "over_slo", "selected_count")},
        "b_intermediate": [{"tokens": row["tokens"], "n": row["n"],
                            "forward_p50_ms": row["forward_p50_ms"],
                            "cuda_actual_p50_ms": row["cuda_actual_p50_ms"]}
                           for row in result["b_intermediate_prefill"]],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
