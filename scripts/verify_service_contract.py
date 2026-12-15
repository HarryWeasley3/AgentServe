#!/usr/bin/env python3
"""Offline verifier for the experiment-service contract v0.1 samples.

Only the Python standard library is used.  The module never talks to the
AutoResearch control service, never starts a subprocess, never touches paths
outside the samples directory and never needs a temporary directory.  It
exports pure functions so the unit tests can tamper with in-memory copies of
the samples without writing files.

Exit codes for the CLI:
  0  every manifest entry and every case matches its expectation
  1  the samples were readable but at least one check failed
  2  the samples directory, manifest.json or a case file could not be parsed
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import posixpath
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAMPLES = ROOT / "docs" / "samples" / "service-contract"

TERMINAL_EVENT_KINDS = ("experiment_finished", "experiment_failed")
TERMINAL_EVENT_REQUIRED = ("experiment_id", "attempt", "manifest_ref")
TERMINAL_EVENT_JUDGEMENTS = (
    "execution_state",
    "artifact_integrity",
    "research_usability",
)
BOT_ESCALATION_CATEGORIES = ("defect", "new_requirement", "unrecoverable_anomaly")
MAX_TOKEN_STEP_DELTA = 1.0
EXPECTED_CONTROL_METHODS = (
    "ping",
    "status",
    "gpus",
    "queue",
    "experiment",
    "submit",
    "cancel",
    "retry",
    "pause",
    "resume",
    "directive",
    "events",
    "ack",
    "report",
    "budget",
)
CONTROL_METHOD_RESULT_FIELDS = {
    "ping": ("version", "pid", "uptime_s", "paused"),
    "status": (
        "paused",
        "servers",
        "gpus",
        "queue",
        "experiments",
        "projects",
        "cycle",
        "budget",
        "counts",
        "updated_at",
    ),
    "gpus": ("gpus", "servers", "summary", "sampled_at"),
    "queue": ("queued", "active", "recent", "counts", "paused"),
    # `experiment` returns a flat Experiment.to_dict() object plus these
    # observed execution fields; not a nested {"experiment": ...} wrapper.
    "experiment": (
        "id",
        "project",
        "state",
        "attempts",
        "display_state",
        "gpu_count",
        "leases",
        "run_status",
        "events",
    ),
    "submit": ("experiment", "deduplicated"),
    "cancel": ("experiment", "changed", "previous_state"),
    # Observed handlers.py returns `previous_state`; `changed` is rejected.
    "retry": ("experiment", "previous_state"),
    "pause": ("paused", "reason"),
    "resume": ("paused",),
    "directive": ("recorded", "directive"),
    "events": ("events", "count", "acked", "pending"),
    "ack": ("acknowledged", "pending"),
    "report": (
        "project",
        "generated_at",
        "improved",
        "regressed",
        "inconclusive",
        "counts",
        "cycles",
        "budget",
    ),
    "budget": (
        "daily_gpu_hour_budget",
        "gpu_hours_used",
        "gpu_hours_remaining",
        "enforced",
        "day",
    ),
}
FEEDBACK_REQUIRED_FIELDS = (
    "experiment_id",
    "attempt",
    "manifest_ref",
    "run_ref",
    "comparisons",
    "gate",
    "research_usability",
    "returned_to",
)
FEEDBACK_DIRECTIONS = ("lower_better", "higher_better")
FEEDBACK_TOLERANCE_MODES = ("absolute", "relative")
FEEDBACK_RESEARCH_USABILITY = ("usable", "not_usable", "inconclusive")
FEEDBACK_RETURNED_TO_PREFIX = "dsh:"
FEEDBACK_COMPARISON_VERDICTS = ("improved", "regressed", "inconclusive")
FEEDBACK_GATE_VERDICTS = ("accepted", "rejected", "inconclusive")


def canonical_json_bytes(obj) -> bytes:
    """Canonical JSON bytes used for embedded summary.json and case digests."""
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def canonical_jsonl_bytes(rows) -> bytes:
    """Canonical JSONL bytes: one canonical object per line, trailing newline."""
    return b"".join(canonical_json_bytes(row) + b"\n" for row in rows)


def _is_relative_local_path(value) -> bool:
    if not isinstance(value, str) or not value:
        return False
    if value.startswith(("/", "\\")):
        return False
    if re.match(r"^[A-Za-z]:", value):
        return False
    parts = value.replace("\\", "/").split("/")
    return ".." not in parts


def _is_number(value) -> bool:
    """True for finite int/float values, excluding bool."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_zero_count(value) -> bool:
    """True only for an explicit integer zero (not False or None)."""
    return isinstance(value, int) and not isinstance(value, bool) and value == 0


def _distribution_mean(value):
    """Scalar for a steps-delta distribution, matching the AutoResearch adapter."""
    if _is_number(value):
        return float(value)
    if isinstance(value, dict):
        for key in ("mean", "p50", "max", "min"):
            item = value.get(key)
            if _is_number(item):
                return float(item)
    return None


def _normalized_relative_path(value):
    if not _is_relative_local_path(value):
        return None
    normalized = posixpath.normpath(value.replace("\\", "/"))
    if not normalized or normalized == "." or normalized.startswith("../") or normalized == "..":
        return None
    return normalized


def _is_under_out_dir(rel_path, out_dir) -> bool:
    """Whether rel_path resolves inside out_dir using POSIX normalization."""
    if not isinstance(out_dir, str) or not out_dir:
        return False
    normalized_out = _normalized_relative_path(out_dir)
    normalized_rel = _normalized_relative_path(rel_path)
    if normalized_out is None or normalized_rel is None:
        return False
    return normalized_rel == normalized_out or normalized_rel.startswith(normalized_out + "/")


# ---------------------------------------------------------------------------
# Case evaluators.  Each returns the computed result that is compared with the
# case's `expected` object.  They implement contract v0.1 semantics, including
# the places where AutoResearch currently has gaps (G1-G9).
# ---------------------------------------------------------------------------


def evaluate_acceptance(case: dict) -> dict:
    inp = case.get("input")
    if not isinstance(inp, dict):
        inp = {}
    manifest = case.get("manifest")
    files = manifest.get("files", []) if isinstance(manifest, dict) else []
    if not isinstance(files, list):
        files = []
    experiment_id = inp.get("experiment_id")
    attempt = inp.get("attempt")
    out_dir = inp.get("out_dir", "")
    legacy = bool(inp.get("legacy_summary_only", False))

    reasons: set[str] = set()
    file_reasons: set[str] = set()
    usable_logs: set[tuple[str, str, str]] = set()
    usable_summary: dict | None = None

    run_ref = inp.get("run_ref")
    run_commit = None
    if not isinstance(run_ref, dict):
        reasons.add("run_ref_missing")
    else:
        candidate_commit = run_ref.get("commit")
        if not isinstance(candidate_commit, str) or not candidate_commit.strip():
            reasons.add("run_ref_commit_missing")
        else:
            run_commit = candidate_commit

    raw_expected = inp.get("expected")
    expected_pairs: list[tuple[str, str]] = []
    expected_valid = isinstance(raw_expected, list) and len(raw_expected) > 0
    if expected_valid:
        for pair in raw_expected:
            if not (
                isinstance(pair, (list, tuple))
                and len(pair) == 2
                and all(isinstance(item, str) and item for item in pair)
            ):
                expected_valid = False
                break
            expected_pairs.append((pair[0], pair[1]))
    if not expected_valid:
        reasons.add("expected_invalid")
        expected_pairs = []

    for entry in files:
        if not isinstance(entry, dict):
            continue
        rel_path = entry.get("relative_path")
        if not entry.get("present", True):
            continue

        path_ok = _is_relative_local_path(rel_path)
        if not path_ok:
            file_reasons.add(f"non_relative_path:{rel_path}")
            reasons.add(f"non_relative_path:{rel_path}")

        encoding = entry.get("encoding")
        content = entry.get("content")
        if encoding == "json":
            data = canonical_json_bytes(content)
        elif encoding == "jsonl":
            data = canonical_jsonl_bytes(content) if isinstance(content, list) else b""
        else:
            data = b""
            file_reasons.add(f"unknown_encoding:{encoding}")
        if path_ok:
            if data and len(data) != entry.get("bytes"):
                file_reasons.add(f"digest_mismatch:{rel_path}")
            if hashlib.sha256(data).hexdigest() != entry.get("sha256"):
                file_reasons.add(f"digest_mismatch:{rel_path}")
            if len(data) == 0:
                file_reasons.add(f"empty_file:{rel_path}")
            if not _is_under_out_dir(rel_path, out_dir):
                file_reasons.add(f"outside_out_dir:{rel_path}")
            owner = entry.get("owner") or {}
            if (
                not isinstance(owner, dict)
                or owner.get("experiment_id") != experiment_id
                or owner.get("attempt") != attempt
            ):
                file_reasons.add(f"ownership_conflict:{rel_path}")

            if not any(r.endswith(f":{rel_path}") for r in file_reasons):
                profile = entry.get("profile")
                scenario = entry.get("scenario")
                file_type = entry.get("file_type")
                if file_type in ("client_log", "scheduler_log"):
                    usable_logs.add((profile, scenario, file_type))
                if entry.get("file_type") == "summary" and isinstance(content, dict):
                    usable_summary = content

    reasons |= file_reasons

    profiles: list[str] = []
    scenarios_by_profile: dict[str, list[str]] = {}
    for profile, scenario in expected_pairs:
        if profile not in profiles:
            profiles.append(profile)
        scenarios_by_profile.setdefault(profile, [])
        if scenario not in scenarios_by_profile[profile]:
            scenarios_by_profile[profile].append(scenario)

    summary_profiles = set()
    summary_scenarios: dict[str, set[str]] = {}
    if usable_summary is not None:
        summary_profiles = set(usable_summary.get("profiles") or {})
        for name, block in (usable_summary.get("scenarios") or {}).items():
            if isinstance(block, dict):
                summary_scenarios[name] = set(block)
    missing: set[str] = set()
    for profile in profiles:
        if profile not in summary_profiles:
            missing.add(f"profile:{profile}")
            continue
        for scenario in scenarios_by_profile[profile]:
            if scenario not in summary_scenarios.get(profile, set()):
                missing.add(f"scenario:{profile}:{scenario}")
            for file_type in ("client_log", "scheduler_log"):
                if (profile, scenario, file_type) not in usable_logs:
                    missing.add(f"{file_type}:{profile}:{scenario}")

    # Semantic gate checks only run against a usable summary, so a tampered,
    # missing or foreign-owned summary reports its integrity problem instead of
    # cascading into dozens of secondary gate failures.
    if usable_summary is not None:
        if run_commit is not None and usable_summary.get("commit") != run_commit:
            reasons.add("commit_mismatch")
        profile_blocks = usable_summary.get("profiles")
        if not isinstance(profile_blocks, dict):
            profile_blocks = {}
        top_scenarios = usable_summary.get("scenarios")
        if not isinstance(top_scenarios, dict):
            top_scenarios = {}
        for profile in profiles:
            pblock = profile_blocks.get(profile)
            if not isinstance(pblock, dict):
                continue
            server = pblock.get("server")
            server = server if isinstance(server, dict) else {}
            if server.get("bench_ok") is not True:
                reasons.add(f"bench_ok:{profile}")
            cleanup = server.get("cleanup")
            if not isinstance(cleanup, dict):
                cleanup = pblock.get("cleanup")
            if not isinstance(cleanup, dict):
                reasons.add(f"cleanup_released:{profile}")
                reasons.add(f"process_group_stopped:{profile}")
            else:
                if cleanup.get("released") is not True:
                    reasons.add(f"cleanup_released:{profile}")
                if cleanup.get("process_group_stopped") is not True:
                    reasons.add(f"process_group_stopped:{profile}")
            if "boot" in pblock:
                boot = pblock.get("boot")
                if not isinstance(boot, dict) or boot.get("ok") is not True:
                    reasons.add(f"boot_ok:{profile}")
            for scenario in scenarios_by_profile.get(profile, []):
                block = None
                top = top_scenarios.get(profile)
                if isinstance(top, dict) and isinstance(top.get(scenario), dict):
                    block = top[scenario]
                else:
                    nested = pblock.get("scenarios")
                    if isinstance(nested, dict) and isinstance(nested.get(scenario), dict):
                        block = nested[scenario]
                if block is None:
                    continue
                client = block.get("client")
                client = client if isinstance(client, dict) else {}
                bench = block.get("bench")
                bench = bench if isinstance(bench, dict) else {}
                errors = client.get("errors")
                bench_errors = bench.get("errors")
                if not _is_zero_count(errors) or (
                    "errors" in bench and not _is_zero_count(bench_errors)
                ):
                    reasons.add(f"scenario_errors:{profile}:{scenario}")
                if "ok" in bench and bench.get("ok") is not True:
                    reasons.add(f"scenario_bench_ok:{profile}:{scenario}")
                client_mean = _distribution_mean(client.get("steps_delta"))
                engine = block.get("engine")
                engine_dist = None
                if isinstance(engine, dict):
                    engine_dist = engine.get(
                        "steps_delta", engine.get("token_step_delta")
                    )
                engine_mean = _distribution_mean(engine_dist)
                evidence = client_mean is not None or engine_mean is not None
                within = all(
                    mean is None or abs(mean) <= MAX_TOKEN_STEP_DELTA
                    for mean in (client_mean, engine_mean)
                )
                if not evidence or not within:
                    reasons.add(f"token_step_within_1:{profile}:{scenario}")

    execution = inp.get("execution") or {}
    if not isinstance(execution, dict):
        execution = {}
    state = execution.get("state")
    state_ok = state == "succeeded" and execution.get("exit_code") == 0
    if not state_ok:
        reasons.add(f"execution_state:{state}")

    log_only_missing = bool(missing) and all(
        r.startswith("client_log:")
        or r.startswith("scheduler_log:")
        or r.startswith("scenario:")
        for r in missing
    )
    if legacy and not file_reasons and state_ok and log_only_missing:
        verdict = "summary_only"
        reasons |= missing | {"summary_only"}
    elif not reasons and not missing:
        verdict = "pass"
    else:
        verdict = "fail"
        reasons |= missing

    return {
        "verdict": verdict,
        "accepted": verdict == "pass",
        "reasons": sorted(reasons),
        "missing": sorted(missing),
    }


def evaluate_idempotency(case: dict) -> dict:
    requests = case["input"]["requests"]
    by_key: dict[tuple, dict] = {}
    next_id = 0
    results = []
    for req in requests:
        params = req.get("params") or {}
        key = req.get("idempotency_key") or params.get("idempotency_key")
        scope = (params.get("project"), key)
        if scope in by_key:
            first_params, experiment_id = by_key[scope]
            if first_params == params:
                results.append(
                    {
                        "request_id": req["request_id"],
                        "outcome": "deduplicated",
                        "experiment_id": experiment_id,
                        "deduplicated": True,
                    }
                )
            else:
                diff = sorted(
                    k
                    for k in set(first_params) | set(params)
                    if first_params.get(k) != params.get(k)
                )
                results.append(
                    {
                        "request_id": req["request_id"],
                        "outcome": "rejected",
                        "code": "conflict",
                        "reason": "idempotency_key_conflict",
                        "conflict_fields": diff,
                    }
                )
        else:
            next_id += 1
            experiment_id = f"X{next_id}"
            by_key[scope] = (dict(params), experiment_id)
            results.append(
                {
                    "request_id": req["request_id"],
                    "outcome": "created",
                    "experiment_id": experiment_id,
                    "state": "queued",
                }
            )
    return {"results": results, "experiment_count": len(by_key)}


def evaluate_worktree(case: dict) -> dict:
    results = []
    for req in case["input"]["requests"]:
        params = req.get("params") or {}
        environment = req.get("environment") or {}
        worktree = params.get("worktree", True)
        issues: list[str] = []
        changes = params.get("candidate_changes")
        if changes:
            if not worktree:
                issues.append("candidate_changes_requires_worktree")
            for item in changes:
                item = item or {}
                path = item.get("path")
                if not _is_relative_local_path(path):
                    issues.append(f"path_escape:{path}")
                if "content" not in item:
                    issues.append(f"missing_content:{path}")
        if issues:
            results.append(
                {
                    "request_id": req["request_id"],
                    "outcome": "rejected",
                    "code": "bad_args",
                    "issues": issues,
                }
            )
            continue
        if worktree:
            if not environment.get("worktree_creation_ok", True):
                results.append(
                    {
                        "request_id": req["request_id"],
                        "outcome": "rejected",
                        "code": "conflict",
                        "reason": "worktree_create_failed",
                        "fallback": False,
                    }
                )
                continue
            results.append(
                {
                    "request_id": req["request_id"],
                    "outcome": "created",
                    "worktree_created": True,
                    "isolation": "worktree",
                }
            )
        else:
            results.append(
                {
                    "request_id": req["request_id"],
                    "outcome": "created",
                    "worktree_created": False,
                    "isolation": "none_explicit",
                }
            )
    return {"results": results}


def evaluate_precheck(case: dict) -> dict:
    results = []
    for req in case["input"]["requests"]:
        params = req.get("params") or {}
        checks = req.get("checks") or {}
        missing: list[str] = []

        auth = checks.get("authorization") or {}
        if not (
            auth.get("granted") is True
            and auth.get("expired") is False
            and auth.get("project") == params.get("project")
        ):
            missing.append("authorization")

        version = checks.get("version_binding") or {}
        if version.get("immutable") is not True or not version.get("ref"):
            missing.append("version")

        snapshot = checks.get("snapshot") or {}
        if snapshot.get("valid") is not True or not snapshot.get("ref"):
            missing.append("snapshot")

        budget = checks.get("budget") or {}
        if not (
            budget.get("bound") is True
            and isinstance(budget.get("limit_seconds"), (int, float))
            and isinstance(budget.get("used_seconds"), (int, float))
            and budget.get("used_seconds") < budget.get("limit_seconds")
        ):
            missing.append("budget")

        lease = checks.get("lease") or {}
        if not (
            lease.get("active") is True
            and lease.get("experiment_id") == params.get("experiment_id")
            and lease.get("attempt") == params.get("attempt")
        ):
            missing.append("lease")

        if missing:
            results.append(
                {
                    "request_id": req["request_id"],
                    "decision": "rejected",
                    "code": "precheck_failed",
                    "started": False,
                    "missing_checks": missing,
                }
            )
        else:
            results.append(
                {
                    "request_id": req["request_id"],
                    "decision": "accepted",
                    "code": "ok",
                    "started": True,
                    "missing_checks": [],
                }
            )
    return {"results": results}


def evaluate_lease_race(case: dict) -> dict:
    server = case["input"]["server"]
    active: set[tuple[str, int]] = set()
    acquired: list[str] = []
    rejected: list[dict] = []
    attempts_recorded: list[dict] = []
    for req in case["input"]["requests"]:
        slot = (server, req["gpu_index"])
        if slot in active:
            rejected.append({"request_id": req["request_id"], "code": "conflict"})
            continue
        active.add(slot)
        acquired.append(req["request_id"])
        attempts_recorded.append(
            {"experiment_id": req["experiment_id"], "attempt": req["attempt"]}
        )
    return {
        "acquired": acquired,
        "rejected": rejected,
        "attempts_recorded": attempts_recorded,
    }


def _evaluate_termination(backend: dict, attempt: int) -> tuple[bool, str]:
    terminate = backend.get("terminate") or {}
    status = backend.get("status") or {}
    if not status.get("present"):
        if terminate.get("success") is True:
            return True, "confirmed"
        return False, "terminate_not_confirmed"
    if status.get("attempt") != attempt:
        return False, "attempt_mismatch"
    if status.get("state") == "finished":
        return True, "confirmed"
    return False, "terminate_not_confirmed"


def evaluate_termination(case: dict) -> dict:
    inp = case["input"]
    attempt = inp["attempt"]
    ticks_out = []
    state = "cancelling"
    lease_state = "active"
    pending = True
    for tick in inp["ticks"]:
        confirmed, reason = _evaluate_termination(tick.get("backend") or {}, attempt)
        if confirmed:
            state = "cancelled"
            lease_state = "released"
            pending = False
        else:
            state = "cancelling"
            lease_state = "active"
            pending = True
        ticks_out.append(
            {
                "tick": tick["tick"],
                "confirmed": confirmed,
                "reason": reason,
                "experiment_state": state,
                "lease_state": lease_state,
                "termination_pending": pending,
            }
        )
    return {
        "ticks": ticks_out,
        "final": {
            "experiment_state": state,
            "lease_state": lease_state,
            "termination_pending": pending,
            "artifacts_retained": True,
        },
    }


def evaluate_late_writeback(case: dict) -> dict:
    inp = case["input"]
    current_attempt = inp["current_attempt"]
    state = inp["initial_state"]
    results = []
    accepted: list[str] = []
    rejected: list[str] = []
    for wb in inp["writebacks"]:
        if wb["experiment_id"] != inp["experiment_id"] or wb["attempt"] != current_attempt:
            rejected.append(wb["writeback_id"])
            results.append(
                {
                    "writeback_id": wb["writeback_id"],
                    "outcome": "rejected",
                    "code": "attempt_mismatch",
                    "state": state,
                    "attempt": current_attempt,
                }
            )
        else:
            state = wb["state"]
            accepted.append(wb["writeback_id"])
            results.append(
                {
                    "writeback_id": wb["writeback_id"],
                    "outcome": "accepted",
                    "state": state,
                    "attempt": current_attempt,
                }
            )
    return {
        "results": results,
        "final_state": state,
        "final_attempt": current_attempt,
        "accepted": accepted,
        "rejected": rejected,
    }


def evaluate_events(case: dict) -> dict:
    stored: list[dict] = []
    by_id: dict[str, dict] = {}
    deduped_ids: list[str] = []
    rejected: list[dict] = []
    for event in case["input"]["publish"]:
        event_id = event["event_id"]
        kind = event["kind"]
        payload = event.get("payload") or {}
        if event_id in by_id:
            deduped_ids.append(event_id)
            continue
        if kind in TERMINAL_EVENT_KINDS:
            missing = [f for f in TERMINAL_EVENT_REQUIRED if not payload.get(f)]
            if missing:
                rejected.append(
                    {"event_id": event_id, "code": "bad_event", "missing_fields": missing}
                )
                continue
        record = {
            "event_id": event_id,
            "kind": kind,
            "payload": dict(payload),
            "delivered": False,
            "acked": False,
        }
        stored.append(record)
        by_id[event_id] = record

    results = []
    for op in case["input"]["ops"]:
        name = op["op"]
        if name == "pull":
            limit = op.get("limit", 20)
            pending_records = [r for r in stored if not r["acked"]]
            # Unacknowledged events are redelivered even if a prior pull already
            # stamped delivered_at; only ack removes them from the pending set.
            chosen = pending_records[:limit]
            for r in chosen:
                r["delivered"] = True
            acked_now = 0
            if op.get("ack", False):
                for r in chosen:
                    if not r["acked"]:
                        r["acked"] = True
                        acked_now += 1
            results.append(
                {
                    "op": "pull",
                    "delivered_ids": [r["event_id"] for r in chosen],
                    "acked": acked_now,
                    "pending": sum(1 for r in stored if not r["acked"]),
                }
            )
        elif name == "ack":
            ids = op.get("event_ids")
            if ids is None:
                ids = op.get("ids") or []
            acked_now = 0
            for event_id in ids:
                r = by_id.get(event_id)
                if r is not None and not r["acked"]:
                    r["acked"] = True
                    acked_now += 1
            results.append(
                {
                    "op": "ack",
                    "acked": acked_now,
                    "pending": sum(1 for r in stored if not r["acked"]),
                }
            )
        elif name == "query":
            event_id = op["event_id"]
            r = by_id.get(event_id)
            if r is None:
                results.append(
                    {"op": "query", "event_id": event_id, "found": False, "status": "not_found"}
                )
            else:
                status = "acked" if r["acked"] else ("delivered" if r["delivered"] else "pending")
                results.append(
                    {"op": "query", "event_id": event_id, "found": True, "status": status}
                )
    return {
        "stored_count": len(stored),
        "deduped_ids": deduped_ids,
        "rejected": rejected,
        "results": results,
    }


def evaluate_cancel_retry(case: dict) -> dict:
    inp = case["input"]
    experiment_id = inp["experiment_id"]
    max_retries = inp["max_retries"]
    state = "queued"
    attempt = 0
    retries_used = 0
    lease_state = "none"
    termination_pending = False
    cancellation_requested = False
    results = []

    for op in inp["ops"]:
        name = op["op"]
        if name == "cancel":
            if state == "queued":
                state = "cancelled"
                results.append(
                    {
                        "op": "cancel",
                        "changed": True,
                        "cancellation_requested": False,
                        "state": state,
                        "started": False,
                    }
                )
            elif state in ("running", "leased", "launching"):
                cancellation_requested = True
                state = "cancelling"
                results.append(
                    {
                        "op": "cancel",
                        "changed": True,
                        "cancellation_requested": True,
                        "state": state,
                        "started": False,
                    }
                )
            else:
                results.append(
                    {
                        "op": "cancel",
                        "changed": False,
                        "cancellation_requested": cancellation_requested,
                        "state": state,
                        "started": False,
                    }
                )
        elif name == "retry":
            if state not in ("succeeded", "failed", "timeout", "cancelled", "unknown"):
                results.append(
                    {"op": "retry", "outcome": "rejected", "code": "conflict", "state": state}
                )
            elif retries_used >= max_retries:
                results.append(
                    {
                        "op": "retry",
                        "outcome": "rejected",
                        "code": "attempts_exhausted",
                        "attempt": attempt,
                        "retries_used": retries_used,
                        "state": state,
                    }
                )
            else:
                retries_used += 1
                state = "queued"
                results.append(
                    {
                        "op": "retry",
                        "outcome": "queued",
                        "attempt": attempt,
                        "retries_used": retries_used,
                        "state": state,
                    }
                )
        elif name == "launch":
            attempt += 1
            state = "running"
            lease_state = "active"
            results.append(
                {
                    "op": "launch",
                    "attempt": attempt,
                    "state": state,
                    "run_dir": f"results/dsh-autoresearch/{experiment_id}-a{attempt}",
                    "lease_state": lease_state,
                }
            )
        elif name == "finish":
            state = op["state"]
            lease_state = "released"
            results.append(
                {
                    "op": "finish",
                    "attempt": attempt,
                    "state": state,
                    "lease_state": lease_state,
                }
            )
        elif name == "tick":
            confirmed, reason = _evaluate_termination(op.get("backend") or {}, attempt)
            if confirmed:
                state = "cancelled"
                lease_state = "released"
                termination_pending = False
                cancellation_requested = False
            else:
                state = "cancelling"
                lease_state = "active"
                termination_pending = True
            results.append(
                {
                    "op": "tick",
                    "confirmed": confirmed,
                    "reason": reason,
                    "state": state,
                    "lease_state": lease_state,
                    "termination_pending": termination_pending,
                }
            )
    return {
        "results": results,
        "final": {
            "state": state,
            "attempt": attempt,
            "retries_used": retries_used,
            "lease_state": lease_state,
            "termination_pending": termination_pending,
            "artifacts_retained": True,
        },
    }


def evaluate_budget(case: dict) -> dict:
    results = []
    for exp in case["input"]["experiments"]:
        used = sum(exp.get("attempt_gpu_seconds") or [])
        projected = used + exp.get("requested_next_seconds", 0)
        reasons = []
        if exp.get("retries_used", 0) >= exp.get("max_retries", 0):
            reasons.append("attempts_exhausted")
        if projected > exp.get("budget_seconds", 0):
            reasons.append("budget_exhausted")
        if reasons:
            results.append(
                {
                    "experiment_id": exp["experiment_id"],
                    "outcome": "rejected",
                    "code": reasons[0],
                    "reasons": reasons,
                    "used_seconds": used,
                    "projected_seconds": projected,
                    "remaining_after_seconds": None,
                }
            )
        else:
            results.append(
                {
                    "experiment_id": exp["experiment_id"],
                    "outcome": "accepted",
                    "code": "ok",
                    "reasons": [],
                    "used_seconds": used,
                    "projected_seconds": projected,
                    "remaining_after_seconds": exp["budget_seconds"] - projected,
                }
            )
    return {"results": results}


def evaluate_escalation(case: dict) -> dict:
    routes = {}
    for event in case["input"]["events"]:
        category = event.get("category")
        routes[event["event_id"]] = (
            "bot" if category in BOT_ESCALATION_CATEGORIES else "software_api"
        )
    return {"routes": routes}


def evaluate_control(case: dict) -> dict:
    """Validate DSH -> service control-method responses against handlers.py."""
    inp = case.get("input")
    inp = inp if isinstance(inp, dict) else {}
    calls = inp.get("calls")
    calls = calls if isinstance(calls, list) else []
    methods = [
        call.get("method") for call in calls if isinstance(call, dict)
    ]
    named_methods = [method for method in methods if isinstance(method, str)]
    coverage_missing = sorted(set(EXPECTED_CONTROL_METHODS) - set(named_methods))
    coverage_extra = sorted(
        {method for method in named_methods if method not in EXPECTED_CONTROL_METHODS}
    )
    results = []
    drifted: list[str] = []
    for call in calls:
        if not isinstance(call, dict):
            results.append(
                {
                    "method": None,
                    "status": "bad_call",
                    "missing_required_fields": [],
                    "forbidden_present": [],
                    "doc_fields_not_in_result": [],
                    "result_required_fields_not_in_doc": [],
                    "drift_detected": False,
                }
            )
            continue
        method = call.get("method")
        response = call.get("response")
        response = response if isinstance(response, dict) else {}
        ok = response.get("ok")
        result = response.get("result")
        entry = {
            "method": method,
            "status": "ok" if ok is True else "error",
            "missing_required_fields": [],
            "forbidden_present": [],
            "doc_fields_not_in_result": [],
            "result_required_fields_not_in_doc": [],
            "drift_detected": False,
        }
        if ok is not True:
            entry["code"] = response.get("code") or response.get("error")
            results.append(entry)
            continue
        if not isinstance(result, dict):
            entry["status"] = "result_not_object"
            entry["missing_required_fields"] = sorted(
                CONTROL_METHOD_RESULT_FIELDS.get(method, ())
            )
            results.append(entry)
            continue
        required = CONTROL_METHOD_RESULT_FIELDS.get(method, ())
        entry["missing_required_fields"] = sorted(
            field for field in required if field not in result
        )
        forbidden_fields = call.get("forbidden_result_fields")
        if not isinstance(forbidden_fields, list):
            forbidden_fields = []
        entry["forbidden_present"] = sorted(
            field for field in forbidden_fields if field in result
        )
        doc_fields = call.get("contracts_doc_fields")
        if isinstance(doc_fields, list):
            doc_set = set(doc_fields)
            entry["doc_fields_not_in_result"] = sorted(
                field for field in doc_fields if field not in result
            )
            entry["result_required_fields_not_in_doc"] = sorted(
                field for field in required if field not in doc_set
            )
            entry["drift_detected"] = bool(
                entry["doc_fields_not_in_result"]
                or entry["result_required_fields_not_in_doc"]
            )
            if entry["drift_detected"] and isinstance(method, str):
                drifted.append(method)
        results.append(entry)
    return {
        "direction": "dsh_to_service",
        "method_count": len(named_methods),
        "coverage_missing": coverage_missing,
        "coverage_extra": coverage_extra,
        "drifted_methods": sorted(set(drifted)),
        "results": results,
    }


def _feedback_comparison(metric, comparison, errors: list[str]) -> dict:
    """Validate one feedback comparison, returning computed values and errors."""
    comp = comparison if isinstance(comparison, dict) else {}
    comp_errors = errors if not isinstance(comparison, dict) else []
    if not isinstance(comparison, dict):
        comp_errors.append(f"comparison_not_object:{metric}")
    if comp.get("metric") != metric:
        comp_errors.append(f"metric_key_mismatch:{metric}")
    baseline = comp.get("baseline")
    candidate = comp.get("candidate")
    numbers_ok = _is_number(baseline) and _is_number(candidate)
    delta = None
    ratio = None
    if numbers_ok:
        delta = round(float(candidate) - float(baseline), 6)
        if float(baseline) != 0.0:
            ratio = round(float(candidate) / float(baseline), 6)
    else:
        comp_errors.append(f"numeric_invalid:{metric}")

    direction = comp.get("direction")
    direction_ok = direction in FEEDBACK_DIRECTIONS
    if not direction_ok:
        comp_errors.append(f"direction_invalid:{metric}")

    tolerance = comp.get("tolerance")
    tolerance = tolerance if isinstance(tolerance, dict) else {}
    tolerance_mode = tolerance.get("mode")
    tolerance_value = tolerance.get("value")
    tolerance_ok = (
        tolerance_mode in FEEDBACK_TOLERANCE_MODES
        and _is_number(tolerance_value)
        and float(tolerance_value) >= 0.0
    )
    if tolerance_mode not in FEEDBACK_TOLERANCE_MODES:
        comp_errors.append(f"tolerance_mode_invalid:{metric}")
    if not _is_number(tolerance_value) or (
        _is_number(tolerance_value) and float(tolerance_value) < 0.0
    ):
        comp_errors.append(f"tolerance_value_invalid:{metric}")

    computed_verdict = None
    if numbers_ok and direction_ok and tolerance_ok and delta is not None:
        band = (
            float(tolerance_value)
            if tolerance_mode == "absolute"
            else abs(float(baseline)) * float(tolerance_value)
        )
        if abs(delta) <= band:
            computed_verdict = "inconclusive"
        elif (direction == "lower_better" and delta < 0) or (
            direction == "higher_better" and delta > 0
        ):
            computed_verdict = "improved"
        else:
            computed_verdict = "regressed"

    stated_delta = comp.get("delta")
    if numbers_ok:
        if not _is_number(stated_delta) or round(float(stated_delta), 6) != delta:
            comp_errors.append(f"delta_mismatch:{metric}")
    stated_ratio = comp.get("ratio")
    if numbers_ok and ratio is not None:
        if not _is_number(stated_ratio) or round(float(stated_ratio), 6) != ratio:
            comp_errors.append(f"ratio_mismatch:{metric}")
    elif numbers_ok and ratio is None:
        if stated_ratio is not None:
            comp_errors.append(f"ratio_mismatch:{metric}")

    gate = comp.get("gate")
    gate = gate if isinstance(gate, dict) else {}
    if not isinstance(comp.get("gate"), dict):
        comp_errors.append(f"comparison_gate_missing:{metric}")
    elif computed_verdict is not None:
        if gate.get("verdict") != computed_verdict:
            comp_errors.append(f"comparison_gate_verdict_mismatch:{metric}")
        if gate.get("passed") is not (computed_verdict == "improved"):
            comp_errors.append(f"comparison_gate_passed_mismatch:{metric}")

    return {
        "metric": metric,
        "computed_delta": delta,
        "computed_ratio": ratio,
        "computed_verdict": computed_verdict,
        "errors": sorted(comp_errors),
    }


def evaluate_feedback(case: dict) -> dict:
    """Validate service -> DSH feedback entries and their comparison math."""
    inp = case.get("input")
    inp = inp if isinstance(inp, dict) else {}
    entries = inp.get("feedback")
    entries = entries if isinstance(entries, list) else []
    results = []
    valid_count = 0
    invalid_count = 0
    for item in entries:
        fb = item if isinstance(item, dict) else {}
        errors: list[str] = []
        missing_fields = sorted(
            field for field in FEEDBACK_REQUIRED_FIELDS if field not in fb
        )
        for field in missing_fields:
            errors.append(f"missing_field:{field}")

        returned_to = fb.get("returned_to")
        returned_to_ok = (
            isinstance(returned_to, str)
            and returned_to.startswith(FEEDBACK_RETURNED_TO_PREFIX)
            and len(returned_to) > len(FEEDBACK_RETURNED_TO_PREFIX)
        )
        if "returned_to" in fb and not returned_to_ok:
            errors.append("returned_to_prefix")

        usability = fb.get("research_usability")
        usability_ok = usability in FEEDBACK_RESEARCH_USABILITY
        if "research_usability" in fb and not usability_ok:
            errors.append("research_usability_invalid")

        experiment_id = fb.get("experiment_id")
        attempt = fb.get("attempt")
        if "experiment_id" in fb and (
            not isinstance(experiment_id, str) or not experiment_id.strip()
        ):
            errors.append("experiment_id_invalid")
        if "attempt" in fb and (
            not isinstance(attempt, int)
            or isinstance(attempt, bool)
            or attempt < 1
        ):
            errors.append("attempt_invalid")
        manifest_ref = fb.get("manifest_ref")
        if "manifest_ref" in fb and (
            not isinstance(manifest_ref, str) or not manifest_ref.strip()
        ):
            errors.append("manifest_ref_invalid")
        run_ref = fb.get("run_ref")
        run_ref_ok = (
            isinstance(run_ref, dict)
            and isinstance(run_ref.get("commit"), str)
            and bool(run_ref["commit"].strip())
            and isinstance(run_ref.get("worktree_dirty"), bool)
            and isinstance(run_ref.get("diff_sha256"), str)
            and bool(run_ref["diff_sha256"])
            and isinstance(run_ref.get("snapshot_sha256"), str)
            and bool(run_ref["snapshot_sha256"])
        )
        if "run_ref" in fb and not run_ref_ok:
            errors.append("run_ref_invalid")

        comparisons = fb.get("comparisons")
        comparison_results = []
        if "comparisons" in fb and not isinstance(comparisons, dict):
            errors.append("comparisons_invalid")
            comparisons = {}
        elif isinstance(comparisons, dict) and not comparisons:
            errors.append("comparisons_invalid")
        if isinstance(comparisons, dict):
            for metric in sorted(comparisons):
                comparison_errors: list[str] = []
                result = _feedback_comparison(
                    metric, comparisons[metric], comparison_errors
                )
                comparison_results.append(result)
                errors.extend(result["errors"])

        computed_verdicts = [
            result["computed_verdict"]
            for result in comparison_results
            if result["computed_verdict"] is not None
        ]
        failed_metrics = sorted(
            result["metric"]
            for result in comparison_results
            if result["computed_verdict"] == "regressed"
        )
        all_comparable = len(computed_verdicts) == len(comparison_results)
        if not comparison_results or not all_comparable:
            computed_gate = {
                "verdict": "invalid",
                "passed": False,
                "failed_metrics": failed_metrics,
            }
        elif failed_metrics:
            computed_gate = {
                "verdict": "rejected",
                "passed": False,
                "failed_metrics": failed_metrics,
            }
        elif any(verdict == "improved" for verdict in computed_verdicts):
            computed_gate = {
                "verdict": "accepted",
                "passed": True,
                "failed_metrics": [],
            }
        else:
            computed_gate = {
                "verdict": "inconclusive",
                "passed": False,
                "failed_metrics": [],
            }

        stated_gate = fb.get("gate")
        if "gate" in fb and not isinstance(stated_gate, dict):
            errors.append("gate_invalid")
        elif isinstance(stated_gate, dict):
            if stated_gate.get("verdict") not in FEEDBACK_GATE_VERDICTS:
                errors.append("gate_invalid")
            elif stated_gate.get("verdict") != computed_gate["verdict"]:
                errors.append("gate_verdict_mismatch")
            if stated_gate.get("passed") is not computed_gate["passed"]:
                errors.append("gate_passed_mismatch")
            failed_stated = stated_gate.get("failed_metrics")
            if (
                not isinstance(failed_stated, list)
                or failed_stated != computed_gate["failed_metrics"]
            ):
                errors.append("gate_failed_metrics_mismatch")

        if usability in FEEDBACK_RESEARCH_USABILITY:
            if usability == "usable" and computed_gate["passed"] is not True:
                errors.append("usability_gate_mismatch")
            elif usability == "not_usable" and computed_gate["passed"] is not False:
                errors.append("usability_gate_mismatch")
            elif (
                usability == "inconclusive"
                and computed_gate["verdict"] != "inconclusive"
            ):
                errors.append("usability_gate_mismatch")

        outcome = "valid" if not errors else "invalid"
        if errors:
            invalid_count += 1
        else:
            valid_count += 1
        results.append(
            {
                "experiment_id": experiment_id,
                "attempt": attempt,
                "missing_fields": missing_fields,
                "returned_to_ok": returned_to_ok,
                "research_usability": usability,
                "research_usability_ok": usability_ok,
                "computed_gate": computed_gate,
                "comparison_results": comparison_results,
                "errors": sorted(errors),
                "outcome": outcome,
            }
        )
    return {
        "direction": "service_to_dsh",
        "feedback_count": len(entries),
        "valid_count": valid_count,
        "invalid_count": invalid_count,
        "results": results,
    }


EVALUATORS = {
    "acceptance": evaluate_acceptance,
    "idempotency": evaluate_idempotency,
    "worktree": evaluate_worktree,
    "precheck": evaluate_precheck,
    "lease_race": evaluate_lease_race,
    "termination": evaluate_termination,
    "late_writeback": evaluate_late_writeback,
    "events": evaluate_events,
    "cancel_retry": evaluate_cancel_retry,
    "budget": evaluate_budget,
    "escalation": evaluate_escalation,
    "control": evaluate_control,
    "feedback": evaluate_feedback,
}


# ---------------------------------------------------------------------------
# Structural validation.

CASE_REQUIRED = ("case_id", "title", "kind", "source", "input", "manifest", "expected")


def _validate_acceptance_manifest(case: dict) -> list[str]:
    errors: list[str] = []
    files = case.get("manifest", {}).get("files")
    if not isinstance(files, list):
        return ["manifest.files must be a list"]
    for i, entry in enumerate(files):
        where = f"manifest.files[{i}]"
        if not isinstance(entry, dict):
            errors.append(f"{where} must be an object")
            continue
        for key in ("profile", "scenario", "scope", "file_type", "relative_path", "present"):
            if key not in entry:
                errors.append(f"{where} missing {key}")
        if not entry.get("present", True):
            if not isinstance(entry.get("missing_reason"), str) or not entry.get("missing_reason"):
                errors.append(f"{where} missing missing_reason")
            continue
        for key in ("owner", "encoding", "bytes", "sha256", "content"):
            if key not in entry:
                errors.append(f"{where} missing {key}")
        owner = entry.get("owner")
        if not isinstance(owner, dict) or "experiment_id" not in owner or "attempt" not in owner:
            errors.append(f"{where}.owner must have experiment_id and attempt")
        if entry.get("encoding") not in ("json", "jsonl"):
            errors.append(f"{where}.encoding must be json or jsonl")
        if entry.get("encoding") == "jsonl" and not isinstance(entry.get("content"), list):
            errors.append(f"{where}.content must be a list for jsonl")
        if not isinstance(entry.get("bytes"), int):
            errors.append(f"{where}.bytes must be an int")
        sha = entry.get("sha256")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            errors.append(f"{where}.sha256 must be 64 lowercase hex")
    return errors


def _validate_events_case(case: dict) -> list[str]:
    errors: list[str] = []
    inp = case.get("input")
    publish = inp.get("publish", []) if isinstance(inp, dict) else []
    if not isinstance(publish, list):
        return ["input.publish must be a list"]
    for event in publish:
        if not isinstance(event, dict):
            errors.append("event must be an object")
            continue
        if event.get("kind") in TERMINAL_EVENT_KINDS:
            payload = event.get("payload") or {}
            if not isinstance(payload, dict):
                errors.append("event payload must be an object")
                continue
            if all(payload.get(f) for f in TERMINAL_EVENT_REQUIRED):
                for field in TERMINAL_EVENT_JUDGEMENTS:
                    if not payload.get(field):
                        errors.append(
                            f"terminal event {event.get('event_id')} missing {field}"
                        )
    return errors


def _validate_control_case(case: dict) -> list[str]:
    errors: list[str] = []
    inp = case.get("input")
    calls = inp.get("calls") if isinstance(inp, dict) else None
    if not isinstance(calls, list) or not calls:
        return ["input.calls must be a non-empty list"]
    for i, call in enumerate(calls):
        where = f"input.calls[{i}]"
        if not isinstance(call, dict):
            errors.append(f"{where} must be an object")
            continue
        if not isinstance(call.get("method"), str) or not call["method"]:
            errors.append(f"{where}.method must be a non-empty string")
        if not isinstance(call.get("response"), dict):
            errors.append(f"{where}.response must be an object")
    return errors


def _validate_feedback_case(case: dict) -> list[str]:
    errors: list[str] = []
    inp = case.get("input")
    entries = inp.get("feedback") if isinstance(inp, dict) else None
    if not isinstance(entries, list) or not entries:
        return ["input.feedback must be a non-empty list"]
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"input.feedback[{i}] must be an object")
    return errors


def verify_case(case: dict) -> list[str]:
    """Validate one case structurally and compare its computed result to expected."""
    errors: list[str] = []
    if not isinstance(case, dict):
        return ["case must be an object"]
    for key in CASE_REQUIRED:
        if key not in case:
            errors.append(f"case missing {key}")
    if errors:
        return errors
    kind = case.get("kind")
    evaluator = EVALUATORS.get(kind)
    if evaluator is None:
        return [f"unknown case kind: {kind}"]
    if not isinstance(case.get("expected"), dict):
        return ["expected must be an object"]
    if not isinstance(case.get("source"), str) or not case["source"].strip():
        errors.append("source must be a non-empty string")
    if not isinstance(case.get("manifest"), dict):
        errors.append("manifest must be an object")
    if not isinstance(case.get("contract_gaps", []), list):
        errors.append("contract_gaps must be a list")

    if kind == "acceptance":
        errors.extend(_validate_acceptance_manifest(case))
    if kind == "events":
        errors.extend(_validate_events_case(case))
    if kind == "control":
        errors.extend(_validate_control_case(case))
    if kind == "feedback":
        errors.extend(_validate_feedback_case(case))

    try:
        computed = evaluator(case)
    except (KeyError, TypeError, ValueError) as exc:
        return errors + [f"evaluator error: {type(exc).__name__}: {exc}"]

    expected = case["expected"]
    if computed != expected:
        for key in sorted(set(computed) | set(expected)):
            if computed.get(key) != expected.get(key):
                errors.append(
                    f"expectation mismatch on {key}: expected={expected.get(key)!r} "
                    f"actual={computed.get(key)!r}"
                )
    return errors


# ---------------------------------------------------------------------------
# Manifest validation.


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


READ_ERRORS = (OSError, UnicodeDecodeError, json.JSONDecodeError)


def _is_clean_case_path(rel) -> bool:
    if not isinstance(rel, str) or not _is_relative_local_path(rel):
        return False
    if "\\" in rel or "//" in rel or not rel.startswith("cases/"):
        return False
    if not rel.endswith(".json"):
        return False
    return posixpath.normpath(rel) == rel


def verify_manifest(samples_dir: Path, manifest: dict | None = None) -> list[str]:
    """Check manifest self-integrity and references; returns a list of errors."""
    samples_dir = Path(samples_dir)
    errors: list[str] = []
    if manifest is None:
        manifest_path = samples_dir / "manifest.json"
        if not manifest_path.is_file():
            return [f"manifest not found: {manifest_path}"]
        try:
            manifest = _load_json(manifest_path)
        except READ_ERRORS as exc:
            return [f"manifest unreadable: {type(exc).__name__}: {exc}"]
    if not isinstance(manifest, dict):
        return ["manifest must be an object"]
    if not isinstance(manifest.get("contract"), str) or not manifest["contract"]:
        errors.append("manifest.contract must be a non-empty string")
    cases = manifest.get("cases")
    if not isinstance(cases, list) or not cases:
        return errors + ["manifest.cases must be a non-empty list"]

    seen: set[str] = set()
    listed_paths: set[str] = set()
    parsed_cases: dict[str, dict] = {}
    for i, entry in enumerate(cases):
        where = f"manifest.cases[{i}]"
        if not isinstance(entry, dict):
            errors.append(f"{where} must be an object")
            continue
        case_id = entry.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            errors.append(f"{where}.case_id must be a non-empty string")
            continue
        if case_id in seen:
            errors.append(f"duplicate case_id: {case_id}")
        seen.add(case_id)
        rel = entry.get("path")
        if not _is_clean_case_path(rel):
            errors.append(f"{where}.path must be a relative path under cases/: {rel!r}")
            continue
        listed_paths.add(rel)
        path = samples_dir / rel
        if not path.is_file():
            errors.append(f"case file missing: {rel}")
            continue
        try:
            data = path.read_bytes()
        except OSError as exc:
            errors.append(f"case file unreadable: {rel}: {type(exc).__name__}: {exc}")
            continue
        if entry.get("bytes") != len(data):
            errors.append(f"bytes mismatch for {rel}")
        if entry.get("sha256") != hashlib.sha256(data).hexdigest():
            errors.append(f"sha256 mismatch for {rel}")
        try:
            case = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"case unparseable: {rel}: {type(exc).__name__}: {exc}")
            continue
        if not isinstance(case, dict):
            errors.append(f"case must be an object: {rel}")
            continue
        if case.get("case_id") != case_id:
            errors.append(f"case_id mismatch in {rel}")
        if case.get("kind") != entry.get("kind"):
            errors.append(f"kind mismatch for {rel}")
        parsed_cases[case_id] = case

    cases_dir = samples_dir / "cases"
    if cases_dir.is_dir():
        for found in sorted(cases_dir.rglob("*.json")):
            rel = found.relative_to(samples_dir).as_posix()
            if rel not in listed_paths:
                errors.append(f"unlisted case file: {rel}")

    gaps = manifest.get("gaps")
    gap_ids: set[str] = set()
    gap_refs: dict[str, list[str]] = {}
    if not isinstance(gaps, list) or not gaps:
        errors.append("manifest.gaps must be a non-empty list")
        gaps = []
    for i, gap in enumerate(gaps):
        if not isinstance(gap, dict) or not isinstance(gap.get("id"), str):
            errors.append(f"manifest.gaps[{i}] must have a string id")
            continue
        gap_id = gap["id"]
        if gap_id in gap_ids:
            errors.append(f"duplicate gap id: {gap_id}")
        gap_ids.add(gap_id)
        refs = gap.get("cases")
        if not isinstance(refs, list) or not refs:
            errors.append(f"gap {gap_id} must reference at least one case")
            continue
        seen_refs: set[str] = set()
        for ref in refs:
            if not isinstance(ref, str):
                errors.append(f"gap {gap_id} has non-string case reference")
                continue
            if ref in seen_refs:
                errors.append(f"gap {gap_id} has duplicate case reference: {ref}")
            seen_refs.add(ref)
            if ref not in seen:
                errors.append(f"gap {gap_id} references unknown case: {ref}")
        gap_refs[gap_id] = sorted(seen_refs)

    case_gap_refs: dict[str, set[str]] = {}
    for case_id, case in parsed_cases.items():
        refs = case.get("contract_gaps", [])
        if not isinstance(refs, list):
            errors.append(f"case {case_id} contract_gaps must be a list")
            continue
        seen_case_gaps: set[str] = set()
        for gap_id in refs:
            if not isinstance(gap_id, str):
                errors.append(f"case {case_id} has non-string contract_gaps entry")
                continue
            if gap_id in seen_case_gaps:
                errors.append(f"case {case_id} has duplicate contract_gaps entry: {gap_id}")
            seen_case_gaps.add(gap_id)
            if gap_id not in gap_ids:
                errors.append(f"case {case_id} references unknown gap: {gap_id}")
            elif case_id not in gap_refs.get(gap_id, []):
                errors.append(
                    f"case {case_id} lists gap {gap_id} but gap does not list the case"
                )
        case_gap_refs[case_id] = seen_case_gaps

    for gap_id, refs in gap_refs.items():
        for ref in refs:
            case_refs = case_gap_refs.get(ref)
            if case_refs is not None and gap_id not in case_refs:
                errors.append(
                    f"gap {gap_id} lists case {ref} but case does not list the gap"
                )

    if samples_dir.is_dir():
        for found in sorted(samples_dir.rglob("*.jsonl")):
            errors.append(f"raw jsonl file must not be committed: {found.relative_to(samples_dir)}")
    return errors


def verify_samples(samples_dir: Path) -> dict:
    """Run the full verification and return a JSON-serialisable report.

    The report's `fatal` list is non-empty when the samples directory or the
    manifest/case files could not be read or parsed (CLI exit code 2).
    """
    samples_dir = Path(samples_dir)
    report = {
        "ok": False,
        "contract": "experiment-service-v0.1",
        "samples": str(samples_dir),
        "fatal": [],
        "manifest_errors": [],
        "case_count": 0,
        "passed": 0,
        "failed": 0,
        "cases": [],
        "gaps": [],
    }
    if not samples_dir.is_dir():
        report["fatal"].append(f"samples directory not found: {samples_dir}")
        return report
    manifest_path = samples_dir / "manifest.json"
    try:
        manifest = _load_json(manifest_path)
    except OSError as exc:
        report["fatal"].append(f"manifest unreadable: {type(exc).__name__}: {exc}")
        return report
    except UnicodeDecodeError as exc:
        report["fatal"].append(f"manifest unreadable: {type(exc).__name__}: {exc}")
        return report
    except json.JSONDecodeError as exc:
        report["fatal"].append(f"manifest unparseable: {type(exc).__name__}: {exc}")
        return report

    report["manifest_errors"] = verify_manifest(samples_dir, manifest)
    if not isinstance(manifest, dict):
        report["fatal"].append("manifest must be an object")
        report["ok"] = False
        return report
    gaps = manifest.get("gaps")
    if isinstance(gaps, list):
        report["gaps"] = [
            gap.get("id") for gap in gaps if isinstance(gap, dict) and isinstance(gap.get("id"), str)
        ]
    if isinstance(manifest.get("contract"), str) and manifest["contract"]:
        report["contract"] = manifest["contract"]
    cases = manifest.get("cases") if isinstance(manifest.get("cases"), list) else []
    for entry in cases:
        if not isinstance(entry, dict):
            continue
        case_id = entry.get("case_id", "?")
        rel = entry.get("path")
        errors: list[str] = []
        case = None
        if isinstance(rel, str) and _is_relative_local_path(rel):
            path = samples_dir / rel
            try:
                case = json.loads(path.read_text(encoding="utf-8"))
            except OSError as exc:
                report["fatal"].append(
                    f"case unreadable: {rel}: {type(exc).__name__}: {exc}"
                )
                errors.append("case unreadable")
            except UnicodeDecodeError as exc:
                report["fatal"].append(
                    f"case unreadable: {rel}: {type(exc).__name__}: {exc}"
                )
                errors.append("case unreadable")
            except json.JSONDecodeError as exc:
                report["fatal"].append(
                    f"case unparseable: {rel}: {type(exc).__name__}: {exc}"
                )
                errors.append("case unparseable")
        else:
            errors.append(f"invalid manifest path: {rel!r}")
        if case is not None:
            errors.extend(verify_case(case))
        report["case_count"] += 1
        if errors:
            report["failed"] += 1
        else:
            report["passed"] += 1
        report["cases"].append({"case_id": case_id, "ok": not errors, "errors": errors})

    report["ok"] = not report["fatal"] and not report["manifest_errors"] and report["failed"] == 0
    return report


def exit_code_for(report: dict) -> int:
    if report.get("fatal"):
        return 2
    if report.get("manifest_errors") or report.get("failed"):
        return 1
    return 0 if report.get("ok") else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify the offline experiment-service contract v0.1 samples."
    )
    parser.add_argument(
        "--samples",
        default=str(DEFAULT_SAMPLES),
        help="sample directory containing manifest.json (default: docs/samples/service-contract)",
    )
    parser.add_argument("--out", help="optional path to write the JSON report")
    args = parser.parse_args(argv)
    report = verify_samples(Path(args.samples))
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    print(text)
    if args.out:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = Path.cwd() / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    return exit_code_for(report)


if __name__ == "__main__":
    sys.exit(main())
