#!/usr/bin/env python3
"""P2/P3 scheduling-policy experiment driver for the RTX 3060 Laptop host.

This is a thin experiment layer over ``p1_3060``.  It reuses the P1 3060
prompts, per-run fresh-server harness, warmups, GPU gate, scheduler probe and
cleanup checks, while adding the scheduler-policy and SLO axes:

* three policies: prefill_first, round_robin (PR #197), slack_stealing;
* P1 off/on modes (default off and skip_output);
* fixed prefill budgets used as chunk sizes for fixed policies and as the cap
  for slack_stealing;
* one common analysis/control SLO per invocation;
* capacity, correctness and performance phases.

The driver itself is deliberately policy-agnostic.  Policy scheduling lives in
``p2_scheduler`` and the P1/runtime integration lives in ``v02_worker`` and
``p1_lightweight``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import p1_3060 as p1  # noqa: E402
import p2_analyze  # noqa: E402
import p2_scheduler  # noqa: E402


P2_POLICIES = p2_scheduler.POLICIES
DEFAULT_P1_MODES = ("off", "skip_output")
DEFAULT_SLO_MS = 50.0
DEFAULT_CAPACITY_BUDGET = 512
P2_PLAN_VERSION = 1


def _parse_modes(raw: str) -> tuple[str, ...]:
    values = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not values:
        raise ValueError("modes 不能为空")
    unknown = [v for v in values if v not in p1.MODES]
    if unknown:
        raise ValueError(f"未知 P1 mode：{unknown}")
    return values


def _parse_budgets(raw: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if not values:
        raise ValueError("budgets 不能为空")
    if any(v <= 0 for v in values):
        raise ValueError("budget 必须为正整数")
    return values


def _parse_policies(raw: str) -> tuple[str, ...]:
    values = tuple(part.strip().lower() for part in raw.split(",") if part.strip())
    if not values:
        raise ValueError("policies 不能为空")
    unknown = [v for v in values if v not in P2_POLICIES]
    if unknown:
        raise ValueError(f"未知 scheduler policy：{unknown}")
    return values


def build_p2_phase_plan(
    phase: str,
    modes: tuple[str, ...],
    budgets: tuple[int, ...],
    policies: tuple[str, ...],
    slo_ms: float,
    repeat: int,
    scenarios: tuple[str, ...],
    *,
    capacity_budget: int = DEFAULT_CAPACITY_BUDGET,
) -> list[dict[str, Any]]:
    """Build a phase plan without touching GPU or scheduler state."""
    if phase == "capacity":
        items: list[dict[str, Any]] = []
        for mode in modes:
            for policy in policies:
                items.append({
                    "index": len(items), "order_index": len(items),
                    "phase": phase, "mode": mode, "budget": int(capacity_budget),
                    "scheduler_policy": policy, "slo_ms": float(slo_ms),
                    "repeat": 0, "scenarios": ["concurrent_stream"],
                })
        return items

    cells = [
        (mode, budget, policy)
        for mode in modes for budget in budgets for policy in policies
    ]
    items = []
    if phase == "correctness":
        random.Random(p1.PROMPT_SEED).shuffle(cells)
        for mode, budget, policy in cells:
            items.append({
                "index": len(items), "order_index": len(items),
                "phase": phase, "mode": mode, "budget": int(budget),
                "scheduler_policy": policy, "slo_ms": float(slo_ms),
                "repeat": 0, "scenarios": list(scenarios),
            })
        return items
    if phase == "performance":
        for r in range(int(repeat)):
            round_cells = list(cells)
            random.Random(p1.PROMPT_SEED + 1000 + r).shuffle(round_cells)
            for mode, budget, policy in round_cells:
                entry: dict[str, Any] = {
                    "index": len(items), "order_index": len(items),
                    "phase": phase, "mode": mode, "budget": int(budget),
                    "scheduler_policy": policy, "slo_ms": float(slo_ms),
                    "repeat": r,
                }
                ordered = list(scenarios)
                if (len(items) + r) % 2:
                    ordered.reverse()
                entry["scenarios"] = ordered
                items.append(entry)
        return items
    raise ValueError(f"未知 phase：{phase!r}")


def slack_env_from_args(args: argparse.Namespace) -> dict[str, str]:
    env: dict[str, str] = {}
    pairs = (
        ("slack_margin_ms", "AGENTSERVE_SLACK_MARGIN_MS"),
        ("slack_candidates", "AGENTSERVE_SLACK_CANDIDATES"),
        ("slack_max_decode_streak", "AGENTSERVE_SLACK_MAX_DECODE_STREAK"),
        ("slack_calibration", "AGENTSERVE_SLACK_CALIBRATION"),
        ("slack_init_prefill_overhead_ms", "AGENTSERVE_SLACK_INIT_PREFILL_OVERHEAD_MS"),
        ("slack_init_prefill_ms_per_token", "AGENTSERVE_SLACK_INIT_PREFILL_MS_PER_TOKEN"),
        ("slack_init_decode_ms", "AGENTSERVE_SLACK_INIT_DECODE_MS"),
        ("slack_ewma_alpha", "AGENTSERVE_SLACK_EWMA_ALPHA"),
    )
    for attr, env_name in pairs:
        value = getattr(args, attr, None)
        if value is not None and str(value).strip():
            env[env_name] = str(value)
    return env


def _augment_env(
    out: Path, ctx: p1.ExperimentContext, args: argparse.Namespace,
    modes: tuple[str, ...], budgets: tuple[int, ...],
    policies: tuple[str, ...], slo_ms: float,
) -> None:
    path = out / "env.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        payload = {}
    payload.update({
        "design": "p2-p3-scheduler-study",
        "p2_driver_path": str(Path(__file__).resolve()),
        "p2_driver_sha256": p1._file_sha(Path(__file__).resolve()),
        "server_script": str(ctx.server_script),
        "runtime_manifest": p1.runtime_manifest(ctx.server_script),
        "modes": modes,
        "budgets": budgets,
        "policies": policies,
        "slo_ms": float(slo_ms),
        "capacity_budget": int(args.capacity_budget),
        "slack_options": slack_env_from_args(args),
    })
    p1._write_json(path, payload)


def _median(cell: dict[str, Any], path: str) -> Any:
    return (cell.get("medians") or {}).get(path)


def _num(value: Any, digits: int = 2) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _render_summary_md(summary: dict[str, Any]) -> str:
    lines = ["# P2/P3 RTX 3060 scheduling experiment summary", ""]
    capacity = summary.get("capacity")
    if capacity:
        lines.append(
            f"- Capacity: ok={capacity.get('ok')}, "
            f"runs={capacity.get('run_count')}.")
    correctness = summary.get("correctness")
    if correctness:
        lines.append(f"- Token-ID correctness: ok={correctness.get('ok')}.")
    performance = summary.get("performance")
    if not performance:
        lines.append("- Performance: not present.")
        return "\n".join(lines) + "\n"

    cells = performance.get("cells") or {}
    lines.extend([
        "",
        "## Concurrent target (medians across valid repeats)",
        "",
        "| policy | P1 | budget | SLO | valid | target max all ms | "
        "target p95 ms | target max long-window ms | engine max ms | "
        "SLO violations | all-pass fraction | goodput tok/s | aggregate tok/s |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for cell in sorted(cells.values(),
                       key=lambda c: (
                           str(c.get("metadata", {}).get("scheduler_policy")),
                           str(c.get("metadata", {}).get("mode")),
                           int(c.get("metadata", {}).get("budget") or 0),
                       )):
        meta = cell.get("metadata") or {}
        lines.append(
            f"| {meta.get('scheduler_policy')} | {meta.get('mode')} | "
            f"{meta.get('budget')} | {_num(meta.get('slo_ms'), 1)} | "
            f"{cell.get('valid_run_count')}/{len(cell.get('expected_repeats') or [])} | "
            f"{_num(_median(cell, 'concurrent_stream.target_client_content_itl_all.stats.max'))} | "
            f"{_num(_median(cell, 'concurrent_stream.target_client_content_itl_all.stats.p95'))} | "
            f"{_num(_median(cell, 'concurrent_stream.target_client_content_itl_long_window.stats.max'))} | "
            f"{_num(_median(cell, 'concurrent_stream.target_engine_token_itl_all.stats.max'))} | "
            f"{_num(_median(cell, 'concurrent_stream.target_client_content_itl_all.violation_count'), 2)} | "
            f"{_num((cell.get('pass_fractions') or {}).get('concurrent_stream.client_content_slo_pass_all'), 3)} | "
            f"{_num(_median(cell, 'concurrent_stream.target_content_goodput_tps'))} | "
            f"{_num(_median(cell, 'concurrent_stream.target_aggregate_output_tps'))} |")
    lines.extend([
        "",
        "## Long prefill, interleaving and scheduler overhead",
        "",
        "| policy | P1 | budget | long TTFT ms | long server prefill ms | "
        "chunk median tokens | decode insertions | max consecutive prefill | "
        "schedule median ms | p2 policy median ms | prediction MAE ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for cell in sorted(cells.values(),
                       key=lambda c: (
                           str(c.get("metadata", {}).get("scheduler_policy")),
                           str(c.get("metadata", {}).get("mode")),
                           int(c.get("metadata", {}).get("budget") or 0),
                       )):
        meta = cell.get("metadata") or {}
        chunk_stats = cell.get("concurrent_long_prefill_chunks") or {}
        lines.append(
            f"| {meta.get('scheduler_policy')} | {meta.get('mode')} | "
            f"{meta.get('budget')} | "
            f"{_num(_median(cell, 'concurrent_stream.long_client_ttft_ms'))} | "
            f"{_num(_median(cell, 'concurrent_stream.long_server_prefill_ms'))} | "
            f"{_num(chunk_stats.get('median'), 2)} | "
            f"{_num(_median(cell, 'concurrent_stream.long_prefill_span.decode_insertions'), 2)} | "
            f"{_num(_median(cell, 'concurrent_stream.long_prefill_span.max_consecutive_prefill'), 2)} | "
            f"{_num(_median(cell, 'scheduler.schedule_dt_ms.median'))} | "
            f"{_num(_median(cell, 'scheduler.p2_decisions.policy_ms.median'))} | "
            f"{_num(_median(cell, 'scheduler.prediction_error.updated.mae_ms'))} |")
    lines.extend([
        "",
        "ITL values use client-visible content chunks; engine token-event and "
        "long-window ITLs, prediction errors and raw traces are in `summary.json`.",
    ])
    return "\n".join(lines) + "\n"


def capacity_summary_p2(phase_dir: Path) -> dict[str, Any]:
    runs = []
    for path in sorted(phase_dir.glob("*/run.json")):
        try:
            runs.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    entries = []
    for run in runs:
        measurement = (run.get("measurements") or {}).get("concurrent_stream") or {}
        long_metrics = (measurement.get("long") or {}).get("metrics") or {}
        target_metrics = (measurement.get("target") or {}).get("metrics") or {}
        cleanup = run.get("cleanup") or {}
        entries.append({
            "run_name": run.get("run_name"),
            "mode": run.get("mode"),
            "scheduler_policy": run.get("scheduler_policy", "prefill_first"),
            "slo_ms": run.get("slo_ms"),
            "status": run.get("status"),
            "errors": run.get("errors", []),
            "cleanup_released": cleanup.get("released"),
            "long_input_len": (measurement.get("long") or {}).get("input_len"),
            "target_input_len": (measurement.get("target") or {}).get("input_len"),
            "long_prefill_ms": long_metrics.get("server_prefill_ms"),
            "target_output_tokens": target_metrics.get("output_tokens"),
            "target_max_output_gap_ms": target_metrics.get("max_output_gap_ms"),
            "boot": run.get("boot"),
            "gpu_summary": run.get("gpu_summary"),
            "log": run.get("log_facts"),
        })
    ok = bool(runs) and all(
        entry["status"] == "done" and not entry["errors"]
        and bool(entry["cleanup_released"]) for entry in entries)
    return {
        "ok": ok,
        "run_count": len(runs),
        "runs": entries,
        "criterion": "all capacity runs complete with two concurrent requests "
                     "and confirmed GPU/process cleanup",
    }


def _expected_token_length(scenario: str, role: str) -> int:
    if scenario == "single_long" and role == "long":
        return int(p1.SINGLE_LONG_OUTPUT_TOKENS)
    if scenario == "concurrent_stream" and role == "long":
        return int(p1.LONG_CONCURRENT_OUTPUT_TOKENS)
    if scenario == "concurrent_stream" and role == "target":
        return int(p1.TARGET_MAX_TOKENS)
    raise KeyError((scenario, role))


def _cell_label(run_or_item: dict[str, Any]) -> str:
    policy = str(run_or_item.get("scheduler_policy", "prefill_first"))
    mode = str(run_or_item.get("mode"))
    slo = run_or_item.get("slo_ms")
    if slo is None:
        return f"{policy}:{mode}"
    return f"{policy}:{mode}:s{float(slo):g}"


def correctness_summary_p2(
    phase_dir: Path, items: list[dict[str, Any]],
) -> dict[str, Any]:
    runs = []
    for path in sorted(phase_dir.glob("*/run.json")):
        try:
            runs.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    expected_labels_by_budget: dict[int, set[str]] = {}
    for item in items:
        if item.get("phase") != "correctness":
            continue
        expected_labels_by_budget.setdefault(int(item["budget"]), set()).add(
            _cell_label(item))
    sequences: dict[tuple[int, str, str], dict[str, list[int]]] = {}
    run_status: list[dict[str, Any]] = []
    for run in runs:
        budget = run.get("budget")
        label = _cell_label(run)
        if budget is not None:
            run_status.append({
                "run_name": run.get("run_name"),
                "cell": label,
                "status": run.get("status"),
                "errors": run.get("errors", []),
                "cleanup_released": (run.get("cleanup") or {}).get("released"),
            })
        for scenario in p1.SCENARIOS:
            measurement = (run.get("measurements") or {}).get(scenario)
            if not measurement:
                continue
            for role in ("long", "target"):
                item = measurement.get(role)
                if not item:
                    continue
                metrics = item.get("metrics") if isinstance(item.get("metrics"), dict) else {}
                token_ids = metrics.get("token_ids", item.get("token_ids"))
                if token_ids is None:
                    continue
                sequences.setdefault(
                    (int(budget), scenario, role), {}
                )[label] = [int(v) for v in token_ids]

    checks: dict[str, Any] = {}
    all_ok = True
    for budget, labels in sorted(expected_labels_by_budget.items()):
        for scenario in p1.SCENARIOS:
            roles = ("long", "target") if scenario == "concurrent_stream" else ("long",)
            for role in roles:
                by_cell = sequences.get((budget, scenario, role), {})
                missing = sorted(label for label in labels if label not in by_cell)
                expected_length = _expected_token_length(scenario, role)
                length_ok = all(
                    len(by_cell.get(label, [])) == expected_length
                    for label in labels)
                present = [by_cell[label] for label in sorted(labels) if label in by_cell]
                pattern = {tuple(seq) for seq in present} if present else set()
                identical = bool(
                    not missing and len(pattern) == 1 and all(present))
                ok = identical and length_ok and all(
                    row["status"] == "done" and not row["errors"]
                    and bool(row["cleanup_released"]) for row in run_status)
                all_ok = all_ok and ok
                checks[f"{budget}:{scenario}:{role}"] = {
                    "ok": ok,
                    "identical": identical,
                    "length_ok": length_ok,
                    "expected_length": expected_length,
                    "missing_cells": missing,
                    "hashes": {
                        label: p1.v04.hashlib.sha256(
                            ",".join(str(t) for t in by_cell[label]).encode()
                        ).hexdigest()
                        for label in sorted(by_cell)
                    },
                    "lengths": {
                        label: len(by_cell[label]) for label in sorted(by_cell)
                    },
                    "sequences": {label: by_cell[label] for label in sorted(by_cell)},
                }
    return {
        "ok": all_ok and bool(runs) and bool(expected_labels_by_budget),
        "criterion": "same ordered scheduler token IDs and expected output length "
                     "for every policy/P1-mode cell within each "
                     "(budget, scenario, request role)",
        "expected_cells_by_budget": {
            str(k): sorted(v) for k, v in expected_labels_by_budget.items()},
        "runs": run_status,
        "checks": checks,
    }


def analyze(root: Path) -> int:
    phase_dirs = {name: root / name for name in ("capacity", "correctness", "performance")}
    summary: dict[str, Any] = {
        "experiment": root.name,
        "profile": p1.PROFILE_NAME,
        "generated_at_utc": p1._utc_now(),
        "source_root": str(root),
        "note": "P2/P3 RTX 3060 scheduling study; independent 3060 analysis.",
    }
    if (root / "env.json").exists():
        try:
            summary["env"] = json.loads((root / "env.json").read_text(encoding="utf-8"))
        except Exception:
            pass
    if phase_dirs["capacity"].is_dir():
        summary["capacity"] = capacity_summary_p2(phase_dirs["capacity"])
    if phase_dirs["correctness"].is_dir():
        plan_path = phase_dirs["correctness"] / "plan.json"
        try:
            items = json.loads(plan_path.read_text(encoding="utf-8")).get("items") or []
        except Exception:
            items = []
        summary["correctness"] = correctness_summary_p2(
            phase_dirs["correctness"], items)
    if phase_dirs["performance"].is_dir():
        try:
            summary["performance"] = p2_analyze.summarize_performance(
                phase_dirs["performance"])
        except Exception as exc:
            summary["performance_error"] = (
                f"{type(exc).__name__}: {exc}")
    p1._write_json(root / "summary.json", summary)
    (root / "summary.md").write_text(
        _render_summary_md(summary), encoding="utf-8")
    return 0


def _slack_defaults(p: argparse.ArgumentParser) -> None:
    p.add_argument("--policies", default=",".join(P2_POLICIES),
                   help="调度策略列表")
    p.add_argument("--slo-ms", type=float, default=DEFAULT_SLO_MS,
                   help="所有策略共用的 ITL 分析约束；slack 同时以此作为控制 SLO")
    p.add_argument("--capacity-budget", type=int, default=DEFAULT_CAPACITY_BUDGET)
    p.add_argument("--slack-margin-ms", type=float, default=5.0)
    p.add_argument("--slack-candidates", default=",".join(
        str(v) for v in p2_scheduler.DEFAULT_CANDIDATES))
    p.add_argument("--slack-max-decode-streak", type=int, default=8)
    p.add_argument("--slack-calibration", default=None)
    # P1 3060 independent-calibration prior: ≈9 ms fixed cost + 0.05 ms/token
    # for prefill; ≈15 ms per decode batch.  The scheduler updates these from
    # CUDA-event timings once warmup observations are available.
    p.add_argument("--slack-init-prefill-overhead-ms", type=float, default=9.0)
    p.add_argument("--slack-init-prefill-ms-per-token", type=float, default=0.05)
    p.add_argument("--slack-init-decode-ms", type=float, default=15.0)
    p.add_argument("--slack-ewma-alpha", type=float, default=0.2)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--gpu", required=True)
        p.add_argument("--model", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--repo-root", default=str(REPO_ROOT))
        p.add_argument("--minisgl-root", default=None)
        p.add_argument("--server-script", default=None)
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--port", type=int, default=1919)
        p.add_argument("--modes", default=",".join(DEFAULT_P1_MODES))
        p.add_argument("--budgets", default=",".join(str(b) for b in p1.BUDGETS))
        p.add_argument("--repeat", type=int, default=3)
        p.add_argument("--long-tokens", type=int, default=3000)
        p.add_argument("--num-pages", type=int,
                       default=p1.SERVER_CONFIG_3060["num_pages"])
        p.add_argument("--max-seq-len", type=int,
                       default=p1.SERVER_CONFIG_3060["max_seq_len_override"])
        p.add_argument("--max-running-requests", type=int,
                       default=p1.SERVER_CONFIG_3060["max_running_requests"])
        p.add_argument("--startup-timeout", type=float, default=300.0)
        p.add_argument("--request-timeout", type=float, default=900.0)
        p.add_argument("--keep-going", action="store_true")
        p.add_argument("--only-first", action="store_true")
        p.add_argument("--resume", action="store_true")
        _slack_defaults(p)

    for phase in ("capacity", "correctness", "performance"):
        add_common(sub.add_parser(phase))
    analyze_parser = sub.add_parser("analyze")
    analyze_parser.add_argument("--in", dest="input", required=True)
    return parser


def _write_prompt_spec(
    phase_dir: Path, ctx: p1.ExperimentContext, args: argparse.Namespace,
    modes: tuple[str, ...], budgets: tuple[int, ...],
    policies: tuple[str, ...], slo_ms: float,
) -> None:
    p1._write_json(phase_dir / "prompt_spec.json", {
        "design": "p2-p3-scheduler-study",
        "long_tokens": int(args.long_tokens),
        "modes": modes,
        "budgets": budgets,
        "policies": policies,
        "slo_ms": float(slo_ms),
        "scenarios": list(p1.SCENARIOS),
        "prompts": {
            name: p1.prompt_public_spec(prompt)
            for name, prompt in ctx.prompts.items() if isinstance(prompt, dict)
        },
        "server_config": ctx.config,
    })


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.phase == "analyze":
        return analyze(Path(args.input).resolve())

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    phase_dir = out / args.phase
    resume = bool(args.resume)
    if phase_dir.exists() and any(phase_dir.iterdir()):
        if not resume:
            raise SystemExit(f"phase 目录已存在且非空，拒绝覆盖：{phase_dir}")
    phase_dir.mkdir(parents=True, exist_ok=True)
    p1._check_provenance(args, out)

    modes = _parse_modes(args.modes)
    budgets = _parse_budgets(args.budgets)
    policies = _parse_policies(args.policies)
    slo_ms = float(args.slo_ms)
    if not math.isfinite(slo_ms) or slo_ms <= 0:
        raise SystemExit("slo_ms 必须为正的有限数值")
    if int(args.repeat) <= 0:
        raise SystemExit("repeat 必须为正整数")
    if int(args.capacity_budget) <= 0:
        raise SystemExit("capacity-budget 必须为正整数")

    ctx = p1.ExperimentContext(args)
    ctx.env.update(slack_env_from_args(args))
    ctx.load()
    _augment_env(out, ctx, args, modes, budgets, policies, slo_ms)
    _write_prompt_spec(phase_dir, ctx, args, modes, budgets, policies, slo_ms)

    existing_plan = phase_dir / "plan.json"
    if resume and existing_plan.exists():
        plan_payload = json.loads(existing_plan.read_text(encoding="utf-8"))
        plan = list(plan_payload.get("items") or [])
        if not plan:
            raise SystemExit("resume 的 plan.json 没有 items")
        old_phase = phase_dir / "phase.json"
        if old_phase.exists() and not (phase_dir / "phase-before-resume.json").exists():
            (phase_dir / "phase-before-resume.json").write_bytes(old_phase.read_bytes())
    else:
        plan = build_p2_phase_plan(
            args.phase, modes, budgets, policies, slo_ms, int(args.repeat),
            p1.SCENARIOS, capacity_budget=int(args.capacity_budget))
        if args.only_first:
            plan = plan[:1]
        plan_payload = {
            "phase": args.phase,
            "profile": p1.PROFILE_NAME,
            "design": "p2-p3-scheduler-study",
            "config": ctx.config,
            "modes": modes,
            "budgets": budgets,
            "policies": policies,
            "slo_ms": slo_ms,
            "slack_options": slack_env_from_args(args),
            "items": plan,
            "policy": {
                "warmup": "与 P1 3060 相同：每个 server 先发 short+long 两个不计入测量的请求",
                "prefix_cache": "每个 measured prompt 的首 token 互异，并检查 match.matched==0",
                "scheduler": "v02_probe 记录 schedule/p2 决策与 CUDA Event 预测误差",
                "interleaving": "性能阶段每轮对全部 mode/budget/policy cell 做确定性打乱，"
                                "每轮重复独立启动 server，场景顺序交替",
            },
        }
        p1._write_json(existing_plan, plan_payload)

    gpu_before = p1.v04.nvidia_gpu_row(args.gpu)
    apps_before = p1.nvidia_compute_apps_3060(args.gpu)
    p1._write_json(phase_dir / "gpu_start.json", {
        "gpu": gpu_before, "apps": apps_before,
        "telemetry": p1.gpu_telemetry(args.gpu), "t_unix": time.time(),
    })
    if apps_before:
        raise SystemExit(f"目标卡启动前已有计算进程，拒绝实验：{apps_before}")
    baseline_used = int(gpu_before.get("used_mib") or 0)

    to_run: list[dict[str, Any]] = []
    executed: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    for item in plan:
        if not resume:
            to_run.append(item)
            continue
        run_name = p1.run_dir_name(item)
        run_json = phase_dir / run_name / "run.json"
        if run_json.exists():
            try:
                prior = json.loads(run_json.read_text(encoding="utf-8"))
            except Exception:
                prior = {}
            if prior.get("status") == "done" and not prior.get("errors"):
                continue
            old_dir = phase_dir / run_name
            target_dir = phase_dir / f"{run_name}.failed-{int(time.time())}"
            if old_dir.exists() and not target_dir.exists():
                old_dir.rename(target_dir)
        to_run.append(item)

    for item in to_run:
        result = p1.run_item(item, ctx, phase_dir, baseline_used)
        executed.append(item)
        results.append(result)
        print(json.dumps({
            "run": result["run_name"], "status": result["status"],
            "errors": result.get("errors", [])[:3],
        }, ensure_ascii=False), flush=True)
        if not p1.should_continue_after_failure(result, bool(args.keep_going)):
            break

    statuses: dict[str, str] = {}
    for item in plan:
        run_name = p1.run_dir_name(item)
        run_json = phase_dir / run_name / "run.json"
        if not run_json.exists():
            statuses[run_name] = "missing"
            continue
        try:
            statuses[run_name] = str(
                json.loads(run_json.read_text(encoding="utf-8")).get("status"))
        except Exception:
            statuses[run_name] = "unreadable"
    phase_payload: dict[str, Any] = {
        "phase": args.phase,
        "items_planned": len(plan),
        "items_executed_this_invocation": len(executed),
        "items_with_run_json": sum(1 for s in statuses.values() if s != "missing"),
        "plan_matches_execution": all(s != "missing" for s in statuses.values()),
        "resumed": resume,
        "statuses": statuses,
        "all_ok": bool(statuses) and all(s == "done" for s in statuses.values()),
    }
    p1._write_json(phase_dir / "phase.json", phase_payload)
    if args.phase == "correctness" and phase_payload["all_ok"]:
        correctness = correctness_summary_p2(phase_dir, plan)
        p1._write_json(phase_dir / "correctness.json", correctness)
        if not correctness.get("ok"):
            print("TOKEN_ID_CORRECTNESS_FAILED", flush=True)
            return 2
        print("TOKEN_ID_CORRECTNESS_OK", flush=True)
    elif args.phase == "capacity":
        capacity = capacity_summary_p2(phase_dir)
        p1._write_json(phase_dir / "capacity.json", capacity)
        print(json.dumps(capacity, ensure_ascii=False), flush=True)
        if not capacity.get("ok"):
            return 2
    return 0 if phase_payload["all_ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
