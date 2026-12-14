"""V0.3 GPU 结果聚合：在正式测量窗口下比较原版与候选缓存实现。

输入是若干次 `scripts/v02.py run` 回传目录（含 summary.json 与 profiles/*/scheduler.jsonl）。
输出每个（档位, 场景）在多次运行中的绝对值、中位数，以及候选相对基线档位的比值。

只使用标准库，因此回传后可以在 Windows 开发机上复核。比较基线按场景选：
- S1/S2/S4（base 场景）以 `radix` 为基线（候选 radix-set / radix-heap 与它同负载）；
- S3-reuse（pressure 场景）以 `pressure` 为基线（pressure-set / pressure-heap 与它同负载）。
不把不同负载、不同页池的档位互相比较，也不使用 V0.2 旧口径的吞吐。

指标分两层，因为它们的统计范围不同：
- 场景级（summary.scenarios[profile][scenario]）：客户端 TTFT/TPOT/E2E、正式窗口
  吞吐、命中率——每次场景单独统计；
- 档位级（summary.profiles[profile].engine）：淘汰次数/耗时、decode 间隔——整个
  服务进程生命周期累计，只能按档位比较，不能按场景拆分。
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

BASELINES = {"radix": "radix", "radix-set": "radix", "radix-heap": "radix",
             "pressure": "pressure", "pressure-set": "pressure",
             "pressure-heap": "pressure"}
SCENARIO_METRICS = {
    "ttft_p50_ms": ("client", "ttft_ms", "p50"),
    "tpot_p50_ms": ("client", "tpot_ms", "p50"),
    "e2e_p50_ms": ("client", "e2e_ms", "p50"),
    "otps": ("client", "output_token_rate", None),
    "measure_wall_s": ("client", "measure_wall_s", None),
    "hit_ratio": ("engine", "cache_hit_ratio", None),
}
PROFILE_METRICS = {
    "evictions": ("engine", "evictions", None),
    "evict_mean_ms": ("engine", "evict_ms", "mean"),
    "evict_p99_ms": ("engine", "evict_ms", "p99"),
    "decode_gap_p50_ms": ("engine", "decode_gap_ms", "p50"),
    "idle_ratio": ("engine", "idle_ratio", None),
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _pick(container: dict[str, Any], key: str, sub: str | None) -> Any:
    value = container.get(key)
    if sub is not None:
        value = value.get(sub) if isinstance(value, dict) else None
    return value


def extract_scenario(summary: dict[str, Any], profile: str, scenario: str) -> dict[str, Any] | None:
    data = (summary.get("scenarios") or {}).get(profile, {}).get(scenario)
    if not data:
        return None
    row: dict[str, Any] = {}
    for name, (group, key, sub) in SCENARIO_METRICS.items():
        row[name] = _pick(data.get(group) or {}, key, sub)
    row["throughput_basis"] = (data.get("client") or {}).get("throughput_basis")
    return row


def extract_profile(summary: dict[str, Any], profile: str) -> dict[str, Any] | None:
    data = (summary.get("profiles") or {}).get(profile)
    if data is None:
        return None
    engine = data.get("engine") or {}
    row: dict[str, Any] = {}
    for name, (_group, key, sub) in PROFILE_METRICS.items():
        row[name] = _pick(engine, key, sub)
    return row


def evict_events(path: Path) -> dict[str, Any]:
    """统计候选缓存档位在 scheduler.jsonl 里的淘汰事件与内部计数。"""
    if not path.exists():
        return {"evict_events": 0}
    evicts = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            event = json.loads(line)
            if event.get("e") == "evict":
                evicts.append(event)
    if not evicts:
        return {"evict_events": 0}
    result: dict[str, Any] = {
        "evict_events": len(evicts),
        "evict_total_ms": round(sum(event.get("dt", 0.0) for event in evicts) * 1000, 3),
        "evict_max_ms": round(max(event.get("dt", 0.0) for event in evicts) * 1000, 3),
    }
    for key in ("evicted_tokens", "candidates", "heap_len", "heap_pushes",
                "heap_refreshes", "heap_stale_pops", "heap_compactions"):
        values = [event[key] for event in evicts if key in event]
        if values:
            result[f"{key}_sum"] = int(sum(values))
            result[f"{key}_max"] = int(max(values))
    result["compactions_max"] = result.get("heap_compactions_max")
    return result


def _aggregate(runs: list[dict[str, Any]], getter, keys: dict[str, Any]) -> dict[str, Any]:
    values: dict[str, list[Any]] = {name: [] for name in keys}
    per_run = []
    for run in runs:
        row = getter(run["summary"])
        if row is None:
            continue
        for name in keys:
            values[name].append(row.get(name))
        per_run.append({"run": run["run"], **row})
    return {"per_run": per_run, "values": values}


def _compare(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for name, cand_values in candidate["values"].items():
        cand = [value for value in cand_values if value is not None]
        base = [value for value in baseline["values"][name] if value is not None]
        if not cand or not base:
            continue
        cand_median = statistics.median(cand)
        base_median = statistics.median(base)
        metrics[name] = {
            "candidate_median": round(cand_median, 4),
            "baseline_median": round(base_median, 4),
            "ratio": None if not base_median else round(cand_median / base_median, 4),
        }
    return metrics


def collect(run_dirs: list[Path]) -> dict[str, Any]:
    runs = []
    for run_dir in run_dirs:
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(summary_path)
        summary = load_json(summary_path)
        runs.append({"run": run_dir.name, "commit": summary.get("commit"),
                     "summary": summary, "dir": run_dir})
    profiles = sorted({name for run in runs for name in (run["summary"].get("scenarios") or {})})
    scenarios_by_profile: dict[str, list[str]] = {}
    for profile in profiles:
        names: set[str] = set()
        for run in runs:
            names.update((run["summary"].get("scenarios") or {}).get(profile, {}))
        scenarios_by_profile[profile] = sorted(names)

    series: dict[str, dict[str, dict[str, Any]]] = {}
    profile_series: dict[str, dict[str, Any]] = {}
    for profile, scenarios in scenarios_by_profile.items():
        series[profile] = {}
        profile_series[profile] = _aggregate(
            runs, lambda summary, p=profile: extract_profile(summary, p), PROFILE_METRICS)
        for scenario in scenarios:
            series[profile][scenario] = _aggregate(
                runs,
                lambda summary, p=profile, s=scenario: extract_scenario(summary, p, s),
                SCENARIO_METRICS)

    scenario_comparisons = []
    profile_comparisons = []
    for profile, scenarios in series.items():
        base = BASELINES.get(profile)
        if base is None or base == profile:
            continue
        base_scenarios = series.get(base, {})
        for scenario, detail in scenarios.items():
            if scenario in base_scenarios:
                scenario_comparisons.append(
                    {"profile": profile, "baseline": base, "scenario": scenario,
                     "metrics": _compare(detail, base_scenarios[scenario])})
        if base in profile_series:
            profile_comparisons.append(
                {"profile": profile, "baseline": base,
                 "metrics": _compare(profile_series[profile], profile_series[base])})

    events = {}
    for run in runs:
        for profile in profiles:
            path = run["dir"] / "profiles" / profile / "scheduler.jsonl"
            events.setdefault(profile, {})[run["run"]] = evict_events(path)

    return {"runs": [run["run"] for run in runs],
            "commits": sorted({run["commit"] for run in runs if run["commit"]}),
            "series": series, "profile_series": profile_series,
            "comparisons": scenario_comparisons,
            "profile_comparisons": profile_comparisons,
            "events": events}


def _ratio(metrics: dict[str, Any], name: str) -> str:
    item = metrics.get(name)
    return "-" if not item or item["ratio"] is None else f"{item['ratio']}×"


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# V0.3 GPU 端到端对照（自动生成）",
        "",
        f"- 运行目录：{', '.join(result['runs'])}",
        f"- 提交：{', '.join(result['commits'])}",
        "- 场景指标取每次运行正式测量窗口（预热结束到最后一个请求完成）；"
        "表中除逐次值外给出中位数。吞吐不再使用包含预热的总耗时。",
        "- 淘汰次数/耗时与 decode 间隔是整个服务进程的生命周期统计，见档位级表。",
        "",
        "## 场景级：逐次运行",
        "",
        "| 档位 | 场景 | 运行 | TTFT p50 ms | TPOT p50 ms | E2E p50 ms | 输出 tok/s | 命中率 | 窗口 s |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for profile, scenarios in result["series"].items():
        for scenario, detail in scenarios.items():
            for row in detail["per_run"]:
                lines.append(
                    "| {profile} | {scenario} | {run} | {ttft} | {tpot} | {e2e} | {otps} | {hit} | {wall} |".format(
                        profile=profile, scenario=scenario, run=row["run"][-8:],
                        ttft=row.get("ttft_p50_ms"), tpot=row.get("tpot_p50_ms"),
                        e2e=row.get("e2e_p50_ms"), otps=row.get("otps"),
                        hit=row.get("hit_ratio"), wall=row.get("measure_wall_s")))
    lines += ["", "## 场景级：候选相对基线的中位数比值（候选 / 基线）", "",
              "| 场景 | 档位 | 基线 | TTFT | TPOT | E2E | 输出 tok/s | 命中率 | 窗口 |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for entry in result["comparisons"]:
        metrics = entry["metrics"]
        lines.append(
            "| {scenario} | {profile} | {base} | {ttft} | {tpot} | {e2e} | {otps} | {hit} | {wall} |".format(
                scenario=entry["scenario"], profile=entry["profile"], base=entry["baseline"],
                ttft=_ratio(metrics, "ttft_p50_ms"), tpot=_ratio(metrics, "tpot_p50_ms"),
                e2e=_ratio(metrics, "e2e_p50_ms"), otps=_ratio(metrics, "otps"),
                hit=_ratio(metrics, "hit_ratio"), wall=_ratio(metrics, "measure_wall_s")))
    lines += ["", "## 档位级：逐次运行（整服务生命周期）", "",
              "| 档位 | 运行 | 淘汰次数 | 淘汰均值 ms | 淘汰 p99 ms | decode 间隔 p50 ms | idle 占比 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for profile, detail in result["profile_series"].items():
        for row in detail["per_run"]:
            lines.append(
                "| {profile} | {run} | {ev} | {mean} | {p99} | {gap} | {idle} |".format(
                    profile=profile, run=row["run"][-8:], ev=row.get("evictions"),
                    mean=row.get("evict_mean_ms"), p99=row.get("evict_p99_ms"),
                    gap=row.get("decode_gap_p50_ms"), idle=row.get("idle_ratio")))
    if result["profile_comparisons"]:
        lines += ["", "## 档位级：候选相对基线", "",
                  "| 档位 | 基线 | 淘汰次数 | 淘汰均值 | 淘汰 p99 | decode 间隔 p50 |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"]
        for entry in result["profile_comparisons"]:
            metrics = entry["metrics"]
            lines.append(
                "| {profile} | {base} | {ev} | {mean} | {p99} | {gap} |".format(
                    profile=entry["profile"], base=entry["baseline"],
                    ev=_ratio(metrics, "evictions"), mean=_ratio(metrics, "evict_mean_ms"),
                    p99=_ratio(metrics, "evict_p99_ms"),
                    gap=_ratio(metrics, "decode_gap_p50_ms")))
    events = result.get("events") or {}
    if events:
        lines += ["", "## 淘汰事件与候选结构计数（按运行）", "",
                  "| 档位 | 运行 | 淘汰事件 | 累计 ms | 最长 ms | 淘汰 token | 候选数最大 | 堆长最大 | 刷新 | 陈旧弹出 | 压缩 |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for profile, per_run in events.items():
            for run, item in per_run.items():
                lines.append(
                    "| {profile} | {run} | {ev} | {total} | {mx} | {tokens} | {cand} | {heap} | {refresh} | {stale} | {compact} |".format(
                        profile=profile, run=run[-8:], ev=item.get("evict_events", 0),
                        total=item.get("evict_total_ms"), mx=item.get("evict_max_ms"),
                        tokens=item.get("evicted_tokens_sum", "-"),
                        cand=item.get("candidates_max", "-"),
                        heap=item.get("heap_len_max", "-"),
                        refresh=item.get("heap_refreshes_sum", "-"),
                        stale=item.get("heap_stale_pops_sum", "-"),
                        compact=item.get("heap_compactions_sum", "-")))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V0.3 GPU result aggregation")
    parser.add_argument("--runs", nargs="+", required=True, help="回传的结果目录")
    parser.add_argument("--json", type=Path, default=None, help="输出 JSON 路径")
    parser.add_argument("--md", type=Path, default=None, help="输出 markdown 路径")
    args = parser.parse_args(argv)
    result = collect([Path(item) for item in args.runs])
    if args.json:
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    if args.md:
        args.md.write_text(render_markdown(result), encoding="utf-8")
    print(json.dumps({"runs": result["runs"],
                      "profiles": sorted(result["series"]),
                      "comparisons": len(result["comparisons"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
