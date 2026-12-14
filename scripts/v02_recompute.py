"""用当前分析口径重算已回传的 V0.2 结果，并列出与旧 summary.json 的差异。

用途：预热统计口径修正后（预热只参与 uid 配对、不进入任何指标；吞吐分母改用
正式测量窗口），需要在不重跑 GPU 实验的前提下刷新聚合摘要。本脚本只读原始
`client.jsonl` / `scheduler.jsonl` / `bench.json`，不修改它们，因此可以反复执行。

两类指标的处理方式不同：
- 可准确恢复：命中率、引擎 token 数、排队等待、调度到首 token、TTFT/TPOT 等
  逐请求统计。它们只依赖原始逐请求记录，重算结果与旧值同源可比。
- 不可准确恢复：输出吞吐。旧 `bench.json` 没有记录预热结束时刻（`measure_wall_s`），
  正式窗口无法还原，因此 `analyze` 会回落到含预热的 `wall_s` 并把
  `throughput_basis` 标为 `legacy_wall_includes_warmup`，需要补跑才能修正。

用法（本地，指向已回传的结果目录）：

    uv run --frozen --no-sync --offline python scripts/v02_recompute.py \
        --out results/returned/v02-server-<...> [--report]

加 `--report` 时打印新旧对照，便于核对哪些数值发生了变化、变化幅度多少。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v02_analyze  # noqa: E402


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def scenario_deltas(old: dict, new: dict) -> list[dict]:
    """逐档位逐场景对比新旧引擎侧与客户端指标，只保留有变化的项。"""
    rows: list[dict] = []
    for profile, scenarios in new.get("scenarios", {}).items():
        for scenario, detail in scenarios.items():
            old_entry = ((old.get("scenarios", {}).get(profile) or {}).get(scenario) or {})
            old_engine = old_entry.get("engine") or {}
            new_engine = detail.get("engine") or {}
            new_client = detail.get("client") or {}
            if not old_engine:
                continue
            changed = {
                "hit": (old_engine.get("cache_hit_ratio"), new_engine.get("cache_hit_ratio")),
                "engine_tokens": (old_engine.get("engine_tokens"), new_engine.get("engine_tokens")),
                "queue_p50": ((old_engine.get("queue_ms") or {}).get("p50"),
                              (new_engine.get("queue_ms") or {}).get("p50")),
                "prefill_p50": ((old_engine.get("prefill_to_first_token_ms") or {}).get("p50"),
                                (new_engine.get("prefill_to_first_token_ms") or {}).get("p50")),
            }
            if all(a == b for a, b in changed.values()):
                continue
            rows.append({
                "profile": profile, "scenario": scenario,
                **{f"{key}_old": pair[0] for key, pair in changed.items()},
                **{f"{key}_new": pair[1] for key, pair in changed.items()},
                "throughput_basis": new_client.get("throughput_basis"),
                "warmup_rows": new_engine.get("warmup_rows"),
            })
    return rows


def recompute(out: Path, report: bool, write: bool) -> int:
    old = load_json(out / "summary.json")
    summary = v02_analyze.analyze(out)
    deltas = scenario_deltas(old, summary)

    if write:
        (out / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (out / "summary.md").write_text(v02_analyze.render_markdown(summary), encoding="utf-8")
        action = "已写入"
    else:
        action = "仅预览（未写入，加 --write 才落盘）"

    print(f"[v02-recompute] {out}：{len(deltas)} 个档位/场景组合的指标有变化，{action}",
          flush=True)
    if report:
        for row in deltas:
            print(f"  {row['profile']:12s} {row['scenario']:13s} "
                  f"命中率 {row['hit_old']} -> {row['hit_new']}，"
                  f"引擎 token {row['engine_tokens_old']} -> {row['engine_tokens_new']}，"
                  f"排队 p50 {row['queue_p50_old']} -> {row['queue_p50_new']}，"
                  f"调度到首 token p50 {row['prefill_p50_old']} -> {row['prefill_p50_new']}，"
                  f"预热行 {row['warmup_rows']}，吞吐口径 {row['throughput_basis']}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="按当前口径重算 V0.2 结果")
    parser.add_argument("--out", required=True, nargs="+",
                        help="一个或多个已回传的结果目录")
    parser.add_argument("--report", action="store_true", help="打印新旧指标对照")
    parser.add_argument("--write", action="store_true",
                        help="覆盖写入 summary.json/summary.md；默认只预览，"
                             "避免无意改动 SHA256SUMS 覆盖的原始产物")
    args = parser.parse_args()
    for raw in args.out:
        recompute(Path(raw), args.report, args.write)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
