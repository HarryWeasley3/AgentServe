"""V0.2 跨档位输出一致性检查。

目的：在贪心解码（temperature=0、top_k=1）下，同一 prompt 无论走 radix 前缀
缓存、naive 无缓存，还是关闭 overlap 调度，都应该生成同样的 token 序列。如果
不同档位对同一 prompt 的输出哈希不一致，说明前缀复用、页管理或调度顺序改变
了推理语义，性能数据也就不再可信。这个脚本只读回传的 `client.jsonl`，属于
离线分析，不需要 GPU。

客户端在 `v02_bench.Client.chat()` 里为每条响应记录 `text_sha256`（只存哈希，
不存全文），这里按 request key 对齐两侧记录并统计一致率。

用法（本地，对已回传的结果目录）：

    uv run python scripts/v02_correctness.py --run results/returned/v02-server-<...>

输出 `correctness.json` 与 `correctness.md`，可直接作为正确性证据引用。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

BASE = "radix"


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def index_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """按 request key 建索引；预热请求单独返回，避免污染正式比较。"""
    real = {row["key"]: row for row in rows if not row.get("warmup")}
    return real


def describe(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"requests": len(rows), "errors": sum(1 for row in rows if row.get("error"))}


def compare(left: dict[str, dict[str, Any]], right: dict[str, dict[str, Any]]) -> dict[str, Any]:
    common = sorted(set(left) & set(right))
    same_text = 0
    same_tokens = 0
    unavailable = 0
    mismatches: list[dict[str, Any]] = []
    for key in common:
        a, b = left[key], right[key]
        tokens_equal = a.get("ntokens") == b.get("ntokens")
        same_tokens += int(tokens_equal)
        ha, hb = a.get("text_sha256"), b.get("text_sha256")
        if not ha or not hb:
            unavailable += 1
            continue
        if ha == hb:
            same_text += 1
        elif len(mismatches) < 5:
            mismatches.append({
                "key": key,
                "left_tokens": a.get("ntokens"),
                "right_tokens": b.get("ntokens"),
                "left_sha256": ha,
                "right_sha256": hb,
                "left_chars": a.get("text_chars"),
                "right_chars": b.get("text_chars"),
            })
    compared = len(common) - unavailable
    return {
        "compared": compared,
        "missing_left": len(set(right) - set(left)),
        "missing_right": len(set(left) - set(right)),
        "text_equal": same_text,
        "text_equal_ratio": round(same_text / compared, 4) if compared else None,
        "tokens_equal": same_tokens,
        "tokens_equal_ratio": round(same_tokens / len(common), 4) if common else None,
        "hash_unavailable": unavailable,
        "mismatch_examples": mismatches,
    }


def repeat_consistency(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """同一档位内重复出现的 prompt（如 S3 复用场景）应当得到相同输出。

    radix 档位第 2、3 次请求整段命中缓存，只有第 1 次真正做 prefill；如果缓存复用
    正确，贪心解码下 3 次应当同文。把首次哈希作为基准，记录后续哪些次偏离。
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("warmup") or not row.get("text_sha256"):
            continue
        groups.setdefault(row["key"], []).append(row)
    unstable: list[dict[str, Any]] = []
    for key, group in groups.items():
        hashes = [row.get("text_sha256") for row in group]
        if len(set(hashes)) > 1:
            unstable.append({
                "key": key,
                "occurrences": len(group),
                "hashes": hashes,
                "ntokens": [row.get("ntokens") for row in group],
            })
    return {
        "repeated_prompts": sum(1 for group in groups.values() if len(group) > 1),
        "inconsistent_prompts": len(unstable),
        "examples": unstable[:3],
    }


def scenario_names(profiles_dir: Path, profiles: list[str]) -> list[str]:
    names: set[str] = set()
    for profile in profiles:
        root = profiles_dir / profile / "scenarios"
        if root.is_dir():
            names.update(p.name for p in root.iterdir() if p.is_dir())
    return sorted(names)


def baseline_for(scenario: str, profiles_dir: Path, profiles: list[str]) -> str | None:
    """为每个场景挑选比较基线。

    radix 档位覆盖的是基础负载；S3-reuse 只在 reuse-radix / reuse-naive 两个档位里
    跑，所以不能写死 BASE，必须按"该场景存在且名字带 radix"的规则挑选。等价命名
    使 reuse-radix 成为 S3-reuse 的基线，radix 仍是其余场景的基线。
    """
    present = [profile for profile in profiles
               if (profiles_dir / profile / "scenarios" / scenario / "client.jsonl").is_file()]
    if BASE in present:
        return BASE
    for profile in present:
        if "radix" in profile:
            return profile
    # V0.3 的 pressure 组用 2048 页池复现高频淘汰，档位名为 pressure /
    # pressure-set / pressure-heap；这些名字不含 radix，但 pressure 是原版基线。
    if "pressure" in present:
        return "pressure"
    return None


def analyze(root: Path) -> dict[str, Any]:
    profiles_dir = root / "profiles"
    if not profiles_dir.is_dir():
        raise FileNotFoundError(f"missing profiles directory under {root}")
    profiles = sorted(p.name for p in profiles_dir.iterdir() if p.is_dir())
    result: dict[str, Any] = {"run": root.name, "profiles": profiles, "scenarios": {}}
    for scenario in scenario_names(profiles_dir, profiles):
        entry: dict[str, Any] = {}
        for profile in profiles:
            path = profiles_dir / profile / "scenarios" / scenario / "client.jsonl"
            if not path.is_file():
                continue
            rows = load_rows(path)
            entry[profile] = {"rows": rows, "index": index_rows(rows), "summary": describe(rows)}
        baseline = baseline_for(scenario, profiles_dir, profiles)
        if baseline is None or baseline not in entry:
            continue
        for profile in profiles:
            if profile == baseline or profile not in entry:
                continue
            entry[profile]["compare_to_baseline"] = compare(
                entry[baseline]["index"], entry[profile]["index"]
            )
        for profile in profiles:
            if profile in entry:
                entry[profile]["repeat_consistency"] = repeat_consistency(entry[profile]["rows"])
        entry = {profile: {k: v for k, v in value.items() if k not in ("rows", "index")}
                 for profile, value in entry.items()}
        entry["baseline"] = baseline
        result["scenarios"][scenario] = entry
    return result


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# V0.2 跨档位输出一致性",
        "",
        "贪心解码下同一 prompt 在不同缓存/调度档位应生成相同 token 序列。"
        "表内为与基线档位逐请求比较的结果（只统计非预热请求）；基础场景以 radix "
        "为基线，S3-reuse 等只在复用档位出现的场景以 reuse-radix 为基线。"
        "末尾一列统计同一档位内重复出现的 prompt 是否得到不同输出。",
        "",
        f"- 结果目录：`{summary['run']}`",
        f"- 档位：{', '.join(summary['profiles'])}",
        "",
    ]
    for scenario, entry in summary["scenarios"].items():
        baseline = entry.get("baseline", BASE)
        lines += [f"## {scenario}（基线：{baseline}）", ""]
        lines += ["| 档位 | 请求数 | 错误数 | 比较数 | 文本一致 | 文本一致率 | token 数一致 | 重复 prompt 不一致 |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for profile, value in entry.items():
            if profile == "baseline":
                continue
            cmp_ = value.get("compare_to_baseline", {})
            repeat = value.get("repeat_consistency", {})
            lines.append(
                "| {profile} | {rows} | {errors} | {compared} | {equal} | {ratio} | {tokens} | {repeat} |".format(
                    profile=profile,
                    rows=value["summary"]["requests"],
                    errors=value["summary"]["errors"],
                    compared=cmp_.get("compared", "-"),
                    equal=cmp_.get("text_equal", "-"),
                    ratio=cmp_.get("text_equal_ratio", "-"),
                    tokens=cmp_.get("tokens_equal_ratio", "-"),
                    repeat=repeat.get("inconsistent_prompts", "-"),
                )
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V0.2 cross-profile output consistency check")
    parser.add_argument("--run", type=Path, required=True, help="回传的结果目录")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    summary = analyze(args.run)
    out = args.out or args.run
    out.mkdir(parents=True, exist_ok=True)
    (out / "correctness.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "correctness.md").write_text(render_markdown(summary), encoding="utf-8")
    for scenario, entry in summary["scenarios"].items():
        baseline = entry.get("baseline", BASE)
        for profile, value in entry.items():
            if profile == "baseline":
                continue
            cmp_ = value.get("compare_to_baseline")
            if cmp_ is not None:
                print(
                    f"{scenario} {profile} (baseline {baseline}): compared={cmp_['compared']} "
                    f"text_equal={cmp_['text_equal']} ratio={cmp_['text_equal_ratio']} "
                    f"hash_unavailable={cmp_['hash_unavailable']}"
                )
            repeat = value.get("repeat_consistency") or {}
            if repeat.get("repeated_prompts"):
                print(
                    f"{scenario} {profile}: repeated={repeat['repeated_prompts']} "
                    f"inconsistent={repeat['inconsistent_prompts']}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
