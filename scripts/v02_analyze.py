"""V0.2 实验分析：把客户端原始记录与调度器探针事件合并成可复核的指标。

只使用标准库，因此回传结果后可以在 Windows 开发机上重新计算，不依赖实验机
的 venv。输入是 scripts/v02.py 产生的目录结构：

    <out>/run.json
    <out>/profiles/<profile>/scheduler.jsonl
    <out>/profiles/<profile>/scenarios/<scenario>/client.jsonl
    <out>/profiles/<profile>/scenarios/<scenario>/bench.json
    <out>/profiles/<profile>/gpu.csv

输出 <out>/summary.json 与 <out>/summary.md。所有指标都是"从原始记录重算"
得到，不读取任何中间汇总，避免二次加工造成不可追溯。
"""

from __future__ import annotations

import argparse
import bisect
import json
import sys
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    records = []
    if not path.exists():
        return records
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def percentile(values, q: float):
    items = sorted(value for value in values if value is not None)
    if not items:
        return None
    if len(items) == 1:
        return items[0]
    position = (len(items) - 1) * q
    low = int(position)
    high = min(low + 1, len(items) - 1)
    fraction = position - low
    return items[low] * (1 - fraction) + items[high] * fraction


def stats(values) -> dict:
    items = [value for value in values if value is not None]
    if not items:
        return {"count": 0}
    return {
        "count": len(items),
        "mean": round(sum(items) / len(items), 3),
        "p50": round(percentile(items, 0.5), 3),
        "p90": round(percentile(items, 0.9), 3),
        "p95": round(percentile(items, 0.95), 3),
        "p99": round(percentile(items, 0.99), 3),
        "max": round(max(items), 3),
        "min": round(min(items), 3),
    }


def index_events(events: list[dict]) -> dict:
    boot = None
    arrivals: dict[int, dict] = {}
    by_key: dict[str, list[int]] = {}
    schedules: dict[int, list[dict]] = {}
    tokens: dict[int, list[float]] = {}
    matches: dict[int, dict] = {}
    cache_events: dict[int, dict] = {}
    forward: dict[str, list[float]] = {}
    sync: dict[str, list[float]] = {}
    evicts: list[float] = []
    idle: list[float] = []
    schedule_events: list[dict] = []
    first_t = last_t = None
    for event in events:
        moment = event["t"]
        first_t = moment if first_t is None or moment < first_t else first_t
        last_t = moment if last_t is None or moment > last_t else last_t
        kind = event["e"]
        if kind == "boot":
            boot = event
        elif kind == "arrive":
            arrivals[event["uid"]] = event
            by_key.setdefault(event["key"], []).append(event["uid"])
        elif kind == "schedule":
            schedule_events.append(event)
            for req in event.get("reqs") or []:
                uid = req[0]
                schedules.setdefault(uid, []).append(
                    {"t": moment, "phase": event["phase"], "extend": req[1],
                     "cached_len": req[2], "device_len": req[3]})
        elif kind == "token":
            tokens.setdefault(event["uid"], []).append(moment)
        elif kind == "match":
            matches[event["uid"]] = event
        elif kind == "cache":
            cache_events[event["uid"]] = event
        elif kind == "forward":
            forward.setdefault(event["phase"], []).append(event["dt"])
        elif kind == "sync":
            sync.setdefault(event["phase"], []).append(event["dt"])
        elif kind == "evict":
            evicts.append(event["dt"])
        elif kind == "idle":
            idle.append((moment, event["dt"]))
    return {
        "boot": boot,
        "arrivals": arrivals,
        "by_key": by_key,
        "schedules": schedules,
        "tokens": tokens,
        "matches": matches,
        "cache": cache_events,
        "forward": forward,
        "sync": sync,
        "evicts": evicts,
        "idle": idle,
        "schedule_events": schedule_events,
        "first_t": first_t,
        "last_t": last_t,
    }


def engine_batch_summary(index: dict) -> dict:
    wall = None
    if index["first_t"] is not None:
        wall = index["last_t"] - index["first_t"]
    # idle 占比只在"第一个请求到达 → 最后一个 token"的窗口内有意义：
    # 启动加载、tokenizer 等纯 CPU 阶段的空闲属于服务生命周期，不是调度行为。
    window_start = index["first_t"]
    if index["arrivals"]:
        window_start = min(event["t"] for event in index["arrivals"].values())
    window = None if index["last_t"] is None else index["last_t"] - window_start
    prefill = [event["n"] for event in index["schedule_events"] if event["phase"] == "prefill"]
    decode = [event["n"] for event in index["schedule_events"] if event["phase"] == "decode"]
    idle_total = sum(dt for _, dt in index["idle"])
    idle_window = sum(dt for moment, dt in index["idle"] if moment >= window_start)
    ordered = sorted(index["schedule_events"], key=lambda event: event["t"])
    decode_events = [event for event in ordered if event["phase"] == "decode"]
    prefill_times = [event["t"] for event in ordered if event["phase"] == "prefill"]
    gaps: list[float] = []
    interleaved = 0
    for earlier, later in zip(decode_events, decode_events[1:]):
        gaps.append((later["t"] - earlier["t"]) * 1000)
        lo, hi = earlier["t"], later["t"]
        if bisect.bisect_right(prefill_times, hi) > bisect.bisect_right(prefill_times, lo):
            interleaved += 1
    return {
        "wall_s": None if wall is None else round(wall, 3),
        "window_s": None if window is None else round(window, 3),
        "prefill_batches": len(prefill),
        "prefill_batch_sizes": stats(prefill),
        "decode_batches": len(decode),
        "decode_batch_sizes": stats(decode),
        "decode_gap_ms": stats(gaps),
        "decode_steps_measured": len(gaps),
        "decode_steps_with_prefill": interleaved,
        "prefill_share_of_decode_gaps": None if not gaps else round(interleaved / len(gaps), 4),
        "forward_ms": {phase: stats([dt * 1000 for dt in values])
                       for phase, values in index["forward"].items()},
        "sync_ms": {phase: stats([dt * 1000 for dt in values])
                    for phase, values in index["sync"].items()},
        "evictions": len(index["evicts"]),
        "evict_ms": stats([dt * 1000 for dt in index["evicts"]]),
        "idle_s": round(idle_total, 3),
        "idle_window_s": round(idle_window, 3),
        "idle_ratio": None if not window else round(idle_window / window, 4),
        "idle_events": len(index["idle"]),
        "schedule_overhead_ms": stats([event["dt"] * 1000 for event in index["schedule_events"]]),
    }


def request_metrics(index: dict, rows: list[dict]) -> dict:
    """把客户端记录与引擎侧 uid 配对，得到逐请求的分解指标。

    预热请求只参与 uid 配对（它们确实占用了引擎侧 uid），但不进入任何统计：
    命中率、排队等待、调度到首 token、引擎 token 数都必须只反映正式请求，
    否则预热会同时污染分子与分母。
    """
    pairs = []
    used: set[int] = set()
    for row in rows:
        if row.get("error") or "key" not in row:
            continue
        key = row["key"]
        candidates = [uid for uid in index["by_key"].get(key, []) if uid not in used]
        if not candidates:
            pairs.append({"row": row, "uid": None})
            continue
        uid = candidates[0]
        used.add(uid)
        pairs.append({"row": row, "uid": uid})

    measured = [pair for pair in pairs if not pair["row"].get("warmup")]
    queue, prefill_to_token, server_tpot, decode_steps = [], [], [], []
    matched_tokens, input_tokens, token_mismatch = [], [], []
    step_deltas: list[int] = []
    engine_tokens = 0
    for pair in measured:
        row, uid = pair["row"], pair["uid"]
        if uid is None:
            continue
        arrival = index["arrivals"][uid]
        entries = index["schedules"].get(uid, [])
        prefill = [entry for entry in entries if entry["phase"] == "prefill"]
        first_schedule = prefill[0]["t"] if prefill else None
        token_times = index["tokens"].get(uid, [])
        engine_tokens += len(token_times)
        if first_schedule is not None:
            queue.append((first_schedule - arrival["t"]) * 1000)
        if first_schedule is not None and token_times:
            prefill_to_token.append((token_times[0] - first_schedule) * 1000)
        if len(token_times) >= 2:
            server_tpot.append((token_times[-1] - token_times[0]) * 1000 / (len(token_times) - 1))
        decode_steps.append(len([entry for entry in entries if entry["phase"] == "decode"]))
        matched = index["matches"].get(uid, {}).get("matched")
        if matched is not None:
            matched_tokens.append(matched)
            input_tokens.append(arrival["input_len"])
        if row.get("ntokens") is not None:
            step_deltas.append(len(token_times) - row["ntokens"])
        if row.get("ntokens") is not None and len(token_times) != row["ntokens"]:
            token_mismatch.append({"key": row["key"], "client": row["ntokens"],
                                   "engine": len(token_times)})
    hit_ratio = (sum(matched_tokens) / sum(input_tokens)) if input_tokens and sum(input_tokens) else None
    return {
        "requests": len(measured),
        "matched_to_engine": sum(1 for pair in measured if pair["uid"] is not None),
        "queue_ms": stats(queue),
        "prefill_to_first_token_ms": stats(prefill_to_token),
        "server_tpot_ms": stats(server_tpot),
        "decode_steps": stats(decode_steps),
        "engine_tokens": engine_tokens,
        "token_step_delta": stats(step_deltas),
        "matched_tokens": sum(matched_tokens),
        "input_tokens": sum(input_tokens),
        "cache_hit_ratio": None if hit_ratio is None else round(hit_ratio, 4),
        "token_count_mismatch": token_mismatch[:20],
        "token_count_mismatch_count": len(token_mismatch),
        "warmup_rows": len(pairs) - len(measured),
    }


def client_summary(rows: list[dict], wall_s: float) -> dict:
    """汇总客户端逐请求指标。

    `wall_s` 必须是**正式测量窗口**（预热结束到最后一个请求完成），不能是包含
    预热的整段场景耗时，否则吞吐分母被预热放大、正式吞吐被系统性低估。
    """
    usable = [row for row in rows if "key" in row and not row.get("warmup")]
    errors = [row for row in rows if row.get("error")]
    ttft = [row.get("ttft_ms") for row in usable if row.get("ttft_ms") is not None]
    tpot = [row.get("tpot_ms") for row in usable if row.get("tpot_ms") is not None]
    e2e = [row.get("e2e_ms") for row in usable if row.get("e2e_ms") is not None]
    out_tokens = sum(row.get("ntokens") or 0 for row in usable)
    in_tokens = sum(row.get("input_len") or 0 for row in usable)
    streams: dict[str, dict] = {}
    for row in usable:
        name = row.get("stream")
        if not name:
            continue
        item = streams.setdefault(name, {"requests": 0, "ttft_ms": [], "tpot_ms": []})
        item["requests"] += 1
        if row.get("ttft_ms") is not None:
            item["ttft_ms"].append(row["ttft_ms"])
        if row.get("tpot_ms") is not None:
            item["tpot_ms"].append(row["tpot_ms"])
    stream_stats = {
        name: {"requests": item["requests"],
               "ttft_ms": stats(item["ttft_ms"]),
               "tpot_ms": stats(item["tpot_ms"])}
        for name, item in streams.items()
    }
    return {
        "requests": len(rows),
        "usable": len(usable),
        "warmup": len(rows) - len(usable),
        "errors": len(errors),
        "error_samples": [row.get("error") for row in errors[:5]],
        "ttft_ms": stats(ttft),
        "tpot_ms": stats(tpot),
        "e2e_ms": stats(e2e),
        "steps_delta": stats([row.get("steps_delta") for row in usable
                              if row.get("steps_delta") is not None]),
        "streams": stream_stats,
        "input_tokens": in_tokens,
        "output_tokens": out_tokens,
        "measure_wall_s": wall_s,
        "input_token_rate": None if not wall_s else round(in_tokens / wall_s, 1),
        "output_token_rate": None if not wall_s else round(out_tokens / wall_s, 1),
        "request_rate": None if not wall_s else round(len(usable) / wall_s, 3),
    }


def gpu_summary(path: Path) -> dict:
    used, util, total = [], [], []
    if not path.exists():
        return {"samples": 0}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = [item.strip() for item in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            total.append(float(parts[1]))
            used.append(float(parts[2]))
            util.append(float(parts[4]))
        except ValueError:
            continue
    return {
        "samples": len(used),
        "memory_total_mib": total[0] if total else None,
        "memory_used_mib": stats(used),
        "utilization_pct": stats(util),
    }


def compare(left: dict, right: dict, keys) -> dict:
    result = {}
    for name in keys:
        a, b = left.get(name), right.get(name)
        if isinstance(a, dict) and isinstance(b, dict):
            result[name] = {"radix_p50": a.get("p50"), "naive_p50": b.get("p50"),
                            "ratio": None if not b.get("p50") else round(a["p50"] / b["p50"], 4)}
        else:
            result[name] = {"radix": a, "naive": b}
    return result


def analyze(out: Path) -> dict:
    profiles_dir = out / "profiles"
    run = json.loads((out / "run.json").read_text(encoding="utf-8")) if (out / "run.json").exists() else {}
    prepare = json.loads((out / "prepare.json").read_text(encoding="utf-8")) if (out / "prepare.json").exists() else {}
    result = {
        "measured_at_utc": None,
        "commit": run.get("commit") or prepare.get("commit"),
        "gpu_uuid": run.get("gpu_uuid"),
        "gpu": run.get("gpu"),
        "host": run.get("host"),
        "profiles": {},
        "scenarios": {},
    }
    for profile_dir in sorted(profiles_dir.glob("*")):
        if not profile_dir.is_dir():
            continue
        profile = profile_dir.name
        config = {}
        profile_json = profile_dir / "profile.json"
        if profile_json.exists():
            config = json.loads(profile_json.read_text(encoding="utf-8"))
        result["profiles"][profile] = {
            "config": config.get("config", {}),
            "server": {key: value for key, value in config.items()
                       if key in ("ready_s", "exit_code", "started_utc", "finished_utc",
                                  "cleanup", "bench_ok", "command")},
            "gpu": gpu_summary(profile_dir / "gpu.csv"),
        }
        events = load_jsonl(profile_dir / "scheduler.jsonl")
        index = index_events(events)
        if not events:
            result["profiles"][profile]["error"] = "缺少 scheduler.jsonl"
            continue
        result["profiles"][profile]["boot"] = index["boot"]
        result["profiles"][profile]["engine"] = engine_batch_summary(index)
        scenarios = {}
        for scenario_dir in sorted((profile_dir / "scenarios").glob("*")):
            if not scenario_dir.is_dir():
                continue
            rows = load_jsonl(scenario_dir / "client.jsonl")
            bench = json.loads((scenario_dir / "bench.json").read_text(encoding="utf-8"))
            # measure_wall_s 是预热结束后的正式窗口；旧结果目录只有含预热的
            # wall_s，此时吞吐按旧口径计算并在 summary 里显式标注，避免把两种
            # 分母混在一张表里比较。
            measure_wall = bench.get("measure_wall_s")
            legacy_wall = measure_wall is None
            wall = measure_wall if measure_wall is not None else (bench.get("wall_s") or 0.0)
            client = client_summary(rows, wall)
            client["throughput_basis"] = "legacy_wall_includes_warmup" if legacy_wall \
                else "measure_window_excludes_warmup"
            scenarios[scenario_dir.name] = {
                "client": client,
                "engine": request_metrics(index, rows),
                "bench": bench,
            }
        result["scenarios"][profile] = scenarios
    radix = result["scenarios"].get("radix", {})
    naive = result["scenarios"].get("naive", {})
    comparisons = {}
    for name in sorted(set(radix) & set(naive)):
        comparisons[name] = {
            "client": compare(radix[name]["client"], naive[name]["client"],
                              ["ttft_ms", "tpot_ms", "e2e_ms", "output_token_rate"]),
            "engine": compare(radix[name]["engine"], naive[name]["engine"],
                              ["prefill_to_first_token_ms", "server_tpot_ms", "cache_hit_ratio"]),
        }
    result["comparisons"] = comparisons
    result["measured_at_utc"] = __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ",
                                                           __import__("time").gmtime())
    return result


def render_markdown(summary: dict) -> str:
    lines = ["# V0.2 实验结果汇总（自动生成）", ""]
    lines.append(f"- 提交：`{summary.get('commit')}`")
    lines.append(f"- GPU UUID：`{summary.get('gpu_uuid')}`")
    gpu = summary.get("gpu") or {}
    if gpu:
        lines.append(f"- 显卡：{gpu.get('name')}，驱动 {gpu.get('driver')}，"
                     f"启动前整卡已用 {gpu.get('used_mib')} MiB / {gpu.get('total_mib')} MiB")
    lines.append(f"- 汇总时间：{summary.get('measured_at_utc')}（UTC）")
    lines.append("")
    for profile, data in summary.get("profiles", {}).items():
        boot = data.get("boot") or {}
        lines.append(f"## 档位 {profile}")
        lines.append("")
        if boot:
            lines.append(f"- 页数 {boot.get('num_pages')}，页大小 {boot.get('page_size')}，"
                         f"max_seq_len {boot.get('max_seq_len')}，max_running {boot.get('max_running_req')}，"
                         f"cache_type {boot.get('cache_type')}，"
                         f"KV 池 {boot.get('kv_pool_mib')} MiB（{boot.get('kv_bytes_per_token')} B/token）")
        engine = data.get("engine") or {}
        if engine:
            lines.append(f"- 服务端窗口 {engine.get('wall_s')} s，idle 占比 {engine.get('idle_ratio')}，"
                         f"prefill 批 {engine.get('prefill_batches')}，decode 批 {engine.get('decode_batches')}，"
                         f"淘汰次数 {engine.get('evictions')}")
            gap = engine.get("decode_gap_ms") or {}
            if gap.get("count"):
                lines.append(f"- decode 步间隔 p50/p95：{gap.get('p50')}/{gap.get('p95')} ms；"
                             f"被 prefill 打断的 decode 间隔占比 {engine.get('prefill_share_of_decode_gaps')}"
                             f"（{engine.get('decode_steps_with_prefill')}/{engine.get('decode_steps_measured')}）")
        gpu_data = data.get("gpu") or {}
        used = (gpu_data.get("memory_used_mib") or {})
        util = (gpu_data.get("utilization_pct") or {})
        if used.get("count"):
            lines.append(f"- 显存占用 p50/p95/max：{used.get('p50')}/{used.get('p95')}/{used.get('max')} MiB；"
                         f"GPU 利用率均值 {util.get('mean')}%，p95 {util.get('p95')}%（{used.get('count')} 个样本）")
        lines.append("")
        for scenario, detail in summary.get("scenarios", {}).get(profile, {}).items():
            client = detail["client"]
            engine = detail["engine"]
            lines.append(f"### {profile} / {scenario}")
            lines.append("")
            basis = client.get("throughput_basis")
            legacy = basis == "legacy_wall_includes_warmup"
            window_label = "场景总耗时（含预热，旧口径）" if legacy else "正式测量窗口"
            lines.append(f"- 请求 {client.get('requests')}（可用 {client.get('usable')}，"
                         f"预热 {client.get('warmup')}，失败 {client.get('errors')}），"
                         f"{window_label} {client.get('measure_wall_s')} s")
            ttft, tpot = client.get("ttft_ms") or {}, client.get("tpot_ms") or {}
            lines.append(f"- 客户端 TTFT p50/p95/p99：{ttft.get('p50')}/{ttft.get('p95')}/"
                         f"{ttft.get('p99')} ms；TPOT p50/p95/p99：{tpot.get('p50')}/"
                         f"{tpot.get('p95')}/{tpot.get('p99')} ms")
            note = "（旧口径：分母含预热，需补跑）" if legacy else ""
            lines.append(f"- 吞吐：输入 {client.get('input_token_rate')} tok/s，"
                         f"输出 {client.get('output_token_rate')} tok/s，"
                         f"{client.get('request_rate')} req/s{note}")
            queue, prefill = engine.get("queue_ms") or {}, engine.get("prefill_to_first_token_ms") or {}
            lines.append(f"- 引擎侧：排队等待 p50/p95 {queue.get('p50')}/{queue.get('p95')} ms，"
                         f"调度到首 token p50/p95 {prefill.get('p50')}/{prefill.get('p95')} ms，"
                         f"命中 token 占比 {engine.get('cache_hit_ratio')}")
            delta = engine.get("token_step_delta") or {}
            if delta.get("count"):
                lines.append(f"- token 步数（引擎-客户端）均值 {delta.get('mean')}、"
                             f"范围 {delta.get('min')}..{delta.get('max')}，"
                             f"不一致 {engine.get('token_count_mismatch_count')} 个"
                             f"（引擎 token {engine.get('engine_tokens')} 个）")
            streams = client.get("streams") or {}
            if streams:
                parts = []
                for name, item in streams.items():
                    ttft_s = item.get("ttft_ms") or {}
                    tpot_s = item.get("tpot_ms") or {}
                    parts.append(f"{name}（{item.get('requests')} 个请求）：TTFT p50/p95 "
                                 f"{ttft_s.get('p50')}/{ttft_s.get('p95')} ms，TPOT p50/p95 "
                                 f"{tpot_s.get('p50')}/{tpot_s.get('p95')} ms")
                lines.append("- 分流：" + "；".join(parts))
            lines.append("")
    comparisons = summary.get("comparisons") or {}
    if comparisons:
        lines.append("## radix 与 naive 对照（p50，比值 = radix / naive）")
        lines.append("")
        lines.append("| 场景 | TTFT ms | TPOT ms | 输出 tok/s | 调度到首 token ms | 命中率 |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for scenario, data in comparisons.items():
            client = data["client"]
            engine = data["engine"]
            def cell(item):
                if not isinstance(item, dict):
                    return "-"
                return f"{item.get('radix_p50')}/{item.get('naive_p50')}（{item.get('ratio')}×）"
            def flat(item):
                if not isinstance(item, dict):
                    return "-"
                return f"{item.get('radix')}/{item.get('naive')}"
            lines.append(f"| {scenario} | {cell(client.get('ttft_ms'))} | {cell(client.get('tpot_ms'))} | "
                         f"{flat(client.get('output_token_rate'))} | {cell(engine.get('prefill_to_first_token_ms'))} | "
                         f"{flat(engine.get('cache_hit_ratio'))} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="V0.2 实验分析")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    summary = analyze(out)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    (out / "summary.md").write_text(render_markdown(summary), encoding="utf-8")
    print(f"[v02-analyze] 写出 {out / 'summary.json'} 与 {out / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
