"""Mooncake Trace 适配（CPU 即可运行）。

把 Mooncake FAST25 的公开 trace 转成 AgentServe 能理解、能回放的结构化负载：

1. 按固定 commit 从 raw.githubusercontent.com 下载三份 jsonl（带 SHA256 校验，
   默认使用 conversation_trace，也就是论文里"对话式 Agent 负载"的代表），
   缓存到 ``~/.cache/agentserve/mooncake/``，避免重复下载；
2. 校验字段不变式 ``len(hash_ids) == ceil(input_length / 512)``，统计长度、
   到达时间与按 hash 链 trie 计算的前缀复用率（与论文 §5.2.1 交叉验证）；
3. 用确定性随机数把每个 hash id 重建为 512 个 Qwen3 词表内的 token，拼出
   prompt 文本，再走与真实服务一致的 chat template + tokenizer 得到实测长度，
   记录"目标长度 vs 实测长度"的偏差和共享前缀在 token 级的保持程度。

必须如实记录的偏差（写进 trace.json 与文档）：token 是重建的、没有真实语义；
到达时间戳只有约 3 秒的桶；prefix 命中率是块级结构估计而不是真实 KV 命中率；
本适配不宣称复现 Kimi 的生产性能，只能作为"结构化合成负载回放"。

用法（服务器 venv，CPU 或 GPU 均可）：

    python scripts/v02_trace.py --out results/.../trace \
        --tokenizer results/.../model-path.txt 的内容 --sample 200 --scale 0.1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import urllib.error
import urllib.request
from pathlib import Path

TRACE_COMMIT = "3cca71daccf2"
TRACE_BLOCK = 512
TRACE_BASE = (
    "https://raw.githubusercontent.com/kvcache-ai/Mooncake/"
    f"{TRACE_COMMIT}/FAST25-release/traces"
)
TRACE_FILES = {
    # 文件: (记录数, 字节数, 目录最后变更的 commit 下核对的 SHA256)
    "conversation": (
        "conversation_trace.jsonl",
        12031,
        "b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df",
    ),
    "toolagent": (
        "toolagent_trace.jsonl",
        23608,
        "48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71",
    ),
    "synthetic": (
        "synthetic_trace.jsonl",
        3993,
        "bd070915a98fc0ed264d7cfef2ce746002eb3076a695ec31ba2674c0111ec131",
    ),
}


def cache_dir() -> Path:
    base = os.environ.get("HF_HOME")
    root = Path(base) if base else Path.home() / ".cache" / "agentserve"
    return root / "mooncake"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(kind: str, directory: Path | None = None, force: bool = False) -> tuple[Path, str]:
    """下载并校验一份 trace，返回（本地路径, SHA256）。"""
    filename, records, expected = TRACE_FILES[kind]
    directory = directory or cache_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    if path.exists() and not force and file_sha256(path) == expected:
        return path, expected
    url = f"{TRACE_BASE}/{filename}"
    print(f"[trace] 下载 {url}")
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            payload = response.read()
    except (urllib.error.URLError, OSError) as error:
        raise SystemExit(f"[trace] 下载失败：{error}；可改用 --trace-file 指定本地副本")
    path.write_bytes(payload)
    digest = file_sha256(path)
    if digest != expected:
        raise SystemExit(f"[trace] SHA256 不符：期望 {expected}，实际 {digest}")
    print(f"[trace] {filename} 校验通过：{len(payload)} 字节，目标 {records} 条")
    return path, digest


def load(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _length_stats(values: list[int]) -> dict:
    def pct(sorted_values: list[int], ratio: float) -> float:
        position = (len(sorted_values) - 1) * ratio
        lower = int(position)
        upper = min(lower + 1, len(sorted_values) - 1)
        weight = position - lower
        return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight

    ordered = sorted(values)
    return {
        "count": len(ordered),
        "mean": round(sum(ordered) / len(ordered), 1),
        "p50": round(pct(ordered, 0.50), 1),
        "p90": round(pct(ordered, 0.90), 1),
        "p99": round(pct(ordered, 0.99), 1),
        "max": ordered[-1],
    }


def check_records(records: list[dict], block: int = TRACE_BLOCK) -> dict:
    """校验字段不变式并统计长度、时间与前缀复用（块级与 token 级）。"""
    seen: set[int] = set()
    violations = 0
    total_tokens = 0
    matched_tokens = 0
    total_blocks = 0
    matched_blocks = 0
    input_lengths: list[int] = []
    output_lengths: list[int] = []
    timestamps: list[int] = []
    for record in records:
        try:
            timestamp = int(record["timestamp"])
            input_length = int(record["input_length"])
            output_length = int(record["output_length"])
            hash_ids = [int(value) for value in record["hash_ids"]]
        except (KeyError, TypeError, ValueError):
            violations += 1
            continue
        if len(hash_ids) != -(-input_length // block):
            violations += 1
        input_lengths.append(input_length)
        output_lengths.append(output_length)
        timestamps.append(timestamp)
        total_tokens += input_length
        total_blocks += len(hash_ids)
        for index, hash_id in enumerate(hash_ids):
            if hash_id in seen:
                shared = block * (index + 1)
                matched_blocks += 1
                matched_tokens += min(input_length, shared) - min(input_length, shared - block)
            seen.add(hash_id)
    timestamps.sort()
    mods: dict[int, int] = {}
    for timestamp in timestamps:
        key = timestamp % 1000
        mods[key] = mods.get(key, 0) + 1
    top_mods = sorted(mods.items(), key=lambda item: -item[1])[:4]
    unique_ts = len(set(timestamps))
    return {
        "records": len(records),
        "violations": violations,
        "block": block,
        "total_input_tokens": total_tokens,
        "total_blocks": total_blocks,
        "matched_blocks": matched_blocks,
        "block_hit_ratio": round(matched_blocks / total_blocks, 4) if total_blocks else 0.0,
        "token_hit_ratio": round(matched_tokens / total_tokens, 4) if total_tokens else 0.0,
        "input_length": _length_stats(input_lengths) if input_lengths else {},
        "output_length": _length_stats(output_lengths) if output_lengths else {},
        "timestamp": {
            "span_s": round((timestamps[-1] - timestamps[0]) / 1000.0, 1) if timestamps else 0.0,
            "unique": unique_ts,
            "top_mod_1000": [[key, count] for key, count in top_mods],
        },
    }


def sample_records(records: list[dict], count: int, seed: int,
                   max_input: int | None = None) -> list[dict]:
    """均匀抽样；可丢弃超过 max_input 的长请求（不改变抽取规则之外的任何字段）。"""
    pool = records
    if max_input is not None:
        pool = [record for record in records if int(record["input_length"]) <= max_input]
    count = min(count, len(pool))
    picked = random.Random(seed).sample(pool, count)
    return sorted(picked, key=lambda record: (int(record["timestamp"]), int(record["input_length"])))


def block_tokens(records: list[dict], vocab_size: int, block: int = TRACE_BLOCK,
                 seed: int = 7) -> dict[int, list[int]]:
    """为每个 hash id 生成确定性 token 块；同一 hash id 在任何请求里都是同一段内容。"""
    table: dict[int, list[int]] = {}
    for record in records:
        for hash_id in (int(value) for value in record["hash_ids"]):
            if hash_id in table:
                continue
            rng = random.Random(seed * 1_000_003 + hash_id)
            table[hash_id] = [rng.randrange(vocab_size) for _ in range(block)]
    return table


def prompt_tokens(record: dict, table: dict[int, list[int]]) -> list[int]:
    target = int(record["input_length"])
    tokens: list[int] = []
    for hash_id in (int(value) for value in record["hash_ids"]):
        tokens.extend(table[hash_id])
    return tokens[:target]


def longest_common_prefix(first: list[int], second: list[int],
                          limit: int | None = None) -> int:
    length = min(len(first), len(second), limit if limit is not None else 1 << 30)
    index = 0
    while index < length and first[index] == second[index]:
        index += 1
    return index


def reconstruct(records: list[dict], block: int, seed: int, vocab_size: int,
                tokenizer, limit_pairs: int = 20000) -> dict:
    """重建 prompt 文本，测量 chat template 后的实测长度与共享前缀偏差。"""
    from v02_bench import prompt_ids

    table = block_tokens(records, vocab_size=vocab_size, block=block, seed=seed)
    targets: list[int] = []
    measured: list[int] = []
    encoded: list[list[int]] = []
    chains: list[list[int]] = []
    for record in records:
        tokens = prompt_tokens(record, table)
        text = tokenizer.decode(tokens, skip_special_tokens=False)
        ids = prompt_ids(tokenizer, [{"role": "user", "content": text}])
        targets.append(int(record["input_length"]))
        measured.append(len(ids))
        encoded.append(ids)
        chains.append([int(value) for value in record["hash_ids"]])

    pairs = 0
    pair_deviation: list[int] = []
    expected_shares: list[int] = []
    actual_shares: list[int] = []
    for left in range(len(records)):
        for right in range(left + 1, len(records)):
            shared = 0
            for first, second in zip(chains[left], chains[right]):
                if first != second:
                    break
                shared += 1
            if not shared:
                continue
            expected = min(shared * block,
                           targets[left], targets[right])
            # 只比较"需求前缀"范围内的 token；模板与后缀不影响这段公共前缀
            actual = longest_common_prefix(encoded[left], encoded[right], expected)
            expected_shares.append(expected)
            actual_shares.append(actual)
            pair_deviation.append(expected - actual)
            pairs += 1
            if pairs >= limit_pairs:
                break
        if pairs >= limit_pairs:
            break

    deltas = [measured_value - target for target, measured_value in zip(targets, measured)]
    return {
        "vocab_size": vocab_size,
        "target_length": {
            "mean": round(sum(targets) / len(targets), 1) if targets else 0.0,
            "max": max(targets) if targets else 0,
        },
        "measured_length": {
            "mean": round(sum(measured) / len(measured), 1) if measured else 0.0,
            "max": max(measured) if measured else 0,
        },
        "delta": {
            "count": len(deltas),
            "mean": round(sum(deltas) / len(deltas), 2) if deltas else 0.0,
            "min": min(deltas) if deltas else 0,
            "max": max(deltas) if deltas else 0,
        },
        "shared_prefix": {
            "pairs": pairs,
            "expected_tokens_mean": round(sum(expected_shares) / pairs, 1) if pairs else 0.0,
            "actual_tokens_mean": round(sum(actual_shares) / pairs, 1) if pairs else 0.0,
            "deviation_mean": round(sum(pair_deviation) / pairs, 2) if pairs else 0.0,
            "deviation_max": max(pair_deviation) if pair_deviation else 0,
        },
    }


def replay_plan(records: list[dict], scale: float, block: int,
                vocab_size: int, tokenizer, table_seed: int = 7) -> dict:
    """生成回放用 spec：时间轴按 scale 缩放，prompt 由重建文本给出。"""
    table = block_tokens(records, vocab_size=vocab_size, block=block, seed=table_seed)
    if not records:
        return {"scale": scale, "requests": []}
    start = min(int(record["timestamp"]) for record in records)
    requests = []
    for index, record in enumerate(records):
        tokens = prompt_tokens(record, table)
        text = tokenizer.decode(tokens, skip_special_tokens=False)
        requests.append({
            "index": index,
            "arrival_s": round((int(record["timestamp"]) - start) / 1000.0 * scale, 3),
            "input_length": int(record["input_length"]),
            "max_tokens": int(record["output_length"]),
            "messages": [{"role": "user", "content": text}],
        })
    return {
        "scale": scale,
        "span_s": requests[-1]["arrival_s"] if requests else 0.0,
        "requests": requests,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="输出目录（写入 trace.json/plan.json）")
    parser.add_argument("--trace", default="conversation",
                        choices=sorted(TRACE_FILES), help="使用哪份 trace")
    parser.add_argument("--trace-file", default=None, help="本地 jsonl 副本（跳过下载）")
    parser.add_argument("--sample", type=int, default=200, help="重建/回放抽样的请求数")
    parser.add_argument("--scale", type=float, default=0.1, help="到达时间轴缩放系数")
    parser.add_argument("--max-input", type=int, default=8192,
                        help="丢弃超过该输入长度的请求；0 表示不丢弃")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tokenizer", default=None,
                        help="模型目录；给出时执行 tokenizer 重建与偏差测量")
    parser.add_argument("--plan", action="store_true", help="同时输出回放 spec")
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    source = {"kind": args.trace}
    if args.trace_file:
        path = Path(args.trace_file)
        source["path"] = str(path)
        expected = TRACE_FILES[args.trace][2]
        digest = file_sha256(path)
        source["sha256"] = digest
        if digest != expected:
            print(f"[trace] 警告：{path} 的 SHA256 与固定版本不一致（{digest}）")
    else:
        path, digest = fetch(args.trace)
        source.update({"url": f"{TRACE_BASE}/{TRACE_FILES[args.trace][0]}",
                       "commit": TRACE_COMMIT, "sha256": digest})
    records = load(path)
    checked = check_records(records)
    print(f"[trace] {len(records)} 条，违例 {checked['violations']}，"
          f"token 级前缀复用 {checked['token_hit_ratio']:.1%}")

    max_input = args.max_input or None
    sample = sample_records(records, args.sample, args.seed, max_input)
    result = {
        "source": source,
        "checks": checked,
        "sampling": {
            "records": len(records),
            "sample": len(sample),
            "seed": args.seed,
            "max_input": max_input,
            "rule": "uniform = random.Random(seed).sample(过滤后记录)",
        },
        "notes": [
            "token 内容由确定性 RNG 重建，没有真实语义；只保证块级哈希结构一致。",
            "到达时间戳原始精度约 3 秒一桶，毫秒级到达分布不可恢复。",
            "token 级前缀复用率是块级结构估计，不等于真实 KV Cache 命中率。",
            "本适配用于结构化合成负载回放，不宣称复现 Kimi 的生产性能。",
        ],
    }
    if args.tokenizer:
        from v02_bench import load_tokenizer

        tokenizer = load_tokenizer(args.tokenizer)
        vocab_size = len(tokenizer)
        result["reconstruction"] = reconstruct(
            sample, block=TRACE_BLOCK, seed=args.seed,
            vocab_size=vocab_size, tokenizer=tokenizer)
        if args.plan:
            plan = replay_plan(sample, args.scale, TRACE_BLOCK, vocab_size, tokenizer)
            (out / "plan.json").write_text(
                json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    (out / "trace.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    print(f"[trace] 已写入 {out / 'trace.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
