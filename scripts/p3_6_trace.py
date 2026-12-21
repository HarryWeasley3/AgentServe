"""P3.6 closed-session FreeInference plans; no tool content is executed/exported.

The release stores chained 16-token block IDs, not text.  We sample one endpoint
every ``input_block_stride`` blocks and encode it as eight safe Qwen token IDs.
With the default stride two and output divisor four, both input and output are
scaled by four.  This preserves exact equality of retained chained prefixes, but
does not recover text or preserve the original GPU workload.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REV = "f65ece8f88f53e3d4e86766b565b8bc3f79344b1"
WEEK = "2026-05-17_2026-05-23"
BASE = ("https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace/"
        f"resolve/{REV}/release/{WEEK}")
MANIFEST = "ee47aab41342750b6dd66388ee43891e4e0b28cdd203435b54ec9742528c5153"
SCHEMA = 3
MAX_ACTIVE = 4
MAX_SEQ_LEN = 8192
MAX_NUM_PAGES = 24576
MAX_SESSION_START_MS = 24 * 3600 * 1000
DAYS = ("2026-05-21", "2026-05-22", "2026-05-23")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def normalize_json(value):
    """Canonicalize JSON boundary types, including Counter's string keys."""
    if isinstance(value, dict):
        return {str(k): normalize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize_json(v) for v in value]
    if isinstance(value, bool) or value is None or isinstance(value, (str, int, float)):
        return value
    raise TypeError(f"non-JSON trace value: {type(value).__name__}")


def fetch(cache, name):
    path = cache / Path(name).name
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{BASE}/{name}", timeout=90) as response:
            data = response.read()
        with path.open("xb") as stream:
            stream.write(data)
    return path


def sessions(cache):
    """Verify the pinned week's uncompressed bytes, yielding complete roots."""
    import zstandard

    manifest = fetch(cache, "manifest.json").read_bytes()
    if digest(manifest) != MANIFEST:
        raise ValueError("unexpected FreeInference manifest")
    for name, spec in sorted(json.loads(manifest)["files"].items()):
        path = fetch(cache, name + ".zst")
        sha = hashlib.sha256()
        count = 0
        with path.open("rb") as src, zstandard.ZstdDecompressor().stream_reader(src) as z:
            for line in io.BufferedReader(z):
                sha.update(line)
                count += 1
                yield json.loads(line)
        if count != spec["lines"] or sha.hexdigest() != spec["sha256"]:
            raise ValueError(f"source integrity failure: {name}")


def block_tokens(block_id):
    # This is an injective encoding for the weekly range, not a tokenizer
    # inversion.  Keep IDs out of Qwen's >=151000 special-token region.
    if not isinstance(block_id, int) or not 0 <= block_id < 100_000_000:
        raise ValueError("invalid weekly block id")
    pair = (1000 + block_id % 10000, 10000 + block_id // 10000)
    # Repetition retains an injective ordered encoding.  It changes neither
    # source semantics nor the fact that text cannot be recovered from hashes.
    return pair * 4


def sample_endpoints(blocks, stride):
    if not blocks or stride < 1:
        raise ValueError("empty chain or invalid stride")
    # Do not add a separately sampled final partial group: its chained prefix
    # includes the preceding blocks, so keeping the last endpoint is enough.
    return [blocks[min(end + stride, len(blocks)) - 1]
            for end in range(0, len(blocks), stride)]


def tokens(blocks, stride=2):
    return [token for block in sample_endpoints(blocks, stride)
            for token in block_tokens(block)]


def common_prefix(left, right):
    n = 0
    for a, b in zip(left, right):
        if a != b:
            break
        n += 1
    return n


def has_subagent(session):
    return any(call.get("subagent") is not None
               for request in session["requests"]
               for call in request["tool_calls"])


def prepare_session(session, *, input_stride=2, output_divisor=4,
                    time_scale=1 / 120, wait_cap_s=60.0, max_seq_len=None,
                    num_pages=None):
    """Make a closed-loop session; return ``None`` for documented exclusions."""
    requests = session["requests"]
    if not requests or has_subagent(session):
        return None
    if any(r["provider_tokens"]["completion"] <= 0 for r in requests):
        # A forced one-token request would not be the observed zero-token call.
        return None
    rows = []
    previous_blocks = []
    previous = None
    for r in requests:
        blocks = r["block_ids"]
        if not blocks or (previous is not None and r["start_ms"] < previous["end_ms"]):
            raise ValueError("invalid session request ordering")
        sampled = sample_endpoints(blocks, input_stride)
        shared = common_prefix(previous_blocks, sampled)
        ids = [token for block in sampled for token in block_tokens(block)]
        output = r["provider_tokens"]["completion"]
        limit = math.ceil(output / output_divisor)
        if limit <= 0 or len(ids) + limit > (max_seq_len or MAX_SEQ_LEN):
            return None
        if num_pages is not None and len(ids) + limit > num_pages:
            return None
        raw_gap = max(0, r["start_ms"] - previous["end_ms"]) if previous else 0
        scaled_gap = raw_gap * time_scale
        replay_gap = min(scaled_gap, wait_cap_s * 1000)
        rows.append(dict(
            index=len(rows), step=r["step"], turn_index=r["turn_index"],
            start_ms=r["start_ms"], end_ms=r["end_ms"], source_ttft_ms=r["ttft_ms"],
            source_block_count=len(blocks),
            source_block_token_upper_bound=len(blocks) * 16,
            source_input=len(blocks) * 16, source_output=output, input_ids=ids,
            max_tokens=limit, dependency_wait_ms=raw_gap,
            replay_wait_ms=replay_gap, wait_capped=replay_gap < scaled_gap,
            step_trigger=r["step_trigger"], link_reason=r["link_reason"],
            mutation=r["mutation"], source_shared_blocks=shared,
            source_increment_blocks=max(0, len(sampled) - shared),
            replay_prefix_to_previous=shared * len(block_tokens(0)),
            replay_increment=len(ids) - shared * len(block_tokens(0)),
            source_prefix_to_previous=shared * len(block_tokens(0)),
            source_increment=len(ids) - shared * len(block_tokens(0)),
            input_scale_ratio=len(ids) / (len(blocks) * 16),
            output_scale_ratio=limit / output,
            tool_count=len(r["tool_calls"]),
            tool_result_tokens=sum(c.get("result_tokens") or 0 for c in r["tool_calls"]),
            tool_result_missing=sum(c.get("result_tokens") is None for c in r["tool_calls"]),
        ))
        previous_blocks, previous = sampled, r
    return dict(source_session_sha256=digest(session["session_id"].encode()),
                source_model=requests[0]["model"], source_harness=session["harness"],
                start_ms=requests[0]["start_ms"], end_ms=requests[-1]["end_ms"],
                requests=rows)


def quantiles(values):
    seq = sorted(values)
    if not seq:
        return None
    return {k: seq[math.ceil(len(seq) * p) - 1]
            for k, p in (("min", 1 / len(seq)), ("p50", .5),
                         ("p95", .95), ("max", 1))}


def describe(rows, sessions_):
    """Structural plan facts, never a prediction of live Radix Cache hits."""
    inputs = [len(r["input_ids"]) for s in sessions_ for r in s["requests"]]
    increments = [r["source_increment"] for s in sessions_ for r in s["requests"][1:]]
    shared = [r["source_prefix_to_previous"] for s in sessions_ for r in s["requests"][1:]]
    waits = [r["dependency_wait_ms"] for s in sessions_ for r in s["requests"][1:]]
    return dict(
        requests=len(rows), sessions=len(sessions_),
        input=quantiles(inputs), output=quantiles([r["max_tokens"] for r in rows]),
        source_input=quantiles([r["source_input"] for r in rows]),
        source_output=quantiles([r["source_output"] for r in rows]),
        input_scale_ratio=quantiles([r["input_scale_ratio"] for r in rows]),
        output_scale_ratio=quantiles([r["output_scale_ratio"] for r in rows]),
        subsequent_increment=quantiles(increments),
        source_prefix_to_previous=quantiles(shared),
        source_dependency_wait_ms=quantiles(waits),
        replay_wait_ms=quantiles([r["replay_wait_ms"] for s in sessions_
                                  for r in s["requests"][1:]]),
        capped_waits=sum(r["wait_capped"] for s in sessions_ for r in s["requests"]),
        total_input=sum(inputs), total_source_input=sum(r["source_input"] for r in rows),
        total_output=sum(r["max_tokens"] for r in rows),
        total_source_output=sum(r["source_output"] for r in rows),
        mutation_counts=Counter((r["mutation"] or {}).get("transition", "initial") for r in rows),
        increment_over_budget={str(n): sum(r["source_increment"] > n for r in rows)
                               for n in (128, 256, 512, 1024)},
        source_session_start_minutes=quantiles([s["at_ms"] / 60000 for s in sessions_]),
    )


def build(cache, out, *, day="2026-05-22", start_minute=0.0, end_minute=1440.0,
          input_stride=2, output_divisor=4, time_scale=1 / 120, wait_cap_s=60.0,
          max_active=MAX_ACTIVE, num_pages=MAX_NUM_PAGES, max_seq_len=MAX_SEQ_LEN,
          wait_scale=None, anchor_first=True):
    if wait_scale is None:
        wait_scale = time_scale
    if (not all(isinstance(x, (int, float)) and math.isfinite(x)
                for x in (time_scale, wait_scale, wait_cap_s))
            or not 1 <= max_active <= 16 or num_pages < max_seq_len
            or input_stride * 2 != output_divisor or output_divisor <= 0
            or time_scale <= 0 or wait_scale <= 0 or wait_cap_s <= 0):
        raise ValueError("invalid service capacity/scaling: "
                         f"stride={input_stride}, divisor={output_divisor}, "
                         f"active={max_active}, pages={num_pages}, seq={max_seq_len}, "
                         f"time={time_scale!r}, wait={wait_scale!r}, cap={wait_cap_s!r}")
    if not 0 <= start_minute < end_minute <= 1440:
        raise ValueError("invalid session-start window")
    origin = int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp() * 1000)
    counts = Counter()
    chosen = []
    for source in sessions(cache):
        if source["day"] != day:
            continue
        counts["root_sessions"] += 1
        counts["root_requests"] += len(source["requests"])
        if not origin + start_minute * 60000 <= source["start_ms"] < origin + end_minute * 60000:
            counts["outside_start_window"] += 1
            continue
        if has_subagent(source):
            counts["excluded_subagent"] += 1
            continue
        if any(r["provider_tokens"]["completion"] <= 0 for r in source["requests"]):
            counts["excluded_zero_output_session"] += 1
            continue
        prepared = prepare_session(source, input_stride=input_stride,
                                   output_divisor=output_divisor, time_scale=wait_scale,
                                   wait_cap_s=wait_cap_s, max_seq_len=max_seq_len,
                                   num_pages=num_pages)
        if prepared is None:
            counts["excluded_sequence_capacity"] += 1
            continue
        counts["included_requests"] += len(prepared["requests"])
        chosen.append(prepared)
    chosen.sort(key=lambda s: (s["start_ms"], s["source_session_sha256"]))
    if not chosen:
        raise ValueError("empty complete-session plan")
    rows = []
    for sid, session in enumerate(chosen):
        session["session"] = sid
        session["at_ms"] = round((session["start_ms"]
                                 - (chosen[0]["start_ms"] if anchor_first else origin)) * time_scale)
        if not 0 <= session["at_ms"] <= MAX_SESSION_START_MS:
            raise ValueError("session admission is outside the one-day envelope")
        for r in session["requests"]:
            r.update(index=len(rows), session=sid,
                     nominal_at_ms=round((r["start_ms"] - session["start_ms"]) * time_scale))
            rows.append(r)
    config = dict(day=day, start_minute=start_minute, end_minute=end_minute,
                  input_block_stride=input_stride, output_divisor=output_divisor,
                  time_scale=time_scale, wait_scale=wait_scale, wait_cap_s=wait_cap_s,
                  max_active=max_active, num_pages=num_pages, max_seq_len=max_seq_len,
                  tokens_per_sampled_block=8, anchor_first=anchor_first)
    data = b"".join((json.dumps(s, separators=(",", ":")) + "\n").encode() for s in chosen)
    summary = dict(schema=SCHEMA, revision=REV, week=WEEK, config=config, counts=counts,
                   **describe(rows, chosen), sha256=digest(data))
    out.mkdir(parents=True, exist_ok=False)
    (out / "sessions.jsonl").write_bytes(data)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_plan(plan):
    summary = json.loads((plan / "summary.json").read_text(encoding="utf-8"))
    data = (plan / "sessions.jsonl").read_bytes()
    if (summary["schema"] != SCHEMA or summary["revision"] != REV
            or summary["sha256"] != digest(data)):
        raise ValueError("trace revision, schema or digest mismatch")
    sessions_ = [json.loads(line) for line in data.splitlines()]
    if not sessions_ or len(sessions_) != summary["sessions"]:
        raise ValueError("empty or missing sessions")
    config = summary["config"]
    indices, rows = set(), []
    for sid, session in enumerate(sessions_):
        if session["session"] != sid or not session["requests"]:
            raise ValueError("invalid session identity")
        previous = None
        for step, r in enumerate(session["requests"]):
            if (r["session"] != sid or r["step"] != step
                    or not r["input_ids"] or not 1 <= r["max_tokens"]
                    or len(r["input_ids"]) + r["max_tokens"] > config["max_seq_len"]
                    or len(r["input_ids"]) + r["max_tokens"] > config["num_pages"]
                    or any(not 1000 <= token < 30000 for token in r["input_ids"])):
                raise ValueError("invalid request shape")
            if r["index"] in indices:
                raise ValueError("duplicate request index")
            if previous is not None and (r["dependency_wait_ms"] < 0
                                        or r["start_ms"] < previous["end_ms"]):
                raise ValueError("invalid dependency timing")
            if previous is None and r["replay_wait_ms"] != 0:
                raise ValueError("a session's first request cannot have tool wait")
            if (r["source_prefix_to_previous"] < 0 or r["source_increment"] < 0
                    or r["source_prefix_to_previous"] + r["source_increment"] != len(r["input_ids"])):
                raise ValueError("invalid source prefix accounting")
            indices.add(r["index"])
            rows.append(r)
            previous = r
    expected = normalize_json(summary)
    digest_value = expected["sha256"]
    calculated = dict(schema=SCHEMA, revision=REV, week=WEEK, config=config,
                      counts=summary["counts"], **describe(rows, sessions_),
                      sha256=digest_value)
    actual = normalize_json(calculated)
    if actual != expected:
        differences = [key for key in set(actual) | set(expected)
                       if actual.get(key) != expected.get(key)]
        raise ValueError(f"invalid trace summary fields: {sorted(differences)}")
    return summary, sessions_


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--day", required=True)
    parser.add_argument("--start-minute", type=float, default=0.0)
    parser.add_argument("--end-minute", type=float, default=1440.0)
    parser.add_argument("--input-stride", type=int, default=2)
    parser.add_argument("--output-divisor", type=int, default=4)
    parser.add_argument("--time-scale", type=float, default=1 / 120)
    parser.add_argument("--wait-cap-s", type=float, default=60.0)
    parser.add_argument("--max-active", type=int, default=MAX_ACTIVE)
    parser.add_argument("--num-pages", type=int, default=MAX_NUM_PAGES)
    parser.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN)
    parser.add_argument("--wait-scale", type=float, default=None)
    parser.add_argument("--no-anchor-first", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(args.cache, args.out, day=args.day,
                           start_minute=args.start_minute, end_minute=args.end_minute,
                           input_stride=args.input_stride,
                           output_divisor=args.output_divisor,
                           time_scale=args.time_scale, wait_cap_s=args.wait_cap_s,
                           max_active=args.max_active, num_pages=args.num_pages,
                           max_seq_len=args.max_seq_len, wait_scale=args.wait_scale,
                           anchor_first=not args.no_anchor_first), indent=2))
