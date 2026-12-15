"""V0.4 离线 TTFT 测量分析工具（纯标准库、只读原始产物）。

本工具读取 V0.2/V0.3 阶段回传的原始 GPU run 目录，按 profile / scenario 汇总
客户端与服务端（scheduler.jsonl）的耗时证据，并对事件语义、分母、场景切分、
重复 key 与配对歧义、批次归属做可复核审计。它不会修改输入目录，也不执行任何
GPU、网络或新的测量；默认把结构化报告打印到 stdout，只有显式传入 ``--out``
且目标目录不存在、又不在输入 run 目录内部时才写文件。

口径与语义（与 V0.2/V0.3 兼容但更严格）
--------------------------------------
1. 时钟域：client.jsonl 的 ``ttft_ms`` 等来自客户端进程时钟；scheduler.jsonl 的
   ``t`` / ``dt`` 来自 scheduler 进程的 ``time.perf_counter()``。不同 profile 是
   不同进程，时钟起点互不相同，跨 profile 或跨时钟域的绝对时间不可相减，本工具
   不输出任何跨时钟差值或分位数之差。
2. 旧客户端 TTFT 的真正截止点（见 ``scripts/v02_bench.py:104-152``）：发起 HTTP
   请求前取 ``start=perf_counter()``，每解析到一个 ``data:`` SSE 项先把
   ``sse_events`` 加一，第一个项记录 ``first_chunk``；若该项
   ``finish_reason`` 非空则只累加 ``finish_chunks`` 并跳过，否则才计入
   ``steps``，并且只在 ``first_token is None`` 时把 ``first_token`` 设为当前
   时刻，之后才读取 ``delta.content`` 并在非空时累积文本。因此 ``ttft_ms`` 是从
   请求开始到「第一条 finish_reason 为空的已解析 SSE data 项」的耗时，该项可能
   只是只有 role、content 为空的块，并不保证包含非空内容，不能标成首个非空内容
   chunk；``v02_bench.py`` 顶部 docstring 第 9 行的描述与实现不一致。原产物没有
   保存逐事件时间戳或 SSE payload，事后无法验证首条是否含内容。
3. 旧 client.jsonl 记录没有任何 uid 字段（也没有 SSE uid），无法把客户端行与
   scheduler 的 uid 做逐请求身份对齐；本工具在整个 profile 内（跨全部场景、
   warmup 行、error 行）检查 key 的出现次数，只有 key 全局唯一、scheduler
   arrive key 也唯一、场景切分一致且行本身有效时才建立配对。重复 key 明确排除，
   绝不按「同场景内第一个未使用 uid」之类顺序猜测。
4. scheduler 时间边界：``schedule.t`` 记录的是调度决策完成/发射之后；``token.t``
   记录的是 token 发送之前。``arrive -> first_schedule(prefill)`` 包含排队等待与
   首批准备（match/alloc/调度决策等），不等同于排队本身；
   ``first_schedule -> first_token`` 包含后续 chunked prefill 分片、overlap 调度
   干扰、处理与发送前记录，不能归为 GPU forward 时间；``arrive -> first_token``
   是整段引擎同域耗时。并发批中不把 forward 归因到单个请求。
5. 只有确定配对时才并排给出客户端 ``ttft_ms`` 与引擎同请求
   ``arrive -> first_token`` 的差，并且该字段只表示客户端与引擎两端的合计残差，
   包含客户端建连/发送/网络、服务端排队与首批准备、调度/分片/overlap/处理以及
   SSE 回传等全部未拆分因素的总和；禁止推断或归因为任何单一阶段。
6. 不可测或无效样本不填 0、不伪造数据；空样本统计只返回 ``{"count": 0}`` 和
   排除原因计数。warmup 在 client.jsonl 有标记，在 scheduler.jsonl 没有标记，
   因此按 ``profile.json["scenarios"]`` 顺序与每个场景 client 行数切分 arrive，
   并用 per-scenario key 多重集合以及 warmup key 多重集合交叉校验（S4 的 client
   文件行序按完成顺序，与 arrive 顺序不同，只做多重集合校验，不依赖文件顺序）。
7. 缺失的 profile（如第 2 轮因 GPU 占用未启动的 naive）显式标成 missing，保持
   ``run.json["profiles"]`` 的顺序，不崩溃、不补造数据。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

TOOL = "v04_ttft"
VERSION = "0.4.0"

CLIENT_STAT_FIELDS = (
    ("ttft_ms", False),
    ("first_chunk_ms", False),
    ("e2e_ms", False),
    ("tpot_ms", False),
    ("steps_delta", True),
)
STREAM_STAT_FIELDS = (
    ("ttft_ms", False),
    ("first_chunk_ms", False),
    ("e2e_ms", False),
    ("tpot_ms", False),
)

DURATION_REASONS = (
    "duplicate_arrive_uid",
    "arrive_invalid_t",
    "missing_prefill_schedule",
    "schedule_invalid_t",
    "schedule_before_arrive",
    "missing_token",
    "token_invalid_t",
    "token_before_arrive",
    "token_before_first_prefill_schedule",
)

SEMANTICS = {
    "clock_domains": {
        "client": "client process perf_counter based durations (ttft_ms, first_chunk_ms, e2e_ms, tpot_ms); stored per request",
        "scheduler": "scheduler process time.perf_counter() based monotonic seconds in scheduler.jsonl; comparable only within the same profile process",
        "cross_clock_subtraction": False,
        "cross_profile_absolute_time_comparison": False,
        "note": "不同 profile 是不同 scheduler 进程，时钟起点不同；本工具只输出同域时长与分布，不做跨时钟相减，也不做分位数相减。",
    },
    "client": {
        "client_uid_available": False,
        "sse_uid_present": False,
        "raw_sse_timestamps_saved": False,
        "sse_payload_saved": False,
        "ttft_ms": {
            "definition": "从发起 HTTP 请求到收到第一条 finish_reason 为空的已解析 SSE data 项的耗时；旧客户端在解析到该项时立即记录 first_token，不检查 delta.content 是否非空，因此可能只是 role 块",
            "ends_at": "first parsed SSE data item with finish_reason is None",
            "guaranteed_non_empty_content": False,
            "may_be_role_only_chunk": True,
            "content_checked_by_v02_client": False,
            "docstring_mismatch": "scripts/v02_bench.py:9 把 TTFT 描述为第一个含 content 的流式 chunk，但实现（scripts/v02_bench.py:104-152）只在首条非 finish SSE 项上记录，未检查 content；本工具以原产物字段与实现为准。",
        },
        "first_chunk_ms": {
            "definition": "从发起 HTTP 请求到收到首条已解析 SSE data 项的耗时，不论该项 finish_reason 是否非空；始终不晚于 ttft_ms",
        },
        "e2e_ms": {
            "definition": "从发起 HTTP 请求到流结束的客户端耗时，包含完整输出生成与回传",
        },
        "tpot_ms": {
            "definition": "客户端时钟域内 (last_token - first_token) * 1000 / (ntokens - 1)；first_token 未记录或 ntokens < 2 时为缺失",
            "boundary": "first_token 为首条 finish_reason 为空的 SSE 项，last_token 为最后一个 finish_reason 为空的 SSE 项；同样不检查内容是否非空",
        },
        "steps_delta": {
            "definition": "ntokens - max_tokens；-1 为允许值（上游 overlap 可能让最后 ack 丢 1 token），>0 或 <-1 会被旧客户端标为 error",
        },
    },
    "scheduler": {
        "schedule_t": "调度决策完成并发射之后记录的时刻，不是 GPU 开始时刻",
        "token_t": "token 发送之前记录的时刻，不是客户端收到时刻",
        "arrive_t": "请求到达 scheduler 并记录队列状态的时刻",
        "forward_dt": "scheduler 进程记录的整批 forward 事件耗时段（事件级，不归因到单个请求）",
        "sync_dt": "scheduler 进程记录的整批 sync 事件耗时段（事件级，不归因到单个请求）",
        "warmup_marking": "scheduler.jsonl 没有 warmup 字段；按 profile.json scenario 顺序与 client 行数切分 arrive，并用 key 多重集合及 warmup key 多重集合校验",
        "no_gpu_single_request_attribution": "并发批中不把 GPU forward 或淘汰成本归因到某个单请求",
    },
    "intervals": {
        "arrive_to_first_schedule_prefill_ms": {
            "label": "arrive 到首次 prefill schedule 区间（含排队等待与首批准备）",
            "starts": "scheduler arrive 时刻",
            "ends": "该 uid 第一次出现在 phase=prefill schedule 的 reqs 中的事件时刻",
            "includes": ["排队等待", "首批准备", "match", "alloc", "调度决策与发射记录"],
            "equals_queue_wait_only": False,
            "pure_queue_wait": False,
            "note": "这是排队等待与首批准备之和，不能当作排队本身或排队等待的单一度量。",
        },
        "first_schedule_to_first_token_ms": {
            "label": "首次 prefill schedule 到首 token 发送前记录区间（含分块、overlap 与处理）",
            "starts": "该 uid 第一次 prefill schedule 事件时刻",
            "ends": "该 uid 第一条 token 事件时刻（发送前记录）",
            "includes": ["后续 chunked prefill 分片", "overlap 调度干扰", "处理", "发送前记录"],
            "pure_gpu": False,
            "equals_gpu_forward": False,
            "note": "chunked prefill 时首次 schedule 之后还会继续有 prefill 分片；该区间包含分片、overlap 干扰、处理与发送前记录，不是 GPU forward 时间。",
        },
        "arrive_to_first_token_ms": {
            "label": "arrive 到首 token 发送前记录区间（整段引擎同域耗时）",
            "starts": "scheduler arrive 时刻",
            "ends": "该 uid 第一条 token 事件时刻（发送前记录）",
            "includes": ["排队与首批准备", "chunked prefill 后续分片", "overlap 干扰", "处理", "发送前记录"],
            "pure_gpu": False,
        },
        "client_minus_engine_arrive_to_first_token_ms": {
            "label": "客户端与引擎两端合计残差",
            "formula": "client ttft_ms - scheduler (arrive -> first_token) ms；只在 profile 内 key 全局唯一且可确定配对时给出",
            "includes": ["客户端建连与发送", "网络传输", "服务端排队与首批准备", "调度与分片/overlap/处理", "SSE 回传与客户端解析"],
            "single_stage_attribution_allowed": False,
            "note": "该差值是客户端与引擎两端合计残差，包含两端全部未拆分因素，禁止推断或归因到任何单一阶段或单一实现。",
        },
    },
    "pairing_policy": {
        "method": "profile 全局 key 唯一性检查：跨所有场景、warmup 行与 error 行统计 client key，同时要求 scheduler arrive key 唯一且场景切分一致；旧记录无 SSE uid 也没有逐事件时间戳，不做顺序猜测配对",
        "ambiguous_key_policy": "重复 key、warmup/error 行复用 key、跨场景重复或 scheduler arrive 不唯一/缺失时一律排除配对，保留 client 与 scheduler 分侧统计",
    },
    "field_notes": {
        "ttft_ms": "旧客户端字段：到第一条 finish_reason 为空的 SSE data 项为止；可能仅有 role、content 为空；不保证包含非空内容，事后无法从产物核实首条内容。",
        "first_chunk_ms": "首条已解析 SSE data 项耗时，含 finish 项。",
        "queue_prepare_interval": "arrive 到首次 prefill schedule 含排队与首批准备，非单一排队度量。",
        "schedule_to_token_interval": "首次 prefill schedule 到首 token 含 chunked prefill 后续分片、overlap 干扰、处理与发送前记录。",
        "residual": "客户端与引擎两端合计残差，禁止推断单项归因。",
    },
}


# ---------------------------------------------------------------------------
# 基础统计工具（与 scripts/v02_analyze.py 的线性插值百分位口径兼容）
# ---------------------------------------------------------------------------


def is_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def r3(value):
    if value is None:
        return None
    rounded = round(float(value), 3)
    return 0.0 if rounded == 0 else rounded


def percentile(values, q):
    """线性插值百分位，与 scripts/v02_analyze.py:percentile 一致。"""
    items = sorted(float(v) for v in values)
    if not items:
        return None
    if len(items) == 1:
        return items[0]
    position = (len(items) - 1) * q
    low = int(position)
    high = min(low + 1, len(items) - 1)
    fraction = position - low
    return items[low] * (1.0 - fraction) + items[high] * fraction


def numeric_stats(values):
    vals = [float(v) for v in values if is_number(v)]
    if not vals:
        return {"count": 0}
    return {
        "count": len(vals),
        "min": r3(min(vals)),
        "p50": r3(percentile(vals, 0.5)),
        "p90": r3(percentile(vals, 0.9)),
        "p95": r3(percentile(vals, 0.95)),
        "p99": r3(percentile(vals, 0.99)),
        "mean": r3(sum(vals) / len(vals)),
        "max": r3(max(vals)),
    }


def empty_exclusions() -> dict:
    return {"missing": 0, "invalid_type": 0, "non_finite": 0, "negative": 0}


def value_stats(raw_values, *, allow_negative: bool = False) -> dict:
    """对原始字段值做防御性校验：缺失、非法类型、NaN/Inf、负值分别计数并排除。"""
    exclusions = empty_exclusions()
    valid = []
    for value in raw_values:
        if value is None:
            exclusions["missing"] += 1
            continue
        if type(value) not in (int, float):
            exclusions["invalid_type"] += 1
            continue
        if not math.isfinite(value):
            exclusions["non_finite"] += 1
            continue
        if not allow_negative and value < 0:
            exclusions["negative"] += 1
            continue
        valid.append(float(value))
    out = numeric_stats(valid)
    out["excluded"] = exclusions
    return out


def duration_stats(values, exclusions: dict) -> dict:
    out = numeric_stats(values)
    out["excluded"] = {k: exclusions.get(k, 0) for k in DURATION_REASONS}
    return out


# ---------------------------------------------------------------------------
# 只读输入与文件指纹
# ---------------------------------------------------------------------------


def sha256_file(path: Path):
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


class InputReader:
    """只读访问 run 目录，记录每个实际读取文件的大小与 SHA256。"""

    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.fingerprints = []
        self.missing = []
        self.read_errors = []
        self._seen = set()

    def _path(self, rel: str) -> Path:
        return self.run_dir / Path(rel)

    def resolve_json(self, rel: str):
        path = self._path(rel)
        if not path.is_file():
            if rel not in self.missing:
                self.missing.append(rel)
            return None, "missing"
        self._record(path, rel)
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            self.read_errors.append({"path": rel, "error": f"decode/read: {exc}"})
            return None, "read_error"
        try:
            return json.loads(text), None
        except json.JSONDecodeError as exc:
            self.read_errors.append({"path": rel, "error": f"bad_json: {exc.msg} line {exc.lineno}"})
            return None, "bad_json"

    def resolve_jsonl(self, rel: str):
        meta = {
            "missing": False,
            "lines": 0,
            "blank_lines": 0,
            "parsed_rows": 0,
            "bad_json_lines": 0,
            "non_object_lines": 0,
        }
        path = self._path(rel)
        if not path.is_file():
            meta["missing"] = True
            if rel not in self.missing:
                self.missing.append(rel)
            return [], meta
        self._record(path, rel)
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            self.read_errors.append({"path": rel, "error": f"decode/read: {exc}"})
            meta["read_error"] = True
            return [], meta
        rows = []
        for line in text.splitlines():
            meta["lines"] += 1
            if not line.strip():
                meta["blank_lines"] += 1
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                meta["bad_json_lines"] += 1
                continue
            if not isinstance(obj, dict):
                meta["non_object_lines"] += 1
                continue
            rows.append(obj)
        meta["parsed_rows"] = len(rows)
        return rows, meta

    def _record(self, path: Path, rel: str) -> None:
        if rel in self._seen:
            return
        self._seen.add(rel)
        try:
            digest, size = sha256_file(path)
        except OSError as exc:
            self.read_errors.append({"path": rel, "error": f"hash/read: {exc}"})
            return
        self.fingerprints.append({"path": rel, "size": size, "sha256": digest})


# ---------------------------------------------------------------------------
# client.jsonl 统计
# ---------------------------------------------------------------------------


def client_key(row) -> str | None:
    key = row.get("key")
    if isinstance(key, str) and key:
        return key
    return None


def row_is_warmup(row) -> bool:
    return bool(row.get("warmup"))


def row_error(row) -> bool:
    return bool(row.get("error"))


def row_class(row) -> str:
    if row_is_warmup(row):
        return "warmup"
    if row_error(row):
        return "error"
    return "measured"


def analyze_client_rows(rows, meta: dict, scenario_name: str) -> dict:
    denominators = {
        "total_rows": len(rows),
        "warmup_rows": 0,
        "nonwarmup_rows": 0,
        "error_rows": 0,
        "measured_rows": 0,
        "missing_key_rows": 0,
        "invalid_key_type_rows": 0,
        "scenario_field_mismatch_rows": 0,
        "duplicate_measured_key_rows": 0,
        "unique_measured_keys": 0,
    }
    measured = []
    warmup = []
    errors = []
    measured_key_counter = Counter()
    for row in rows:
        cls = row_class(row)
        if cls == "warmup":
            denominators["warmup_rows"] += 1
            warmup.append(row)
        elif cls == "error":
            denominators["error_rows"] += 1
            errors.append(row)
        else:
            denominators["measured_rows"] += 1
            measured.append(row)
            key = client_key(row)
            if key is None:
                denominators["missing_key_rows"] += 1
                if row.get("key") not in (None, ""):
                    denominators["invalid_key_type_rows"] += 1
            else:
                measured_key_counter[key] += 1
        if row.get("scenario") not in (None, scenario_name):
            denominators["scenario_field_mismatch_rows"] += 1
    denominators["nonwarmup_rows"] = len(rows) - denominators["warmup_rows"]
    denominators["duplicate_measured_key_rows"] = sum(
        count for count in measured_key_counter.values() if count > 1
    )
    denominators["unique_measured_keys"] = len(measured_key_counter)

    stats = {}
    for field, allow_negative in CLIENT_STAT_FIELDS:
        stats[field] = value_stats([row.get(field) for row in measured], allow_negative=allow_negative)

    by_stream = {}
    streams = sorted({row.get("stream") for row in measured if isinstance(row.get("stream"), str) and row.get("stream")})
    for stream in streams:
        subset = [row for row in measured if row.get("stream") == stream]
        entry = {"requests": len(subset), "stats": {}}
        for field, allow_negative in STREAM_STAT_FIELDS:
            entry["stats"][field] = value_stats(
                [row.get(field) for row in subset], allow_negative=allow_negative
            )
        by_stream[stream] = entry

    # 吞吐分母必须是正式测量窗口 measure_wall_s，不能含预热或整段场景耗时。
    token_sums = {
        "input_tokens_total": 0,
        "output_tokens_total": 0,
        "input_len_valid_rows": 0,
        "input_len_invalid_rows": 0,
        "ntokens_valid_rows": 0,
        "ntokens_invalid_rows": 0,
    }
    for row in measured:
        input_len = row.get("input_len")
        if is_number(input_len) and input_len >= 0:
            token_sums["input_tokens_total"] += input_len
            token_sums["input_len_valid_rows"] += 1
        else:
            token_sums["input_len_invalid_rows"] += 1
        ntokens = row.get("ntokens")
        if is_number(ntokens) and ntokens >= 0:
            token_sums["output_tokens_total"] += ntokens
            token_sums["ntokens_valid_rows"] += 1
        else:
            token_sums["ntokens_invalid_rows"] += 1

    return {
        "scenario": scenario_name,
        "file": meta,
        "denominators": denominators,
        "stats": stats,
        "by_stream": by_stream,
        "token_sums": token_sums,
    }


def attach_throughput(client_report: dict, bench: dict | None) -> None:
    client_report["throughput"] = {
        "basis": "measure_wall_s_excludes_warmup",
        "measure_wall_s": None,
        "input_token_rate": None,
        "output_token_rate": None,
        "request_rate": None,
    }
    if not isinstance(bench, dict):
        return
    wall = bench.get("measure_wall_s")
    if not is_number(wall) or wall <= 0:
        client_report["throughput"]["note"] = "measure_wall_s 缺失或非正，不计算吞吐"
        return
    sums = client_report["token_sums"]
    measured = client_report["denominators"]["measured_rows"]
    client_report["throughput"].update(
        {
            "measure_wall_s": r3(wall),
            "input_token_rate": r3(sums["input_tokens_total"] / wall),
            "output_token_rate": r3(sums["output_tokens_total"] / wall),
            "request_rate": r3(measured / wall),
            "note": "使用 bench.json 正式测量窗口 measure_wall_s；输入/输出 token 来自有效 measured 行的 input_len/ntokens 之和，分母不含预热。",
        }
    )


def summarize_client_files(client_reports: list[dict]) -> dict:
    totals = {
        "total_rows": 0,
        "warmup_rows": 0,
        "error_rows": 0,
        "measured_rows": 0,
        "missing_key_rows": 0,
        "bad_json_lines": 0,
        "non_object_lines": 0,
        "duplicate_measured_key_rows": 0,
        "unique_measured_keys": 0,
    }
    for rep in client_reports:
        d = rep["denominators"]
        for field in (
            "total_rows",
            "warmup_rows",
            "error_rows",
            "measured_rows",
            "missing_key_rows",
            "duplicate_measured_key_rows",
        ):
            totals[field] += d[field]
        totals["bad_json_lines"] += rep["file"].get("bad_json_lines", 0)
        totals["non_object_lines"] += rep["file"].get("non_object_lines", 0)
    return totals


# ---------------------------------------------------------------------------
# scheduler.jsonl 事件审计与请求级统计
# ---------------------------------------------------------------------------


def _phase_bucket(phase) -> str:
    if phase == "prefill":
        return "prefill"
    if phase == "decode":
        return "decode"
    return "none"


def analyze_events(events) -> dict:
    counts = Counter()
    audit = defaultdict(int)
    phase_counts = Counter()
    batch_sizes = {"prefill": Counter(), "decode": Counter(), "none": Counter()}
    batch_req_slots = {"prefill": 0, "decode": 0, "none": 0}
    event_dt = {
        "forward": {"prefill": [], "decode": [], "none": []},
        "sync": {"prefill": [], "decode": [], "none": []},
    }
    process_counts = Counter()
    match_dt_values = []

    arrives = {}
    arrives_order = []
    dup_arrive_uids = set()
    arrives_by_key = defaultdict(list)
    schedules_by_uid = defaultdict(list)
    schedule_uid_refs = []
    tokens_by_uid = defaultdict(list)
    token_pairs = set()
    matches_by_uid = defaultdict(list)
    token_finished_counts = Counter()

    previous_t = None
    for event in events:
        kind = event.get("e")
        if not isinstance(kind, str) or not kind:
            audit["missing_event_kind"] += 1
            continue
        counts[kind] += 1

        t = event.get("t")
        t_ok = is_number(t)
        if not t_ok:
            audit["invalid_or_missing_t"] += 1
        else:
            if previous_t is not None and t < previous_t:
                audit["non_monotonic_t"] += 1
            previous_t = t

        dt = event.get("dt")
        dt_ok = False
        if "dt" in event:
            if not is_number(dt):
                audit["invalid_or_missing_dt"] += 1
            elif dt < 0:
                audit["negative_dt"] += 1
            else:
                dt_ok = True

        if kind == "arrive":
            uid = event.get("uid")
            key = event.get("key")
            if uid is None:
                audit["arrive_missing_uid"] += 1
            else:
                try:
                    hash(uid)
                    uid_ok = True
                except TypeError:
                    audit["arrive_invalid_uid_type"] += 1
                    uid_ok = False
                if uid_ok:
                    if uid in arrives:
                        dup_arrive_uids.add(uid)
                        audit["duplicate_arrive_uid"] += 1
                    record = {
                        "uid": uid,
                        "key": key,
                        "t": float(t) if t_ok else None,
                        "t_raw": t,
                        "input_len": event.get("input_len"),
                        "max_tokens": event.get("max_tokens"),
                    }
                    arrives_order.append(record)
                    if uid not in arrives:
                        arrives[uid] = record
                    if isinstance(key, str) and key:
                        arrives_by_key[key].append(uid)
                    else:
                        audit["arrive_missing_or_invalid_key"] += 1
                    if not t_ok:
                        audit["arrive_invalid_t"] += 1
                else:
                    arrives_order.append({"uid": None, "key": key, "t": float(t) if t_ok else None, "t_raw": t})
            continue

        if kind == "schedule":
            phase = event.get("phase")
            if phase not in (None, "prefill", "decode"):
                audit["schedule_invalid_phase"] += 1
            bucket = _phase_bucket(phase)
            phase_counts[phase if phase in ("prefill", "decode") else "none"] += 1
            reqs = event.get("reqs")
            n = event.get("n")
            reqs_is_list = isinstance(reqs, list)
            if not reqs_is_list:
                # phase=None 且 n=0 的空调度记录不携带 reqs 字段，属于正常空转事件；
                # 仅在非空调度或 reqs 类型非法时记为异常。
                if reqs is None and phase is None and (n is None or (is_number(n) and int(n) == 0)):
                    reqs_list = []
                else:
                    audit["schedule_missing_reqs"] += 1
                    reqs_list = []
            else:
                reqs_list = reqs
            if is_number(n) and reqs_is_list and int(n) != len(reqs_list):
                audit["schedule_n_mismatch"] += 1
            if phase is None and reqs_list:
                audit["phase_none_with_reqs"] += 1
            if not t_ok:
                audit["schedule_invalid_t"] += 1
            batch_size = len(reqs_list) if reqs_is_list else (int(n) if is_number(n) else 0)
            batch_sizes[bucket][str(batch_size)] += 1
            batch_req_slots[bucket] += len(reqs_list)
            seen_in_batch = set()
            for item in reqs_list:
                if not isinstance(item, (list, tuple)) or len(item) == 0:
                    audit["schedule_malformed_req_entry"] += 1
                    continue
                uid = item[0]
                try:
                    hash(uid)
                except TypeError:
                    audit["schedule_invalid_req_uid_type"] += 1
                    continue
                if uid in seen_in_batch:
                    audit["schedule_duplicate_uid_in_batch"] += 1
                seen_in_batch.add(uid)
                entry = {
                    "t": float(t) if t_ok else None,
                    "phase": bucket,
                    "phase_raw": phase,
                    "n": n,
                    "batch_size": batch_size,
                }
                schedules_by_uid[uid].append(entry)
                schedule_uid_refs.append(uid)
            continue

        if kind == "token":
            uid = event.get("uid")
            if uid is None:
                audit["token_missing_uid"] += 1
                continue
            try:
                hash(uid)
            except TypeError:
                audit["token_invalid_uid_type"] += 1
                continue
            if "finished" not in event:
                audit["token_missing_finished"] += 1
            else:
                token_finished_counts[str(bool(event.get("finished"))).lower()] += 1
            if not t_ok:
                audit["token_invalid_t"] += 1
            if t_ok:
                pair = (uid, t)
                if pair in token_pairs:
                    audit["duplicate_token_same_time"] += 1
                token_pairs.add(pair)
            tokens_by_uid[uid].append(
                {
                    "t": float(t) if t_ok else None,
                    "tok": event.get("tok"),
                    "finished": event.get("finished"),
                }
            )
            continue

        if kind == "match":
            uid = event.get("uid")
            if uid is None:
                audit["match_missing_uid"] += 1
                continue
            dt_value = float(dt) * 1000.0 if dt_ok else None
            matches_by_uid[uid].append({"t": float(t) if t_ok else None, "dt_ms": dt_value,
                                        "matched": event.get("matched")})
            if dt_value is not None:
                match_dt_values.append(dt_value)
            continue

        if kind in ("forward", "sync"):
            raw_dt = event.get("dt")
            bucket = _phase_bucket(event.get("phase"))
            if is_number(raw_dt):
                event_dt[kind][bucket].append(float(raw_dt) * 1000.0)
            elif raw_dt is None:
                event_dt[kind][bucket].append(None)
            elif type(raw_dt) is str:
                event_dt[kind][bucket].append(raw_dt)
            else:
                event_dt[kind][bucket].append(raw_dt)
            continue

        if kind == "process":
            process_counts[_phase_bucket(event.get("phase"))] += 1
            continue

        # boot / idle / alloc / cache / evict 等只做计数与 dt 审计（上面已统计）。

    # 第二遍：引用一致性与顺序审计
    for uid, tokens in tokens_by_uid.items():
        if uid not in arrives:
            audit["orphan_token_events"] += len(tokens)
            continue
        arrive_t = arrives[uid]["t"]
        if arrive_t is None:
            continue
        for token in tokens:
            if token["t"] is not None and token["t"] < arrive_t:
                audit["token_before_arrive"] += 1

    for uid in schedule_uid_refs:
        if uid not in arrives:
            audit["orphan_schedule_req_entries"] += 1

    for uid, entries in schedules_by_uid.items():
        if uid not in arrives:
            continue
        arrive_t = arrives[uid]["t"]
        if arrive_t is None:
            continue
        for entry in entries:
            if entry["t"] is not None and entry["t"] < arrive_t:
                audit["schedule_before_arrive"] += 1

    for uid in arrives:
        entries = schedules_by_uid.get(uid, [])
        has_prefill = any(entry["phase"] == "prefill" for entry in entries)
        if not entries:
            audit["arrive_without_schedule"] += 1
        if not has_prefill:
            audit["arrive_without_prefill_schedule"] += 1
        if uid not in tokens_by_uid:
            audit["arrive_without_token"] += 1

    requests = {}
    for uid, record in arrives.items():
        entries = schedules_by_uid.get(uid, [])
        prefill_entries = [entry for entry in entries if entry["phase"] == "prefill"]
        decode_entries = [entry for entry in entries if entry["phase"] == "decode"]
        tokens = tokens_by_uid.get(uid, [])
        info = build_request_record(
            uid, record, prefill_entries, decode_entries, tokens, uid in dup_arrive_uids
        )
        if info["metrics"]["audit_token_before_first_prefill"]:
            audit["token_before_first_prefill_schedule"] += 1
        requests[uid] = info

    for uid in tokens_by_uid:
        if uid not in arrives:
            audit["orphan_token_uids"] += 1

    counts_report = {
        "lines": None,  # 由外层填入文件元数据
        "counts": {kind: counts[kind] for kind in sorted(counts)},
    }
    return {
        "counts": counts_report,
        "audit": dict(audit),
        "phase_counts": {
            "prefill": phase_counts.get("prefill", 0),
            "decode": phase_counts.get("decode", 0),
            "none": phase_counts.get("none", 0),
        },
        "batch_stats": {
            "prefill": {
                "batch_count": sum(batch_sizes["prefill"].values()),
                "request_slots": batch_req_slots["prefill"],
                "size_distribution": {k: batch_sizes["prefill"][k] for k in sorted(batch_sizes["prefill"], key=lambda x: int(x))},
            },
            "decode": {
                "batch_count": sum(batch_sizes["decode"].values()),
                "request_slots": batch_req_slots["decode"],
                "size_distribution": {k: batch_sizes["decode"][k] for k in sorted(batch_sizes["decode"], key=lambda x: int(x))},
            },
            "none": {
                "batch_count": sum(batch_sizes["none"].values()),
                "request_slots": batch_req_slots["none"],
                "size_distribution": {k: batch_sizes["none"][k] for k in sorted(batch_sizes["none"], key=lambda x: int(x))},
                "note": "phase=None 的 schedule 事件单独统计，不计入 prefill/decode 有效批次分布；通常 n=0、reqs=[]。",
            },
            "attribution": "请求与批次的归属只使用 schedule.reqs 中的 uid，不靠事件顺序猜测；同批多请求不相互归因。",
        },
        "event_durations_ms": {
            "forward": {
                bucket: value_stats(vals, allow_negative=False)
                for bucket, vals in event_dt["forward"].items()
            },
            "sync": {
                bucket: value_stats(vals, allow_negative=False)
                for bucket, vals in event_dt["sync"].items()
            },
            "note": "forward/sync 分布是 scheduler 记录的整批事件级耗时，仅按事件统计，不归因到单个请求，也不代表单请求 GPU 时间。",
        },
        "process_event_counts": dict(process_counts),
        "match_dt_ms": numeric_stats(match_dt_values),
        "requests": requests,
        "arrives_order": arrives_order,
        "arrives_by_key": dict(arrives_by_key),
        "token_finished_counts": dict(token_finished_counts),
        "dup_arrive_uids": sorted(dup_arrive_uids, key=lambda x: str(x)),
    }


def build_request_record(uid, record, prefill_entries, decode_entries, tokens, duplicate_arrive):
    arrive_t = record["t"]
    arrive_reason = None
    if duplicate_arrive:
        arrive_reason = "duplicate_arrive_uid"
    elif arrive_t is None:
        arrive_reason = "arrive_invalid_t"

    prefill_reason = None
    if arrive_reason is not None:
        prefill_reason = arrive_reason
    elif not prefill_entries:
        prefill_reason = "missing_prefill_schedule"
    elif any(entry["t"] is None for entry in prefill_entries):
        prefill_reason = "schedule_invalid_t"
    elif any(entry["t"] < arrive_t for entry in prefill_entries):
        prefill_reason = "schedule_before_arrive"

    first_token_t = tokens[0]["t"] if tokens else None
    token_reason = None
    if arrive_reason is not None:
        token_reason = arrive_reason
    elif not tokens:
        token_reason = "missing_token"
    elif first_token_t is None:
        token_reason = "token_invalid_t"
    elif first_token_t < arrive_t:
        token_reason = "token_before_arrive"

    first_prefill_t = prefill_entries[0]["t"] if prefill_entries else None
    order_reason = None
    if prefill_reason is None and token_reason is None and first_token_t is not None:
        if first_prefill_t is not None and first_token_t < first_prefill_t:
            order_reason = "token_before_first_prefill_schedule"

    def make_metric(value, reason):
        if reason is not None:
            return {"value": None, "reason": reason}
        return {"value": r3(value), "reason": None}

    a2s_reason = prefill_reason
    s2t_reason = prefill_reason or token_reason or order_reason
    a2t_reason = prefill_reason or token_reason or order_reason

    a2s = None
    if a2s_reason is None:
        a2s = (first_prefill_t - arrive_t) * 1000.0
    s2t = None
    if s2t_reason is None:
        s2t = (first_token_t - first_prefill_t) * 1000.0
    a2t = None
    if a2t_reason is None:
        a2t = (first_token_t - arrive_t) * 1000.0

    return {
        "uid": uid,
        "key": record["key"],
        "arrive_t": arrive_t,
        "arrive_valid": arrive_reason is None,
        "prefill_schedule_count": len(prefill_entries),
        "decode_schedule_count": len(decode_entries),
        "prefill_schedule_times": [entry["t"] for entry in prefill_entries],
        "token_count": len(tokens),
        "token_times": [token["t"] for token in tokens],
        "first_token_t": first_token_t,
        "last_token_t": tokens[-1]["t"] if tokens else None,
        "chunked_prefill": len(prefill_entries) >= 2,
        "metrics": {
            "arrive_to_first_schedule_prefill_ms": make_metric(a2s or 0.0, a2s_reason),
            "first_schedule_to_first_token_ms": make_metric(s2t or 0.0, s2t_reason),
            "arrive_to_first_token_ms": make_metric(a2t or 0.0, a2t_reason),
            "exclusion_reason": a2t_reason if a2t_reason is not None else (prefill_reason or token_reason or order_reason),
            "audit_token_before_first_prefill": order_reason is not None,
        },
        "raw": record,
    }


def summarize_requests(requests: dict, subset_uids=None) -> dict:
    if subset_uids is None:
        uids = list(requests.keys())
    else:
        uids = [uid for uid in subset_uids if uid in requests]

    values = {metric: [] for metric in (
        "arrive_to_first_schedule_prefill_ms",
        "first_schedule_to_first_token_ms",
        "arrive_to_first_token_ms",
    )}
    exclusions = {metric: {reason: 0 for reason in DURATION_REASONS} for metric in values}

    prefill_count_dist = Counter()
    chunked_uids = []
    token_count_values = []
    for uid in uids:
        info = requests[uid]
        count = info["prefill_schedule_count"]
        prefill_count_dist[str(count)] += 1
        if count >= 2:
            chunked_uids.append(uid)
        token_count_values.append(info["token_count"])
        for metric in values:
            entry = info["metrics"][metric]
            if entry["value"] is None:
                reason = entry["reason"]
                if reason in exclusions[metric]:
                    exclusions[metric][reason] += 1
                else:
                    exclusions[metric][reason] = exclusions[metric].get(reason, 0) + 1
            else:
                values[metric].append(entry["value"])

    durations = {}
    for metric in values:
        ex = {reason: exclusions[metric].get(reason, 0) for reason in DURATION_REASONS}
        for reason, count in exclusions[metric].items():
            if reason not in ex and count:
                ex[reason] = count
        durations[metric] = duration_stats(values[metric], ex)

    return {
        "request_count": len(uids),
        "chunked_prefill_request_count": len(chunked_uids),
        "chunked_prefill_request_uids": chunked_uids,
        "prefill_schedule_count_distribution": {
            k: prefill_count_dist[k] for k in sorted(prefill_count_dist, key=lambda x: int(x))
        },
        "tokens_per_request": numeric_stats(token_count_values),
        "durations_ms": durations,
    }


# ---------------------------------------------------------------------------
# 场景切分
# ---------------------------------------------------------------------------


def partition_arrives(arrives_order, scenario_reports, order_source):
    """按 profile.json scenario 顺序与各场景 client 行数切分 scheduler arrive 序列。

    文件顺序不用于配对或推断场景归属，只用 key 多重集合做交叉校验；
    每个场景前 warmup 行数个 arrive 与 warmup key 多重集合交叉校验。
    """
    per_scenario = {}
    slices = {}
    cursor = 0
    counts_match = True
    overall_ok = True
    warmup_records = {}
    total_arrives = len(arrives_order)
    total_rows = 0
    for rep in scenario_reports:
        name = rep["scenario"]
        rows = rep["_rows"]
        expected = len(rows)
        total_rows += expected
        slice_records = arrives_order[cursor:cursor + expected]
        cursor += expected
        if len(slice_records) != expected:
            counts_match = False
        client_keys = [client_key(row) for row in rows]
        arrive_keys = [rec.get("key") for rec in slice_records]
        missing_client_keys = sum(1 for key in client_keys if key is None)
        missing_arrive_keys = sum(1 for key in arrive_keys if not isinstance(key, str) or not key)
        multiset_match = (
            missing_client_keys == 0
            and missing_arrive_keys == 0
            and Counter(client_keys) == Counter(arrive_keys)
        )
        order_match = (
            missing_client_keys == 0
            and missing_arrive_keys == 0
            and client_keys == arrive_keys
        )
        warmup_keys = [client_key(row) for row in rows if row_is_warmup(row)]
        warmup_count = len(warmup_keys)
        warmup_arrive_keys = arrive_keys[:warmup_count] if warmup_count else []
        warmup_match = None
        warmup_records[name] = [
            {"index": rec.get("uid"), "key": rec.get("key"), "t": rec.get("t")}
            for rec in slice_records[:warmup_count]
        ] if warmup_count else []
        if warmup_count:
            warmup_match = (
                len(slice_records) >= warmup_count
                and None not in warmup_keys
                and Counter(warmup_keys) == Counter(warmup_arrive_keys)
            )
        scenario_uids = []
        for rec in slice_records:
            uid = rec.get("uid")
            if uid is not None:
                try:
                    hash(uid)
                except TypeError:
                    continue
                if uid not in scenario_uids:
                    scenario_uids.append(uid)
        slices[name] = scenario_uids
        per_scenario[name] = {
            "client_rows": expected,
            "assigned_arrives": len(slice_records),
            "arrive_key_multiset_match": multiset_match,
            "client_order_equals_arrive_order": order_match,
            "missing_client_key_rows": missing_client_keys,
            "missing_arrive_key_rows": missing_arrive_keys,
            "warmup_rows": warmup_count,
            "warmup_key_multiset_match": warmup_match,
        }
        if expected != len(slice_records) or not multiset_match:
            overall_ok = False
        if warmup_count and warmup_match is False:
            overall_ok = False

    return {
        "method": "按 profile.json 的 scenario 顺序和每个场景 client 行数顺序切分 scheduler arrive；用 per-scenario key 多重集合与 warmup key 多重集合交叉校验，不依赖 client 文件行序，也不推断 S4 的文件顺序等于 arrive 顺序",
        "scenario_order_source": order_source,
        "client_rows_total": total_rows,
        "arrive_total": total_arrives,
        "counts_match": counts_match and cursor == total_arrives,
        "per_scenario": per_scenario,
        "ok": overall_ok and cursor == total_arrives,
        "warmup_identification": "scheduler.jsonl 无 warmup 标记；将每个场景切分切片的前 warmup_count 个 arrive 与 client 场景内 warmup 行的 key 多重集合交叉校验，并按 warmup 行 key 识别；配对仍依赖全局 key 唯一性。",
        "warmup_arrives": warmup_records,
    }, slices


# ---------------------------------------------------------------------------
# 配对与全局 key 歧义
# ---------------------------------------------------------------------------


def build_pairing(profile_name, scenario_reports, scenario_uids, partition, events_report, scheduler_meta):
    arrive_key_counter = Counter()
    events_report = events_report or {}
    arrives_by_key = events_report.get("arrives_by_key", {})
    requests = events_report.get("requests", {})
    for key, uids in arrives_by_key.items():
        arrive_key_counter[key] = len(uids)

    global_counts = {}
    for rep in scenario_reports:
        for row in rep["_rows"]:
            key = client_key(row)
            if key is None:
                continue
            slot = global_counts.setdefault(
                key,
                {"total": 0, "warmup": 0, "error": 0, "measured": 0, "scenarios": set(), "rows": []},
            )
            slot["total"] += 1
            slot[row_class(row)] += 1
            scenario = rep["scenario"]
            slot["scenarios"].add(scenario)
            slot["rows"].append((scenario, row_class(row)))

    measured_keys = set()
    for rep in scenario_reports:
        for row in rep["_rows"]:
            if row_class(row) == "measured":
                key = client_key(row)
                if key is not None:
                    measured_keys.add(key)

    ambiguous_keys = []
    for key in sorted(measured_keys):
        g = global_counts[key]
        arrives_for_key = arrives_by_key.get(key, [])
        reasons = []
        if g["warmup"] > 0:
            reasons.append("key_in_warmup")
        if g["error"] > 0:
            reasons.append("key_in_error_row")
        if g["measured"] > 1:
            reasons.append("duplicate_measured_key")
        if len(g["scenarios"]) > 1:
            reasons.append("key_across_scenarios")
        if len(arrives_for_key) == 0:
            reasons.append("scheduler_key_missing")
        elif len(arrives_for_key) > 1:
            reasons.append("scheduler_key_not_unique")
        if scheduler_meta.get("missing") and "scheduler_missing" not in reasons:
            reasons.append("scheduler_missing")
        if g["total"] > 1 and not any(
            r in reasons for r in ("key_in_warmup", "key_in_error_row", "duplicate_measured_key")
        ):
            reasons.append("duplicate_key_in_profile")
        if reasons:
            ambiguous_keys.append(
                {
                    "key": key,
                    "client_total_rows": g["total"],
                    "client_warmup_rows": g["warmup"],
                    "client_error_rows": g["error"],
                    "client_measured_rows": g["measured"],
                    "client_scenarios": sorted(g["scenarios"]),
                    "scheduler_arrive_count": len(arrives_for_key),
                    "scheduler_uids": arrives_for_key,
                    "reasons": reasons,
                }
            )

    pairs = []
    exclusions = []
    exclusion_reason_counts = Counter()
    exclusion_all_reason_counts = Counter()
    residual_values = []
    residual_by_stream_values = defaultdict(list)
    residual_unavailable = 0
    paired_by_scenario = Counter()
    excluded_by_scenario = Counter()
    scenario_partition_ok = bool(partition.get("ok", False)) if partition else False
    scheduler_missing = bool(scheduler_meta.get("missing"))

    uid_to_scenario = {}
    for scenario, uids in scenario_uids.items():
        for uid in uids:
            uid_to_scenario.setdefault(uid, scenario)
    duplicate_arrive_uids = set(events_report.get("dup_arrive_uids", []))

    for rep in scenario_reports:
        scenario = rep["scenario"]
        for row in rep["_rows"]:
            if row_class(row) != "measured":
                continue
            key = client_key(row)
            reasons = []
            if key is None:
                reasons.append("client_key_missing")
            else:
                g = global_counts[key]
                if g["warmup"] > 0:
                    reasons.append("key_in_warmup")
                if g["error"] > 0:
                    reasons.append("key_in_error_row")
                if g["measured"] > 1:
                    reasons.append("duplicate_measured_key")
                if len(g["scenarios"]) > 1:
                    reasons.append("key_across_scenarios")
                if g["total"] > 1 and not any(
                    r in reasons for r in ("key_in_warmup", "key_in_error_row", "duplicate_measured_key")
                ):
                    reasons.append("duplicate_key_in_profile")
                if scheduler_missing:
                    reasons.append("scheduler_missing")
                else:
                    arrives_for_key = arrives_by_key.get(key, [])
                    if not arrives_for_key:
                        reasons.append("scheduler_key_missing")
                    elif len(arrives_for_key) > 1:
                        reasons.append("scheduler_key_not_unique")
                    elif arrives_for_key[0] in duplicate_arrive_uids:
                        reasons.append("scheduler_uid_duplicate_arrive")
                if not scheduler_missing and not scenario_partition_ok:
                    reasons.append("scenario_partition_mismatch")
            if row.get("scenario") not in (None, scenario):
                reasons.append("client_scenario_field_mismatch")

            uid = None
            if not reasons:
                uid = arrives_by_key[key][0]
                if uid not in scenario_uids.get(scenario, []):
                    reasons.append("scheduler_arrive_outside_scenario")

            if reasons:
                primary = reasons[0]
                excluded_by_scenario[scenario] += 1
                exclusion_reason_counts[primary] += 1
                for reason in reasons:
                    exclusion_all_reason_counts[reason] += 1
                exclusions.append(
                    {
                        "scenario": scenario,
                        "key": key,
                        "index": row.get("index"),
                        "reasons": reasons,
                        "primary_reason": primary,
                    }
                )
                continue

            info = requests.get(uid)
            client_ttft = row.get("ttft_ms")
            client_ttft_ok = is_number(client_ttft) and client_ttft >= 0
            engine_entry = info["metrics"]["arrive_to_first_token_ms"] if info else None
            engine_ok = engine_entry is not None and engine_entry["value"] is not None
            residual = None
            residual_reason = None
            if not client_ttft_ok:
                residual_reason = "client_ttft_invalid"
            elif not engine_ok:
                residual_reason = "engine_duration_invalid"
            else:
                residual = client_ttft - engine_entry["value"]
                residual_values.append(residual)
                stream = row.get("stream")
                if isinstance(stream, str) and stream:
                    residual_by_stream_values[stream].append(residual)
            if residual_reason is not None:
                residual_unavailable += 1

            pair = {
                "profile": profile_name,
                "scenario": scenario,
                "key": key,
                "scheduler_uid": uid,
                "client": {
                    "index": row.get("index"),
                    "turn": row.get("turn"),
                    "stream": row.get("stream"),
                    "arrival_s": row.get("arrival_s"),
                    "input_len": row.get("input_len"),
                    "ntokens": row.get("ntokens"),
                    "ttft_ms": client_ttft if client_ttft_ok else None,
                    "first_chunk_ms": row.get("first_chunk_ms") if is_number(row.get("first_chunk_ms")) else None,
                    "e2e_ms": row.get("e2e_ms") if is_number(row.get("e2e_ms")) else None,
                    "tpot_ms": row.get("tpot_ms") if is_number(row.get("tpot_ms")) else None,
                    "finish_chunks": row.get("finish_chunks"),
                    "sse_events": row.get("sse_events"),
                    "text_chars": row.get("text_chars"),
                    "text_sha256": row.get("text_sha256"),
                },
                "scheduler": {
                    "arrive_to_first_schedule_prefill_ms": edge_value(info, "arrive_to_first_schedule_prefill_ms"),
                    "first_schedule_to_first_token_ms": edge_value(info, "first_schedule_to_first_token_ms"),
                    "arrive_to_first_token_ms": engine_entry["value"] if engine_ok else None,
                    "prefill_schedule_count": info["prefill_schedule_count"] if info else None,
                    "chunked_prefill": info["chunked_prefill"] if info else None,
                    "token_count": info["token_count"] if info else None,
                },
                "client_minus_engine_arrive_to_first_token_ms": r3(residual) if residual is not None else None,
                "residual_reason": residual_reason,
                "residual_scope": "客户端与引擎两端合计残差，包含客户端建连/发送/网络、服务端排队与首批准备、调度/分片/overlap/处理以及 SSE 回传等全部未拆分因素的总和；禁止推断或归因为任何单一阶段。",
                "residual_single_stage_attribution": False,
            }
            pairs.append(pair)
            paired_by_scenario[scenario] += 1

    measured_total = len(pairs) + len(exclusions)
    if measured_total == 0:
        status = "none"
    elif not exclusions:
        status = "paired"
    elif not pairs:
        status = "excluded"
    else:
        status = "partial"

    residual_stats = numeric_stats(residual_values)
    residual_stats["excluded"] = {
        "missing": 0,
        "invalid_type": 0,
        "non_finite": 0,
        "negative": 0,
        "unavailable": residual_unavailable,
    }
    residual_stats["scope"] = "客户端与引擎两端合计残差；禁止推断或归因为任何单一阶段。"
    residual_stats["note"] = "仅对确定配对的请求计算 client ttft_ms - scheduler arrive_to_first_token_ms；不是跨时钟绝对时间相减，也不拆分归因。"

    residual_by_stream = {}
    for stream in sorted(residual_by_stream_values):
        vals = residual_by_stream_values[stream]
        residual_by_stream[stream] = numeric_stats(vals)

    pairing = {
        "status": status,
        "client_uid_available": False,
        "sse_uid_present": False,
        "pairing_method": SEMANTICS["pairing_policy"]["method"],
        "measured_rows": measured_total,
        "paired_count": len(pairs),
        "excluded_count": len(exclusions),
        "exclusion_reason_counts": dict(sorted(exclusion_reason_counts.items())),
        "exclusion_all_reason_counts": dict(sorted(exclusion_all_reason_counts.items())),
        "paired_by_scenario": dict(paired_by_scenario),
        "excluded_by_scenario": dict(excluded_by_scenario),
        "ambiguous_keys": ambiguous_keys[:50],
        "ambiguous_keys_total": len(ambiguous_keys),
        "ambiguous_keys_truncated": len(ambiguous_keys) > 50,
        "residual_stats": residual_stats,
        "residual_by_stream": residual_by_stream,
        "pairs": pairs,
        "exclusions": exclusions[:200],
        "exclusions_truncated": len(exclusions) > 200,
    }
    return pairing


def edge_value(info, metric):
    if info is None:
        return None
    return info["metrics"][metric]["value"]


# ---------------------------------------------------------------------------
# profile / run 分析
# ---------------------------------------------------------------------------


def analyze_profile(reader: InputReader, profile_name: str, profile_dir_missing: bool) -> dict:
    prefix = f"profiles/{profile_name}"
    missing_artifacts = []
    if profile_dir_missing or not (reader.run_dir / prefix).is_dir():
        missing_artifacts.append(prefix + "/")
        return {
            "profile": profile_name,
            "status": "missing",
            "missing_artifacts": missing_artifacts,
            "profile_meta": None,
            "scenarios": [],
            "scheduler": None,
            "client_overall": None,
            "pairing": {
                "status": "none",
                "client_uid_available": False,
                "sse_uid_present": False,
                "measured_rows": 0,
                "paired_count": 0,
                "excluded_count": 0,
                "note": "profile 目录缺失或为空，未收集到任何客户端或 scheduler 产物。",
            },
            "notes": ["profile 缺失（如 GPU 空闲检查失败导致未启动），不补造数据。"],
        }

    profile_json, profile_err = reader.resolve_json(f"{prefix}/profile.json")
    if profile_err == "missing":
        missing_artifacts.append(f"{prefix}/profile.json")

    profile_dir = reader.run_dir / prefix
    scenario_root = profile_dir / "scenarios"
    if isinstance(profile_json, dict) and isinstance(profile_json.get("scenarios"), dict):
        scenario_order = list(profile_json["scenarios"].keys())
        order_source = "profile.json scenarios order"
    elif scenario_root.is_dir():
        scenario_order = sorted(p.name for p in scenario_root.iterdir() if p.is_dir())
        order_source = "directory_sorted_fallback (profile.json 缺失或无 scenarios 字典)"
    else:
        scenario_order = []
        order_source = "none (profile.json 与 scenarios 目录均缺失)"

    scheduler_events, scheduler_file_meta = reader.resolve_jsonl(f"{prefix}/scheduler.jsonl")
    if scheduler_file_meta.get("missing"):
        missing_artifacts.append(f"{prefix}/scheduler.jsonl")

    scenario_reports = []
    scenario_uids = {}
    unlisted_scenario_dirs = []
    if scenario_root.is_dir():
        listed = set(scenario_order)
        unlisted_scenario_dirs = sorted(
            p.name for p in scenario_root.iterdir() if p.is_dir() and p.name not in listed
        )
    for scenario in scenario_order:
        sprefix = f"{prefix}/scenarios/{scenario}"
        sdir = reader.run_dir / sprefix
        scenario_missing = []
        if not sdir.is_dir():
            scenario_missing.append(sprefix + "/")
        client_rows, client_meta = reader.resolve_jsonl(f"{sprefix}/client.jsonl")
        if client_meta.get("missing"):
            scenario_missing.append(f"{sprefix}/client.jsonl")
        bench, bench_err = reader.resolve_json(f"{sprefix}/bench.json")
        if bench_err == "missing":
            scenario_missing.append(f"{sprefix}/bench.json")
        spec, spec_err = reader.resolve_json(f"{sprefix}/spec.json")
        if spec_err == "missing":
            scenario_missing.append(f"{sprefix}/spec.json")

        client_report = analyze_client_rows(client_rows, client_meta, scenario)
        client_report["_rows"] = client_rows
        attach_throughput(client_report, bench if isinstance(bench, dict) else None)
        scenario_report = {
            "scenario": scenario,
            "status": "missing" if not sdir.is_dir() else ("partial" if scenario_missing else "ok"),
            "missing_artifacts": scenario_missing,
            "bench": bench if isinstance(bench, dict) else None,
            "bench_error": bench_err,
            "spec": spec if isinstance(spec, dict) else None,
            "spec_error": spec_err,
            "client": client_report,
            "scheduler": None,
            "pairing": None,
            "_rows": client_rows,
        }
        scenario_reports.append(scenario_report)

    events_report = None
    scheduler_report = None
    if scheduler_file_meta.get("missing"):
        scheduler_report = {
            "file": scheduler_file_meta,
            "missing": True,
            "events": None,
            "audit": None,
            "note": "scheduler.jsonl 缺失，无法给出引擎同域时长或事件审计。",
        }
    else:
        events_report = analyze_events(scheduler_events)
        partition, scenario_uids = partition_arrives(
            events_report["arrives_order"], scenario_reports, order_source
        )
        profile_requests = summarize_requests(events_report["requests"])
        per_scenario_requests = {}
        for rep in scenario_reports:
            uids = scenario_uids.get(rep["scenario"], [])
            per_scenario_requests[rep["scenario"]] = summarize_requests(events_report["requests"], uids)
            rep["scheduler"] = {
                "scene_uids": uids,
                "scene_profile": per_scenario_requests[rep["scenario"]],
                "partition_scope": partition["per_scenario"].get(rep["scenario"]),
            }

        scheduler_report = {
            "file": scheduler_file_meta,
            "missing": False,
            "events": events_report["counts"],
            "audit": events_report["audit"],
            "phase_counts": events_report["phase_counts"],
            "batch_stats": events_report["batch_stats"],
            "event_durations_ms": events_report["event_durations_ms"],
            "process_event_counts": events_report["process_event_counts"],
            "match_dt_ms": events_report["match_dt_ms"],
            "token_finished_counts": events_report["token_finished_counts"],
            "profile": profile_requests,
            "partition": partition,
        }
    scheduler_missing = scheduler_file_meta.get("missing", False)

    if events_report is not None:
        pairing = build_pairing(
            profile_name, scenario_reports, scenario_uids,
            scheduler_report["partition"], events_report, scheduler_file_meta,
        )
    else:
        pairing = build_pairing(
            profile_name, scenario_reports, scenario_uids,
            None, {"arrives_by_key": {}, "requests": {}, "dup_arrive_uids": []},
            scheduler_file_meta,
        )

    for rep in scenario_reports:
        scenario = rep["scenario"]
        rep["pairing"] = {
            "status": "none",
            "paired_count": pairing.get("paired_by_scenario", {}).get(scenario, 0),
            "excluded_count": pairing.get("excluded_by_scenario", {}).get(scenario, 0),
        }
        paired_n = rep["pairing"]["paired_count"]
        excluded_n = rep["pairing"]["excluded_count"]
        if paired_n + excluded_n == 0:
            rep["pairing"]["status"] = "none"
        elif excluded_n == 0:
            rep["pairing"]["status"] = "paired"
        elif paired_n == 0:
            rep["pairing"]["status"] = "excluded"
        else:
            rep["pairing"]["status"] = "partial"

    client_overall = summarize_client_files([r["client"] for r in scenario_reports])
    client_overall["stats"] = {}
    profile_measured_keys = Counter()
    for rep in scenario_reports:
        for row in rep["_rows"]:
            if row_class(row) == "measured":
                key = client_key(row)
                if key is not None:
                    profile_measured_keys[key] += 1
    client_overall["unique_measured_keys"] = len(profile_measured_keys)
    client_overall["duplicate_measured_key_rows"] = sum(
        count for count in profile_measured_keys.values() if count > 1
    )
    client_overall["duplicate_measured_unique_keys"] = sum(
        1 for count in profile_measured_keys.values() if count > 1
    )
    for field, allow_negative in CLIENT_STAT_FIELDS:
        values = []
        for rep in scenario_reports:
            for row in rep["_rows"]:
                if row_class(row) == "measured":
                    values.append(row.get(field))
        client_overall["stats"][field] = value_stats(values, allow_negative=allow_negative)

    all_missing = list(missing_artifacts)
    for rep in scenario_reports:
        all_missing.extend(rep["missing_artifacts"])
    status = "ok"
    if profile_err == "missing" or scheduler_missing or any(r["status"] != "ok" for r in scenario_reports):
        status = "partial"
    if profile_dir.is_dir() and not any(profile_dir.iterdir()):
        status = "missing"

    # 去掉内部字段，保持输出干净和可序列化
    for rep in scenario_reports:
        rep["client"].pop("_rows", None)
        rep.pop("_rows", None)

    profile_report = {
        "profile": profile_name,
        "status": status,
        "missing_artifacts": all_missing,
        "profile_meta": None if profile_json is None else {
            "profile": profile_json.get("profile"),
            "started_utc": profile_json.get("started_utc"),
            "finished_utc": profile_json.get("finished_utc"),
            "bench_ok": profile_json.get("bench_ok"),
            "error": profile_json.get("error"),
            "ready_s": profile_json.get("ready_s"),
            "config": profile_json.get("config"),
        },
        "profile_json_error": profile_err if profile_err != "missing" else None,
        "unlisted_scenario_dirs": unlisted_scenario_dirs,
        "scenarios": scenario_reports,
        "scheduler": scheduler_report,
        "client_overall": client_overall,
        "pairing": pairing,
        "semantics": {
            "client_uid_available": False,
            "sse_uid_present": False,
            "ttft_ms_definition": SEMANTICS["client"]["ttft_ms"]["definition"],
            "first_chunk_ms_definition": SEMANTICS["client"]["first_chunk_ms"]["definition"],
            "residual_scope": SEMANTICS["intervals"]["client_minus_engine_arrive_to_first_token_ms"]["note"],
        },
        "notes": [],
    }
    return profile_report


def analyze_run(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    reader = InputReader(run_dir)
    if not run_dir.is_dir():
        return {
            "tool": TOOL,
            "version": VERSION,
            "input": {
                "run_dir": str(run_dir),
                "exists": False,
                "files": [],
                "missing": [],
                "read_errors": [],
            },
            "semantics": SEMANTICS,
            "run": {"status": "missing", "profiles_order": [], "failures": []},
            "profiles": [],
            "totals": {"profiles_total": 0, "profiles_ok": 0, "profiles_partial": 0, "profiles_missing": 0},
            "notes": ["输入 run 目录不存在；未读取或写入任何文件。"],
        }

    run_json, run_err = reader.resolve_json("run.json")
    if isinstance(run_json, dict) and isinstance(run_json.get("profiles"), list):
        profiles_order = [str(p) for p in run_json["profiles"]]
        profiles_source = "run.json profiles order"
    else:
        profiles_dir = run_dir / "profiles"
        profiles_order = sorted(p.name for p in profiles_dir.iterdir() if p.is_dir()) if profiles_dir.is_dir() else []
        profiles_source = "profiles directory sorted fallback (run.json 缺失或无 profiles 列表)"

    profile_reports = []
    for profile_name in profiles_order:
        pdir = run_dir / "profiles" / profile_name
        profile_reports.append(analyze_profile(reader, profile_name, not pdir.is_dir()))

    profile_status = Counter(rep["status"] for rep in profile_reports)
    totals = {
        "profiles_total": len(profile_reports),
        "profiles_ok": profile_status.get("ok", 0),
        "profiles_partial": profile_status.get("partial", 0),
        "profiles_missing": profile_status.get("missing", 0),
        "client_total_rows": sum(rep.get("client_overall", {}).get("total_rows", 0) if rep.get("client_overall") else 0 for rep in profile_reports),
        "client_measured_rows": sum(rep.get("client_overall", {}).get("measured_rows", 0) if rep.get("client_overall") else 0 for rep in profile_reports),
        "client_warmup_rows": sum(rep.get("client_overall", {}).get("warmup_rows", 0) if rep.get("client_overall") else 0 for rep in profile_reports),
        "bad_json_lines": sum(
            rep.get("client_overall", {}).get("bad_json_lines", 0) if rep.get("client_overall") else 0
            for rep in profile_reports
        ),
    }
    audit_totals = Counter()
    for rep in profile_reports:
        sched = rep.get("scheduler")
        if sched and isinstance(sched.get("audit"), dict):
            for key, value in sched["audit"].items():
                audit_totals[key] += value
    totals["scheduler_audit_anomalies"] = dict(sorted(audit_totals.items()))
    totals["scheduler_audit_total"] = sum(audit_totals.values())

    run_report = {
        "status": run_json.get("status") if isinstance(run_json, dict) else None,
        "run_json_error": run_err if run_err != "missing" else None,
        "started_utc": run_json.get("started_utc") if isinstance(run_json, dict) else None,
        "finished_utc": run_json.get("finished_utc") if isinstance(run_json, dict) else None,
        "commit": run_json.get("commit") if isinstance(run_json, dict) else None,
        "host": run_json.get("host") if isinstance(run_json, dict) else None,
        "model": run_json.get("model") if isinstance(run_json, dict) else None,
        "gpu": run_json.get("gpu") if isinstance(run_json, dict) else None,
        "gpu_uuid": run_json.get("gpu_uuid") if isinstance(run_json, dict) else None,
        "warmup": run_json.get("warmup") if isinstance(run_json, dict) else None,
        "trace": run_json.get("trace") if isinstance(run_json, dict) else None,
        "failures": run_json.get("failures") if isinstance(run_json, dict) else None,
        "profiles_order": profiles_order,
        "profiles_source": profiles_source,
    }

    report = {
        "tool": TOOL,
        "version": VERSION,
        "input": {
            "run_dir": str(run_dir),
            "exists": True,
            "files": sorted(reader.fingerprints, key=lambda item: item["path"]),
            "missing": sorted(set(reader.missing)),
            "read_errors": reader.read_errors,
        },
        "semantics": SEMANTICS,
        "run": run_report,
        "totals": totals,
        "profiles": profile_reports,
    }
    return report


# ---------------------------------------------------------------------------
# Markdown 摘要与 CLI
# ---------------------------------------------------------------------------


def fmt_stat(stats, key="p50"):
    if not isinstance(stats, dict) or stats.get("count", 0) == 0:
        return "n/a"
    value = stats.get(key)
    return "n/a" if value is None else f"{value:.3f}"


def render_markdown(report: dict) -> str:
    lines = []
    run = report.get("run", {})
    lines.append("# V0.4 离线 TTFT 测量分析报告")
    lines.append("")
    lines.append(f"- 工具：{report.get('tool')} {report.get('version')}")
    lines.append(f"- 输入：`{report.get('input', {}).get('run_dir')}`")
    lines.append(f"- run.status：`{run.get('status')}`；commit：`{run.get('commit')}`；"
                 f"GPU：`{(run.get('gpu') or {}).get('name') if isinstance(run.get('gpu'), dict) else run.get('gpu_uuid')}`")
    lines.append(f"- profiles（按 run.json 顺序）：{', '.join(run.get('profiles_order') or [])}")
    failures = run.get("failures") or []
    if failures:
        lines.append(f"- run.failures 数量：{len(failures)}")
    lines.append("")
    lines.append("## 口径要点")
    lines.append("")
    lines.append("- 旧客户端 `ttft_ms` 截止于首条 finish_reason 为空的 SSE data 项，可能只有 role、content 为空，不保证非空内容，产物中也没有 SSE uid。")
    lines.append("- `arrive -> first_schedule(prefill)` 含排队等待与首批准备，不等于排队本身；"
                 "`first_schedule -> first_token` 含 chunked prefill 后续分片、overlap 干扰、处理与发送前记录，不能归为 GPU forward 时间。")
    lines.append("- 配对只在整个 profile 内 key 全局唯一、scheduler arrive 唯一且场景切分一致时成立；"
                 "重复 key、warmup/error 复用、跨场景重复一律排除。")
    lines.append("- 配对后的 `client_minus_engine_arrive_to_first_token_ms` 是客户端与引擎两端合计残差，"
                 "包含两端全部未拆分因素，禁止推断或归因为单一阶段。")
    lines.append("- 不同 profile 的 scheduler 时钟不可比较；工具不输出跨时钟差值或分位数之差。")
    lines.append("")
    lines.append("## 汇总")
    lines.append("")
    totals = report.get("totals", {})
    lines.append(f"- profile 数：{totals.get('profiles_total', 0)}，ok {totals.get('profiles_ok', 0)}，"
                 f"partial {totals.get('profiles_partial', 0)}，missing {totals.get('profiles_missing', 0)}")
    lines.append(f"- client 行：{totals.get('client_total_rows', 0)}；measured {totals.get('client_measured_rows', 0)}；"
                 f"warmup {totals.get('client_warmup_rows', 0)}")
    anomalies = totals.get("scheduler_audit_anomalies", {})
    if anomalies:
        detail = "，".join(f"{k}={v}" for k, v in anomalies.items())
        lines.append(f"- scheduler 审计异常计数：{detail}")
    else:
        lines.append("- scheduler 审计异常计数：全部为 0")
    lines.append("")
    lines.append("## 各 profile")
    lines.append("")
    lines.append("| profile | 状态 | 场景数 | measured | 配对状态/配对/排除 | ttft p50/p95/p99 (ms) | 引擎 arrive→first_token p50/p95 (ms) | chunked 请求 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for rep in report.get("profiles", []):
        client = rep.get("client_overall") or {}
        measured = client.get("measured_rows", 0)
        pairing = rep.get("pairing") or {}
        ttft = (client.get("stats") or {}).get("ttft_ms", {})
        sched = rep.get("scheduler")
        engine = ((sched or {}).get("profile") or {}).get("durations_ms", {}).get(
            "arrive_to_first_token_ms", {})
        chunked = ((sched or {}).get("profile") or {}).get("chunked_prefill_request_count", 0)
        lines.append(
            f"| {rep.get('profile')} | {rep.get('status')} | {len(rep.get('scenarios') or [])} | {measured} | "
            f"{pairing.get('status', 'n/a')}/{pairing.get('paired_count', 0)}/{pairing.get('excluded_count', 0)} | "
            f"{fmt_stat(ttft, 'p50')}/{fmt_stat(ttft, 'p95')}/{fmt_stat(ttft, 'p99')} | "
            f"{fmt_stat(engine, 'p50')}/{fmt_stat(engine, 'p95')} | {chunked} |"
        )
    lines.append("")
    lines.append("## 场景明细")
    lines.append("")
    for rep in report.get("profiles", []):
        if not rep.get("scenarios"):
            lines.append(f"### {rep.get('profile')}（{rep.get('status')}）")
            lines.append("")
            lines.append(f"缺失：{', '.join(rep.get('missing_artifacts') or []) or '无记录'}")
            lines.append("")
            continue
        lines.append(f"### {rep.get('profile')}（{rep.get('status')}）")
        lines.append("")
        sched = rep.get("scheduler") or {}
        partition = sched.get("partition") or {}
        if partition:
            lines.append(f"- 场景切分校验：ok={partition.get('ok')}，arrive 总数 {partition.get('arrive_total')}，"
                         f"client 行总数 {partition.get('client_rows_total')}，来源：{partition.get('scenario_order_source')}")
        audit = sched.get("audit") or {}
        nonzero = {k: v for k, v in audit.items() if v}
        lines.append(f"- 事件审计异常：{nonzero if nonzero else '全部为 0'}")
        sched_profile = sched.get("profile") or {}
        if sched_profile:
            lines.append(f"- prefill schedule 次数分布：{sched_profile.get('prefill_schedule_count_distribution')}；"
                         f"chunked prefill 请求数：{sched_profile.get('chunked_prefill_request_count')}")
        lines.append("")
        for scen in rep.get("scenarios", []):
            client = scen["client"]
            d = client["denominators"]
            ttft = client["stats"].get("ttft_ms", {})
            lines.append(f"- **{scen['scenario']}**（{scen['status']}）：总行 {d['total_rows']}，"
                         f"warmup {d['warmup_rows']}，measured {d['measured_rows']}，"
                         f"唯一 measured key {d['unique_measured_keys']}，重复 key 行 {d['duplicate_measured_key_rows']}；"
                         f"ttft_ms count {ttft.get('count', 0)}，p50 {fmt_stat(ttft, 'p50')}，"
                         f"p95 {fmt_stat(ttft, 'p95')}，p99 {fmt_stat(ttft, 'p99')}")
            if scen.get("pairing"):
                lines.append(f"  配对：{scen['pairing'].get('status')}（paired {scen['pairing'].get('paired_count', 0)}，"
                             f"excluded {scen['pairing'].get('excluded_count', 0)}）")
            scene_sched = (scen.get("scheduler") or {}).get("scene_profile") or {}
            if scene_sched:
                durations = scene_sched.get("durations_ms", {})
                lines.append(
                    "  引擎同域：arrive→first_schedule p50 "
                    f"{fmt_stat(durations.get('arrive_to_first_schedule_prefill_ms', {}), 'p50')} ms，"
                    "first_schedule→first_token p50 "
                    f"{fmt_stat(durations.get('first_schedule_to_first_token_ms', {}), 'p50')} ms，"
                    "arrive→first_token p50 "
                    f"{fmt_stat(durations.get('arrive_to_first_token_ms', {}), 'p50')} ms"
                )
            if client.get("by_stream"):
                for stream, entry in sorted(client["by_stream"].items()):
                    st = entry["stats"].get("ttft_ms", {})
                    lines.append(f"  stream={stream}：{entry['requests']} 条，ttft p50 {fmt_stat(st, 'p50')} ms，"
                                 f"p95 {fmt_stat(st, 'p95')} ms")
        pairing = rep.get("pairing") or {}
        residual = pairing.get("residual_stats") or {}
        if residual.get("count", 0):
            lines.append(f"- 配对残差（两端合计残差，不可单项归因）：count {residual.get('count')}，"
                         f"p50 {fmt_stat(residual, 'p50')} ms，p95 {fmt_stat(residual, 'p95')} ms")
        lines.append("")
    lines.append("## 文件指纹")
    lines.append("")
    for item in report.get("input", {}).get("files", []):
        lines.append(f"- `{item['path']}` size={item['size']} sha256=`{item['sha256']}`")
    missing = report.get("input", {}).get("missing", [])
    if missing:
        lines.append("")
        lines.append("缺失文件：" + "，".join(f"`{m}`" for m in missing))
    lines.append("")
    return "\n".join(lines)


def validate_out_dir(out_arg: str, run_dir: Path) -> Path | None:
    out = Path(out_arg)
    if out.exists():
        return None
    out_resolved = out.resolve()
    run_resolved = run_dir.resolve()
    if out_resolved == run_resolved or run_resolved in out_resolved.parents:
        return None
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="V0.4 离线 TTFT 测量分析工具（只读原始 run 目录，纯标准库）。"
    )
    parser.add_argument("run_dir", help="原始 run 目录（含 run.json 与 profiles/）")
    parser.add_argument(
        "--out",
        default=None,
        help="可选：写入一个尚不存在且不在输入 run 目录内部的新目录（report.json 与 report.md）",
    )
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        print(f"错误：输入 run 目录不存在或不是目录：{run_dir}", file=sys.stderr)
        return 2

    out_dir = None
    if args.out is not None:
        out_dir = validate_out_dir(args.out, run_dir)
        if out_dir is None:
            print(
                "错误：--out 目标已存在，或位于输入 run 目录内部；拒绝写入任何文件。",
                file=sys.stderr,
            )
            return 2

    report = analyze_run(run_dir)
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)

    if out_dir is None:
        print(payload)
        return 0

    markdown = render_markdown(report)
    try:
        out_dir.mkdir(parents=True, exist_ok=False)
        (out_dir / "report.json").write_text(payload + "\n", encoding="utf-8")
        (out_dir / "report.md").write_text(markdown, encoding="utf-8")
    except OSError as exc:
        print(f"错误：写入输出目录失败：{exc}", file=sys.stderr)
        return 3
    summary = {
        "ok": True,
        "out_dir": str(out_dir),
        "files": ["report.json", "report.md"],
        "profiles": report["totals"]["profiles_total"],
        "profiles_ok": report["totals"]["profiles_ok"],
        "profiles_missing": report["totals"]["profiles_missing"],
        "scheduler_audit_total": report["totals"]["scheduler_audit_total"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
