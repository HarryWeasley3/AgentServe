"""AgentServe V0.4 端到端实验：共享 vs 拆分 tokenizer worker。

研究问题：Mini-SGLang 默认 `--num-tokenizer 0`（`share_tokenizer=true`）时，
detokenizer 与 tokenizer 由同一个 worker 进程串行处理，约 3000 token 长输入的
同步 encode 可能推迟并发短输出流式请求的首个内容或后续 token 交付；拆分为
独立 tokenizer worker（`--num-tokenizer 1`）后这种推迟是否下降。

运行方式（在实验机仓库根目录，使用已有 CPython 3.12 虚拟环境）：
    .venv-v01/bin/python scripts/v04_gpu_e2e.py run --gpu GPU-... \
        --model /home/lx/.cache/agentserve/hf-verified-c1899de2/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
        --repo-root "$HOME/projects/AgentServe" \
        --minisgl-root "$HOME/projects/AgentServe/third_party/mini-sglang" \
        --out /tmp/v04-gpu-e2e-<UTC> --repeat 3
只有标准库的开发机可以运行纯函数与结果摘要：
    python scripts/v04_gpu_e2e.py analyze --in results/v04-gpu-e2e-<UTC> \
        --out results/v04-gpu-e2e-<UTC>-analysis

时间域约定：服务端每个进程（scheduler、每个 worker、API）各自用
`time.perf_counter()` 记录事件，文件内每条记录带 `t`、`t_unix`、`clock`、
`pid`；客户端在驱动进程内记录 `C0 = time.perf_counter()`（在
`json.dumps` 序列化与 HTTP 连接之前）。不同进程的 `perf_counter()` 原点不同，
不得相减；跨端只通过客户端解析的 SSE `id=cmpl-<uid>` 与服务端事件里的 uid /
request key 配对，或在同一驱动进程内用请求发出时刻与 chunk 到达时刻比较。

根因诊断（B/C）使用同一驱动：
    --patterns tokenize_only,prefill_only,midstream --only-long-inputs both
    --target-token-trigger 3
负对照组作为 A；B 走真实 worker encode 但不进入 scheduler；C 注入与 D 相同的
预分词 token ID；D 使用完整 HTTP 请求路径。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import http.client
import json
import os
import platform
import re
import secrets
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv-v01"
HOST, PORT = "127.0.0.1", 1919
UUID_RE = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
REPO = "Qwen/Qwen3-0.6B"
REV = "c1899de289a04d12100db370d81485cdf75e47ca"
WEIGHT_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
MINISGL_COMMIT = "9a91cfafe754aa85daee49998176275667eb58f2"

TOPOLOGIES = ("shared", "split")
SIGKILL = getattr(signal, "SIGKILL", signal.SIGTERM)

# 固定服务端配置；shared/split 唯一差异是 --num-tokenizer 0/1。
# 最小矩阵 4.1 的底座是 --max-seq-len-override 2560，但 V0.4 的长输入约
# 3000 token，2560 无法容纳。本实验把 4096 作为显式预注册偏离，审批状态
# 单独记录在 env/spec/plan 与实验文档中，不默默沿用。
SERVER_CONFIG = {
    "dtype": "bfloat16",
    "tp_size": 1,
    "attn": "fi",
    "page_size": 1,
    "num_pages": 16384,
    "max_seq_len_override": 4096,
    "max_prefill_length": 2048,
    "max_running_requests": 8,
    "cuda_graph_max_bs": 0,
    "cache_type": "radix",
    "host": HOST,
    "port": PORT,
}
MATRIX_BASE_SERVER_CONFIG = dict(SERVER_CONFIG, max_seq_len_override=2560)
CONFIG_DEVIATION = {
    "matrix_base_max_seq_len_override": 2560,
    "actual_max_seq_len_override": 4096,
    "reason": "长输入目标约 3000 token，2560 无法容纳；所有正式档位统一使用 4096。",
    "approval_status": "approved",
    "approved_by": "GPT independent review, user-confirmed 2026-12-15",
    "evidence_basis": "v04-minimal-matrix.md 4.1/140; V0.4 long-input design",
}
WARMUP_COUNT = 2
WARMUP_MAX_TOKENS = 4
PATTERN_NAMES = ("midstream", "head", "tokenize_only", "prefill_only")
P1_MODES = ("off", "skip_sampling", "skip_output")
OVERLAP_SCHEDULING_DEFAULT = True
PRE_REQUEST_WAIT_S = 0.15
STALL_THRESHOLDS_MS = (10.0, 15.0, 20.0)
PRIMARY_STALL_THRESHOLD_MS = 15.0


def target_token_trigger_count(args: Any) -> int:
    value = getattr(args, "target_token_trigger", 0)
    return value if isinstance(value, int) else 0


def content_stall_metrics(target_row: dict[str, Any]) -> dict[str, Any]:
    """Compute per-threshold stream stalls on delivered content chunks.

    The full visible sequence is retained; a missing final client ack is not
    reconstructed or truncated. Thresholds are pre-registered and reported
    together, with 15 ms as the primary threshold.
    """
    content = [
        event for event in target_row.get("chunks", [])
        if event.get("kind") == "chunk" and event.get("has_content")
    ]
    times = [float(event.get("t_ms", 0.0)) for event in content]
    gaps = [b - a for a, b in zip(times, times[1:])]
    by_threshold: dict[str, Any] = {}
    for threshold in STALL_THRESHOLDS_MS:
        stalls = [
            {
                "after_content_index": index,
                "start_ms": times[index],
                "end_ms": times[index + 1],
                "gap_ms": gap,
                "excess_ms": gap - threshold,
            }
            for index, gap in enumerate(gaps)
            if gap > threshold
        ]
        by_threshold[f"{threshold:g}"] = {
            "threshold_ms": threshold,
            "count": len(stalls),
            "excess_ms": sum(stall["excess_ms"] for stall in stalls),
            "max_ms": max((stall["gap_ms"] for stall in stalls), default=None),
            "stalls": stalls,
        }
    return {
        "content_chunks": len(content),
        "content_times_ms": times,
        "content_gaps_ms": gaps,
        "thresholds_ms": list(STALL_THRESHOLDS_MS),
        "primary_threshold_ms": PRIMARY_STALL_THRESHOLD_MS,
        "by_threshold": by_threshold,
    }
SIGNAL_NAMES = tuple(
    sig for sig in (
        getattr(signal, "SIGINT", None),
        getattr(signal, "SIGTERM", None),
        getattr(signal, "SIGHUP", None),
    ) if sig is not None
)
GPU_VISIBILITY_POLICY = (
    "每个 run 启动服务前在短生命周期子进程中调用固定仓库 scripts.v01.visible_device："
    "CUDA_VISIBLE_DEVICES 与 NVIDIA_VISIBLE_DEVICES 必须等于授权 UUID，torch 可见设备数"
    "必须恰好为 1，设备 UUID 必须与授权值一致，且设备为 RTX 4090 并支持 BF16；失败不启动服务。"
)
WARMUP_POLICY = (
    "每个 run 发送 2 个 warmup，不计入 measured 统计；warmup 文本按 "
    "topology/long_inputs/pattern 与序号隔离，并记录独立 warmup_key/seed。"
)


def expected_actual_max_seq_len(config: dict[str, Any] | None = None) -> int:
    """按固定版本 engine.py 的 min(max_seq_len, num_pages*page_size) 计算实际上限。"""
    cfg = SERVER_CONFIG if config is None else config
    return min(int(cfg["max_seq_len_override"]), int(cfg["num_pages"]) * int(cfg["page_size"]))


def config_deviation_facts(config: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = SERVER_CONFIG if config is None else config
    return {
        "matrix_base": {
            "max_seq_len_override": int(MATRIX_BASE_SERVER_CONFIG["max_seq_len_override"]),
        },
        "actual_server_config": dict(cfg),
        "actual_max_seq_len": expected_actual_max_seq_len(cfg),
        "deviation": dict(CONFIG_DEVIATION),
    }

WORDS = tuple(
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi "
    "rho sigma tau upsilon phi chi psi omega server cache batch prefix stream token memory "
    "gpu kernel layer tensor attention query key value decode prefill request response scheduler "
    "queue latency throughput window sample signal vector matrix buffer channel socket thread "
    "process segment block page slot handle router policy metric trace profile baseline warm "
    "cold steady random uniform normal sample count rate ratio limit budget cost gain "
    "proof check review audit test run stage step round cycle loop event record read write "
    "open close start stop pause resume retry fail pass warn error debug info trace log".split()
)


# ---------------------------------------------------------------------------
# 通用小工具（纯函数，可离线单测）
# ---------------------------------------------------------------------------

def utc_stamp() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write_json(path: str | Path, data: Any) -> None:
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def request_key(token_ids: list[int] | Any) -> str:
    ids = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
    payload = struct.pack(f"<{len(ids)}i", *(int(token) for token in ids))
    return hashlib.sha1(payload).hexdigest()[:16]


def parse_cmpl_uid(chunk_id: Any) -> int | None:
    if not isinstance(chunk_id, str) or not chunk_id.startswith("cmpl-"):
        return None
    tail = chunk_id[5:]
    return int(tail) if tail.isdigit() else None


# ---------------------------------------------------------------------------
# SSE 解析器：C1 为首个 finish_reason 为空的 chunk，V 为首个非空 content chunk
# ---------------------------------------------------------------------------

class SSEParser:
    """逐行解析 OpenAI 风格 SSE，时间由调用方在读入时传入（同一时钟域）。"""

    def __init__(self, c0: float) -> None:
        self.c0 = c0
        self.buffer = b""
        self.events: list[dict[str, Any]] = []
        # 与固定版本 Mini-SGLang 的真实 SSE 语义对齐：
        # api_server.stream_chat_completions 对每个 ack 发一个 finish_reason=None
        # 的 chunk（首个 ack 可能同时带 role，finished ack 可能内容为空），随后
        # 才发 finish_reason="stop" 的收尾 chunk 和 [DONE]。因此这里把 ack
        # chunk 数作为客户端可见的引擎步数，同时单独统计真内容 chunk。
        self.ack_chunks = 0
        self.steps = 0          # 兼容旧字段：等于 ack_chunks
        self.content_chunks = 0
        self.content_chars = 0
        self.role_only_chunks = 0
        self.empty_delta_chunks = 0
        self.sse_events = 0
        self.parse_errors = 0
        self.finish_reasons: list[str] = []
        self.finish_chunks = 0
        self.done = False
        self.uid: int | None = None
        self.first_chunk: float | None = None
        self.c1: float | None = None
        self.v: float | None = None
        self.first_ack_ts: float | None = None
        self.last_ack_ts: float | None = None
        self.first_content_ts: float | None = None
        self.last_content_ts: float | None = None
        self.finish_ts: float | None = None
        self.done_ts: float | None = None
        self.text_parts: list[str] = []

    def _ms(self, ts: float) -> float:
        return (ts - self.c0) * 1000.0

    def feed(self, data: bytes, now: float) -> list[dict[str, Any]]:
        """喂入原始字节，返回本次解析出的新事件列表。"""
        new_events: list[dict[str, Any]] = []
        self.buffer += data
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            line = line.strip()
            if not line or not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                self.done = True
                self.done_ts = now
                event = {"kind": "done", "t_ms": self._ms(now)}
                self.events.append(event)
                new_events.append(event)
                continue
            if self.done:
                continue
            try:
                item = json.loads(payload)
            except Exception as exc:
                self.parse_errors += 1
                event = {"kind": "parse_error", "t_ms": self._ms(now),
                         "error": f"{type(exc).__name__}: {exc}",
                         "raw": payload[:200].decode("utf-8", "replace")}
                self.events.append(event)
                new_events.append(event)
                continue
            choice = (item.get("choices") or [{}])[0]
            finish_reason = choice.get("finish_reason")
            delta = choice.get("delta") or {}
            content = delta.get("content") or ""
            uid = parse_cmpl_uid(item.get("id"))
            if uid is not None and self.uid is None:
                self.uid = uid
            if self.first_chunk is None:
                self.first_chunk = now
            self.sse_events += 1
            has_role = bool(delta.get("role"))
            event: dict[str, Any] = {
                "kind": "chunk",
                "t_ms": self._ms(now),
                "id": item.get("id"),
                "uid": uid,
                "finish_reason": finish_reason,
                "delta_keys": sorted(delta.keys()),
                "content_chars": len(content),
                "has_content": bool(content),
                "has_role": has_role,
            }
            if finish_reason is not None:
                self.finish_chunks += 1
                self.finish_reasons.append(str(finish_reason))
                if self.finish_ts is None:
                    self.finish_ts = now
            else:
                self.ack_chunks += 1
                self.steps += 1
                if self.c1 is None:
                    self.c1 = now
                if self.first_ack_ts is None:
                    self.first_ack_ts = now
                self.last_ack_ts = now
                if not content:
                    self.empty_delta_chunks += 1
                    if has_role:
                        self.role_only_chunks += 1
                if content:
                    self.content_chunks += 1
                    self.content_chars += len(content)
                    if self.v is None:
                        self.v = now
                    if self.first_content_ts is None:
                        self.first_content_ts = now
                    self.last_content_ts = now
                    self.text_parts.append(content)
            self.events.append(event)
            new_events.append(event)
        return new_events

    def result(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        text = "".join(self.text_parts)

        def ms(ts: float | None) -> float | None:
            return None if ts is None else (ts - self.c0) * 1000.0

        row: dict[str, Any] = {
            "uid": self.uid,
            "first_chunk_ms": ms(self.first_chunk),
            "c1_ms": ms(self.c1),
            "first_content_ms": ms(self.v),
            "first_ack_ms": ms(self.first_ack_ts),
            "last_ack_ms": ms(self.last_ack_ts),
            "first_content_chunk_ms": ms(self.first_content_ts),
            "last_content_chunk_ms": ms(self.last_content_ts),
            # 兼容旧字段：first/last_token 指全部 ack chunk；内容端点单独放在
            # first_content_chunk_ms/last_content_chunk_ms，TPOT 只使用后者。
            "first_token_ms": ms(self.first_ack_ts),
            "last_token_ms": ms(self.last_ack_ts),
            "finish_chunk_ms": ms(self.finish_ts),
            "done_ms": ms(self.done_ts),
            "e2e_ms": ms(self.done_ts if self.done_ts is not None else self.finish_ts),
            "tpot_ms": None if self.first_content_ts is None or self.content_chunks < 2
            else (self.last_content_ts - self.first_content_ts) * 1000.0 / (self.content_chunks - 1),
            "tpot_basis": "first_last_content_chunk_over_content_chunks_minus_one",
            "ntokens": self.steps,
            "ack_chunks": self.ack_chunks,
            "content_chunks": self.content_chunks,
            "content_tokens": self.content_chunks,
            "content_tokens_basis": "content_chunks_proxy",
            "content_chars": self.content_chars,
            "role_only_chunks": self.role_only_chunks,
            "empty_delta_chunks": self.empty_delta_chunks,
            "sse_events": self.sse_events,
            "parse_errors": self.parse_errors,
            "finish_chunks": self.finish_chunks,
            "finish_reasons": list(self.finish_reasons),
            "done": self.done,
            "text": text,
            "text_chars": len(text),
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
            "chunks": list(self.events),
        }
        if extra:
            row.update(extra)
        return row


# ---------------------------------------------------------------------------
# 服务器命令构造（纯函数，可离线单测）
# ---------------------------------------------------------------------------

def build_server_command(python_exe: str, server_script: str, model_path: str,
                         topology: str, config: dict[str, Any] | None = None,
                         *, allow_prefill_budget_override: bool = False) -> list[str]:
    """构造 v04_server.py 的完整命令行；shared/split 仅 --num-tokenizer 不同。"""
    if topology not in TOPOLOGIES:
        raise ValueError(f"未知拓扑：{topology}")
    if config is not None:
        cfg = dict(config)
        if allow_prefill_budget_override:
            # P1 sweeps chunk size while keeping every other V0.4 setting fixed.
            allowed = dict(SERVER_CONFIG, max_prefill_length=cfg.get("max_prefill_length"))
            if cfg != allowed:
                raise ValueError("P1 只允许 max_prefill_length 偏离 SERVER_CONFIG")
        elif cfg != SERVER_CONFIG:
            raise ValueError("V0.4 只允许预注册的 SERVER_CONFIG，拒绝未记录的配置偏离")
    else:
        cfg = dict(SERVER_CONFIG)
    if not isinstance(cfg.get("max_prefill_length"), int) or cfg["max_prefill_length"] <= 0:
        raise ValueError("max_prefill_length 必须是正整数")
    num_tokenizer = 0 if topology == "shared" else 1
    return [
        python_exe, server_script,
        "--model-path", model_path,
        "--dtype", str(cfg["dtype"]),
        "--tp-size", str(cfg["tp_size"]),
        "--attn", str(cfg["attn"]),
        "--page-size", str(cfg["page_size"]),
        "--num-pages", str(cfg["num_pages"]),
        "--max-seq-len-override", str(cfg["max_seq_len_override"]),
        "--max-prefill-length", str(cfg["max_prefill_length"]),
        "--max-running-requests", str(cfg["max_running_requests"]),
        "--cuda-graph-max-bs", str(cfg["cuda_graph_max_bs"]),
        "--cache-type", str(cfg["cache_type"]),
        "--host", str(cfg["host"]),
        "--port", str(cfg["port"]),
        "--num-tokenizer", str(num_tokenizer),
    ]


def balanced_topology_order(repeats: int, topologies: tuple[str, ...] = TOPOLOGIES,
                            start: int = 0) -> list[str]:
    """对所有重复做交替排列（A,B,A,B,...），保证每个拓扑出现次数均衡且顺序交错。"""
    if repeats < 1:
        raise ValueError("repeat 必须 >= 1")
    result: list[str] = []
    for i in range(repeats):
        for j in range(len(topologies)):
            result.append(topologies[(start + i * len(topologies) + j) % len(topologies)])
    return result


def normalize_patterns(patterns: Any) -> tuple[str, ...]:
    """校验并规范化 pattern 列表；未知、空或重复值直接失败，不静默过滤。"""
    pats = tuple(str(p).strip() for p in patterns if str(p).strip())
    if not pats:
        raise ValueError("patterns 不能为空")
    unknown = [p for p in pats if p not in PATTERN_NAMES]
    if unknown:
        raise ValueError(f"未知 pattern：{unknown}；只允许 {list(PATTERN_NAMES)}")
    if len(set(pats)) != len(pats):
        raise ValueError(f"pattern 重复：{list(pats)}")
    return pats


def build_plan(repeats: int, long_inputs: bool = True, patterns: tuple[str, ...] = ("midstream", "head"),
               start: int = 0, only_topology: str | None = None) -> list[dict[str, Any]]:
    """生成实际执行计划。

    每个 item 都单独启动一个全新服务端。`repeat` 是每个
    (topology, pattern) 组合的独立重复序号；同一个 cycle 内所有
    topology × pattern 组合各出现一次。long_inputs=1 时按 pattern 轮换，
    但每个 item 的拓扑仍保持交替（例如共享 midstream、拆分 head、共享
    head、拆分 midstream），避免旧实现把同一拓扑的两个 pattern 连续排在一起。
    `long_inputs=False` 只生成负对照，不展开 patterns。
    """
    if repeats < 1:
        raise ValueError("repeat 必须 >= 1")
    pats = normalize_patterns(patterns)
    topologies = TOPOLOGIES if only_topology is None else (only_topology,)
    if only_topology is not None and only_topology not in TOPOLOGIES:
        raise ValueError(f"未知 topology：{only_topology}")
    plan: list[dict[str, Any]] = []
    if not long_inputs:
        for repeat in range(repeats):
            for t_index in range(len(topologies)):
                topology = topologies[(start + t_index) % len(topologies)]
                plan.append({
                    "index": len(plan),
                    "order_index": len(plan),
                    "topology": topology,
                    "long_inputs": 0,
                    "repeat": repeat,
                    "pattern": "negative_control",
                    "cycle_index": repeat,
                    "within_cycle_index": t_index,
                })
        return plan
    for repeat in range(repeats):
        for pattern_offset in range(len(pats)):
            for t_index in range(len(topologies)):
                topology = topologies[(start + t_index) % len(topologies)]
                pattern = pats[(repeat + pattern_offset + t_index) % len(pats)]
                plan.append({
                    "index": len(plan),
                    "order_index": len(plan),
                    "topology": topology,
                    "long_inputs": 1,
                    "repeat": repeat,
                    "pattern": pattern,
                    "cycle_index": repeat,
                    "within_cycle_index": pattern_offset * len(topologies) + t_index,
                })
    return plan


def plan_long_inputs(repeats: int, only: str = "both",
                     patterns: tuple[str, ...] = ("midstream", "head")) -> list[list[dict[str, Any]]]:
    """返回按 long_inputs 分组的计划；每组内拓扑顺序交替，组内重复独立启动。"""
    if only not in ("both", "0", "1"):
        raise ValueError(f"未知 only_long_inputs：{only}")
    groups: list[list[dict[str, Any]]] = []
    if only in ("both", "0"):
        groups.append(build_plan(repeats, long_inputs=False))
    if only in ("both", "1"):
        groups.append(build_plan(repeats, long_inputs=True, patterns=patterns))
    return groups


def build_execution_plan(repeats: int, only: str, patterns: Any) -> tuple[
        list[list[dict[str, Any]]], list[dict[str, Any]]]:
    pats = normalize_patterns(patterns)
    groups = plan_long_inputs(repeats, only, pats)
    items = [item for group in groups for item in group]
    # 负对照组与 long_inputs 组分别生成时 index/order_index 会从 0 重新开始；
    # 在这里统一成全局顺序，保证 plan.json 能唯一标识实际执行顺序。
    for index, item in enumerate(items):
        item["index"] = index
        item["order_index"] = index
    return groups, items


def classify_run_status(failure: str | None, contaminated: bool,
                        cleanup_released: bool, validation_ok: bool) -> str:
    if failure:
        return "failed"
    if contaminated:
        return "failed_contaminated"
    if not cleanup_released:
        return "failed_cleanup"
    if not validation_ok:
        return "failed_validation"
    return "done"


def should_stop_after_result(result: dict[str, Any]) -> bool:
    """资源释放失败、GPU 可见性异常或端口占用后停止后续实验。"""
    status = result.get("status")
    if status in ("failed_gpu_visibility", "failed_port_in_use"):
        return True
    validation = result.get("validation") or {}
    if validation.get("cleanup_released") is False:
        return True
    cleanup = result.get("cleanup") or {}
    return cleanup.get("released") is False


# ---------------------------------------------------------------------------
# 远程/本地服务器子进程管理
# ---------------------------------------------------------------------------

def base_env(gpu_uuid: str | None = None, extra_pythonpath: list[str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    paths: list[str] = []
    if VENV.exists():
        paths.append(str(VENV / "bin"))
    for candidate in ("/usr/local/cuda-12.4", "/usr/local/cuda-12.6", "/usr/local/cuda"):
        if Path(candidate, "bin", "nvcc").exists():
            env.setdefault("CUDA_HOME", candidate)
            paths.append(str(Path(candidate, "bin")))
            break
    if env.get("PATH"):
        paths.append(env["PATH"])
    if paths:
        env["PATH"] = os.pathsep.join(paths)
    env.update(PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    hf_home = Path.home() / ".cache" / "agentserve" / "hf-verified-c1899de2"
    if hf_home.exists():
        env.setdefault("HF_HOME", str(hf_home))
        env.setdefault("HF_HUB_CACHE", str(hf_home / "hub"))
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("TRANSFORMERS_OFFLINE", "1")
        env.setdefault("UV_OFFLINE", "1")
    if gpu_uuid:
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        env["NVIDIA_VISIBLE_DEVICES"] = gpu_uuid
    env.pop("VIRTUAL_ENV", None)
    env.pop("UV_PROJECT_ENVIRONMENT", None)
    if extra_pythonpath:
        existing = env.get("PYTHONPATH", "")
        parts = [p for p in extra_pythonpath if p]
        if existing:
            parts.append(existing)
        env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def check_output(args: list[str], env: dict[str, str] | None = None, timeout: float = 20.0) -> str:
    return subprocess.check_output(args, text=True, env=env, timeout=timeout).strip()


def nvidia_gpu_row(uuid: str) -> dict[str, Any]:
    out = check_output([
        "nvidia-smi", "-i", uuid,
        "--query-gpu=uuid,name,memory.total,memory.used,memory.free,driver_version,utilization.gpu",
        "--format=csv,noheader,nounits",
    ])
    parts = [item.strip() for item in out.splitlines()[0].split(",")]
    return {"uuid": parts[0], "name": parts[1], "total_mib": int(parts[2]),
            "used_mib": int(parts[3]), "free_mib": int(parts[4]),
            "driver": parts[5], "utilization_pct": int(parts[6])}


def nvidia_compute_apps(uuid: str) -> list[dict[str, Any]]:
    out = check_output([
        "nvidia-smi", "-i", uuid,
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ])
    apps = []
    for line in out.splitlines():
        if line.strip():
            pid, name, used = [item.strip() for item in line.split(",", 2)]
            apps.append({"pid": int(pid), "name": name, "used_mib": int(used)})
    return apps


def own_descendant_pids(root_pid: int) -> set[int]:
    """通过 /proc 读取 root_pid 的全部后代 PID（仅 Linux）。"""
    parents: dict[int, int] = {}
    proc = Path("/proc")
    if not proc.exists():
        return {root_pid}
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            # comm 可能含空格和括号，取最后一个 ')' 之后的部分
            rest = stat[stat.rfind(")") + 2:].split()
            parents[int(entry.name)] = int(rest[1])
        except Exception:
            continue
    result = {root_pid}
    changed = True
    while changed:
        changed = False
        for pid, ppid in parents.items():
            if ppid in result and pid not in result:
                result.add(pid)
                changed = True
    return result


def process_group_pids(pgid: int) -> set[int] | None:
    """返回进程组内仍存活（非僵尸）的 PID；/proc 不可用时返回 None。"""
    proc = Path("/proc")
    if not proc.exists():
        return None
    pids: set[int] = set()
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            rest = stat[stat.rfind(")") + 2:].split()
            state, ppid, pgrp = rest[0], int(rest[1]), int(rest[2])
        except Exception:
            continue
        if pgrp == pgid and state != "Z":
            pids.add(int(entry.name))
    return pids


def pid_in_process_group(pid: int, pgid: int) -> bool | None:
    pids = process_group_pids(pgid)
    if pids is None:
        return None
    return int(pid) in pids


def _listener_inodes(port: int) -> set[str] | None:
    """读取 /proc/net/tcp{,6} 中 LISTEN 在该端口的 socket inode。"""
    found: set[str] = set()
    any_table = False
    for name in ("tcp", "tcp6"):
        path = Path("/proc/net") / name
        if not path.exists():
            continue
        any_table = True
        try:
            lines = path.read_text().splitlines()[1:]
        except Exception:
            continue
        for line in lines:
            fields = line.split()
            if len(fields) < 10:
                continue
            try:
                local_port = int(fields[1].rsplit(":", 1)[1], 16)
            except Exception:
                continue
            if local_port == int(port) and fields[3].upper() == "0A":
                found.add(fields[9])
    return found if any_table else None


def group_owns_listener(pgid: int, port: int) -> bool | None:
    """确认监听端口的 socket 被本次服务进程组持有；/proc 不可用时返回 None。"""
    inodes = _listener_inodes(port)
    if inodes is None:
        return None
    if not inodes:
        return False
    pids = process_group_pids(pgid)
    if pids is None:
        return None
    for pid in pids:
        fd_dir = Path("/proc") / str(pid) / "fd"
        try:
            entries = list(fd_dir.iterdir())
        except Exception:
            continue
        for entry in entries:
            try:
                target = os.readlink(entry)
            except Exception:
                continue
            for inode in inodes:
                if target == f"socket:[{inode}]":
                    return True
    return False


def check_port_free(host: str, port: int, timeout_s: float = 0.25) -> dict[str, Any]:
    """启动前检查端口：已有监听或无法绑定时返回 free=False。"""
    result: dict[str, Any] = {"host": host, "port": int(port), "free": True, "reason": ""}
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_s):
            result.update(free=False, reason="port_listening")
            return result
    except ConnectionRefusedError:
        pass
    except OSError as exc:
        if isinstance(exc, ConnectionRefusedError):
            pass
        elif isinstance(exc, TimeoutError):
            result.update(free=False, reason="connect_timeout")
            return result
        else:
            # 连接探测在某些环境会因地址族等原因失败；继续用 bind 探测。
            result["connect_note"] = f"{type(exc).__name__}: {exc}"
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((host, int(port)))
    except OSError as exc:
        result.update(free=False, reason=f"bind_failed: {type(exc).__name__}: {exc}")
    finally:
        probe.close()
    return result


def read_ready_file(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _raise_on_signal(signum: int, frame: Any) -> None:
    """与 scripts/v01.py 相同的信号处理：把信号转为可被 finally 捕获的异常。"""
    raise KeyboardInterrupt(f"signal {signum}")


def check_gpu_visibility(uuid: str, env: dict[str, str], python_exe: str,
                         repo_root: str | Path, timeout_s: float = 120.0) -> dict[str, Any]:
    """在短生命周期子进程内验证恰好一张可见 GPU 且 UUID 与授权值一致。

    不在驱动进程里 import torch / 建立 CUDA 上下文，避免残留显存占用；复用
    scripts.v01.visible_device 的检查逻辑。
    """
    result: dict[str, Any] = {
        "ok": False,
        "uuid": uuid,
        "python": python_exe,
        "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
        "nvidia_visible_devices": env.get("NVIDIA_VISIBLE_DEVICES"),
        "errors": [],
    }
    if result["cuda_visible_devices"] != uuid:
        result["errors"].append(
            f"CUDA_VISIBLE_DEVICES={result['cuda_visible_devices']!r} != {uuid!r}")
    if result["nvidia_visible_devices"] != uuid:
        result["errors"].append(
            f"NVIDIA_VISIBLE_DEVICES={result['nvidia_visible_devices']!r} != {uuid!r}")
    if result["errors"]:
        return result
    code = (
        "import sys; from scripts.v01 import visible_device; "
        "visible_device(sys.argv[1])"
    )
    try:
        proc = subprocess.run(
            [python_exe, "-c", code, uuid],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        result["errors"].append(f"visible_device 子进程超时 {timeout_s}s")
        return result
    except Exception as exc:
        result["errors"].append(f"visible_device 子进程失败：{type(exc).__name__}: {exc}")
        return result
    result.update(
        returncode=proc.returncode,
        stdout=(proc.stdout or "")[-2000:],
        stderr=(proc.stderr or "")[-2000:],
    )
    result["ok"] = proc.returncode == 0
    if not result["ok"]:
        result["errors"].append(f"visible_device 返回非零：{proc.returncode}")
    return result


def _sample_gpu(uuid: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    gpu = nvidia_gpu_row(uuid)
    apps = nvidia_compute_apps(uuid)
    return gpu, apps


def monitor_gpu(run_dir: Path, uuid: str, server_pid: int, stop: threading.Event,
                start_perf: float) -> None:
    """后台采样 GPU 与计算进程，写入 gpu.csv；发现非本进程树计算进程记录污染。"""
    csv_path = run_dir / "gpu.csv"
    polluted_path = run_dir / "contamination.jsonl"
    with csv_path.open("w", encoding="utf-8") as handle:
        handle.write("t_ms,t_unix,mem_used_mib,mem_free_mib,util_pct,app_count,app_pids,own_pids\n")
        while not stop.is_set():
            sample_perf = time.perf_counter()
            try:
                gpu, apps = _sample_gpu(uuid)
                own = own_descendant_pids(server_pid) if server_pid else set()
                own_apps = [a for a in apps if a["pid"] in own]
                foreign = [a for a in apps if a["pid"] not in own]
                handle.write(
                    f"{(sample_perf - start_perf) * 1000.0:.3f},{time.time():.6f},"
                    f"{gpu['used_mib']},{gpu['free_mib']},{gpu['utilization_pct']},"
                    f"{len(apps)},{'|'.join(str(a['pid']) for a in apps)},"
                    f"{'|'.join(str(p) for p in sorted(own))}\n")
                handle.flush()
                if foreign:
                    with polluted_path.open("a", encoding="utf-8") as ph:
                        ph.write(json.dumps({"t_unix": time.time(), "foreign": foreign,
                                             "all": apps}, ensure_ascii=False) + "\n")
            except Exception as exc:
                handle.write(f"error:{type(exc).__name__}:{exc}\n")
                handle.flush()
            stop.wait(0.25)


def _fetch_models(host: str, port: int, timeout_s: float = 2.0) -> dict[str, Any]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}")
        return json.loads(body)
    finally:
        conn.close()


def wait_http_ready(host: str, port: int, timeout_s: float = 240.0,
                    proc: subprocess.Popen[Any] | None = None,
                    ready_path: Path | None = None,
                    pgid: int | None = None) -> dict[str, Any]:
    """等待 ready 文件、服务进程组归属与 HTTP /v1/models 三重就绪。

    仅返回 200 不能证明响应来自本次子进程，因此要求 ready.json 中的 pid 属于
    本次启动的进程组，并在 /proc 可用时确认监听 socket 也属于该进程组。
    """
    if ready_path is None:
        raise RuntimeError("必须提供 ready_path 才能验证服务归属")
    deadline = time.perf_counter() + timeout_s
    last_error = "尚未就绪"
    while time.perf_counter() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"服务端进程提前退出，退出码 {proc.returncode}")
        ready = read_ready_file(ready_path)
        if ready is None:
            last_error = "ready.json 缺失或不可解析"
            time.sleep(0.25)
            continue
        ready_pid = ready.get("pid")
        if not isinstance(ready_pid, int):
            last_error = "ready.json 缺少 pid"
            time.sleep(0.25)
            continue
        our_pgid = pgid if pgid is not None else (proc.pid if proc is not None else None)
        if our_pgid is None:
            raise RuntimeError("缺少进程组信息，无法验证 ready 归属")
        owned = pid_in_process_group(ready_pid, our_pgid)
        if owned is None:
            # 非 /proc 平台只能退化为进程树比对；Linux 实验机不会走这里。
            owned = bool(proc and (ready_pid == proc.pid or
                                   ready_pid in own_descendant_pids(proc.pid)))
        if not owned:
            last_error = f"ready.json pid={ready_pid} 不属于本次进程组 pgid={our_pgid}"
            time.sleep(0.25)
            continue
        listener_owned = group_owns_listener(our_pgid, port)
        if listener_owned is False:
            last_error = f"端口 {port} 的监听 socket 不属于本次进程组"
            time.sleep(0.25)
            continue
        try:
            models = _fetch_models(host, port)
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(0.25)
            continue
        # HTTP 200 之后再次确认进程仍存活且归属未变化。
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"服务端进程在就绪后退出，退出码 {proc.returncode}")
        if pid_in_process_group(ready_pid, our_pgid) is False:
            last_error = "ready pid 在 HTTP 检查期间离开进程组"
            time.sleep(0.25)
            continue
        return {
            "models": models,
            "ready_path": str(ready_path),
            "ready": ready,
            "ready_pid": ready_pid,
            "pgid": our_pgid,
            "ready_pid_owned": True,
            "listener_owned": listener_owned,
        }
    raise RuntimeError(f"等待服务就绪超时：{last_error}")


def _killpg_safe(pgid: int, sig: int) -> str | None:
    if hasattr(os, "killpg"):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return None
        except Exception as exc:
            return f"{type(exc).__name__}: {exc}"
        return None
    return "os.killpg unavailable"


def stop_process_group(proc: subprocess.Popen[Any], timeout_s: float = 20.0,
                       pgid: int | None = None) -> dict[str, Any]:
    """无论父进程是否已退出，都清理自己启动的整个进程组。"""
    if pgid is None:
        try:
            pgid = os.getpgid(proc.pid)
        except Exception:
            pgid = proc.pid
    result: dict[str, Any] = {"pid": proc.pid, "pgid": int(pgid)}
    before = process_group_pids(int(pgid))
    result["group_pids_before"] = sorted(before) if before is not None else None
    # 关键：不能因为父进程 poll() 已完成就跳过 killpg；worker/scheduler 子进程
    # 可能仍在同进程组内占用 GPU。
    signal_error = _killpg_safe(int(pgid), signal.SIGTERM)
    if signal_error:
        result["signal_error"] = signal_error
        if proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is None:
            try:
                proc.wait(timeout=0.1)
            except subprocess.TimeoutExpired:
                pass
        alive = process_group_pids(int(pgid))
        if alive is None:
            if proc.poll() is not None:
                break
        elif not alive:
            break
        time.sleep(0.1)
    alive = process_group_pids(int(pgid))
    forced = False
    if alive:
        forced = True
        _killpg_safe(int(pgid), SIGKILL)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    pass
            alive_after = process_group_pids(int(pgid))
            if alive_after is None or not alive_after:
                break
            time.sleep(0.1)
        alive = process_group_pids(int(pgid))
    remaining = sorted(alive) if alive is not None else []
    result.update(
        forced=forced,
        signal_error=signal_error,
        exit_code=proc.poll(),
        remaining_pids=remaining,
        group_empty=(alive is None and proc.poll() is not None) or (alive is not None and not alive),
    )
    return result


# ---------------------------------------------------------------------------
# 提示词构造与客户端请求
# ---------------------------------------------------------------------------

def _words(rng_seed: int, count: int) -> str:
    import random

    rng = random.Random(rng_seed)
    return " ".join(rng.choice(WORDS) for _ in range(count))


def context_text(tokenizer: Any, target_tokens: int, seed: int) -> str:
    """与 v02_bench 相同的翻倍构造法，生成接近 target_tokens 的自然词文本。"""
    import random

    rng = random.Random(seed)
    words: list[str] = []
    tokens: list[int] = []
    while len(tokens) < target_tokens:
        batch = max(16, (target_tokens - len(tokens)) // 2)
        words.extend(rng.choice(WORDS) for _ in range(batch))
        tokens = tokenizer.encode(" ".join(words))
    return tokenizer.decode(tokens[:target_tokens])


def prompt_text(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def prompt_ids(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    text = prompt_text(tokenizer, messages)
    return tokenizer.encode(text, return_tensors="pt").view(-1).tolist()


def warmup_messages(topology: str, long_inputs: int, pattern: str,
                    index: int) -> tuple[list[dict[str, str]], str, int]:
    """返回带有场景隔离 key/seed 的固定 warmup 消息。

    文本本身也带有 topology/long_inputs/pattern 与序号，避免不同场景共享同一
    前缀；warmup_key 与 measured 的 prompt key 命名空间分离。
    """
    key = f"warmup:{topology}:{long_inputs}:{pattern}:{index}"
    seed = int.from_bytes(
        hashlib.sha256(f"{topology}:{long_inputs}:{pattern}:{index}".encode()).digest()[:3],
        "big",
    ) % 100000
    text = (
        f"Warmup request {index} for scenario {pattern}, topology {topology}, "
        f"long_inputs {long_inputs}. Reply with one short sentence."
    )
    return [{"role": "user", "content": text}], key, seed


def make_payload(model: str, messages: list[dict[str, str]], max_tokens: int) -> dict[str, Any]:
    return {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "ignore_eos": True,
        "stream": True,
    }


def chat_request(host: str, port: int, model: str, messages: list[dict[str, str]],
                 max_tokens: int, timeout_s: float = 120.0) -> dict[str, Any]:
    """单条流式 chat 请求；C0 在序列化与连接之前记录。"""
    c0_perf = time.perf_counter()  # 必须在 json.dumps 与 HTTPConnection 之前
    c0_unix = time.time()
    c0_monotonic = time.monotonic()
    payload = make_payload(model, messages, max_tokens)
    t0 = time.perf_counter()
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    serialize_ms = (time.perf_counter() - t0) * 1000.0
    row: dict[str, Any] = {
        "request_kind": "chat",
        "model": model,
        "max_tokens": int(max_tokens),
        "messages_chars": [len(m["content"]) for m in messages],
        "payload_sha256": hashlib.sha256(body).hexdigest()[:16],
        "c0_perf": c0_perf,
        "c0_unix": c0_unix,
        "c0_monotonic": c0_monotonic,
        "serialize_ms": serialize_ms,
        "first_chunk_ms": None,
        "c1_ms": None,
        "first_content_ms": None,
        "e2e_ms": None,
        "tpot_ms": None,
        "ntokens": 0,
        "error": None,
    }
    parser = SSEParser(c0_perf)
    connection = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        t_conn = time.perf_counter()
        connection.connect()
        row["connect_ms"] = (time.perf_counter() - t_conn) * 1000.0
        t_send = time.perf_counter()
        connection.request("POST", "/v1/chat/completions", body,
                           {"Content-Type": "application/json",
                            "Accept": "text/event-stream"})
        row["send_ms"] = (time.perf_counter() - t_send) * 1000.0
        response = connection.getresponse()
        row["http_status"] = response.status
        if response.status != 200:
            error_body = response.read(4000).decode("utf-8", "replace")
            raise RuntimeError(f"HTTP {response.status}: {error_body}")
        while True:
            chunk = response.read1(65536)
            now = time.perf_counter()
            if not chunk:
                break
            parser.feed(chunk, now)
            if parser.done:
                break
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            connection.close()
        except Exception:
            pass
    row.update(parser.result())
    row["request_kind"] = "chat"
    row["c0_perf"] = c0_perf
    row["c0_unix"] = c0_unix
    row["c0_monotonic"] = c0_monotonic
    row["serialize_ms"] = serialize_ms
    row["payload_sha256"] = hashlib.sha256(body).hexdigest()[:16]
    row["messages_chars"] = [len(m["content"]) for m in messages]
    row["model"] = model
    row["max_tokens"] = int(max_tokens)
    # steps_delta 沿用 V0.2 归档口径：客户端可见 ack chunk 数减去请求的
    # max_tokens。固定版本在默认 overlap 下可能出现 -1，需由阶段探针解释。
    row["steps_delta"] = int(row["ntokens"]) - int(max_tokens)
    return row


def tokenize_only_request(host: str, port: int, messages: list[dict[str, str]],
                          max_tokens: int, timeout_s: float = 120.0) -> dict[str, Any]:
    """Ask the serving tokenizer worker to encode, without entering the scheduler."""
    c0_perf = time.perf_counter()
    c0_unix = time.time()
    payload = {
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "ignore_eos": True,
    }
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    row: dict[str, Any] = {
        "request_kind": "chat",
        "max_tokens": int(max_tokens),
        "diagnostic_mode": "tokenize_only",
        "c0_perf": c0_perf,
        "c0_unix": c0_unix,
        "c0_monotonic": time.monotonic(),
        "serialize_ms": 0.0,
        "payload_sha256": hashlib.sha256(body).hexdigest()[:16],
        "uid": None,
        "http_status": None,
        "error": None,
        "done": False,
        "ntokens": 0,
        "ack_chunks": 0,
        "content_chunks": 0,
        "content_tokens": 0,
        "content_chars": 0,
        "sse_events": 0,
        "parse_errors": 0,
        "finish_chunks": 0,
        "finish_reasons": [],
        "e2e_ms": None,
        "encoded_length": None,
    }
    connection = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        t0 = time.perf_counter()
        connection.request("POST", "/v04/tokenize-only", body,
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        row["http_status"] = response.status
        raw = response.read()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {raw.decode('utf-8', 'replace')[:4000]}")
        data = json.loads(raw.decode("utf-8"))
        row["uid"] = data.get("uid")
        row["encoded_length"] = data.get("length")
        row["done"] = True
        row["e2e_ms"] = (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            connection.close()
        except Exception:
            pass
    return row


def pretokenized_chat_request(host: str, port: int, model: str, input_ids: list[int],
                              max_tokens: int, timeout_s: float = 120.0) -> dict[str, Any]:
    """Stream a chat request whose token IDs were produced before the timer."""
    c0_perf = time.perf_counter()
    c0_unix = time.time()
    c0_monotonic = time.monotonic()
    payload = {
        "model": model,
        "input_ids": [int(token_id) for token_id in input_ids],
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "ignore_eos": True,
        "stream": True,
    }
    t0 = time.perf_counter()
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    serialize_ms = (time.perf_counter() - t0) * 1000.0
    row: dict[str, Any] = {
        "request_kind": "chat",
        "model": model,
        "max_tokens": int(max_tokens),
        "diagnostic_mode": "prefill_only",
        "payload_sha256": hashlib.sha256(body).hexdigest()[:16],
        "c0_perf": c0_perf,
        "c0_unix": c0_unix,
        "c0_monotonic": c0_monotonic,
        "serialize_ms": serialize_ms,
        "first_chunk_ms": None,
        "c1_ms": None,
        "first_content_ms": None,
        "e2e_ms": None,
        "tpot_ms": None,
        "ntokens": 0,
        "error": None,
    }
    parser = SSEParser(c0_perf)
    connection = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        t_conn = time.perf_counter()
        connection.connect()
        row["connect_ms"] = (time.perf_counter() - t_conn) * 1000.0
        t_send = time.perf_counter()
        connection.request("POST", "/v04/pretokenized", body,
                           {"Content-Type": "application/json",
                            "Accept": "text/event-stream"})
        row["send_ms"] = (time.perf_counter() - t_send) * 1000.0
        response = connection.getresponse()
        row["http_status"] = response.status
        if response.status != 200:
            error_body = response.read(4000).decode("utf-8", "replace")
            raise RuntimeError(f"HTTP {response.status}: {error_body}")
        while True:
            chunk = response.read1(65536)
            now = time.perf_counter()
            if not chunk:
                break
            parser.feed(chunk, now)
            if parser.done:
                break
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            connection.close()
        except Exception:
            pass
    row.update(parser.result())
    row["request_kind"] = "chat"
    row["c0_perf"] = c0_perf
    row["c0_unix"] = c0_unix
    row["c0_monotonic"] = c0_monotonic
    row["serialize_ms"] = serialize_ms
    row["payload_sha256"] = hashlib.sha256(body).hexdigest()[:16]
    row["model"] = model
    row["max_tokens"] = int(max_tokens)
    if row.get("uid") is None:
        row["uid"] = parser.uid
    row["steps_delta"] = int(row["ntokens"]) - int(max_tokens)
    return row


def wait_for_target_token_event(scheduler_path: Path, target_key: str,
                                trigger_tokens: int, timeout_s: float = 30.0) -> dict[str, Any]:
    """Tail scheduler events until the target has emitted k scheduler tokens."""
    if trigger_tokens < 1:
        raise ValueError("trigger_tokens 必须 >= 1")
    deadline = time.perf_counter() + timeout_s
    position = 0
    target_uid: int | None = None
    seen = 0
    while time.perf_counter() < deadline:
        if scheduler_path.exists():
            with scheduler_path.open("rb") as handle:
                handle.seek(position)
                data = handle.read()
            consumed = 0
            for raw in data.splitlines(keepends=True):
                if not raw.endswith(b"\n"):
                    break
                consumed += len(raw)
                try:
                    event = json.loads(raw.decode("utf-8"))
                except Exception:
                    continue
                if (target_uid is None and event.get("e") == "arrive"
                        and event.get("key") == target_key):
                    target_uid = int(event.get("uid"))
                elif (target_uid is not None and event.get("e") == "token"
                      and int(event.get("uid", -1)) == target_uid):
                    seen += 1
                    if seen >= trigger_tokens:
                        return {
                            "ok": True,
                            "target_uid": target_uid,
                            "token_count": seen,
                            "trigger_perf": time.perf_counter(),
                            "trigger_event_t": event.get("t"),
                        }
            position += consumed
        time.sleep(0.002)
    return {
        "ok": False,
        "target_uid": target_uid,
        "token_count": seen,
        "trigger_perf": None,
        "error": f"timeout waiting for {trigger_tokens} target tokens",
    }


def scheduled_chat(host: str, port: int, model: str, messages: list[dict[str, str]],
                   max_tokens: int, base_perf: float, offset_ms: float,
                   barrier: threading.Barrier, out: dict[str, Any], slot: str,
                   timeout_s: float = 120.0) -> None:
    """按统一绝对时刻 base_perf+offset 启动请求（同一驱动进程时钟）。"""
    try:
        barrier.wait(timeout=10.0)
    except threading.BrokenBarrierError:
        pass
    target_perf = base_perf + offset_ms / 1000.0
    while time.perf_counter() < target_perf:
        time.sleep(0.0005)
    out[slot] = chat_request(host, port, model, messages, max_tokens, timeout_s)


def scheduled_noop(base_perf: float, offset_ms: float,
                   barrier: threading.Barrier) -> None:
    """Match the paired request's wait/barrier timing without sending anything."""
    try:
        barrier.wait(timeout=10.0)
    except threading.BrokenBarrierError:
        pass
    target_perf = base_perf + offset_ms / 1000.0
    while time.perf_counter() < target_perf:
        time.sleep(0.0005)


def run_negative_control_request(host: str, port: int, model: str,
                                 messages: list[dict[str, str]], max_tokens: int,
                                 base_perf: float, target_offset_ms: float,
                                 sham_offset_ms: float,
                                 timeout_s: float = 120.0) -> dict[str, Any]:
    """Send the target from the same threaded/barrier path as the paired runs.

    The second thread waits like the long-request sender but sends nothing.
    This removes the direct-main-thread/immediate-send difference from the
    negative control.
    """
    barrier = threading.Barrier(2)
    results: dict[str, Any] = {}
    target_thread = threading.Thread(
        target=scheduled_chat,
        args=(host, port, model, messages, max_tokens, base_perf,
              target_offset_ms, barrier, results, "target", timeout_s),
    )
    sham_thread = threading.Thread(
        target=scheduled_noop,
        args=(base_perf, sham_offset_ms, barrier),
    )
    target_thread.start()
    sham_thread.start()
    target_thread.join(timeout=150.0)
    sham_thread.join(timeout=150.0)
    if "target" not in results:
        raise RuntimeError("负对照目标请求线程未完成")
    return results["target"]


# ---------------------------------------------------------------------------
# 驱动主流程
# ---------------------------------------------------------------------------

def sha256sums(directory: Path, exclude: set[str] | None = None) -> dict[str, str]:
    """生成相对路径 -> SHA256 映射（不含 SHA256SUMS 自身）。"""
    exclude = exclude or set()
    result: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(directory).as_posix()
        if rel == "SHA256SUMS" or rel in exclude:
            continue
        result[rel] = file_sha256(path)
    return result


def write_sha256sums(directory: Path) -> int:
    mapping = sha256sums(directory)
    lines = [f"{digest}  {rel}\n" for rel, digest in mapping.items()]
    (directory / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")
    return len(lines)


def verify_sha256sums(directory: Path) -> dict[str, Any]:
    sums_path = directory / "SHA256SUMS"
    if not sums_path.exists():
        return {"ok": False, "reason": "missing SHA256SUMS", "checked": 0, "mismatches": []}
    mismatches: list[str] = []
    checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        target = directory / rel
        checked += 1
        if not target.is_file() or file_sha256(target) != digest:
            mismatches.append(rel)
    return {"ok": not mismatches, "checked": checked, "mismatches": mismatches}


class Driver:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        p1_mode = getattr(args, "p1_mode", "off")
        self.p1_mode = p1_mode if p1_mode in P1_MODES else "off"
        prefill_budget = getattr(args, "prefill_budget",
                                 SERVER_CONFIG["max_prefill_length"])
        if not isinstance(prefill_budget, int) or prefill_budget <= 0:
            prefill_budget = int(SERVER_CONFIG["max_prefill_length"])
        self.prefill_budget = int(prefill_budget)
        self.server_config = dict(SERVER_CONFIG, max_prefill_length=self.prefill_budget)
        self.out = Path(args.out).resolve()
        self.server_script = str(Path(args.server_script).resolve())
        self.model_path = str(Path(args.model).resolve())
        self.port = int(args.port)
        self.host = args.host
        self.uuid = args.gpu
        if not UUID_RE.fullmatch(self.uuid):
            raise SystemExit("必须显式提供 nvidia-smi 中的 GPU UUID（GPU-...）")
        self.tokenizer = None
        self.env_facts: dict[str, Any] = {}
        self.client_dir = Path(args.client_dir).resolve() if args.client_dir else None
        self.repo_root = Path(args.repo_root).resolve() if getattr(args, "repo_root", None) else None
        self.minisgl_root = (Path(args.minisgl_root).resolve()
                             if getattr(args, "minisgl_root", None) else None)

    def _script_env(self) -> dict[str, str]:
        paths = [self.client_dir] if self.client_dir else []
        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in paths:
            paths.append(script_dir)
        repo_root = self.repo_root or ROOT
        repo_scripts = str(repo_root / "scripts")
        if repo_scripts not in paths:
            paths.append(repo_scripts)
        env = base_env(self.uuid, extra_pythonpath=paths)
        env["AGENTSERVE_P1_MODE"] = self._effective_p1_mode()
        return env

    def _effective_p1_mode(self) -> str:
        mode = getattr(self, "p1_mode", "off")
        return mode if mode in P1_MODES else "off"

    def _effective_server_config(self) -> dict[str, Any]:
        config = getattr(self, "server_config", None)
        return dict(config) if config is not None else dict(SERVER_CONFIG)

    def prepare(self) -> None:
        if self.out.exists() and any(self.out.iterdir()):
            raise SystemExit(f"结果目录已存在且非空，拒绝覆盖：{self.out}")
        self.out.mkdir(parents=True, exist_ok=True)
        env = self._script_env()
        repo_root = (self.repo_root or ROOT).resolve()
        minisgl_root = (self.minisgl_root or (repo_root / "third_party" / "mini-sglang")).resolve()
        self.repo_root = repo_root
        self.minisgl_root = minisgl_root
        weights = Path(self.model_path) / "model.safetensors"
        weight_sha = file_sha256(weights) if weights.exists() else None

        def safe_sha(path: Path) -> str | None:
            try:
                return file_sha256(path) if path.is_file() else None
            except Exception:
                return None

        def git_probe(root: Path) -> dict[str, Any]:
            out: dict[str, Any] = {"path": str(root), "errors": []}
            try:
                out["head"] = check_output(["git", "-C", str(root), "rev-parse", "HEAD"])
            except Exception as exc:
                out["head"] = None
                out["errors"].append(f"rev-parse: {type(exc).__name__}: {exc}")
            try:
                out["status"] = check_output(["git", "-C", str(root), "status", "--porcelain"])
            except Exception as exc:
                out["status"] = None
                out["errors"].append(f"status: {type(exc).__name__}: {exc}")
            return out

        server_script = Path(self.server_script).resolve()
        executed_scripts = {
            "v04_gpu_e2e.py": Path(__file__).resolve(),
            "v04_server.py": server_script,
            "v04_probe.py": server_script.parent / "v04_probe.py",
            "v02_worker.py": server_script.parent / "v02_worker.py",
            "v02_probe.py": server_script.parent / "v02_probe.py",
            "p1_lightweight.py": server_script.parent / "p1_lightweight.py",
        }
        repo_scripts = {
            name: repo_root / "scripts" / name for name in executed_scripts
        }
        executed_hashes = {name: safe_sha(path) for name, path in executed_scripts.items()}
        repo_hashes = {name: safe_sha(path) for name, path in repo_scripts.items()}
        scripts_match_repo = all(
            executed_hashes[name] is not None
            and repo_hashes[name] is not None
            and executed_hashes[name] == repo_hashes[name]
            for name in executed_scripts
        )

        model_path = Path(self.model_path)
        parts = model_path.resolve().parts
        observed_revision = REV if REV in parts else model_path.name
        repo_probe = git_probe(repo_root)
        minisgl_probe = git_probe(minisgl_root)
        facts: dict[str, Any] = {
            "t_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": sys.version,
            "python_executable": sys.executable,
            "model_path": self.model_path,
            "model_revision_expected": REV,
            "model_revision_observed": observed_revision,
            "model_revision_ok": observed_revision == REV,
            "weight_expected_sha256": WEIGHT_SHA256,
            "weight_actual_sha256": weight_sha,
            "weight_ok": weight_sha == WEIGHT_SHA256,
            "minisgl_expected_commit": MINISGL_COMMIT,
            "repo_root": str(repo_root),
            "repo_head": repo_probe.get("head"),
            "repo_status": repo_probe.get("status"),
            "repo_clean": repo_probe.get("status") == "",
            "repo_git_errors": repo_probe["errors"],
            "minisgl_root": str(minisgl_root),
            "minisgl_head": minisgl_probe.get("head"),
            "minisgl_status": minisgl_probe.get("status"),
            "minisgl_clean": minisgl_probe.get("status") == "",
            "minisgl_git_errors": minisgl_probe["errors"],
            "executed_script_paths": {k: str(v) for k, v in executed_scripts.items()},
            "executed_script_sha256": executed_hashes,
            "repo_script_sha256": repo_hashes,
            "scripts_match_repo": scripts_match_repo,
            "driver_script_sha256": executed_hashes.get("v04_gpu_e2e.py"),
            "server_script_sha256": executed_hashes.get("v04_server.py"),
            "probe_script_sha256": executed_hashes.get("v04_probe.py"),
            "v02_worker_sha256": executed_hashes.get("v02_worker.py"),
            "v02_probe_sha256": executed_hashes.get("v02_probe.py"),
            "p1_lightweight_sha256": executed_hashes.get("p1_lightweight.py"),
            "p1_mode": self._effective_p1_mode(),
            "p1_long_only": bool(getattr(self.args, "p1_long_only", False)),
            "prefill_budget": int(self._effective_server_config()["max_prefill_length"]),
            "server_config": self._effective_server_config(),
            "max_seq_len_override": int(self._effective_server_config()["max_seq_len_override"]),
            "actual_max_seq_len": expected_actual_max_seq_len(),
            "config_deviation": config_deviation_facts(self._effective_server_config()),
            "gpu_uuid": self.uuid,
            "output_tokens": int(self.args.output_tokens),
            "long_tokens": int(self.args.long_tokens),
            "repeats": 1 if getattr(self.args, "pilot", False) else int(self.args.repeat),
            "pilot": bool(getattr(self.args, "pilot", False)),
            "warmup_count": WARMUP_COUNT,
            "warmup_policy": WARMUP_POLICY,
            "overlap_scheduling_default": OVERLAP_SCHEDULING_DEFAULT,
            "gpu_visibility_policy": GPU_VISIBILITY_POLICY,
            "arrival_offsets_ms": {"midstream_long_after_target": int(self.args.midstream_delay_ms),
                                   "head_target_after_long": int(self.args.head_delay_ms)},
        }
        try:
            facts["nvidia_smi"] = check_output([
                "nvidia-smi", "--query-gpu=uuid,name,memory.total,memory.used,memory.free,"
                "driver_version,utilization.gpu", "--format=csv,noheader,nounits"])
        except Exception as exc:
            facts["nvidia_smi_error"] = f"{type(exc).__name__}: {exc}"
        for mod in ("torch", "transformers", "minisgl"):
            try:
                facts[f"module_{mod}"] = check_output([
                    sys.executable, "-c",
                    f"import {mod}, importlib.metadata as m; print(getattr({mod}, '__version__', '') "
                    f"or m.version('{mod}'))"], env=env, timeout=60.0)
            except Exception as exc:
                facts[f"module_{mod}_error"] = f"{type(exc).__name__}: {exc}"
        self.env_facts = facts
        reasons: list[str] = []
        if not facts["repo_head"]:
            reasons.append("无法取得仓库 HEAD")
        if facts["repo_status"] is None:
            reasons.append("无法取得仓库 git status")
        elif facts["repo_status"] != "":
            reasons.append(f"仓库工作区不干净（要求 clean）：{facts['repo_status'][:200]}")
        if not facts["minisgl_head"]:
            reasons.append("无法取得 Mini-SGLang HEAD")
        elif facts["minisgl_head"] != MINISGL_COMMIT:
            reasons.append(f"Mini-SGLang 版本不匹配：{facts['minisgl_head']} != {MINISGL_COMMIT}")
        if facts["minisgl_status"] is None:
            reasons.append("无法取得 Mini-SGLang git status")
        elif facts["minisgl_status"] != "":
            reasons.append(f"Mini-SGLang 工作区不干净：{facts['minisgl_status'][:200]}")
        if not scripts_match_repo:
            reasons.append("driver/server/probe/worker/probe helper 的脚本哈希缺失或不一致")
        if not facts["model_revision_ok"]:
            reasons.append(f"模型 revision 不匹配：{observed_revision} != {REV}")
        if facts["weight_actual_sha256"] != WEIGHT_SHA256:
            reasons.append(f"模型权重 SHA256 不匹配：{facts['weight_actual_sha256']} != {WEIGHT_SHA256}")
        if facts.get("nvidia_smi_error"):
            reasons.append(f"nvidia-smi 查询失败：{facts['nvidia_smi_error']}")
        for mod in ("torch", "transformers", "minisgl"):
            if not facts.get(f"module_{mod}"):
                reasons.append(f"模块版本不可取得：{mod} {facts.get(f'module_{mod}_error', '')}")
        # 显式偏离 4096 是当前预注册方案；未获审批时允许准备证据，但必须
        # 在 plan/run/summary 中保留 pending 状态，由审核者决定是否上卡。
        facts["provenance_ok"] = not reasons
        facts["provenance_errors"] = reasons
        write_json(self.out / "env.json", facts)
        if reasons:
            raise SystemExit("运行前 provenance 检查失败：" + "；".join(reasons))

    def load_tokenizer(self) -> Any:
        if self.tokenizer is None:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        return self.tokenizer

    def build_prompts(self) -> dict[str, Any]:
        tokenizer = self.load_tokenizer()
        target_messages = [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Reply with a short list of GPU scheduling terms."},
        ]
        long_messages = [
            {"role": "system", "content": "You are a careful assistant. Read the context and answer."},
            {"role": "user", "content": context_text(tokenizer, int(self.args.long_tokens), seed=4021)
             + "\n\nSummarize the context in one word."},
        ]
        target_ids = prompt_ids(tokenizer, target_messages)
        long_ids = prompt_ids(tokenizer, long_messages)
        if getattr(self.args, "p1_long_only", False):
            # P1 single-long baseline: put the long prompt in the target slot
            # and use the normal target thread/validation path.  The long
            # slot remains unused (the caller must select only_long_inputs=0).
            target_messages = long_messages
            target_ids = long_ids
        if not (int(self.args.long_min_tokens) <= len(long_ids) <= int(self.args.long_max_tokens)):
            raise RuntimeError(f"长输入 token 数 {len(long_ids)} 不在要求范围 "
                               f"[{self.args.long_min_tokens}, {self.args.long_max_tokens}]")
        max_seq_len = expected_actual_max_seq_len()
        if len(long_ids) + 1 > max_seq_len:
            raise RuntimeError(f"长输入 {len(long_ids)} + 1 token 超出实际 max_seq_len {max_seq_len}")
        if len(target_ids) + int(self.args.output_tokens) > max_seq_len:
            raise RuntimeError(f"目标输入 {len(target_ids)} + {self.args.output_tokens} token "
                               f"超出实际 max_seq_len {max_seq_len}")
        return {
            "target": {"messages": target_messages, "prompt_ids": target_ids,
                       "key": request_key(target_ids), "input_len": len(target_ids),
                       "max_tokens": int(self.args.output_tokens)},
            "long": {"messages": long_messages, "prompt_ids": long_ids,
                     "key": request_key(long_ids), "input_len": len(long_ids),
                     "max_tokens": 1},
        }

    def write_prompt_spec(self, prompts: dict[str, Any]) -> dict[str, Any]:
        spec = {
            "target": {k: prompts["target"][k] for k in ("key", "input_len", "max_tokens")},
            "long": {k: prompts["long"][k] for k in ("key", "input_len", "max_tokens")},
        }
        spec["target"]["messages_preview"] = [
            {"role": m["role"], "content": m["content"][:160]} for m in prompts["target"]["messages"]]
        spec["long"]["messages_preview"] = [
            {"role": m["role"], "content": m["content"][:160]} for m in prompts["long"]["messages"]]
        return spec

    def run_one(self, item: dict[str, Any], prompts: dict[str, Any], seq: int) -> dict[str, Any]:
        topology = item["topology"]
        pattern = item["pattern"]
        run_name = f"{seq:02d}_{topology}_{item['long_inputs']}_{pattern}_r{item['repeat']}"
        run_dir = self.out / run_name
        run_dir.mkdir(parents=False, exist_ok=False)
        (run_dir / "workers").mkdir()
        warmup_spec = []
        for warm_index in range(WARMUP_COUNT):
            warm_msgs, warm_key, warm_seed = warmup_messages(
                topology, item["long_inputs"], pattern, warm_index)
            warmup_spec.append({
                "index": warm_index,
                "max_tokens": WARMUP_MAX_TOKENS,
                "warmup_key": warm_key,
                "seed": warm_seed,
                "counted": False,
                "messages_preview": [
                    {"role": m["role"], "content": m["content"][:160]} for m in warm_msgs
                ],
            })
        spec: dict[str, Any] = {
            "run_name": run_name,
            "plan_item": item,
            "topology": topology,
            "num_tokenizer": 0 if topology == "shared" else 1,
            "long_inputs": item["long_inputs"],
            "pattern": pattern,
            "repeat": item["repeat"],
            "model_path": self.model_path,
            "gpu_uuid": self.uuid,
            "host": self.host,
            "port": self.port,
            "p1_mode": self._effective_p1_mode(),
            "p1_long_only": bool(getattr(self.args, "p1_long_only", False)),
            "prefill_budget": int(self._effective_server_config()["max_prefill_length"]),
            "server_config": self._effective_server_config(),
            "max_seq_len_override": int(self._effective_server_config()["max_seq_len_override"]),
            "actual_max_seq_len": expected_actual_max_seq_len(),
            "config_deviation": config_deviation_facts(self._effective_server_config()),
            "warmup_policy": WARMUP_POLICY,
            "warmup_count": WARMUP_COUNT,
            "overlap_scheduling_default": OVERLAP_SCHEDULING_DEFAULT,
            "gpu_visibility_policy": GPU_VISIBILITY_POLICY,
            "warmup_spec": warmup_spec,
            "allocation": {
                "target": {"offset_ms": 0.0 if pattern in ("negative_control", "midstream",
                                                           "tokenize_only", "prefill_only")
                           else float(self.args.head_delay_ms)},
                "long": {"offset_ms": float(self.args.midstream_delay_ms) if pattern == "midstream" else 0.0},
            },
            "request_scheduling": {
                "base_wait_ms": round(PRE_REQUEST_WAIT_S * 1000.0, 1),
                "target_thread": True,
                "long_thread": pattern != "negative_control",
                "sham_long_thread": pattern == "negative_control",
                "sham_long_offset_ms": (float(self.args.midstream_delay_ms)
                                        if pattern == "negative_control"
                                        and target_token_trigger_count(self.args) == 0 else None),
                "target_token_trigger": target_token_trigger_count(self.args),
                "trigger_mode": ("target_token"
                                 if target_token_trigger_count(self.args) > 0
                                 and (pattern == "negative_control"
                                      or pattern in ("midstream", "tokenize_only", "prefill_only"))
                                 else "wall_clock"),
                "long_action": ("tokenize_only" if pattern == "tokenize_only"
                                else "prefill_only" if pattern == "prefill_only"
                                else "chat" if pattern == "midstream" else None),
            },
            "prompts": self.write_prompt_spec(prompts),
            "started_unix": time.time(),
        }
        # 保留启动前的资源快照，GPU 分配由调用方负责。
        gpu, apps = _sample_gpu(self.uuid)
        spec["gpu_before"] = gpu
        spec["apps_before"] = apps
        write_json(run_dir / "spec.json", spec)
        run_result: dict[str, Any] = {
            "run_name": run_name, "plan_item": item, "status": "started",
            "started_unix": time.time(), "validation": {}, "errors": [],
        }

        env = self._script_env()
        visibility = check_gpu_visibility(
            self.uuid, env, sys.executable, self.repo_root or ROOT)
        spec["gpu_visibility"] = visibility
        run_result["gpu_visibility"] = visibility
        write_json(run_dir / "spec.json", spec)
        if not visibility["ok"]:
            run_result["status"] = "failed_gpu_visibility"
            run_result["errors"] = visibility["errors"]
            run_result["finished_unix"] = time.time()
            write_json(run_dir / "run.json", run_result)
            return run_result

        port_state = check_port_free(self.host, self.port)
        spec["port_check"] = port_state
        write_json(run_dir / "spec.json", spec)
        if not port_state["free"]:
            run_result["status"] = "failed_port_in_use"
            run_result["errors"] = [f"端口 {self.host}:{self.port} 不可用：{port_state['reason']}"]
            run_result["finished_unix"] = time.time()
            write_json(run_dir / "run.json", run_result)
            return run_result

        server_cmd = build_server_command(
            sys.executable, self.server_script, self.model_path, topology,
            config=self._effective_server_config(),
            allow_prefill_budget_override=(
                self._effective_server_config() != SERVER_CONFIG),
        )
        spec["server_command"] = server_cmd
        write_json(run_dir / "spec.json", spec)
        env["AGENTSERVE_V02_PROBE"] = str(run_dir / "scheduler.jsonl")
        env["AGENTSERVE_V02_READY"] = str(run_dir / "ready.json")
        env["AGENTSERVE_V04_API_PROBE"] = str(run_dir / "api.jsonl")
        env["AGENTSERVE_V04_WORKER_DIR"] = str(run_dir / "workers")
        env["AGENTSERVE_V04_SERVER_PID"] = ""
        log_path = run_dir / "server.log"
        start_perf = time.perf_counter()
        rows: list[dict[str, Any]] = []
        cleanup: dict[str, Any] | None = None
        failure: str | None = None
        interrupted: BaseException | None = None
        proc: subprocess.Popen[Any] | None = None
        pgid: int | None = None
        monitor: threading.Thread | None = None
        stop_monitor: threading.Event | None = None
        log_handle: Any = None
        old_handlers: dict[int, Any] = {}
        for sig in SIGNAL_NAMES:
            try:
                old_handlers[sig] = signal.signal(sig, _raise_on_signal)
            except (ValueError, OSError):
                continue
        try:
            log_handle = log_path.open("w", encoding="utf-8")
            proc = subprocess.Popen(
                server_cmd, cwd=str(self.repo_root or ROOT), env=env,
                stdout=log_handle, stderr=subprocess.STDOUT, start_new_session=True)
            pgid = proc.pid
            stop_monitor = threading.Event()
            monitor = threading.Thread(
                target=monitor_gpu,
                args=(run_dir, self.uuid, proc.pid, stop_monitor, start_perf),
                daemon=True)
            monitor.start()
            readiness = wait_http_ready(
                self.host, self.port, timeout_s=float(self.args.startup_timeout),
                proc=proc, ready_path=run_dir / "ready.json", pgid=pgid)
            run_result["models"] = readiness["models"]
            run_result["startup"] = readiness
            spec["startup"] = readiness
            try:
                boot_events = load_jsonl_strict(run_dir / "scheduler.jsonl")["items"]
                boot = next((ev for ev in boot_events if ev.get("e") == "boot"), None)
                spec["observed_max_seq_len"] = (boot or {}).get("max_seq_len")
            except Exception:
                spec["observed_max_seq_len"] = None
            write_json(run_dir / "spec.json", spec)
            # 预热：短输出请求，不计入统计；使用独立内容避免与正式请求共享前缀。
            for warm_index in range(WARMUP_COUNT):
                warm_msgs, warm_key, warm_seed = warmup_messages(
                    topology, item["long_inputs"], pattern, warm_index)
                warm = chat_request(self.host, self.port, self.model_path,
                                    warm_msgs, max_tokens=WARMUP_MAX_TOKENS)
                warm.update({
                    "warmup": True,
                    "request_kind": "warmup",
                    "counted": False,
                    "warmup_index": warm_index,
                    "warmup_key": warm_key,
                    "warmup_seed": warm_seed,
                    "scenario": pattern,
                    "topology": topology,
                    "long_inputs": item["long_inputs"],
                    "pattern": pattern,
                })
                rows.append(warm)
                if warm.get("error") or warm.get("steps_delta") not in (0, -1):
                    raise RuntimeError(f"预热请求异常：{warm.get('error')} "
                                       f"ntokens={warm.get('ntokens')} "
                                       f"steps_delta={warm.get('steps_delta')}")

            target = prompts["target"]
            long_p = prompts["long"]
            if pattern == "negative_control":
                base = time.perf_counter() + PRE_REQUEST_WAIT_S
                target_off = float(spec["allocation"]["target"]["offset_ms"])
                trigger_after = target_token_trigger_count(self.args)
                if trigger_after > 0:
                    results: dict[str, Any] = {}
                    target_thread = threading.Thread(
                        target=scheduled_chat,
                        args=(self.host, self.port, self.model_path,
                              target["messages"], target["max_tokens"],
                              base, target_off, threading.Barrier(1),
                              results, "target"),
                    )

                    def sham_trigger() -> None:
                        results["trigger"] = wait_for_target_token_event(
                            run_dir / "scheduler.jsonl", target["key"], trigger_after,
                        )

                    trigger_thread = threading.Thread(target=sham_trigger)
                    trigger_thread.start()
                    target_thread.start()
                    target_thread.join(timeout=150.0)
                    trigger_thread.join(timeout=150.0)
                    if not results.get("trigger", {}).get("ok"):
                        raise RuntimeError(
                            f"负对照目标 token 触发失败：{results.get('trigger')}")
                    if "target" not in results:
                        raise RuntimeError("负对照目标请求线程未完成")
                    row = results["target"]
                    row["trigger_observed"] = results["trigger"]
                else:
                    row = run_negative_control_request(
                        self.host, self.port, self.model_path,
                        target["messages"], target["max_tokens"],
                        base, target_off, float(self.args.midstream_delay_ms),
                    )
                row["request_kind"] = "target"
                row.update({"pattern": pattern, "long_inputs": 0,
                            "key": target["key"], "input_len": target["input_len"]})
                if row.get("trigger_observed") and row.get("c0_perf") is not None:
                    trigger_rel = (row["trigger_observed"]["trigger_perf"]
                                   - row["c0_perf"]) * 1000.0
                    row["trigger_observed_rel_ms"] = trigger_rel
                    if row.get("e2e_ms") is not None:
                        row["trigger_observed_before_target_end"] = (
                            trigger_rel < float(row["e2e_ms"]))
                rows.append(row)
            elif (target_token_trigger_count(self.args) > 0
                  and pattern in ("midstream", "tokenize_only", "prefill_only")):
                base = time.perf_counter() + PRE_REQUEST_WAIT_S
                results: dict[str, Any] = {}
                target_off = float(spec["allocation"]["target"]["offset_ms"])
                trigger_tokens = target_token_trigger_count(self.args)
                target_thread = threading.Thread(
                    target=scheduled_chat,
                    args=(self.host, self.port, self.model_path,
                          target["messages"], target["max_tokens"],
                          base, target_off, threading.Barrier(1), results, "target"),
                )

                def trigger_worker() -> None:
                    trig = wait_for_target_token_event(
                        run_dir / "scheduler.jsonl", target["key"], trigger_tokens,
                    )
                    if not trig.get("ok"):
                        results["trigger_error"] = trig
                        return
                    if pattern == "tokenize_only":
                        row = tokenize_only_request(
                            self.host, self.port, long_p["messages"], long_p["max_tokens"],
                        )
                    elif pattern == "prefill_only":
                        row = pretokenized_chat_request(
                            self.host, self.port, self.model_path,
                            long_p["prompt_ids"], long_p["max_tokens"],
                        )
                    else:
                        row = chat_request(
                            self.host, self.port, self.model_path,
                            long_p["messages"], long_p["max_tokens"],
                        )
                    row.update({
                        "trigger_target_tokens": trig["token_count"],
                        "trigger_target_uid": trig["target_uid"],
                        "trigger_perf": trig["trigger_perf"],
                        "trigger_event_t": trig.get("trigger_event_t"),
                        "trigger_to_long_c0_ms": (
                            (row.get("c0_perf") - trig["trigger_perf"]) * 1000.0
                            if row.get("c0_perf") is not None else None),
                    })
                    results["long"] = row

                trigger_thread = threading.Thread(target=trigger_worker)
                trigger_thread.start()
                target_thread.start()
                target_thread.join(timeout=150.0)
                trigger_thread.join(timeout=150.0)
                if results.get("trigger_error"):
                    raise RuntimeError(f"目标 token 触发失败：{results['trigger_error']}")
                if "target" not in results or "long" not in results:
                    raise RuntimeError(f"触发式请求线程未完成：{sorted(results)}")
                target_row = results["target"]
                long_row = results["long"]
                target_row.update({"request_kind": "target", "pattern": pattern,
                                   "long_inputs": 1, "key": target["key"],
                                   "input_len": target["input_len"]})
                long_row.update({"request_kind": "long_input", "pattern": pattern,
                                 "long_inputs": 1, "key": long_p["key"],
                                 "input_len": long_p["input_len"]})
                c0 = target_row["c0_perf"]
                long_c0_rel = (long_row["c0_perf"] - c0) * 1000.0
                long_end_rel = (long_row["c0_perf"] + (long_row.get("e2e_ms") or 0.0) / 1000.0 - c0) * 1000.0
                target_times = [e["t_ms"] for e in target_row["chunks"]
                                if e["kind"] == "chunk" and e.get("finish_reason") is None]
                gaps = []
                for a, b in zip(target_times, target_times[1:]):
                    gaps.append({"start_ms": a, "end_ms": b, "gap_ms": b - a,
                                 "overlaps_long": a <= long_end_rel and b >= long_c0_rel})
                target_row["long_c0_rel_ms"] = long_c0_rel
                target_row["long_started_before_target_end"] = (
                    target_row.get("e2e_ms") is not None
                    and long_c0_rel < float(target_row["e2e_ms"]))
                target_row["long_window_end_rel_ms"] = long_end_rel
                target_row["long_window_overlap_ms"] = [long_c0_rel, long_end_rel]
                target_row["gaps"] = gaps
                overlaps = [g["gap_ms"] for g in gaps if g["overlaps_long"]]
                target_row["max_gap_in_long_window_ms"] = max(overlaps) if overlaps else None
                target_row["max_gap_ms"] = max((g["gap_ms"] for g in gaps), default=None)
                long_row["target_c0_rel_ms"] = (target_row["c0_perf"] - long_row["c0_perf"]) * 1000.0
                rows.append(target_row)
                rows.append(long_row)
            else:
                base = time.perf_counter() + PRE_REQUEST_WAIT_S
                barrier = threading.Barrier(2)
                results: dict[str, Any] = {}
                slots = {}
                target_off = spec["allocation"]["target"]["offset_ms"]
                long_off = spec["allocation"]["long"]["offset_ms"]
                t1 = threading.Thread(target=scheduled_chat,
                                      args=(self.host, self.port, self.model_path,
                                            target["messages"], target["max_tokens"],
                                            base, target_off, barrier, results, "target"))
                t2 = threading.Thread(target=scheduled_chat,
                                      args=(self.host, self.port, self.model_path,
                                            long_p["messages"], long_p["max_tokens"],
                                            base, long_off, barrier, results, "long"))
                t1.start()
                t2.start()
                t1.join(timeout=150.0)
                t2.join(timeout=150.0)
                if "target" not in results or "long" not in results:
                    raise RuntimeError(f"请求线程未完成：{sorted(results)}")
                target_row = results["target"]
                long_row = results["long"]
                target_row.update({"request_kind": "target", "pattern": pattern,
                                   "long_inputs": 1, "key": target["key"],
                                   "input_len": target["input_len"]})
                long_row.update({"request_kind": "long_input", "pattern": pattern,
                                 "long_inputs": 1, "key": long_p["key"],
                                 "input_len": long_p["input_len"]})
                # 同一驱动进程时钟内计算长请求窗口（从长请求 C0 到其结束）与目标流间隔。
                c0 = target_row["c0_perf"]
                long_c0_rel = (long_row["c0_perf"] - c0) * 1000.0
                long_end_rel = (long_row["c0_perf"] + (long_row["e2e_ms"] or 0.0) / 1000.0 - c0) * 1000.0
                target_times = [e["t_ms"] for e in target_row["chunks"]
                                if e["kind"] == "chunk" and e.get("finish_reason") is None]
                gaps = []
                for a, b in zip(target_times, target_times[1:]):
                    gaps.append({"start_ms": a, "end_ms": b, "gap_ms": b - a,
                                 "overlaps_long": a <= long_end_rel and b >= long_c0_rel})
                target_row["long_c0_rel_ms"] = long_c0_rel
                target_row["long_started_before_target_end"] = (
                    target_row.get("e2e_ms") is not None
                    and long_c0_rel < float(target_row["e2e_ms"]))
                target_row["long_window_end_rel_ms"] = long_end_rel
                target_row["long_window_overlap_ms"] = [
                    long_c0_rel, long_end_rel]
                target_row["gaps"] = gaps
                overlaps = [g["gap_ms"] for g in gaps if g["overlaps_long"]]
                target_row["max_gap_in_long_window_ms"] = max(overlaps) if overlaps else None
                target_row["max_gap_ms"] = max((g["gap_ms"] for g in gaps), default=None)
                long_row["target_c0_rel_ms"] = (target_row["c0_perf"] - long_row["c0_perf"]) * 1000.0
                rows.append(target_row)
                rows.append(long_row)
        except BaseException as exc:
            failure = f"{type(exc).__name__}: {exc}"
            run_result["errors"].append(failure)
            if not isinstance(exc, Exception):
                interrupted = exc
            try:
                # 提前失败时仍把已收集到的请求（如预热）落盘，便于排查。
                with (run_dir / "rows.jsonl").open("w", encoding="utf-8") as handle:
                    for row in rows:
                        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            except Exception as row_exc:
                run_result["errors"].append(f"rows_write: {type(row_exc).__name__}: {row_exc}")
        finally:
            # 清理期间忽略新的终止信号，避免 finally 被再次打断；结束后恢复。
            for sig in old_handlers:
                try:
                    signal.signal(sig, signal.SIG_IGN)
                except Exception:
                    pass
            try:
                monitor_error: str | None = None
                if stop_monitor is not None:
                    stop_monitor.set()
                # 先清理服务进程组，再收尾监控线程：即使 Monitor 线程从未成功
                # start 或 join 抛 RuntimeError，也不能跳过 GPU 进程清理。
                if proc is not None:
                    cleanup = stop_process_group(proc, pgid=pgid)
                if monitor is not None:
                    try:
                        monitor.join(timeout=5.0)
                    except BaseException as exc:
                        monitor_error = f"{type(exc).__name__}: {exc}"
                if cleanup is not None and monitor_error:
                    cleanup["monitor_cleanup_error"] = monitor_error
                if log_handle is not None:
                    try:
                        log_handle.close()
                    except Exception:
                        pass
                if cleanup is not None:
                    # 清理后确认目标卡上不再存在我们的进程，并等待显存释放
                    release_ok = False
                    release_samples: list[dict[str, Any]] = []
                    apps_last: list[dict[str, Any]] = []
                    for _ in range(12):
                        try:
                            gpu_after, apps_after = _sample_gpu(self.uuid)
                            release_samples.append({"t_unix": time.time(),
                                                    "used_mib": gpu_after["used_mib"],
                                                    "apps": apps_after})
                            apps_last = apps_after
                            if not apps_after:
                                release_ok = True
                                break
                        except Exception as exc:
                            release_samples.append({"error": f"{type(exc).__name__}: {exc}"})
                        time.sleep(0.5)
                    group_after = process_group_pids(pgid) if pgid is not None else None
                    cleanup["post_group_pids"] = (
                        sorted(group_after) if group_after is not None else None)
                    cleanup["foreign_pids"] = [a.get("pid") for a in apps_last]
                    cleanup["released"] = bool(release_ok and cleanup.get("group_empty"))
                    cleanup["post_samples"] = release_samples
                    write_json(run_dir / "cleanup.json", cleanup)
            except BaseException as cleanup_exc:
                if cleanup is None:
                    cleanup = {
                        "pid": getattr(proc, "pid", None),
                        "pgid": pgid,
                        "released": False,
                    }
                cleanup["released"] = False
                cleanup["cleanup_error"] = f"{type(cleanup_exc).__name__}: {cleanup_exc}"
                try:
                    write_json(run_dir / "cleanup.json", cleanup)
                except Exception:
                    pass
            finally:
                for sig, handler in old_handlers.items():
                    try:
                        signal.signal(sig, handler)
                    except Exception:
                        pass

        for row in rows:
            if row.get("request_kind") == "target":
                stall_metrics = content_stall_metrics(row)
                row["content_stall_metrics"] = stall_metrics
                for threshold, entry in stall_metrics["by_threshold"].items():
                    suffix = f"{threshold}ms"
                    row[f"stall_count_{suffix}"] = entry["count"]
                    row[f"stall_excess_ms_{suffix}"] = entry["excess_ms"]
                    row[f"stall_max_ms_{suffix}"] = entry["max_ms"]
        if failure is None:
            with (run_dir / "rows.jsonl").open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

        contamination_path = run_dir / "contamination.jsonl"
        contaminated = contamination_path.exists() and contamination_path.stat().st_size > 0
        if pattern in ("tokenize_only", "prefill_only"):
            validation = self.validate_root_cause_run(
                run_dir, rows, prompt_set=prompts, plan_item=item)
        else:
            validation = self.validate_run(
                run_dir, rows, prompt_set=prompts, plan_item=item)
        validation["contaminated"] = contaminated
        cleanup_released = bool(cleanup and cleanup.get("released"))
        validation["cleanup_released"] = cleanup_released
        run_result["cleanup"] = cleanup
        if not cleanup_released:
            validation["errors"].append(
                "cleanup: 进程组未完全释放或目标卡仍有计算进程")
            validation["checks"].append({
                "name": "cleanup_released",
                "ok": False,
                "detail": {"cleanup": cleanup},
            })
            validation["ok"] = False
        run_result["validation"] = validation
        run_result["status"] = classify_run_status(
            failure, contaminated, cleanup_released, bool(validation["ok"]))
        if interrupted is not None:
            run_result["interrupted"] = f"{type(interrupted).__name__}: {interrupted}"
        run_result["finished_unix"] = time.time()
        write_json(run_dir / "run.json", run_result)
        write_sha256sums(run_dir)
        if interrupted is not None:
            raise interrupted
        return run_result

    def validate_root_cause_run(self, run_dir: Path, rows: list[dict[str, Any]],
                                prompt_set: dict[str, Any],
                                plan_item: dict[str, Any] | None = None) -> dict[str, Any]:
        """Diagnostic-stage validation for B/C; target and mode-specific evidence only."""
        checks: list[dict[str, Any]] = []
        errors: list[str] = []

        def check(name: str, ok: bool, detail: Any = None) -> None:
            checks.append({"name": name, "ok": bool(ok), "detail": detail})
            if not ok:
                errors.append(f"{name}: {detail}")

        targets = [r for r in rows if r.get("request_kind") == "target"]
        longs = [r for r in rows if r.get("request_kind") == "long_input"]
        warmups = [r for r in rows if r.get("warmup")]
        patterns = (plan_item or {}).get("pattern")
        expected_long = patterns in ("tokenize_only", "prefill_only", "midstream", "head")
        check("target_count", len(targets) == 1, len(targets))
        check("long_count", len(longs) == (1 if expected_long else 0), len(longs))
        check("warmup_count", len(warmups) == WARMUP_COUNT, len(warmups))

        bad_json_lines = 0
        missing_artifacts: list[str] = []
        loaded: dict[str, list[dict[str, Any]]] = {}
        for rel in ("rows.jsonl", "scheduler.jsonl", "api.jsonl"):
            item = load_jsonl_strict(run_dir / rel)
            bad_json_lines += item["bad_lines"]
            if item["missing"]:
                missing_artifacts.append(rel)
            loaded[rel] = item["items"]
        worker_dir = run_dir / "workers"
        worker_events: list[dict[str, Any]] = []
        worker_files = sorted(worker_dir.glob("*.jsonl")) if worker_dir.exists() else []
        if not worker_files:
            missing_artifacts.append("workers/*.jsonl")
        for path in worker_files:
            item = load_jsonl_strict(path)
            bad_json_lines += item["bad_lines"]
            worker_events.extend(item["items"])
        check("bad_json_lines", bad_json_lines == 0, bad_json_lines)
        check("missing_artifacts", not missing_artifacts, missing_artifacts)

        scheduler_events = loaded["scheduler.jsonl"]
        api_events = loaded["api.jsonl"]
        tokens: dict[int, int] = {}
        arrives: dict[int, list[dict[str, Any]]] = {}
        for event in scheduler_events:
            if event.get("e") == "arrive":
                arrives.setdefault(int(event.get("uid", -1)), []).append(event)
            elif event.get("e") == "token":
                uid = int(event.get("uid", -1))
                tokens[uid] = tokens.get(uid, 0) + 1
        api_recv = {int(e.get("uid", -1)) for e in api_events if e.get("e") == "api_recv"}
        api_stream = {int(e.get("uid", -1)) for e in api_events if e.get("e") == "api_stream_start"}
        encode_uids = {
            int(u) for event in worker_events if event.get("e") == "encode_start"
            for u in event.get("uids", [])
        }

        target_uid: int | None = None
        if len(targets) == 1:
            target = targets[0]
            uid = target.get("uid")
            check("target_http", target.get("http_status") == 200, target.get("http_status"))
            check("target_no_error", not target.get("error"), target.get("error"))
            check("target_done", bool(target.get("done")), target.get("done"))
            check("target_uid", isinstance(uid, int), uid)
            check("target_key", target.get("key") == prompt_set["target"]["key"],
                  {"observed": target.get("key"),
                   "expected": prompt_set["target"]["key"]})
            check("target_input_len",
                  target.get("input_len") == prompt_set["target"]["input_len"],
                  {"observed": target.get("input_len"),
                   "expected": prompt_set["target"]["input_len"]})
            check("target_finish",
                  target.get("finish_reasons") == ["stop"]
                  and target.get("finish_chunks") == 1,
                  {"finish_reasons": target.get("finish_reasons"),
                   "finish_chunks": target.get("finish_chunks")})
            check("target_parse_errors", int(target.get("parse_errors", 0)) == 0,
                  target.get("parse_errors"))
            check("target_content_tokens_basis",
                  target.get("content_tokens") == target.get("content_chunks"),
                  {"content_tokens": target.get("content_tokens"),
                   "content_chunks": target.get("content_chunks")})
            if "sse_events" in target and "ack_chunks" in target:
                check("target_sse_events",
                      target.get("sse_events") ==
                      int(target.get("ack_chunks", 0)) + int(target.get("finish_chunks", 0)),
                      {"sse_events": target.get("sse_events"),
                       "ack_chunks": target.get("ack_chunks"),
                       "finish_chunks": target.get("finish_chunks")})
            check("target_ntokens_range",
                  8 <= int(target.get("ntokens") or 0) <= 16,
                  {"ntokens": target.get("ntokens")})
            if isinstance(uid, int):
                target_uid = uid
                check("target_arrive", len(arrives.get(uid, [])) == 1, arrives.get(uid, []))
                check("target_token_events",
                      tokens.get(uid, 0) == int(target.get("max_tokens") or 0),
                      {"observed": tokens.get(uid, 0), "max_tokens": target.get("max_tokens")})
                check("target_api", uid in api_recv and uid in api_stream,
                      {"recv": uid in api_recv, "stream": uid in api_stream})
                check("target_encode", uid in encode_uids, sorted(encode_uids))
            check("target_steps_delta", target.get("steps_delta") in (0, -1),
                  target.get("steps_delta"))

        if len(longs) == 1 and expected_long:
            long_row = longs[0]
            uid = long_row.get("uid")
            check("long_http", long_row.get("http_status") == 200, long_row.get("http_status"))
            check("long_no_error", not long_row.get("error"), long_row.get("error"))
            check("long_done", bool(long_row.get("done")), long_row.get("done"))
            check("long_uid", isinstance(uid, int), uid)
            check("long_uid_differs_from_target",
                  isinstance(uid, int) and target_uid is not None and uid != target_uid,
                  {"target_uid": target_uid, "long_uid": uid})
            check("long_key", long_row.get("key") == prompt_set["long"]["key"],
                  {"observed": long_row.get("key"), "expected": prompt_set["long"]["key"]})
            check("long_input_len",
                  long_row.get("input_len") == prompt_set["long"]["input_len"],
                  {"observed": long_row.get("input_len"),
                   "expected": prompt_set["long"]["input_len"]})
            if isinstance(uid, int):
                if patterns == "tokenize_only":
                    check("long_tokenize_only_no_scheduler",
                          not arrives.get(uid) and tokens.get(uid, 0) == 0,
                          {"arrives": len(arrives.get(uid, [])),
                           "tokens": tokens.get(uid, 0)})
                    check("long_tokenize_only_encode", uid in encode_uids, sorted(encode_uids))
                    check("long_tokenize_length",
                          long_row.get("encoded_length") == prompt_set["long"]["input_len"],
                          {"encoded": long_row.get("encoded_length"),
                           "expected": prompt_set["long"]["input_len"]})
                elif patterns == "prefill_only":
                    long_arrives = arrives.get(uid, [])
                    check("long_prefill_arrive", len(long_arrives) == 1, long_arrives)
                    check("long_prefill_arrive_key",
                          len(long_arrives) == 1
                          and long_arrives[0].get("key") == prompt_set["long"]["key"],
                          long_arrives[0].get("key") if long_arrives else None)
                    check("long_prefill_arrive_input_len",
                          len(long_arrives) == 1
                          and int(long_arrives[0].get("input_len", -1))
                          == prompt_set["long"]["input_len"],
                          long_arrives[0].get("input_len") if long_arrives else None)
                    check("long_prefill_tokens",
                          tokens.get(uid, 0) == int(long_row.get("max_tokens") or 0),
                          {"observed": tokens.get(uid, 0),
                           "max_tokens": long_row.get("max_tokens")})
                    check("long_prefill_api", uid in api_recv and uid in api_stream,
                          {"recv": uid in api_recv, "stream": uid in api_stream})
                    check("long_prefill_no_encode", uid not in encode_uids, sorted(encode_uids))
                    check("long_prefill_finish",
                          long_row.get("finish_reasons") == ["stop"]
                          and long_row.get("finish_chunks") == 1,
                          {"finish_reasons": long_row.get("finish_reasons"),
                           "finish_chunks": long_row.get("finish_chunks")})
                    check("long_prefill_parse_errors",
                          int(long_row.get("parse_errors", 0)) == 0,
                          long_row.get("parse_errors"))
                    check("long_prefill_steps_delta",
                          long_row.get("steps_delta") in (0, -1),
                          long_row.get("steps_delta"))
        return {
            "ok": not errors,
            "errors": errors,
            "checks": checks,
            "bad_json_lines": bad_json_lines,
            "missing_artifacts": sorted(set(missing_artifacts)),
            "scheduler_audit_total": 0,
            "scheduler_audit_anomalies": [],
        }

    def validate_run(self, run_dir: Path, rows: list[dict[str, Any]],
                     prompt_set: dict[str, Any],
                     plan_item: dict[str, Any] | None = None) -> dict[str, Any]:
        checks: list[dict[str, Any]] = []
        errors: list[str] = []
        anomalies: list[dict[str, Any]] = []
        missing_artifacts: list[str] = []
        bad_json_lines_by_file: dict[str, int] = {}
        bad_json_lines_detail: list[dict[str, Any]] = []

        def check(name: str, ok: bool, detail: Any = None) -> None:
            checks.append({"name": name, "ok": bool(ok), "detail": detail})
            if not ok:
                errors.append(f"{name}: {detail}")

        def audit(name: str, detail: Any = None) -> None:
            anomalies.append({"name": name, "detail": detail})
            check(name, False, detail)

        def read_jsonl(rel: str, required: bool = True) -> list[dict[str, Any]]:
            path = run_dir / rel
            loaded = load_jsonl_strict(path)
            if loaded["missing"]:
                if required:
                    missing_artifacts.append(rel)
                    check(f"required_artifact:{rel}", False, "missing")
                return []
            if loaded["bad_lines"]:
                bad_json_lines_by_file[rel] = loaded["bad_lines"]
                bad_json_lines_detail.extend(
                    [dict(item, file=rel) for item in loaded["bad_detail"]])
                check(f"bad_json:{rel}", False, loaded["bad_lines"])
            return loaded["items"]

        targets = [r for r in rows if r.get("request_kind") == "target"]
        longs = [r for r in rows if r.get("request_kind") == "long_input"]
        warmups = [r for r in rows if r.get("warmup")]
        measured = [r for r in rows if not r.get("warmup")]
        expected_long = bool(targets and targets[0].get("long_inputs"))
        check("target_count", len(targets) == 1, len(targets))
        check("long_count", len(longs) == (1 if expected_long else 0), len(longs))
        check("warmup_count", len(warmups) == WARMUP_COUNT,
              {"count": len(warmups), "expected": WARMUP_COUNT})
        check("warmup_indices", sorted(int(r.get("warmup_index", -1)) for r in warmups) ==
              list(range(WARMUP_COUNT)), [r.get("warmup_index") for r in warmups])

        # 读取必需产物；坏行或缺失文件不允许静默通过。
        rows_on_disk = read_jsonl("rows.jsonl")
        if "rows.jsonl" not in missing_artifacts:
            check("rows_count_on_disk", len(rows_on_disk) == len(rows),
                  {"on_disk": len(rows_on_disk), "in_memory": len(rows)})
        scheduler_events = read_jsonl("scheduler.jsonl")
        api_events = read_jsonl("api.jsonl")
        worker_dir = run_dir / "workers"
        if not worker_dir.exists():
            missing_artifacts.append("workers/")
            check("required_artifact:workers/", False, "missing")
            worker_events: list[dict[str, Any]] = []
        else:
            worker_events = []
            worker_files = sorted(worker_dir.glob("*.jsonl"))
            if not worker_files:
                missing_artifacts.append("workers/*.jsonl")
                check("required_artifact:workers/*.jsonl", False, "missing")
            for wpath in worker_files:
                loaded = load_jsonl_strict(wpath)
                rel = wpath.relative_to(run_dir).as_posix()
                if loaded["bad_lines"]:
                    bad_json_lines_by_file[rel] = loaded["bad_lines"]
                    bad_json_lines_detail.extend(
                        [dict(item, file=rel) for item in loaded["bad_detail"]])
                    check(f"bad_json:{rel}", False, loaded["bad_lines"])
                for ev in loaded["items"]:
                    ev["_file"] = wpath.name
                    worker_events.append(ev)
        if (run_dir / "contamination.jsonl").exists():
            read_jsonl("contamination.jsonl", required=False)
        bad_json_lines = sum(bad_json_lines_by_file.values())

        # 客户端请求字段与 SSE 计数口径。
        for row in rows:
            if row.get("warmup"):
                check("warmup_http", row.get("http_status") == 200, row.get("http_status"))
                check("warmup_no_error", not row.get("error"), row.get("error"))
                check("warmup_done", bool(row.get("done")), row.get("done"))
                check("warmup_not_counted", row.get("counted") is False,
                      row.get("counted"))
                if plan_item:
                    check("warmup_scenario", row.get("pattern") == plan_item.get("pattern")
                          and row.get("topology") == plan_item.get("topology"),
                          {"row": {"pattern": row.get("pattern"), "topology": row.get("topology")},
                           "plan": {"pattern": plan_item.get("pattern"),
                                    "topology": plan_item.get("topology")}})
                delta = row.get("steps_delta")
                check("warmup_steps_delta", delta in (0, -1),
                      {"steps_delta": delta, "ntokens": row.get("ntokens"),
                       "max_tokens": row.get("max_tokens")})
                continue
            kind = row.get("request_kind")
            check(f"{kind}_http", row.get("http_status") == 200, row.get("http_status"))
            check(f"{kind}_no_error", not row.get("error"), row.get("error"))
            check(f"{kind}_done", bool(row.get("done")), row.get("done"))
            check(f"{kind}_finish_reasons", row.get("finish_reasons") == ["stop"],
                  row.get("finish_reasons"))
            check(f"{kind}_finish_chunks", row.get("finish_chunks") == 1,
                  row.get("finish_chunks"))
            check(f"{kind}_parse_errors", row.get("parse_errors", 0) == 0,
                  row.get("parse_errors"))
            if "sse_events" in row and "ack_chunks" in row:
                check(f"{kind}_sse_events", row.get("sse_events") ==
                      int(row.get("ack_chunks", 0)) + int(row.get("finish_chunks", 0)),
                      {"sse_events": row.get("sse_events"),
                       "ack_chunks": row.get("ack_chunks"),
                       "finish_chunks": row.get("finish_chunks")})
            check(f"{kind}_content_tokens_basis",
                  row.get("content_tokens") == row.get("content_chunks"),
                  {"content_tokens": row.get("content_tokens"),
                   "content_chunks": row.get("content_chunks")})
            check(f"{kind}_tpot_basis",
                  row.get("tpot_basis") ==
                  "first_last_content_chunk_over_content_chunks_minus_one",
                  row.get("tpot_basis"))
            if kind == "target":
                n = int(row.get("ntokens") or 0)
                check("target_ntokens_range", 8 <= n <= 16,
                      {"ntokens": n, "max_tokens": row.get("max_tokens")})
            uid = row.get("uid")
            check(f"{kind}_uid", isinstance(uid, int), uid)
            key = row.get("key")
            expected = prompt_set["target" if kind == "target" else "long"]
            check(f"{kind}_key", key == expected["key"], {"client": key, "expected": expected["key"]})
            check(f"{kind}_input_len", row.get("input_len") == expected["input_len"],
                  {"client": row.get("input_len"), "expected": expected["input_len"]})
        check("measured_key_unique",
              len({r.get("key") for r in measured}) == len(measured),
              [r.get("key") for r in measured])
        warm_keys = [r.get("warmup_key") for r in warmups]
        check("warmup_key_unique", len(set(warm_keys)) == len(warm_keys), warm_keys)
        check("warmup_key_not_measured",
              not (set(warm_keys) & {r.get("key") for r in measured}),
              {"warmup_keys": warm_keys, "measured_keys": [r.get("key") for r in measured]})

        # 固定版计数语义：scheduler token 事件按 uid 记录；客户端可见 ack chunk
        # 数必须与 max_tokens 的关系只能是 0 或 overlap 的 -1。若为 -1，则
        # scheduler token 事件数必须达到 max_tokens 以证明不是调度端丢步。
        arrives: list[dict[str, Any]] = []
        tokens: dict[int, list[dict[str, Any]]] = {}
        cache_events: list[dict[str, Any]] = []
        evicts = 0
        boot_event: dict[str, Any] | None = None
        for ev in scheduler_events:
            if ev.get("e") == "arrive":
                arrives.append(ev)
            elif ev.get("e") == "token":
                uid = int(ev.get("uid", -1))
                tokens.setdefault(uid, []).append(ev)
            elif ev.get("e") == "cache":
                cache_events.append(ev)
            elif ev.get("e") == "evict":
                evicts += 1
            elif ev.get("e") == "boot":
                boot_event = ev

        known_uids = {int(r["uid"]) for r in rows if isinstance(r.get("uid"), int)}
        for ev in scheduler_events:
            if ev.get("e") in ("arrive", "token") and int(ev.get("uid", -1)) not in known_uids:
                audit("unknown_uid", {"event": ev.get("e"), "uid": ev.get("uid")})
        if boot_event is None:
            audit("missing_boot_event", "scheduler.jsonl 缺少 boot 事件")
        else:
            observed_max = boot_event.get("max_seq_len")
            expected_max = expected_actual_max_seq_len()
            check("observed_max_seq_len", int(observed_max or -1) == expected_max,
                  {"observed": observed_max, "expected": expected_max})
        token_audit: list[dict[str, Any]] = []
        for row in rows:
            if not isinstance(row.get("uid"), int):
                continue
            uid = int(row["uid"])
            kind = row.get("request_kind")
            matched = [a for a in arrives if int(a.get("uid", -1)) == uid]
            if row.get("warmup"):
                check("warmup_arrive_pair", len(matched) == 1,
                      {"uid": uid, "arrives": len(matched),
                       "arrive": matched[0] if matched else None})
            else:
                check(f"{kind}_arrive_pair",
                      len(matched) == 1 and matched[0].get("key") == row.get("key")
                      and int(matched[0].get("input_len", -1)) == int(row.get("input_len", -2)),
                      {"uid": uid, "arrives": len(matched),
                       "arrive": matched[0] if matched else None})
            evs = tokens.get(uid, [])
            max_tokens = int(row.get("max_tokens") or 0)
            ack_chunks = int(row.get("ack_chunks", row.get("ntokens") or 0))
            content_chunks = int(row.get("content_chunks") or 0)
            delta = row.get("steps_delta")
            if delta is None:
                delta = ack_chunks - max_tokens
            if delta not in (0, -1):
                audit("steps_delta_invalid", {
                    "uid": uid, "steps_delta": delta, "ack_chunks": ack_chunks,
                    "max_tokens": max_tokens})
            if not evs:
                audit("missing_token_events", {
                    "uid": uid, "max_tokens": max_tokens, "ack_chunks": ack_chunks})
            # 精确重复事件（相同 t/tok/finished）不是合法生成，直接异常。
            seen_keys = set()
            for ev in evs:
                identity = (ev.get("t"), ev.get("tok"), ev.get("finished"))
                if identity in seen_keys:
                    audit("duplicate_token_event", {"uid": uid, "identity": identity})
                    break
                seen_keys.add(identity)
            if len(evs) < max_tokens:
                audit("missing_token_events", {
                    "uid": uid, "expected": max_tokens, "observed": len(evs)})
            elif len(evs) > max_tokens:
                audit("extra_token_events", {
                    "uid": uid, "expected": max_tokens, "observed": len(evs)})
            if content_chunks > len(evs):
                audit("content_chunks_exceed_probe", {
                    "uid": uid, "content_chunks": content_chunks,
                    "token_events": len(evs)})
            if delta == -1 and len(evs) != max_tokens:
                audit("steps_delta_unexplained", {
                    "uid": uid, "steps_delta": delta,
                    "scheduler_token_events": len(evs), "max_tokens": max_tokens})
            token_audit.append({
                "uid": uid,
                "max_tokens": max_tokens,
                "steps_delta": delta,
                "ack_chunks": ack_chunks,
                "content_chunks": content_chunks,
                "scheduler_token_events": len(evs),
                "overlap_scheduling_default": True,
            })

        api_uids: set[int] = set()
        api_stream_uids: set[int] = set()
        for ev in api_events:
            if ev.get("e") == "api_recv":
                api_uids.add(int(ev.get("uid", -1)))
            elif ev.get("e") == "api_stream_start":
                api_stream_uids.add(int(ev.get("uid", -1)))
        for row in rows:
            if not isinstance(row.get("uid"), int):
                continue
            uid = int(row["uid"])
            label = "warmup" if row.get("warmup") else row.get("request_kind")
            check(f"{label}_api_seen", uid in api_uids and uid in api_stream_uids,
                  {"uid": uid, "api_recv": uid in api_uids,
                   "api_stream_start": uid in api_stream_uids})
        encode_uids = {int(u) for ev in worker_events if ev.get("e") == "encode_start"
                       for u in ev.get("uids", [])}
        for row in rows:
            if not isinstance(row.get("uid"), int):
                continue
            label = "warmup" if row.get("warmup") else row.get("request_kind")
            check(f"{label}_encode_seen", int(row["uid"]) in encode_uids,
                  {"uid": row["uid"], "encode_uids": sorted(encode_uids)})
        summary = {
            "ok": not errors and not anomalies,
            "errors": errors,
            "checks": checks,
            "bad_json_lines": bad_json_lines,
            "bad_json_lines_by_file": bad_json_lines_by_file,
            "bad_json_lines_detail": bad_json_lines_detail,
            "missing_artifacts": sorted(set(missing_artifacts)),
            "scheduler_audit_total": len(anomalies),
            "scheduler_audit_anomalies": anomalies,
            "token_audit": token_audit,
            "overlap_scheduling_default": True,
            "arrives": len(arrives),
            "cache_events": len(cache_events),
            "evicts": evicts,
            "worker_events": len(worker_events),
            "token_events": {uid: len(evs) for uid, evs in sorted(tokens.items())},
            "observed_max_seq_len": (boot_event or {}).get("max_seq_len"),
            "rows_on_disk": len(rows_on_disk),
            "api_events": len(api_events),
        }
        return summary

    def run(self) -> int:
        self.prepare()
        prompts = self.build_prompts()
        only = self.args.only_long_inputs
        repeats = 1 if self.args.pilot else int(self.args.repeat)
        try:
            patterns = normalize_patterns(self.args.patterns.split(","))
        except ValueError as exc:
            raise SystemExit(f"参数错误：{exc}")
        trigger_after = target_token_trigger_count(self.args)
        if any(p in ("tokenize_only", "prefill_only") for p in patterns) and trigger_after < 1:
            raise SystemExit("tokenize_only/prefill_only 诊断模式需要 --target-token-trigger >= 1")
        if trigger_after > 0 and "head" in patterns:
            raise SystemExit("--target-token-trigger 当前只支持 midstream/tokenize_only/prefill_only")
        if getattr(self.args, "p1_long_only", False) and only != "0":
            raise SystemExit("--p1-long-only 必须与 --only-long-inputs 0 一起使用")
        groups, planned_items = build_execution_plan(repeats, only, patterns)
        plan_payload: dict[str, Any] = {
            "prompts": self.write_prompt_spec(prompts),
            "p1_mode": self._effective_p1_mode(),
            "p1_long_only": bool(getattr(self.args, "p1_long_only", False)),
            "prefill_budget": int(self._effective_server_config()["max_prefill_length"]),
            "server_config": self._effective_server_config(),
            "max_seq_len_override": int(self._effective_server_config()["max_seq_len_override"]),
            "actual_max_seq_len": expected_actual_max_seq_len(),
            "config_deviation": config_deviation_facts(self._effective_server_config()),
            "warmup_count": WARMUP_COUNT,
            "warmup_policy": WARMUP_POLICY,
            "overlap_scheduling_default": OVERLAP_SCHEDULING_DEFAULT,
            "patterns": list(patterns),
            "repeats": repeats,
            "pilot": bool(self.args.pilot),
            "only_long_inputs": only,
            "planned_items": planned_items,
            "items": planned_items,
            "order_rule": {
                "topology": "每个 item 独立启动服务，拓扑按 shared/split 交替",
                "pattern": "每个 cycle 内所有 topology x pattern 组合各出现一次；pattern 随 cycle 轮换",
                "negative_control": "负对照单独成组，先于 long_inputs 组执行，拓扑同样交替",
            },
            "arrival_offsets_ms": {"midstream_long_after_target": int(self.args.midstream_delay_ms),
                                   "head_target_after_long": int(self.args.head_delay_ms)},
            "target_token_trigger": trigger_after,
            "stall_thresholds_ms": list(STALL_THRESHOLDS_MS),
            "primary_stall_threshold_ms": PRIMARY_STALL_THRESHOLD_MS,
        }
        write_json(self.out / "plan.json", plan_payload)
        results: list[dict[str, Any]] = []
        seq = 0
        blocked = False
        executed_items: list[dict[str, Any]] = []
        for item in planned_items:
            if blocked:
                break
            result = self.run_one(item, prompts, seq)
            seq += 1
            executed_items.append(item)
            results.append(result)
            print(json.dumps({"run": result["run_name"], "status": result["status"],
                              "errors": result.get("errors", [])[:2]}, ensure_ascii=False),
                  flush=True)
            if should_stop_after_result(result):
                blocked = True
        plan_payload["executed_items"] = executed_items
        plan_payload["unexecuted_items"] = [
            item for item in planned_items if item.get("order_index") is not None
            and item.get("order_index") not in {x.get("order_index") for x in executed_items}
        ]
        plan_payload["plan_matches_execution"] = (
            [i.get("order_index") for i in executed_items] ==
            [i.get("order_index") for i in planned_items])
        plan_payload["items"] = executed_items
        write_json(self.out / "plan.json", plan_payload)
        summary = summarize(self.out, results)
        write_json(self.out / "summary.json", summary)
        (self.out / "summary.md").write_text(render_summary_md(summary), encoding="utf-8")
        write_sha256sums(self.out)
        return 0 if (results and all(r["status"] == "done" for r in results)
                     and summary.get("gates_ok")) else 2


# ---------------------------------------------------------------------------
# 汇总与报告（仅标准库，可在本地对既有目录重算）
# ---------------------------------------------------------------------------

def load_jsonl_strict(path: Path) -> dict[str, Any]:
    """严格读取 JSONL，显式返回缺失、坏行计数与坏行证据，不静默丢弃。"""
    result: dict[str, Any] = {
        "items": [],
        "missing": not path.exists(),
        "bad_lines": 0,
        "bad_detail": [],
    }
    if result["missing"]:
        return result
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except Exception as exc:
            result["bad_lines"] += 1
            if len(result["bad_detail"]) < 50:
                result["bad_detail"].append({
                    "line": lineno,
                    "error": f"{type(exc).__name__}: {exc}",
                    "raw": line[:300],
                })
            continue
        if not isinstance(item, dict):
            result["bad_lines"] += 1
            if len(result["bad_detail"]) < 50:
                result["bad_detail"].append({
                    "line": lineno,
                    "error": "JSON line is not an object",
                    "raw": line[:300],
                })
            continue
        result["items"].append(item)
    return result


def _engine_token_equivalence(valid: list[dict[str, Any]]) -> tuple[bool, list[str], dict[str, Any]]:
    """Check that target UID token events are identical across valid runs."""
    sequences: dict[str, list[int]] = {}
    missing: list[str] = []
    for record in valid:
        run_name = record.get("run_name")
        target = record.get("target")
        target_uid = target.get("uid") if isinstance(target, dict) else None
        token_ids = record.get("target_token_ids")
        if (not isinstance(target_uid, int) or not isinstance(token_ids, list)
                or not token_ids):
            missing.append(run_name)
            continue
        sequences[run_name] = [int(token_id) for token_id in token_ids]
    unique = sorted({tuple(seq) for seq in sequences.values()})
    reasons: list[str] = []
    if not valid:
        reasons.append("no valid runs")
    if missing:
        reasons.append(f"missing target engine token sequence: {missing}")
    if len(unique) > 1:
        reasons.append(f"target engine token sequence mismatch: {unique}")
    return bool(valid) and not missing and len(unique) == 1, reasons, {
        "criterion": "same ordered scheduler target token ID sequence within group",
        "token_ids_by_run": sequences,
        "unique_sequences": [list(seq) for seq in unique],
        "missing_runs": missing,
    }


def _client_text_equivalence(valid: list[dict[str, Any]]) -> tuple[bool, list[str], dict[str, Any]]:
    """Check client-visible target text while allowing the known final-ack omission.

    The engine-side token sequence is checked separately. At the client boundary
    one trailing ack may be missing under the default overlap schedule; the
    visible text must then be a prefix of the full client text and the run must
    carry the normal ``steps_delta=-1`` evidence. Any other difference fails.
    """
    reasons: list[str] = []
    if not valid:
        return False, ["no valid runs"], {}
    targets = [record.get("target") for record in valid]
    if any(not isinstance(target, dict) for target in targets):
        reasons.append("missing target record")
        return False, reasons, {}
    hashes = sorted({target.get("text_sha256") for target in targets
                     if target.get("text_sha256")})
    hash_missing = [
        record.get("run_name") for record in valid
        if not (record.get("target") or {}).get("text_sha256")
    ]
    content_tokens = sorted({
        target.get("content_tokens") for target in targets
        if target.get("content_tokens") is not None
    })
    token_missing = [
        record.get("run_name") for record in valid
        if (record.get("target") or {}).get("content_tokens") is None
    ]
    if hash_missing:
        reasons.append(f"missing target text_sha256: {hash_missing}")
    if token_missing:
        reasons.append(f"missing target content_tokens: {token_missing}")
    if hash_missing or token_missing:
        return False, reasons, {}

    hash_mismatch = len(hashes) > 1
    tokens_equal = len(content_tokens) <= 1
    allowed_tail_missing: list[str] = []
    client_text_differences: list[dict[str, Any]] = []
    prefix_ok = True

    if not hash_mismatch and tokens_equal:
        return True, reasons, {
            "criterion": "same client-visible target text and content chunk count; "
                         "one trailing ack may be omitted only with steps_delta=-1 "
                         "and a prefix client text",
            "hashes": hashes,
            "content_tokens": content_tokens,
            "missing_hash_runs": hash_missing,
            "missing_token_count_runs": token_missing,
            "hash_mismatch": False,
            "allowed_tail_missing_runs": [],
            "client_text_differences": [],
        }

    if not hash_mismatch:
        reasons.append(f"target content_tokens missing/mismatch: {content_tokens} "
                       f"missing={token_missing}")
        return False, reasons, {}
    if tokens_equal:
        reasons.append(f"target text_sha256 mismatch: {hashes}")
        return False, reasons, {}
    if len(content_tokens) != 2 or content_tokens[-1] - content_tokens[-2] != 1:
        reasons.append(f"only one trailing content chunk may be omitted: {content_tokens}")
        return False, reasons, {}

    full_count, short_count = content_tokens[-1], content_tokens[-2]
    full = [record for record in valid
            if (record.get("target") or {}).get("content_tokens") == full_count]
    short = [record for record in valid
             if (record.get("target") or {}).get("content_tokens") == short_count]
    if not full:
        reasons.append("no run with the full client text")
        return False, reasons, {}

    full_texts = {(record.get("target") or {}).get("text") for record in full}
    full_hashes = {(record.get("target") or {}).get("text_sha256") for record in full}
    if len(full_texts) != 1 or len(full_hashes) != 1:
        reasons.append(
            f"full client text/hash mismatch: hashes={sorted(hash for hash in full_hashes if hash)}")
        return False, reasons, {}
    canonical_text = next(iter(full_texts))
    if not isinstance(canonical_text, str):
        reasons.append("full client text is missing")
        return False, reasons, {}

    for record in full:
        target = record.get("target") or {}
        if target.get("max_tokens") != full_count:
            reasons.append(
                f"{record.get('run_name')} full content token count {full_count} "
                f"!= max_tokens {target.get('max_tokens')}")
        if target.get("steps_delta") != 0:
            reasons.append(
                f"{record.get('run_name')} full text has steps_delta={target.get('steps_delta')}")
    for record in short:
        target = record.get("target") or {}
        text = target.get("text")
        run_name = record.get("run_name")
        if target.get("steps_delta") != -1:
            reasons.append(
                f"{run_name} steps_delta={target.get('steps_delta')} for a short client text")
        if not isinstance(text, str) or not isinstance(canonical_text, str):
            reasons.append(f"{run_name} client text is missing")
            prefix_ok = False
        elif text == canonical_text or not canonical_text.startswith(text):
            reasons.append(f"{run_name} client text is not a strict prefix of the full text")
            prefix_ok = False
        else:
            allowed_tail_missing.append(run_name)
        client_text_differences.append({
            "run_name": run_name,
            "text_sha256": target.get("text_sha256"),
            "content_tokens": target.get("content_tokens"),
            "steps_delta": target.get("steps_delta"),
            "prefix_ok": isinstance(text, str) and canonical_text.startswith(text),
        })

    if not allowed_tail_missing:
        reasons.append(f"target text_sha256 mismatch without an allowed prefix difference: {hashes}")
    ok = not reasons
    return ok, reasons, {
        "criterion": "same engine target token ID sequence; client-visible text may omit only "
                     "the final content chunk when steps_delta=-1 and the visible text is a "
                     "prefix of the full client text",
        "hashes": hashes,
        "content_tokens": content_tokens,
        "missing_hash_runs": hash_missing,
        "missing_token_count_runs": token_missing,
        "hash_mismatch": hash_mismatch,
        "full_client_text_runs": [r.get("run_name") for r in full],
        "allowed_tail_missing_runs": allowed_tail_missing,
        "client_text_differences": client_text_differences,
        "prefix_ok": prefix_ok,
    }


def summarize(out: Path, results: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    if results is None:
        results = []
        for run_json in sorted(out.glob("*/run.json")):
            try:
                results.append(json.loads(run_json.read_text(encoding="utf-8")))
            except Exception:
                continue
    runs: list[dict[str, Any]] = []
    groups: dict[str, dict[str, Any]] = {}
    total_bad_lines = 0
    total_scheduler_audit = 0
    for run in results:
        item = run.get("plan_item", {})
        run_dir = out / run["run_name"]
        rows_loaded = load_jsonl_strict(run_dir / "rows.jsonl")
        rows = rows_loaded["items"]
        targets = [r for r in rows if r.get("request_kind") == "target"]
        longs = [r for r in rows if r.get("request_kind") == "long_input"]
        sched_loaded = load_jsonl_strict(run_dir / "scheduler.jsonl")
        sched = sched_loaded["items"]
        api_loaded = load_jsonl_strict(run_dir / "api.jsonl")
        workers: list[dict[str, Any]] = []
        worker_bad = 0
        worker_files = sorted((run_dir / "workers").glob("*.jsonl")) if (run_dir / "workers").exists() else []
        for wpath in worker_files:
            loaded = load_jsonl_strict(wpath)
            worker_bad += loaded["bad_lines"]
            for ev in loaded["items"]:
                ev["_file"] = wpath.name
                workers.append(ev)
        local_bad = rows_loaded["bad_lines"] + sched_loaded["bad_lines"] + \
            api_loaded["bad_lines"] + worker_bad
        local_missing = []
        for name, loaded in (("rows.jsonl", rows_loaded), ("scheduler.jsonl", sched_loaded),
                             ("api.jsonl", api_loaded)):
            if loaded["missing"]:
                local_missing.append(name)
        if not worker_files:
            local_missing.append("workers/*.jsonl")
        validation = run.get("validation", {}) or {}
        scheduler_audit_total = int(validation.get("scheduler_audit_total") or 0)
        encode_events = [ev for ev in workers if ev.get("e") == "encode_end"]
        detok_events = [ev for ev in workers if ev.get("e") == "detok_end"]
        evicts = sum(1 for ev in sched if ev.get("e") == "evict")
        caches = [ev for ev in sched if ev.get("e") == "cache"]
        target = dict(targets[0]) if targets else None
        long_row = dict(longs[0]) if longs else None
        if target is not None:
            # 精简 chunks/gaps 进入 summary，原始 rows.jsonl 保留完整内容
            target.pop("chunks", None)
            target.pop("gaps", None)
        if long_row is not None:
            long_row.pop("chunks", None)
            long_row.pop("gaps", None)
        target_token_ids: list[int] = []
        if target is not None and isinstance(target.get("uid"), int):
            target_token_ids = [
                int(ev["tok"]) for ev in sched
                if ev.get("e") == "token" and ev.get("uid") == target["uid"]
            ]
        record = {
            "run_name": run["run_name"],
            "status": run.get("status"),
            "topology": item.get("topology"),
            "long_inputs": item.get("long_inputs"),
            "pattern": item.get("pattern"),
            "repeat": item.get("repeat"),
            "order_index": item.get("order_index", item.get("index")),
            "validation_ok": validation.get("ok"),
            "contaminated": validation.get("contaminated"),
            "cleanup_released": validation.get("cleanup_released"),
            "bad_json_lines": local_bad,
            "bad_json_lines_validation": validation.get("bad_json_lines"),
            "bad_json_lines_by_file": {
                "rows.jsonl": rows_loaded["bad_lines"],
                "scheduler.jsonl": sched_loaded["bad_lines"],
                "api.jsonl": api_loaded["bad_lines"],
                "workers": worker_bad,
            },
            "scheduler_audit_total": scheduler_audit_total,
            "scheduler_audit_anomalies": validation.get("scheduler_audit_anomalies", []),
            "missing_artifacts": local_missing,
            "target": target,
            "long": long_row,
            "target_token_ids": target_token_ids,
            "scheduler_events": len(sched),
            "api_events": len(api_loaded["items"]),
            "worker_encode_calls": len(encode_events),
            "worker_encode_dt_ms": [round(float(ev.get("dt", 0.0)) * 1000.0, 3)
                                    for ev in encode_events],
            "worker_detok_calls": len(detok_events),
            "worker_detok_dt_ms": [round(float(ev.get("dt", 0.0)) * 1000.0, 3)
                                   for ev in detok_events],
            "evict_count": evicts,
            "cache_event_count": len(caches),
            "worker_files": sorted(p.name for p in (run_dir / "workers").glob("*.jsonl")),
        }
        runs.append(record)
        total_bad_lines += local_bad
        total_scheduler_audit += scheduler_audit_total
        key = f"{record['topology']}:long{record['long_inputs']}:{record['pattern']}"
        groups.setdefault(key, {"valid_runs": [], "failed_runs": []})
        if (record["status"] == "done" and record["validation_ok"]
                and record["cleanup_released"] and record["bad_json_lines"] == 0
                and record["scheduler_audit_total"] == 0
                and not record["missing_artifacts"]):
            groups[key]["valid_runs"].append(record)
        else:
            groups[key]["failed_runs"].append(record["run_name"])
    summary_groups: dict[str, Any] = {}
    for key, bucket in groups.items():
        valid = bucket["valid_runs"]
        metrics: dict[str, Any] = {}
        metric_fields = ["first_chunk_ms", "c1_ms", "first_content_ms", "e2e_ms", "tpot_ms",
                         "max_gap_ms", "max_gap_in_long_window_ms"]
        for threshold in STALL_THRESHOLDS_MS:
            suffix = f"{threshold:g}ms"
            metric_fields.extend([
                f"stall_count_{suffix}",
                f"stall_excess_ms_{suffix}",
                f"stall_max_ms_{suffix}",
            ])
        for field in metric_fields:
            values = [r["target"].get(field) for r in valid
                      if r.get("target") and isinstance(r["target"].get(field), (int, float))]
            if values:
                metrics[field] = {
                    "n": len(values), "min": min(values), "median": sorted(values)[len(values) // 2],
                    "max": max(values), "values": values,
                }
        hashes = sorted({r["target"].get("text_sha256") for r in valid
                         if r.get("target") and r["target"].get("text_sha256")})
        hash_missing = [r["run_name"] for r in valid
                        if not r.get("target") or not r["target"].get("text_sha256")]
        hash_mismatch = len(set(hashes)) > 1
        content_tokens = sorted({r["target"].get("content_tokens") for r in valid
                                 if r.get("target") and r["target"].get("content_tokens") is not None})
        content_tokens_missing = [r["run_name"] for r in valid
                                  if not r.get("target")
                                  or r["target"].get("content_tokens") is None]
        engine_ok, engine_reasons, engine_details = _engine_token_equivalence(valid)
        client_ok, client_reasons, client_details = _client_text_equivalence(valid)
        equivalence_reasons = engine_reasons + client_reasons
        equivalence_ok = bool(valid) and engine_ok and client_ok
        ordered_runs = sorted(valid, key=lambda r: (
            r.get("order_index") if isinstance(r.get("order_index"), int) else 10**9,
            r.get("run_name") or ""))
        summary_groups[key] = {
            "valid_count": len(valid),
            "failed_runs": bucket["failed_runs"],
            "target_metrics": metrics,
            "target_text_sha256": hashes,
            "target_hashes_by_run": {
                r["run_name"]: (r.get("target") or {}).get("text_sha256") for r in valid
            },
            "target_content_tokens": content_tokens,
            "outputs_identical_within_group": len(hashes) <= 1,
            "engine_sequences_identical_within_group": engine_ok,
            "output_equivalence_ok": equivalence_ok,
            "output_equivalence_reasons": equivalence_reasons,
            "output_equivalence": {
                "criterion": "same ordered engine target token ID sequence; client-visible "
                             "text may omit only the final content chunk when steps_delta=-1 "
                             "and the visible text is a prefix of the full client text",
                "engine": engine_details,
                "engine_reasons": engine_reasons,
                "client": client_details,
                "client_reasons": client_reasons,
                "hashes": hashes,
                "content_tokens": content_tokens,
                "missing_hash_runs": hash_missing,
                "hash_mismatch": hash_mismatch,
            },
            "runs": [r["run_name"] for r in valid],
            "order": [r["run_name"] for r in ordered_runs],
            "order_indexes": [r.get("order_index") for r in ordered_runs],
        }
    # 跨拓扑输出等价：同一 long_inputs/pattern 条件下，shared 与 split 必须都有
    # 有效目标输出，且 text_sha256 与内容 token 数一致。长输入本身 max_tokens=1
    # 受 overlap 计数残差影响，这里只以被测量的 target 输出为等价判据。
    by_condition: dict[str, dict[str, Any]] = {}
    valid_by_condition: dict[str, list[dict[str, Any]]] = {}
    for key, bucket in groups.items():
        parts = key.split(":", 2)
        if len(parts) != 3:
            continue
        topology, long_part, pattern = parts
        condition = f"{long_part}:{pattern}"
        valid = bucket["valid_runs"]
        valid_by_condition.setdefault(condition, []).extend(valid)
        hashes = sorted({
            r["target"].get("text_sha256") for r in valid
            if r.get("target") and r["target"].get("text_sha256")
        })
        missing_hash = [r["run_name"] for r in valid
                        if not r.get("target") or not r["target"].get("text_sha256")]
        content_tokens = sorted({
            r["target"].get("content_tokens") for r in valid
            if r.get("target") and r["target"].get("content_tokens") is not None
        })
        missing_tokens = [r["run_name"] for r in valid
                          if not r.get("target")
                          or r["target"].get("content_tokens") is None]
        by_condition.setdefault(condition, {})[topology] = {
            "valid_count": len(valid),
            "runs": [r["run_name"] for r in valid],
            "hashes": hashes,
            "content_tokens": content_tokens,
            "missing_hash_runs": missing_hash,
            "missing_token_count_runs": missing_tokens,
        }
    cross_conditions: dict[str, Any] = {}
    cross_failures: list[str] = []
    for condition, topologies in sorted(by_condition.items()):
        reasons: list[str] = []
        for topology in ("shared", "split"):
            entry = topologies.get(topology)
            if entry is None:
                reasons.append(f"missing topology {topology}")
            elif entry["valid_count"] == 0:
                reasons.append(f"no valid runs for {topology}")
            elif entry["missing_hash_runs"]:
                reasons.append(f"{topology} missing target hash: {entry['missing_hash_runs']}")
            elif entry["missing_token_count_runs"]:
                reasons.append(
                    f"{topology} missing content_tokens: {entry['missing_token_count_runs']}")
        all_hashes = sorted({
            h for entry in topologies.values() for h in entry["hashes"]
        })
        all_tokens = sorted({
            t for entry in topologies.values() for t in entry["content_tokens"]
        })
        if not all_hashes and not reasons:
            reasons.append("no target hashes available")
        condition_valid = valid_by_condition.get(condition, [])
        engine_ok, engine_reasons, engine_details = _engine_token_equivalence(condition_valid)
        client_ok, client_reasons, client_details = _client_text_equivalence(condition_valid)
        if not engine_ok:
            reasons.extend(f"cross-topology {reason}" for reason in engine_reasons)
        if not client_ok:
            reasons.extend(f"cross-topology {reason}" for reason in client_reasons)
        ok = not reasons and engine_ok and client_ok
        cross_conditions[condition] = {
            "ok": ok,
            "topologies": topologies,
            "hashes": all_hashes,
            "content_tokens": all_tokens,
            "engine": engine_details,
            "engine_reasons": engine_reasons,
            "client": client_details,
            "client_reasons": client_reasons,
            "reasons": reasons,
        }
        if not ok:
            cross_failures.append(f"cross_topology:{condition}:{reasons}")
    cross_ok = bool(cross_conditions) and all(
        item["ok"] for item in cross_conditions.values())
    gate_failures: list[str] = []
    if not summary_groups:
        gate_failures.append("no groups")
    if not cross_conditions:
        gate_failures.append("no cross-topology conditions")
    if total_bad_lines:
        gate_failures.append(f"bad_json_lines={total_bad_lines}")
    if total_scheduler_audit:
        gate_failures.append(f"scheduler_audit_total={total_scheduler_audit}")
    for key, group in summary_groups.items():
        if not group["output_equivalence_ok"]:
            gate_failures.append(f"output_equivalence:{key}:{group['output_equivalence_reasons']}")
    gate_failures.extend(cross_failures)
    return {
        "out": str(out),
        "generated_unix": time.time(),
        "all_statuses": {r["run_name"]: r["status"] for r in results},
        "all_done": bool(results) and all(r["status"] == "done" for r in results),
        "bad_json_lines": total_bad_lines,
        "scheduler_audit_total": total_scheduler_audit,
        "output_equivalence_ok": all(g["output_equivalence_ok"] for g in summary_groups.values())
        and bool(summary_groups),
        "cross_topology_output_equivalence_ok": cross_ok,
        "cross_topology_output_equivalence": cross_conditions,
        "gates_ok": not gate_failures,
        "gate_failures": gate_failures,
        "groups": summary_groups,
        "runs": runs,
        "clock_policy": "per-process perf_counter; cross-process timestamps are never subtracted",
    }


def render_summary_md(summary: dict[str, Any]) -> str:
    lines = ["# V0.4 GPU E2E 自动摘要", ""]
    lines.append(f"- 结果目录：`{summary['out']}`")
    lines.append(f"- 全部运行成功：`{summary['all_done']}`")
    lines.append(f"- 门禁通过（bad_json_lines/scheduler_audit/输出等价）：`{summary.get('gates_ok')}`")
    lines.append(f"- bad_json_lines：`{summary.get('bad_json_lines')}`；"
                 f"scheduler_audit_total：`{summary.get('scheduler_audit_total')}`；"
                 f"output_equivalence_ok：`{summary.get('output_equivalence_ok')}`")
    lines.append(f"- 跨拓扑输出等价（shared vs split 目标输出）："
                 f"`{summary.get('cross_topology_output_equivalence_ok')}`")
    if summary.get("gate_failures"):
        lines.append(f"- 门禁失败原因：`{summary['gate_failures']}`")
    lines.append(f"- 时钟策略：{summary['clock_policy']}")
    lines.append("")
    lines.append("| 组 | 有效重复 | 失败 | first_chunk ms (中位) | first_content ms (中位) | "
                 "E2E ms (中位) | TPOT ms (中位) | 长请求窗口内最大间隔 ms (中位) | "
                 "15ms 卡顿次数 (中位) | 15ms 超出量 ms (中位) | 输出等价 |")
    lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for key, group in sorted(summary["groups"].items()):
        metrics = group["target_metrics"]

        def med(field: str) -> str:
            value = metrics.get(field, {}).get("median")
            return "—" if value is None else f"{value:.3f}"

        lines.append(
            f"| {key} | {group['valid_count']} | {len(group['failed_runs'])} | "
            f"{med('first_chunk_ms')} | {med('first_content_ms')} | {med('e2e_ms')} | "
            f"{med('tpot_ms')} | {med('max_gap_in_long_window_ms')} | "
            f"{med('stall_count_15ms')} | {med('stall_excess_ms_15ms')} | "
            f"{group['output_equivalence_ok']} |")
    lines.append("")
    if not summary["all_done"]:
        lines.append("注意：存在未成功运行的分组或重复，失败原因见各 run.json 与数据表。")
    return "\n".join(lines) + "\n"


def analyze(input_dir: Path, analysis_out: Path) -> int:
    """只读分析一个结果目录，把摘要写入新的独立目录。"""
    input_dir = input_dir.resolve()
    analysis_out = analysis_out.resolve()
    if not input_dir.is_dir():
        print(f"输入目录不存在：{input_dir}", file=sys.stderr)
        return 2
    if analysis_out == input_dir or input_dir in analysis_out.parents:
        print("错误：分析输出目录不能等于输入目录，也不能位于输入目录内部。",
              file=sys.stderr)
        return 2
    if analysis_out.exists():
        print(f"错误：分析输出目录已存在，拒绝覆盖：{analysis_out}", file=sys.stderr)
        return 2
    pre_verify = verify_sha256sums(input_dir)
    if not pre_verify["ok"]:
        print(f"输入目录 SHA256SUMS 校验失败：{pre_verify}", file=sys.stderr)
        return 2
    summary = summarize(input_dir)
    summary["input_dir"] = str(input_dir)
    summary["analysis_out"] = str(analysis_out)
    summary["input_sha256sums_before"] = pre_verify
    analysis_out.mkdir(parents=True, exist_ok=False)
    try:
        shutil.copyfile(input_dir / "SHA256SUMS", analysis_out / "input_SHA256SUMS.txt")
        write_json(analysis_out / "summary.json", summary)
        (analysis_out / "summary.md").write_text(render_summary_md(summary), encoding="utf-8")
        write_sha256sums(analysis_out)
    except Exception as exc:
        print(f"写入分析输出失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 3
    post_verify = verify_sha256sums(input_dir)
    summary["input_sha256sums_after"] = post_verify
    # 把分析后复核写入输出；上游输入目录仍保持不变。
    write_json(analysis_out / "summary.json", summary)
    write_sha256sums(analysis_out)
    print(json.dumps({
        "input": str(input_dir),
        "analysis_out": str(analysis_out),
        "sha256sums_before": pre_verify["ok"],
        "sha256sums_after": post_verify["ok"],
        "gates_ok": summary.get("gates_ok"),
        "groups": list(summary["groups"].keys()),
    }, ensure_ascii=False))
    return 0 if pre_verify["ok"] and post_verify["ok"] and summary.get("gates_ok") else 1


def _pattern_arg(value: str) -> str:
    try:
        return ",".join(normalize_patterns(value.split(",")))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="在实验机上执行 V0.4 端到端实验")
    run.add_argument("--gpu", required=True, help="nvidia-smi 中的 GPU UUID")
    run.add_argument("--model", required=True, help="本地模型快照目录")
    run.add_argument("--out", required=True, help="结果目录（必须是新目录）")
    run.add_argument("--repo-root", default=None,
                     help="真实 AgentServe 仓库根（临时目录执行时必须提供）")
    run.add_argument("--minisgl-root", default=None,
                     help="固定版本 Mini-SGLang 仓库根（默认 <repo-root>/third_party/mini-sglang）")
    run.add_argument("--server-script", default=str(Path(__file__).resolve().parent / "v04_server.py"))
    run.add_argument("--client-dir", default=None, help="v04_probe.py 所在目录（默认脚本目录）")
    run.add_argument("--repeat", type=int, default=3)
    run.add_argument("--output-tokens", type=int, default=12)
    run.add_argument("--long-tokens", type=int, default=3000)
    run.add_argument("--long-min-tokens", type=int, default=2850)
    run.add_argument("--long-max-tokens", type=int, default=3150)
    run.add_argument("--patterns", default="midstream,head", type=_pattern_arg,
                     help="逗号分隔的干扰模式，允许 midstream/head/tokenize_only/prefill_only")
    run.add_argument("--midstream-delay-ms", type=int, default=60)
    run.add_argument("--head-delay-ms", type=int, default=30)
    run.add_argument("--only-long-inputs", choices=("both", "0", "1"), default="both")
    run.add_argument("--target-token-trigger", type=int, default=0,
                     help="目标调度器第 k 个输出 token 事件触发长请求；0 表示沿用墙钟偏移")
    run.add_argument("--p1-mode", choices=P1_MODES, default="off",
                     help="P1 中间分片轻量化：off/skip_sampling/skip_output")
    run.add_argument("--prefill-budget", type=int,
                     default=int(SERVER_CONFIG["max_prefill_length"]),
                     help="P1 使用的 --max-prefill-length；其余 V0.4 配置保持不变")
    run.add_argument("--p1-long-only", action="store_true",
                     help="P1 单独长请求基线：目标请求使用长输入，只跑 long_inputs=0 组")
    run.add_argument("--host", default=HOST)
    run.add_argument("--port", type=int, default=PORT)
    run.add_argument("--startup-timeout", type=float, default=240.0)
    run.add_argument("--pilot", action="store_true", help="只做 1 次重复的最小验证")
    ana = sub.add_parser("analyze", help="只读校验输入目录并写入新的分析目录")
    ana.add_argument("--in", dest="input", required=True, help="原始结果目录")
    ana.add_argument("--out", required=True, help="新的分析输出目录（不能已存在，也不能位于输入目录内）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "analyze":
        return analyze(Path(args.input), Path(args.out))
    if not UUID_RE.fullmatch(args.gpu):
        raise SystemExit("必须显式提供 nvidia-smi 中的 GPU UUID（GPU-...）")
    driver = Driver(args)
    return driver.run()


if __name__ == "__main__":
    sys.exit(main())
