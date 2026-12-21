#!/usr/bin/env python3
"""AgentServe P1 experiment for the RTX 3060 Laptop 6GB host.

This driver is deliberately separate from the V0.4 RTX 4090 driver and from
``scripts/v01.visible_device``.  The 4090 configuration and the 4090 GPU policy
remain unchanged.  The profile here is pinned to the user-provided
RTX 3060 Laptop GPU (6144 MiB) and uses an explicit, independent server config.

The experiment compares three P1 modes (off, skip_sampling, skip_output) across
prefill budgets 128, 256, 512, 1024 and a no-chunk negative control (budget
4096 for a ~3000-token prompt), under two scenarios:

* single_long: one long prompt request;
* concurrent_stream: a short streaming request is already decoding when a long
  prompt arrives, so chunked prefill blocks the short request's decode stream.

Each server process is fresh.  Per-run warmups are sent before measured
requests, measured prompts have unique first tokens to keep prefix-cache hits
at zero, and the performance plan interleaves modes and budgets across repeated
rounds.  Scheduler events (scripts/v02_probe.py) provide the actual skipped
chunk count and server-side token IDs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import v04_gpu_e2e as v04  # noqa: E402


PROFILE_NAME = "rtx3060-laptop-6gb"
GPU_NAME_WORD = ("RTX 3060", "Laptop")
MODEL_REPO = "Qwen/Qwen3-0.6B"
REV = "c1899de289a04d12100db370d81485cdf75e47ca"
WEIGHT_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
MINISGL_COMMIT = "9a91cfafe754aa85daee49998176275667eb58f2"

MODES = ("off", "skip_sampling", "skip_output")
BUDGETS = (128, 256, 512, 1024, 4096)
NO_CHUNK_BUDGET = 4096
SCENARIOS = ("single_long", "concurrent_stream")

# Independent 3060 profile.  The 4090 ServerConfig in v04_gpu_e2e is untouched.
# 112 KiB/token for Qwen3-0.6B BF16 (28 layers, 8 KV heads, head_dim 128).
# 12288 pages = 1.3125 GiB KV pool and leaves room for the 3000-token long
# prompt, warmups and a concurrent streaming request without prefix eviction.
SERVER_CONFIG_3060 = {
    "dtype": "bfloat16",
    "tp_size": 1,
    "attn": "fi",
    "page_size": 1,
    "num_pages": 12288,
    "max_seq_len_override": 4096,
    "max_prefill_length": 512,
    "max_running_requests": 2,
    "cuda_graph_max_bs": 0,
    "cache_type": "radix",
    "host": "127.0.0.1",
    "port": 1919,
}

SINGLE_LONG_OUTPUT_TOKENS = 8
LONG_CONCURRENT_OUTPUT_TOKENS = 1
TARGET_MAX_TOKENS = 256
TARGET_TRIGGER_TOKENS = 3
WARMUP_SHORT_TOKENS = 16
WARMUP_LONG_OUTPUT_TOKENS = 4
PROMPT_SEED = 20261218

GPU_POLICY = (
    "独立 3060 配置：每个 run 在启动服务前用短生命周期子进程校验 CUDA_VISIBLE_DEVICES/"
    "NVIDIA_VISIBLE_DEVICES 均等于显式 GPU UUID、torch 可见设备恰好为 1、设备 UUID 一致、"
    "设备名包含 RTX 3060 与 Laptop、总显存约 6 GiB 且支持 BF16；失败不启动服务。"
)


def _utc_now() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read_jsonl(path: Path) -> dict[str, Any]:
    return v04.load_jsonl_strict(path)


def _file_sha(path: Path) -> str | None:
    try:
        return v04.file_sha256(path) if path.is_file() else None
    except Exception:
        return None


def runtime_manifest(server_script: Path) -> dict[str, str | None]:
    """Hash every Python source file the copied runtime directory can import."""
    directory = Path(server_script).resolve().parent
    return {
        path.name: _file_sha(path)
        for path in sorted(directory.glob("*.py"))
    }


def _parse_csv_numbers(text: str) -> list[str]:
    return [part.strip() for part in text.strip().split(",")]


def _maybe_float(value: str) -> float | None:
    try:
        if value.upper() in ("N/A", "[N/A]", "NA", ""):
            return None
        return float(value)
    except ValueError:
        return None


def _maybe_int(value: str) -> int | None:
    number = _maybe_float(value)
    return None if number is None else int(number)


def gpu_telemetry(uuid: str) -> dict[str, Any]:
    """Query the 3060's current memory, clocks, temperature and power."""
    result: dict[str, Any] = {
        "used_mib": None, "free_mib": None, "utilization_pct": None,
        "temperature_c": None, "clock_sm_mhz": None, "power_w": None,
    }
    full_fields = (
        "memory.used,memory.free,utilization.gpu,temperature.gpu,"
        "clocks.current.sm,power.draw"
    )
    try:
        out = v04.check_output(
            ["nvidia-smi", "-i", uuid, f"--query-gpu={full_fields}",
             "--format=csv,noheader,nounits"],
            timeout=20.0,
        )
        lines = [line for line in out.splitlines() if line.strip()]
        parts = _parse_csv_numbers(lines[0]) if lines else []
        if len(parts) < 6:
            raise RuntimeError(f"nvidia-smi 遥测字段不足：{lines[0] if lines else 'empty'!r}")
        result.update({
            "used_mib": _maybe_int(parts[0]),
            "free_mib": _maybe_int(parts[1]),
            "utilization_pct": _maybe_int(parts[2]),
            "temperature_c": _maybe_float(parts[3]),
            "clock_sm_mhz": _maybe_int(parts[4]),
            "power_w": _maybe_float(parts[5]),
        })
        return result
    except Exception:
        # Some WSL/driver combinations reject one of the extended fields.  The
        # memory fields are required for capacity/release checks; temperature
        # and clock fields are diagnostic and may be absent.
        fields = "memory.used,memory.free,utilization.gpu"
        out = v04.check_output(
            ["nvidia-smi", "-i", uuid, f"--query-gpu={fields}",
             "--format=csv,noheader,nounits"],
            timeout=20.0,
        )
        lines = [line for line in out.splitlines() if line.strip()]
        if not lines:
            raise RuntimeError("nvidia-smi 未返回 GPU 遥测行")
        parts = _parse_csv_numbers(lines[0])
        if len(parts) < 3:
            raise RuntimeError(f"nvidia-smi 遥测字段不足：{lines[0]!r}")
        result.update({
            "used_mib": _maybe_int(parts[0]),
            "free_mib": _maybe_int(parts[1]),
            "utilization_pct": _maybe_int(parts[2]),
        })
        return result


def _parse_compute_apps_text(text: str) -> list[dict[str, Any]]:
    """Parse ``--query-compute-apps`` without requiring a numeric memory field.

    WSL's nvidia-smi can return ``[N/A]`` for used_memory while still returning
    a valid PID and process name.  Losing the whole sample (and therefore the
    GPU memory telemetry) on that field is a monitoring defect.
    """
    apps: list[dict[str, Any]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",", 2)]
        if len(parts) != 3:
            apps.append({
                "pid": None, "pid_raw": line, "name": None,
                "used_mib": None, "used_raw": None, "malformed": True,
            })
            continue
        pid_raw, name, used_raw = parts
        apps.append({
            "pid": _maybe_int(pid_raw),
            "pid_raw": pid_raw,
            "name": name,
            "used_mib": _maybe_int(used_raw),
            "used_raw": used_raw,
        })
    return apps


def nvidia_compute_apps_3060(uuid: str) -> list[dict[str, Any]]:
    out = v04.check_output([
        "nvidia-smi", "-i", uuid,
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ])
    return _parse_compute_apps_text(out)


def _csv_field(value: Any) -> str:
    return str(value or "").replace(",", ";").replace("\n", " ").replace("\r", " ")


def visible_device_3060(uuid: str) -> Any:
    """Small lifecycle validation for the independent 3060 profile.

    Kept out of ``scripts/v01.py`` so the existing 4090-oriented V0.1 gate is
    not silently widened.  The name/memory checks are intentionally stricter
    than "any CUDA device".
    """
    import torch

    if (os.environ.get("CUDA_VISIBLE_DEVICES") != uuid
            or not torch.cuda.is_available()
            or torch.cuda.device_count() != 1):
        raise RuntimeError("需要恰好一张可见的 CUDA GPU")
    props = torch.cuda.get_device_properties(0)
    actual = str(props.uuid).lower().removeprefix("gpu-")
    if actual != uuid.lower().removeprefix("gpu-"):
        raise RuntimeError("PyTorch 可见显卡与授权 UUID 不一致")
    name = str(props.name)
    if not all(word in name for word in GPU_NAME_WORD):
        raise RuntimeError(f"3060 profile 需要 RTX 3060 Laptop，当前设备为 {name}")
    total_mib = int(props.total_memory) / (1024 * 1024)
    if not (5600.0 <= total_mib <= 7000.0):
        raise RuntimeError(f"3060 profile 需要约 6 GiB 显存，当前报告 {total_mib:.0f} MiB")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前环境未报告 BF16 支持")
    return props


def check_gpu_visibility(uuid: str, env: dict[str, str], python_exe: str,
                         repo_root: str | Path, timeout_s: float = 120.0) -> dict[str, Any]:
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
        "import sys; import p1_3060; p1_3060.visible_device_3060(sys.argv[1])"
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
        result["errors"].append(f"visible_device_3060 子进程超时 {timeout_s}s")
        return result
    except Exception as exc:
        result["errors"].append(
            f"visible_device_3060 子进程失败：{type(exc).__name__}: {exc}")
        return result
    result.update(
        returncode=proc.returncode,
        stdout=(proc.stdout or "")[-2000:],
        stderr=(proc.stderr or "")[-2000:],
    )
    result["ok"] = proc.returncode == 0
    if not result["ok"]:
        result["errors"].append(f"visible_device_3060 返回非零：{proc.returncode}")
    return result


def monitor_gpu(run_dir: Path, uuid: str, server_pid: int,
                stop: threading.Event, start_perf: float) -> None:
    csv_path = run_dir / "gpu.csv"
    contamination_path = run_dir / "contamination.jsonl"

    def own_snapshot() -> set[int]:
        snapshot = v04.own_descendant_pids(server_pid) if server_pid else set()
        if server_pid:
            group_pids = v04.process_group_pids(server_pid)
            if group_pids:
                snapshot |= group_pids
        return snapshot

    owned_seen: set[int] = set()
    with csv_path.open("w", encoding="utf-8") as handle:
        handle.write(
            "t_ms,t_unix,used_mib,free_mib,util_pct,temp_c,clock_sm_mhz,power_w,"
            "app_count,app_pids,own_pids,app_names,monitor_error\n"
        )
        while not stop.is_set():
            own_before: set[int] = set()
            own_after: set[int] = set()
            monitor_error: str | None = None
            try:
                own_before = own_snapshot()
            except Exception as exc:
                monitor_error = f"own_before: {type(exc).__name__}: {exc}"
            try:
                gpu = gpu_telemetry(uuid)
            except Exception as exc:
                handle.write(
                    f"error,{time.time():.6f},,,,,,{type(exc).__name__}:{exc}\n"
                )
                handle.flush()
                stop.wait(0.5)
                continue
            apps: list[dict[str, Any]] = []
            try:
                apps = nvidia_compute_apps_3060(uuid)
            except Exception as exc:
                monitor_error = f"apps: {type(exc).__name__}: {exc}"
            try:
                own_after = own_snapshot()
            except Exception as exc:
                monitor_error = f"own_after: {type(exc).__name__}: {exc}"
            own = own_before | own_after | owned_seen
            owned_seen |= own
            # Preserve the original PID/name when nvidia-smi cannot report a
            # memory number for a process (common on WSL/WDDM).
            pids = [
                str(a["pid"]) if a.get("pid") is not None
                else str(a.get("pid_raw") or "")
                for a in apps
            ]
            names = [_csv_field(a.get("name")) for a in apps]
            foreign = [a for a in apps if a.get("pid") not in own]
            handle.write(
                f"{(time.perf_counter() - start_perf) * 1000.0:.3f},"
                f"{time.time():.6f},{gpu['used_mib']},{gpu['free_mib']},"
                f"{gpu['utilization_pct']},{gpu['temperature_c']},"
                f"{gpu['clock_sm_mhz']},{gpu['power_w']},{len(apps)},"
                f"{'|'.join(pids)},"
                f"{'|'.join(str(p) for p in sorted(own))},"
                f"{'|'.join(names)},{_csv_field(monitor_error)}\n"
            )
            handle.flush()
            if foreign:
                with contamination_path.open("a", encoding="utf-8") as ph:
                    ph.write(json.dumps(
                        {"t_unix": time.time(), "foreign": foreign, "all": apps},
                        ensure_ascii=False,
                    ) + "\n")
            stop.wait(0.5)


def script_env(uuid: str, repo_root: Path) -> dict[str, str]:
    paths = [str(HERE), str(repo_root / "scripts")]
    env = v04.base_env(uuid, extra_pythonpath=paths)
    for candidate in ("/usr/local/cuda-12.6", "/usr/local/cuda-12.4", "/usr/local/cuda"):
        if Path(candidate, "bin", "nvcc").exists():
            env["CUDA_HOME"] = candidate
            env["CUDA_PATH"] = candidate
            env["FLASHINFER_NVCC"] = str(Path(candidate) / "bin" / "nvcc")
            env["PATH"] = str(Path(candidate) / "bin") + os.pathsep + env.get("PATH", "")
            break
    hf_home = Path.home() / ".cache" / "agentserve" / "hf"
    env["HF_HOME"] = str(hf_home)
    env["HF_HUB_CACHE"] = str(hf_home / "hub")
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["UV_OFFLINE"] = "1"
    env["TVM_FFI_CACHE_DIR"] = str(Path.home() / ".cache" / "agentserve" / "tvm-ffi")
    env["FLASHINFER_WORKSPACE_BASE"] = str(
        Path.home() / ".cache" / "agentserve" / "flashinfer")
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = uuid
    env["NVIDIA_VISIBLE_DEVICES"] = uuid
    return env


def build_server_command(python_exe: str, server_script: Path, model_path: str,
                         config: dict[str, Any]) -> list[str]:
    required = (
        "dtype", "tp_size", "attn", "page_size", "num_pages",
        "max_seq_len_override", "max_prefill_length", "max_running_requests",
        "cuda_graph_max_bs", "cache_type", "host", "port",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"3060 config 缺少字段：{missing}")
    if int(config["max_running_requests"]) < 2:
        raise ValueError("3060 profile 至少需要 max_running_requests >= 2")
    return [
        python_exe, str(server_script),
        "--model-path", str(model_path),
        "--dtype", str(config["dtype"]),
        "--tp-size", str(config["tp_size"]),
        "--attn", str(config["attn"]),
        "--page-size", str(config["page_size"]),
        "--num-pages", str(config["num_pages"]),
        "--max-seq-len-override", str(config["max_seq_len_override"]),
        "--max-prefill-length", str(config["max_prefill_length"]),
        "--max-running-requests", str(config["max_running_requests"]),
        "--cuda-graph-max-bs", str(config["cuda_graph_max_bs"]),
        "--cache-type", str(config["cache_type"]),
        "--host", str(config["host"]),
        "--port", str(config["port"]),
        "--num-tokenizer", "0",
    ]


def completion_request(host: str, port: int, prompt: str, max_tokens: int,
                       timeout_s: float = 900.0) -> dict[str, Any]:
    """Streaming raw-prompt completion request; C0 is recorded before serialize."""
    c0_perf = time.perf_counter()
    payload = {
        "model": MODEL_REPO,
        "prompt": prompt,
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "ignore_eos": True,
        "stream": True,
    }
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    row: dict[str, Any] = {
        "request_kind": "completion",
        "model": MODEL_REPO,
        "max_tokens": int(max_tokens),
        "prompt_chars": len(prompt),
        "payload_sha256": v04.hashlib.sha256(body).hexdigest()[:16],
        "c0_perf": c0_perf,
        "c0_unix": time.time(),
        "first_chunk_ms": None,
        "first_content_ms": None,
        "e2e_ms": None,
        "tpot_ms": None,
        "error": None,
    }
    parser = v04.SSEParser(c0_perf)
    connection = v04.http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        connection.request(
            "POST", "/v1/chat/completions", body,
            {"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        response = connection.getresponse()
        row["http_status"] = response.status
        if response.status != 200:
            raise RuntimeError(
                f"HTTP {response.status}: "
                f"{response.read(4000).decode('utf-8', 'replace')}")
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
    row.update({
        "request_kind": "completion",
        "model": MODEL_REPO,
        "max_tokens": int(max_tokens),
        "prompt_chars": len(prompt),
        "payload_sha256": v04.hashlib.sha256(body).hexdigest()[:16],
        "c0_perf": c0_perf,
        "c0_unix": time.time(),
    })
    row["steps_delta"] = int(row.get("ntokens") or 0) - int(max_tokens)
    return row


def _normalize_nonce(rng: random.Random, tag: str) -> str:
    alphabet = "qwertyuiopasdfghjklzxcvbnmQWERTYUIOPASDFGHJKLZXCVBNM0123456789"
    # Random leading characters are important: a fixed tag prefix would make
    # the first tokenifier token identical across all attempts, defeating the
    # prefix-cache uniqueness check.
    return f"{''.join(rng.choice(alphabet) for _ in range(8))}{tag}"


def _build_context_prompt(tokenizer: Any, target_tokens: int, seed: int,
                          nonce: str, suffix: str) -> tuple[str, list[int]]:
    body_tokens = max(16, int(target_tokens) - 48)
    prompt = ""
    ids: list[int] = []
    for _ in range(12):
        body = v04.context_text(tokenizer, body_tokens, seed)
        prompt = f"{nonce} {body}{suffix}"
        ids = tokenizer.encode(prompt)
        if abs(len(ids) - int(target_tokens)) <= 12:
            return prompt, ids
        body_tokens = max(16, body_tokens + int(target_tokens) - len(ids))
    return prompt, ids


def make_prompts(tokenizer: Any, long_tokens: int) -> dict[str, Any]:
    """Build deterministic prompts whose first tokens are mutually distinct.

    A distinct first token is the explicit prefix-cache control: radix-cache
    lookup cannot reuse any token prefix of another warmup/measured request in
    the same server process.  The check is recorded and asserted after every
    measured request.
    """
    rng = random.Random(PROMPT_SEED)
    used_first: set[int] = set()
    definitions = {
        "single_long": ("single", 4021, " Summarize the context in one word."),
        "concurrent_long": ("conc", 4022, " Answer with one word."),
        "target": ("target", 4023, " List three GPU scheduling terms."),
        "warmup_short": ("warmS", 4024, " Reply with one short sentence."),
        "warmup_long": ("warmL", 4025, " Summarize the context in one word."),
    }
    result: dict[str, Any] = {}
    for name, (tag, seed, suffix) in definitions.items():
        prompt = ""
        ids: list[int] = []
        for _ in range(200):
            nonce = _normalize_nonce(rng, tag)
            if name in ("single_long", "concurrent_long", "warmup_long"):
                prompt, ids = _build_context_prompt(
                    tokenizer, long_tokens, seed, nonce, suffix)
            else:
                if name == "target":
                    prompt = f"{nonce} List three GPU scheduling terms."
                elif name == "warmup_short":
                    prompt = f"{nonce} Reply with one short sentence."
                else:
                    prompt = f"{nonce} {suffix.strip()}"
                ids = tokenizer.encode(prompt)
            if ids and ids[0] not in used_first:
                used_first.add(ids[0])
                break
        else:
            raise RuntimeError(f"无法为 {name} 生成唯一首 token 的 prompt")
        result[name] = {
            "prompt": prompt,
            "input_ids": ids,
            "input_len": len(ids),
            "key": v04.request_key(ids),
            "first_token_id": ids[0] if ids else None,
            "seed": seed,
            "nonce": nonce,
            "suffix": suffix,
            "text_sha256": v04.hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "text_preview": prompt[:160],
        }
    result["long_min_tokens"] = int(long_tokens) - 150
    result["long_max_tokens"] = int(long_tokens) + 150
    return result


def prompt_public_spec(prompt: dict[str, Any]) -> dict[str, Any]:
    return {
        key: prompt[key]
        for key in ("input_len", "key", "first_token_id", "seed", "nonce",
                    "suffix", "text_sha256", "text_preview")
    }


def parse_scheduler_events(events: list[dict[str, Any]], uid: int) -> dict[str, Any]:
    """Extract per-uid timing, prefix-match and skipped-chunk evidence."""
    arrive = None
    matches: list[dict[str, Any]] = []
    tokens: list[dict[str, Any]] = []
    paired: list[tuple[dict[str, Any], dict[str, Any]]] = []
    pending_schedule: dict[str, Any] | None = None
    for event in events:
        kind = event.get("e")
        if kind == "schedule" and event.get("phase") is not None:
            pending_schedule = event
        elif kind == "forward" and pending_schedule is not None:
            paired.append((pending_schedule, event))
            pending_schedule = None
        if kind == "arrive" and event.get("uid") == uid:
            arrive = event
        elif kind == "match" and event.get("uid") == uid:
            matches.append(event)
        elif kind == "token" and event.get("uid") == uid:
            tokens.append(event)
    prefill_batches = 0
    skipped_batches = 0
    skipped_head_batches = 0
    skipped_tokens = 0
    forward_sum_ms = 0.0
    first_prefill_schedule_t: float | None = None
    prefill_chunk_sizes: list[int] = []
    prefill_batch_records: list[dict[str, Any]] = []
    for schedule, forward in paired:
        if schedule.get("phase") != "prefill":
            continue
        req_rows = schedule.get("reqs") or []
        found = [row for row in req_rows if row and int(row[0]) == uid]
        if not found:
            continue
        prefill_batches += 1
        chunk_tokens = sum(int(row[1]) for row in found)
        prefill_chunk_sizes.append(chunk_tokens)
        prefill_batch_records.append({
            "t": schedule.get("t"),
            "tokens": chunk_tokens,
            "n": schedule.get("n"),
            "p1_skip": bool(schedule.get("p1_skip")),
            "p1_skip_head": bool(schedule.get("p1_skip_head")),
            "scheduled_budget": (
                (schedule.get("p2") or {}).get("chunk_budget")
                if isinstance(schedule.get("p2"), dict) else None),
        })
        if first_prefill_schedule_t is None:
            first_prefill_schedule_t = float(schedule.get("t", 0.0))
        forward_sum_ms += float(forward.get("dt") or 0.0) * 1000.0
        if schedule.get("p1_skip"):
            skipped_batches += 1
            skipped_tokens += sum(int(row[1]) for row in found)
        if schedule.get("p1_skip_head"):
            skipped_head_batches += 1
    token_ids = [int(event.get("tok")) for event in tokens]
    token_gaps_ms: list[float] = []
    for a, b in zip(tokens, tokens[1:]):
        token_gaps_ms.append((float(b.get("t", 0.0)) - float(a.get("t", 0.0))) * 1000.0)
    first_token_t = float(tokens[0]["t"]) if tokens else None
    return {
        "arrive_t": float(arrive["t"]) if arrive else None,
        "arrive_input_len": int(arrive.get("input_len")) if arrive else None,
        "arrive_key": arrive.get("key") if arrive else None,
        "prefix_matched": max((int(m.get("matched") or 0) for m in matches), default=None),
        "prefix_match_events": len(matches),
        "token_ids": token_ids,
        "token_count": len(tokens),
        "first_token_event_t": first_token_t,
        "last_token_event_t": float(tokens[-1]["t"]) if tokens else None,
        "arrive_to_first_token_ms": (
            (first_token_t - float(arrive["t"])) * 1000.0
            if arrive and first_token_t is not None else None
        ),
        "first_prefill_schedule_t": first_prefill_schedule_t,
        "prefill_schedule_to_first_token_ms": (
            (first_token_t - first_prefill_schedule_t) * 1000.0
            if first_token_t is not None and first_prefill_schedule_t is not None else None
        ),
        "prefill_batches": prefill_batches,
        "intermediate_prefill_batches": max(0, prefill_batches - 1),
        "skipped_prefill_batches": skipped_batches,
        "skipped_head_batches": skipped_head_batches,
        "skipped_tokens": skipped_tokens,
        "prefill_forward_sum_ms": forward_sum_ms,
        "max_scheduler_token_gap_ms": max(token_gaps_ms) if token_gaps_ms else None,
        "prefill_chunk_sizes": prefill_chunk_sizes,
        "prefill_batch_records": prefill_batch_records,
    }


def content_metrics(row: dict[str, Any]) -> dict[str, Any]:
    content = [
        event for event in row.get("chunks", [])
        if event.get("kind") == "chunk" and event.get("has_content")
        and event.get("finish_reason") is None
    ]
    times = [float(event.get("t_ms", 0.0)) for event in content]
    gaps = [b - a for a, b in zip(times, times[1:])]
    return {
        "content_chunks": len(content),
        "content_times_ms": times,
        "content_gaps_ms": gaps,
        "max_gap_ms": max(gaps) if gaps else None,
    }


def wait_for_target_token_event_robust(scheduler_path: Path, target_key: str,
                                       trigger_tokens: int,
                                       timeout_s: float = 120.0) -> dict[str, Any]:
    """Tail a growing scheduler JSONL without treating a transient 9p error as fatal.

    The experiment result directory lives on the Windows F: drive mounted
    through /mnt/f.  Concurrent append+read of that file occasionally returned
    ``OSError: [Errno 61] No data available`` during a long correctness run.
    The file content itself is valid; retrying the read is enough to make the
    target-token trigger deterministic.
    """
    if trigger_tokens < 1:
        raise ValueError("trigger_tokens 必须 >= 1")
    deadline = time.perf_counter() + timeout_s
    position = 0
    target_uid: int | None = None
    seen = 0
    while time.perf_counter() < deadline:
        if scheduler_path.exists():
            try:
                with scheduler_path.open("rb") as handle:
                    handle.seek(position)
                    data = handle.read()
            except OSError:
                time.sleep(0.05)
                continue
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


def _median(values: list[float]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    return statistics.median(clean) if clean else None


def _expected_intermediate(input_len: int, budget: int, matched: int) -> int:
    remain = max(0, int(input_len) - int(matched))
    if remain <= int(budget):
        return 0
    return int(math.ceil(remain / float(budget))) - 1


def _request_summary(row: dict[str, Any], stats: dict[str, Any],
                     budget: int) -> dict[str, Any]:
    gaps = content_metrics(row)
    expected = _expected_intermediate(
        int(stats.get("arrive_input_len") or row.get("input_len") or 0),
        budget, int(stats.get("prefix_matched") or 0),
    )
    output_tokens = int(stats.get("token_count") or 0)
    e2e_ms = row.get("e2e_ms")
    output_tps = (
        output_tokens / (float(e2e_ms) / 1000.0)
        if e2e_ms and output_tokens else None
    )
    prefill_ms = stats.get("arrive_to_first_token_ms")
    prefill_tps = (
        float(stats.get("arrive_input_len") or 0) / (float(prefill_ms) / 1000.0)
        if prefill_ms and prefill_ms > 0 else None
    )
    return {
        "uid": row.get("uid"),
        "client_ttft_ms": row.get("first_content_ms"),
        "client_first_chunk_ms": row.get("first_chunk_ms"),
        "client_e2e_ms": e2e_ms,
        "client_tpot_ms": row.get("tpot_ms"),
        "content_tokens": row.get("content_tokens"),
        "ack_chunks": row.get("ack_chunks"),
        "steps_delta": row.get("steps_delta"),
        "prefix_matched": stats.get("prefix_matched"),
        "prefix_match_events": stats.get("prefix_match_events"),
        "input_len": stats.get("arrive_input_len"),
        "server_prefill_ms": prefill_ms,
        "server_prefill_schedule_to_first_token_ms": stats.get(
            "prefill_schedule_to_first_token_ms"),
        "prefill_forward_sum_ms": stats.get("prefill_forward_sum_ms"),
        "prefill_batches": stats.get("prefill_batches"),
        "intermediate_prefill_batches": stats.get("intermediate_prefill_batches"),
        "expected_intermediate_prefill_batches": expected,
        "skipped_prefill_batches": stats.get("skipped_prefill_batches"),
        "skipped_head_batches": stats.get("skipped_head_batches"),
        "skipped_tokens": stats.get("skipped_tokens"),
        "output_tokens": output_tokens,
        "output_tps": output_tps,
        "prefill_tps": prefill_tps,
        "max_output_gap_ms": gaps["max_gap_ms"],
        "content_gaps_ms": gaps["content_gaps_ms"],
        "max_scheduler_token_gap_ms": stats.get("max_scheduler_token_gap_ms"),
        "token_ids": stats.get("token_ids"),
    }


def _require_measurement_ok(row: dict[str, Any], label: str) -> None:
    if row.get("error"):
        raise RuntimeError(f"measured {label} 请求失败：{row.get('error')}")
    if not isinstance(row.get("uid"), int):
        raise RuntimeError(f"measured {label} 响应缺少 uid：{row.get('uid')!r}")
    if row.get("steps_delta") not in (0, -1):
        raise RuntimeError(
            f"measured {label} steps_delta={row.get('steps_delta')} "
            f"max_tokens={row.get('max_tokens')}")


def _validate_measurement_evidence(row: dict[str, Any], stats: dict[str, Any],
                                   mode: str, budget: int, role: str,
                                   *, fixed_chunks: bool = True) -> list[str]:
    """Enforce the cache-control, skip-count and token-count invariants."""
    errors: list[str] = []
    input_len = int(stats.get("arrive_input_len") or 0)
    matched = stats.get("prefix_matched")
    expected = _expected_intermediate(input_len, int(budget), int(matched or 0))
    expected_skips = expected if mode in ("skip_sampling", "skip_output") else 0
    expected_heads = expected if mode == "skip_output" else 0
    if matched != 0:
        errors.append(
            f"{role}: prefix cache matched={matched}, expected 0")
    if int(stats.get("prefix_match_events") or 0) < 1:
        errors.append(f"{role}: 缺少 match 事件")
    if stats.get("arrive_key") != row.get("key"):
        errors.append(
            f"{role}: arrive key {stats.get('arrive_key')!r} != prompt key {row.get('key')!r}")
    if input_len != int(row.get("input_len") or 0):
        errors.append(
            f"{role}: arrive input_len {input_len} != prompt input_len {row.get('input_len')}")
    if int(stats.get("token_count") or 0) != int(row.get("max_tokens") or 0):
        errors.append(
            f"{role}: scheduler tokens {stats.get('token_count')} != max_tokens "
            f"{row.get('max_tokens')}")
    if fixed_chunks and int(stats.get("prefill_batches") or 0) != expected + 1:
        errors.append(
            f"{role}: prefill_batches {stats.get('prefill_batches')} != "
            f"expected {expected + 1} (input={input_len}, budget={budget}, "
            f"matched={matched})")
    if fixed_chunks and int(stats.get("skipped_prefill_batches") or 0) != expected_skips:
        errors.append(
            f"{role}: skipped_prefill_batches "
            f"{stats.get('skipped_prefill_batches')} != expected {expected_skips}")
    if fixed_chunks and int(stats.get("skipped_head_batches") or 0) != expected_heads:
        errors.append(
            f"{role}: skipped_head_batches {stats.get('skipped_head_batches')} "
            f"!= expected {expected_heads}")
    # Dynamic chunk policies cannot predict how many intermediate chunks a
    # request will take, but the semantic invariants below still apply.
    actual_skips = int(stats.get("skipped_prefill_batches") or 0)
    actual_heads = int(stats.get("skipped_head_batches") or 0)
    if mode == "off" and actual_skips:
        errors.append(
            f"{role}: P1 off observed {actual_skips} skipped prefill batches")
    if mode == "skip_sampling" and actual_heads:
        errors.append(
            f"{role}: skip_sampling observed skipped head batches {actual_heads}")
    if mode == "skip_output" and actual_heads != actual_skips:
        errors.append(
            f"{role}: skip_output skipped_head_batches {actual_heads} "
            f"!= skipped_prefill_batches {actual_skips}")
    return errors


def _validate_arr_dynamic_chunks(row: dict[str, Any], stats: dict[str, Any],
                                 budget: int, role: str) -> list[str]:
    """Validate the chunk-level invariants of the adaptive policy.

    ARR has no fixed chunk count, so the number of prefill batches cannot be
    predicted up front.  The batch sizes themselves are still observable:
    every chunk must be positive, must not exceed the server's Prefill budget
    or the budget its decision recorded, and the chunks of a cache-cold prompt
    must sum to the prompt length.  A violation here means the scheduler
    processed the wrong number of tokens or ignored its own budget, not merely
    a different chunk split.
    """
    errors: list[str] = []
    input_len = int(stats.get("arrive_input_len") or 0)
    chunks = [int(item) for item in (stats.get("prefill_chunk_sizes") or ())]
    records = list(stats.get("prefill_batch_records") or ())
    if not chunks:
        errors.append(f"{role}: adaptive policy produced no prefill batch")
        return errors
    if any(chunk <= 0 for chunk in chunks):
        errors.append(
            f"{role}: adaptive policy produced non-positive chunk {chunks}")
    if int(budget) > 0 and any(chunk > int(budget) for chunk in chunks):
        errors.append(
            f"{role}: chunk {max(chunks)} exceeds server prefill budget {budget}")
    for record in records:
        chosen = record.get("scheduled_budget")
        if chosen is None:
            errors.append(
                f"{role}: ARR prefill batch has no scheduled chunk_budget")
            continue
        if int(chosen) <= 0 or int(chosen) > int(budget):
            errors.append(
                f"{role}: ARR scheduled chunk_budget {chosen} outside (0, {budget}]")
        if int(record.get("tokens") or 0) > int(chosen):
            errors.append(
                f"{role}: ARR chunk {record.get('tokens')} exceeds its "
                f"scheduled budget {chosen}")
    if input_len > 0 and sum(chunks) != input_len:
        errors.append(
            f"{role}: ARR chunk token sum {sum(chunks)} != input_len {input_len}")
    # ARR changes only the chunk budget, not the P1 eligibility rules.  A
    # pure-intermediate batch must still take the P1 path and a final batch
    # must not.  Restrict the check to single-request Prefill batches so a
    # mixed batch (not used by this workload) cannot create a false alarm.
    mode = str(row.get("mode") or "")
    if mode in ("off", "skip_sampling", "skip_output") and records:
        for index, record in enumerate(records):
            if record.get("n") != 1:
                continue
            intermediate = index < len(records) - 1
            expected_skip = (
                intermediate and mode in ("skip_sampling", "skip_output"))
            expected_head = intermediate and mode == "skip_output"
            if bool(record.get("p1_skip")) != expected_skip:
                errors.append(
                    f"{role}: ARR prefill batch {index} p1_skip="
                    f"{record.get('p1_skip')} expected {expected_skip}")
            if bool(record.get("p1_skip_head")) != expected_head:
                errors.append(
                    f"{role}: ARR prefill batch {index} p1_skip_head="
                    f"{record.get('p1_skip_head')} expected {expected_head}")
    return errors


def _wait_released(uuid: str, baseline_used: int | None, timeout_s: float = 12.0,
                   memory_tolerance_mib: int = 512) -> dict[str, Any]:
    samples: list[dict[str, Any]] = []
    deadline = time.monotonic() + timeout_s
    released = False
    while time.monotonic() < deadline:
        try:
            gpu = v04.nvidia_gpu_row(uuid)
            apps = nvidia_compute_apps_3060(uuid)
            samples.append({
                "t_unix": time.time(),
                "used_mib": gpu.get("used_mib"),
                "free_mib": gpu.get("free_mib"),
                "apps": apps,
            })
            # On the user's Windows laptop the desktop/browser GPU processes
            # can change memory use independently of this experiment.  The
            # process group + compute-apps evidence is primary; allow 512 MiB
            # of drift so a Windows background app cannot abort correctness.
            if not apps and (baseline_used is None
                             or int(gpu["used_mib"]) <= baseline_used + memory_tolerance_mib):
                released = True
                break
        except Exception as exc:
            samples.append({"error": f"{type(exc).__name__}: {exc}"})
        time.sleep(0.5)
    return {
        "released": released,
        "samples": samples,
        "baseline_used_mib": baseline_used,
        "memory_tolerance_mib": memory_tolerance_mib,
    }


def _gpu_summary(run_dir: Path) -> dict[str, Any]:
    csv_path = run_dir / "gpu.csv"
    used: list[float] = []
    free: list[float] = []
    temps: list[float] = []
    clocks: list[float] = []
    powers: list[float] = []
    error_rows = 0
    monitor_error_rows = 0
    if csv_path.exists():
        for line in csv_path.read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
            parts = line.split(",")
            if parts and parts[0] == "error":
                error_rows += 1
                continue
            if len(parts) < 9:
                continue
            if len(parts) >= 13 and parts[12].strip():
                monitor_error_rows += 1
            for column, target in ((2, used), (3, free), (5, temps),
                                   (6, clocks), (7, powers)):
                value = _maybe_float(parts[column])
                if value is not None:
                    target.append(value)
    return {
        "peak_memory_used_mib": max(used) if used else None,
        "min_memory_free_mib": min(free) if free else None,
        "max_temperature_c": max(temps) if temps else None,
        "min_sm_clock_mhz": min(clocks) if clocks else None,
        "max_power_w": max(powers) if powers else None,
        "samples": len(used),
        "error_rows": error_rows,
        "monitor_error_rows": monitor_error_rows,
    }


def _server_log_facts(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "server.log"
    text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    result: dict[str, Any] = {
        "tail": text[-6000:],
        "oom": bool(re.search(r"out of memory|OutOfMemory|CUDA error", text, re.I)),
    }
    for key, pattern in (
        ("free_before_load_gib", r"Free memory before loading model:\s*([0-9.]+)\s*GiB"),
        ("free_after_init_gib", r"Free memory after initialization:\s*([0-9.]+)\s*GiB"),
    ):
        match = re.search(pattern, text)
        if match:
            result[key] = float(match.group(1))
    match = re.search(
        r"Allocating\s+(\d+)\s+tokens for KV cache,\s*K \+ V =\s*([0-9.]+)\s*GiB",
        text,
    )
    if match:
        result["kv_alloc_tokens"] = int(match.group(1))
        result["kv_alloc_gib"] = float(match.group(2))
    return result


def _cleanup_process_and_gpu(proc: subprocess.Popen[Any], pgid: int, uuid: str,
                             baseline_used: int | None) -> dict[str, Any]:
    cleanup = v04.stop_process_group(proc, pgid=pgid)
    release = _wait_released(uuid, baseline_used)
    cleanup.update(release)
    cleanup["group_empty_after"] = (
        v04.process_group_pids(pgid) == set()
        if v04.process_group_pids(pgid) is not None else None
    )
    cleanup["released"] = bool(cleanup.get("released") and cleanup["group_empty_after"])
    return cleanup


def build_phase_plan(phase: str, modes: tuple[str, ...], budgets: tuple[int, ...],
                     repeat: int, scenarios: tuple[str, ...]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if phase == "capacity":
        items.append({
            "index": 0, "order_index": 0, "phase": phase,
            "mode": "off", "budget": 512, "repeat": 0,
            "scenarios": ["concurrent_stream"],
        })
        return items
    if phase == "correctness":
        cells = [(mode, budget) for mode in modes for budget in budgets]
        # Interleave modes/budgets in a deterministic shuffled order.
        random.Random(PROMPT_SEED).shuffle(cells)
        for mode, budget in cells:
            items.append({
                "index": len(items), "order_index": len(items),
                "phase": phase, "mode": mode, "budget": budget, "repeat": 0,
                "scenarios": list(scenarios),
            })
        return items
    for r in range(int(repeat)):
        cells = [(mode, budget) for mode in modes for budget in budgets]
        # Rotate each round so repeated measurements of the same cell are
        # separated by other modes/budgets rather than run back-to-back.
        offset = (r * 5) % max(1, len(cells))
        cells = cells[offset:] + cells[:offset]
        for mode, budget in cells:
            scenarios_ordered = list(scenarios)
            if (len(items) + r) % 2:
                scenarios_ordered.reverse()
            items.append({
                "index": len(items), "order_index": len(items),
                "phase": phase, "mode": mode, "budget": budget, "repeat": r,
                "scenarios": scenarios_ordered,
            })
    return items


def run_dir_name(item: dict[str, Any]) -> str:
    name = (f"{int(item['index']):02d}_{item['mode']}_"
            f"b{int(item['budget'])}_r{int(item['repeat'])}")
    policy = item.get("scheduler_policy")
    if policy is not None:
        name += f"_{policy}"
    slo_ms = item.get("slo_ms")
    if slo_ms is not None:
        name += f"_s{float(slo_ms):g}"
    return name


def should_continue_after_failure(result: dict[str, Any],
                                  keep_going: bool) -> bool:
    """A later run may start only when the previous failure is safe to leave.

    ``--keep-going`` is for request/measurement failures after a confirmed
    cleanup.  It must never continue past an unconfirmed GPU/process release.
    """
    if result.get("_ok"):
        return True
    if not keep_going:
        return False
    if result.get("server_started"):
        cleanup = result.get("cleanup") or {}
        return bool(cleanup.get("released"))
    return True


def _check_provenance(args: argparse.Namespace, root: Path) -> dict[str, Any]:
    repo_root = Path(args.repo_root).resolve()
    minisgl_root = (Path(args.minisgl_root).resolve()
                    if args.minisgl_root else repo_root / "third_party" / "mini-sglang")
    model = Path(args.model).resolve()
    errors: list[str] = []
    try:
        head = v04.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"])
        status = v04.check_output(["git", "-C", str(repo_root), "status", "--porcelain"])
    except Exception as exc:
        raise RuntimeError(f"读取仓库版本失败：{exc}") from exc
    if status:
        errors.append(f"仓库工作区不干净：{status[:300]}")
    try:
        mini_head = v04.check_output(["git", "-C", str(minisgl_root), "rev-parse", "HEAD"])
        mini_status = v04.check_output(["git", "-C", str(minisgl_root), "status", "--porcelain"])
    except Exception as exc:
        raise RuntimeError(f"读取 Mini-SGLang 版本失败：{exc}") from exc
    if mini_head != MINISGL_COMMIT:
        errors.append(f"Mini-SGLang HEAD {mini_head} != {MINISGL_COMMIT}")
    if mini_status:
        errors.append(f"Mini-SGLang 工作区不干净：{mini_status[:300]}")
    weight = model / "model.safetensors"
    actual_sha = _file_sha(weight)
    if actual_sha != WEIGHT_SHA256:
        errors.append(f"模型权重 SHA256 不匹配：{actual_sha}")
    observed_revision = REV if REV in model.parts else model.name
    if observed_revision != REV:
        errors.append(f"模型路径中的 revision 不匹配：{observed_revision} != {REV}")
    driver_sha = _file_sha(Path(__file__).resolve())
    facts = {
        "measured_at_utc": _utc_now(),
        "profile": PROFILE_NAME,
        "hardware_policy": GPU_POLICY,
        "server_config": dict(SERVER_CONFIG_3060),
        "repo_root": str(repo_root),
        "repo_head": head,
        "repo_status": status,
        "minisgl_root": str(minisgl_root),
        "minisgl_head": mini_head,
        "minisgl_status": mini_status,
        "model_path": str(model),
        "model_revision_expected": REV,
        "model_revision_observed": observed_revision,
        "weight_expected_sha256": WEIGHT_SHA256,
        "weight_actual_sha256": actual_sha,
        "driver_path": str(Path(__file__).resolve()),
        "driver_sha256": driver_sha,
        "errors": errors,
    }
    _write_json(root / "env.json", facts)
    if errors:
        raise SystemExit("3060 严格 provenance 检查失败：" + "；".join(errors))
    return facts


def capacity_summary(phase_dir: Path) -> dict[str, Any]:
    runs = []
    for path in sorted(phase_dir.glob("*/run.json")):
        try:
            runs.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    if not runs:
        return {"ok": False, "reason": "没有 capacity run"}
    run = runs[0]
    measurement = (run.get("measurements") or {}).get("concurrent_stream") or {}
    boot = run.get("boot") or {}
    log = run.get("log_facts") or {}
    long_metrics = (measurement.get("long") or {}).get("metrics") or {}
    target_metrics = (measurement.get("target") or {}).get("metrics") or {}
    return {
        "ok": run.get("status") == "done",
        "run": run.get("run_name"),
        "status": run.get("status"),
        "errors": run.get("errors", []),
        "gpu_uuid": run.get("gpu_uuid"),
        "gpu_before": run.get("gpu_before"),
        "server_config": run.get("server_config"),
        "prompts": run.get("prompt_lengths"),
        "target_uid": (measurement.get("target") or {}).get("uid"),
        "long_uid": (measurement.get("long") or {}).get("uid"),
        "long_input_len": (measurement.get("long") or {}).get("input_len"),
        "target_input_len": (measurement.get("target") or {}).get("input_len"),
        "max_running_requests": (run.get("server_config") or {}).get("max_running_requests"),
        "server_memory_pool_allocated_mib": boot.get("memory_pool_allocated_mib"),
        "free_before_load_gib": log.get("free_before_load_gib"),
        "free_after_init_gib": log.get("free_after_init_gib"),
        "kv_alloc_tokens": log.get("kv_alloc_tokens"),
        "kv_alloc_gib": log.get("kv_alloc_gib"),
        "long_prefill_ms": long_metrics.get("server_prefill_ms"),
        "long_prefill_batches": long_metrics.get("prefill_batches"),
        "target_output_tokens": target_metrics.get("output_tokens"),
        "target_max_output_gap_ms": target_metrics.get("max_output_gap_ms"),
        "peak_memory_used_mib": (run.get("gpu_summary") or {}).get("peak_memory_used_mib"),
        "min_memory_free_mib": (run.get("gpu_summary") or {}).get("min_memory_free_mib"),
        "max_temperature_c": (run.get("gpu_summary") or {}).get("max_temperature_c"),
        "cleanup": run.get("cleanup"),
        "log": run.get("log_facts"),
    }


def correctness_summary(phase_dir: Path, budgets: tuple[int, ...],
                        modes: tuple[str, ...]) -> dict[str, Any]:
    runs = []
    for path in sorted(phase_dir.glob("*/run.json")):
        try:
            runs.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    by_key: dict[tuple[int, str, str], dict[str, list[int]]] = {}
    for run in runs:
        budget = run.get("budget")
        mode = run.get("mode")
        for scenario in SCENARIOS:
            measurement = (run.get("measurements") or {}).get(scenario)
            if not measurement:
                continue
            for role in ("long", "target"):
                item = measurement.get(role)
                if not item:
                    continue
                metrics = item.get("metrics") if isinstance(item.get("metrics"), dict) else {}
                token_ids = metrics.get("token_ids", item.get("token_ids"))
                key = (int(budget), scenario, role)
                by_key.setdefault(key, {})[mode] = list(token_ids or [])
    checks: dict[str, Any] = {}
    all_ok = True
    expected_keys = [
        (int(budget), scenario, role)
        for budget in budgets
        for scenario in SCENARIOS
        for role in (("long", "target") if scenario == "concurrent_stream" else ("long",))
    ]
    for budget, scenario, role in expected_keys:
        sequences = by_key.get((budget, scenario, role), {})
        missing_modes = [m for m in modes if m not in sequences]
        pattern = {tuple(seq) for seq in sequences.values() if seq}
        identical = bool(not missing_modes and len(pattern) == 1 and all(sequences.get(m) for m in modes))
        all_ok = all_ok and identical
        checks[f"{budget}:{scenario}:{role}"] = {
            "identical": identical,
            "missing_modes": missing_modes,
            "hashes": {m: v04.hashlib.sha256(
                ",".join(str(t) for t in sequences[m]).encode()).hexdigest()
                for m in modes if m in sequences},
            "lengths": {m: len(sequences.get(m, [])) for m in modes},
            "sequences": {m: sequences.get(m) for m in modes},
        }
    return {
        "ok": all_ok,
        "criterion": "same ordered scheduler token IDs for every mode within each "
                     "(budget, scenario, request role)",
        "checks": checks,
    }


def _extract_metric(measurement: dict[str, Any], role: str, key: str) -> Any:
    return ((measurement.get(role) or {}).get("metrics") or {}).get(key)


def summarize_performance(phase_dir: Path, modes: tuple[str, ...],
                          budgets: tuple[int, ...], repeats: int) -> dict[str, Any]:
    runs = []
    for path in sorted(phase_dir.glob("*/run.json")):
        try:
            runs.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    groups: dict[str, Any] = {}
    for mode in modes:
        for budget in budgets:
            for scenario in SCENARIOS:
                selected = [
                    run for run in runs
                    if run.get("mode") == mode and run.get("budget") == budget
                    and run.get("status") == "done"
                ]
                entries = []
                for run in selected:
                    measurement = (run.get("measurements") or {}).get(scenario) or {}
                    long_metrics = (measurement.get("long") or {}).get("metrics") or {}
                    target_metrics = (measurement.get("target") or {}).get("metrics") or {}
                    entries.append({
                        "run": run.get("run_name"),
                        "repeat": run.get("repeat"),
                        "long": long_metrics,
                        "target": target_metrics,
                        "gpu_summary": run.get("gpu_summary"),
                    })
                if not entries:
                    continue
                metric_keys = [
                    "client_ttft_ms", "server_prefill_ms",
                    "prefill_forward_sum_ms", "output_tps", "prefill_tps",
                    "max_output_gap_ms", "max_scheduler_token_gap_ms",
                    "skipped_prefill_batches", "skipped_head_batches",
                    "skipped_tokens", "prefix_matched",
                ]
                if scenario == "concurrent_stream":
                    metric_keys.extend([
                        "client_e2e_ms", "client_tpot_ms", "output_tokens",
                        "aggregate_output_tps",
                    ])
                long_med = {key: _median([e["long"].get(key) for e in entries])
                            for key in metric_keys}
                target_med = {key: _median([e["target"].get(key) for e in entries])
                              for key in metric_keys}
                if scenario == "concurrent_stream":
                    target_med["max_gap_in_long_window_ms"] = _median([
                        e["target"].get("max_gap_in_long_window_ms") for e in entries])
                key = f"{mode}:{budget}:{scenario}"
                groups[key] = {
                    "mode": mode, "budget": budget, "scenario": scenario,
                    "valid_repeats": len(entries),
                    "expected_repeats": repeats,
                    "long": long_med,
                    "target": target_med if scenario == "concurrent_stream" else None,
                    "entries": entries,
                }
    expected_keys = [
        f"{mode}:{budget}:{scenario}"
        for mode in modes for budget in budgets for scenario in SCENARIOS
    ]
    return {
        "groups": groups,
        "missing_groups": [key for key in expected_keys if key not in groups],
        "all_repeats_present": bool(groups) and all(
            group["valid_repeats"] == repeats for group in groups.values())
        and all(key in groups for key in expected_keys),
        "raw_run_json_count": len(runs),
        "valid_done_run_count": sum(1 for run in runs if run.get("status") == "done"),
        "failed_run_json_names": sorted(
            str(run.get("run_name")) for run in runs if run.get("status") != "done"),
    }


def render_summary_md(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# P1 RTX 3060 Laptop 6GB experiment summary")
    lines.append("")
    lines.append("独立 3060 实验分析；不与 4090 实验数据直接比较。")
    lines.append("")
    lines.append("Metric definitions: `TTFT` = client C0 to first content chunk; "
                 "`prefill` = scheduler arrive to first output token; "
                 "`max gap` = largest gap between consecutive client-visible content "
                 "chunks (for concurrent target the table uses the largest target "
                 "gap whose interval overlaps the long request's client start/end "
                 "window); `tok/s` = scheduler output token count / client E2E; "
                 "`skipped chunks` = schedule events marked `p1_skip` "
                 "(skip_head is recorded separately in raw run records).")
    lines.append("")
    perf = summary.get("performance") or {}
    cap = summary.get("capacity") or {}
    lines.append("## Capacity check")
    lines.append("")
    lines.append(f"- ok: `{cap.get('ok')}`")
    lines.append(f"- GPU: `{cap.get('gpu_uuid')}`")
    if cap.get("server_config"):
        lines.append(f"- server config: `{json.dumps(cap['server_config'], ensure_ascii=False)}`")
    lines.append(f"- max running requests: `{cap.get('max_running_requests')}`")
    lines.append(f"- server memory budget: free before load `{cap.get('free_before_load_gib')}` GiB; "
                 f"KV allocation `{cap.get('kv_alloc_tokens')}` tokens = "
                 f"`{cap.get('kv_alloc_gib')}` GiB; free after init "
                 f"`{cap.get('free_after_init_gib')}` GiB")
    lines.append(f"- torch memory pool allocated at boot: "
                 f"`{cap.get('server_memory_pool_allocated_mib')}` MiB")
    lines.append(f"- WSL nvidia-smi monitor: peak used "
                 f"`{cap.get('peak_memory_used_mib')}` MiB, min free "
                 f"`{cap.get('min_memory_free_mib')}` MiB (monitor view; "
                 f"server-log values above are the capacity evidence)")
    lines.append(f"- long input length: `{cap.get('long_input_len')}`; "
                 f"target input length: `{cap.get('target_input_len')}`")
    lines.append(f"- max temperature: `{cap.get('max_temperature_c')}` C")
    lines.append("")
    lines.append(f"Raw performance run JSONs: `{perf.get('raw_run_json_count')}`, "
                 f"valid done: `{perf.get('valid_done_run_count')}`; "
                 f"failed/retried directories retained: "
                 f"`{perf.get('failed_run_json_names')}`")
    lines.append("")
    corr = summary.get("correctness") or {}
    lines.append("## Token-ID correctness gate")
    lines.append("")
    lines.append(f"- all identical: `{corr.get('ok')}`")
    for key, check in sorted((corr.get("checks") or {}).items()):
        lines.append(f"- `{key}`: identical=`{check.get('identical')}`, lengths="
                     f"`{check.get('lengths')}`")
    lines.append("")
    lines.append("## Performance (medians across repeats)")
    lines.append("")
    lines.append("| mode | budget | scenario | long TTFT ms | long prefill ms | "
                 "long prefill tok/s | long max gap ms | skipped chunks | "
                 "target TTFT ms | target max gap ms | target tok/s | target agg tok/s |")
    lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for group in (perf.get("groups") or {}).values():
        l = group.get("long") or {}
        t = group.get("target") or {}
        lines.append(
            f"| {group['mode']} | {group['budget']} | {group['scenario']} | "
            f"{_fmt(l.get('client_ttft_ms'))} | {_fmt(l.get('server_prefill_ms'))} | "
            f"{_fmt(l.get('prefill_tps'))} | {_fmt(l.get('max_output_gap_ms'))} | "
            f"{_fmt(l.get('skipped_prefill_batches'))} | "
            f"{_fmt(t.get('client_ttft_ms'))} | "
            f"{_fmt(t.get('max_gap_in_long_window_ms'))} | "
            f"{_fmt(t.get('output_tps'))} | {_fmt(t.get('aggregate_output_tps'))} |"
        )
    lines.append("")
    lines.append("All raw per-run measurements are retained in the run directories; "
                 "negative or no-gain results are not filtered.")
    lines.append("")
    return "\n".join(lines) + "\n"


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def analyze(root: Path) -> int:
    phase_dirs = {name: root / name for name in ("capacity", "correctness", "performance")}
    summary: dict[str, Any] = {
        "experiment": root.name,
        "profile": PROFILE_NAME,
        "generated_at_utc": _utc_now(),
        "source_root": str(root),
        "note": "RTX 3060 Laptop 6GB independent analysis; do not compare directly with 4090.",
    }
    if (root / "env.json").exists():
        try:
            summary["env"] = json.loads((root / "env.json").read_text(encoding="utf-8"))
        except Exception:
            pass
    if phase_dirs["capacity"].is_dir():
        summary["capacity"] = capacity_summary(phase_dirs["capacity"])
    if phase_dirs["correctness"].is_dir():
        # The run records contain the declared modes/budgets; use defaults for
        # the expected mode set and infer budgets from records.
        budgets = sorted({
            int(json.loads(p.read_text(encoding="utf-8")).get("budget"))
            for p in phase_dirs["correctness"].glob("*/run.json")
            if p.exists()
        })
        summary["correctness"] = correctness_summary(
            phase_dirs["correctness"], tuple(budgets) if budgets else BUDGETS, MODES)
    if phase_dirs["performance"].is_dir():
        runs = []
        for p in phase_dirs["performance"].glob("*/run.json"):
            try:
                runs.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                continue
        budgets = sorted({int(r.get("budget")) for r in runs if r.get("budget") is not None})
        modes = tuple(sorted({r.get("mode") for r in runs if r.get("mode")}))
        repeats = max({int(r.get("repeat", 0)) + 1 for r in runs}, default=0)
        if modes and budgets:
            summary["performance"] = summarize_performance(
                phase_dirs["performance"], modes, tuple(budgets), repeats)
    _write_json(root / "summary.json", summary)
    (root / "summary.md").write_text(render_summary_md(summary), encoding="utf-8")
    return 0


class ExperimentContext:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.repo_root = Path(args.repo_root).resolve()
        self.minisgl_root = (Path(args.minisgl_root).resolve()
                             if args.minisgl_root else self.repo_root / "third_party" / "mini-sglang")
        self.model_path = Path(args.model).resolve()
        self.server_script = (Path(args.server_script).resolve()
                              if args.server_script else self.repo_root / "scripts" / "v04_server.py")
        self.tokenizer = None
        self.prompts: dict[str, Any] = {}
        self.config = dict(SERVER_CONFIG_3060)
        self.config.update({
            "num_pages": int(args.num_pages),
            "max_seq_len_override": int(args.max_seq_len),
            "max_running_requests": int(args.max_running_requests),
            "host": args.host,
            "port": int(args.port),
        })
        self.env = script_env(args.gpu, self.repo_root)

    def load(self) -> None:
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_path), local_files_only=True)
        self.prompts = make_prompts(self.tokenizer, int(self.args.long_tokens))
        single_len = self.prompts["single_long"]["input_len"]
        conc_len = self.prompts["concurrent_long"]["input_len"]
        if not (self.args.long_tokens - 150 <= single_len <= self.args.long_tokens + 150):
            raise RuntimeError(
                f"single_long 长度 {single_len} 不在目标范围")
        if not (self.args.long_tokens - 150 <= conc_len <= self.args.long_tokens + 150):
            raise RuntimeError(
                f"concurrent_long 长度 {conc_len} 不在目标范围")
        if int(max(self.prompts[k]["input_len"] for k in
                   ("single_long", "concurrent_long"))) + SINGLE_LONG_OUTPUT_TOKENS > int(
                       self.config["max_seq_len_override"]):
            raise RuntimeError("长输入超出 max_seq_len_override")


def run_item(item: dict[str, Any], ctx: ExperimentContext, phase_dir: Path,
             baseline_used: int | None) -> dict[str, Any]:
    args = ctx.args
    budget = int(item["budget"])
    mode = item["mode"]
    scheduler_policy = str(item.get("scheduler_policy", "prefill_first"))
    slo_ms = item.get("slo_ms")
    repeat = int(item["repeat"])
    scenarios = list(item.get("scenarios") or SCENARIOS)
    run_name = run_dir_name(item)
    run_dir = phase_dir / run_name
    if run_dir.exists():
        raise RuntimeError(f"run dir 已存在：{run_dir}")
    run_dir.mkdir(parents=True)
    (run_dir / "workers").mkdir()
    config = dict(ctx.config, max_prefill_length=budget)
    env = dict(ctx.env)
    env["AGENTSERVE_SCHEDULER_POLICY"] = scheduler_policy
    if scheduler_policy == "slack_stealing" and slo_ms is not None:
        env["AGENTSERVE_SLACK_SLO_MS"] = str(slo_ms)
    env.update({
        "AGENTSERVE_P1_MODE": mode,
        "AGENTSERVE_V02_PROBE": str(run_dir / "scheduler.jsonl"),
        "AGENTSERVE_V02_READY": str(run_dir / "ready.json"),
        "AGENTSERVE_V04_API_PROBE": str(run_dir / "api.jsonl"),
        "AGENTSERVE_V04_WORKER_DIR": str(run_dir / "workers"),
        "AGENTSERVE_V04_SERVER_PID": "",
    })
    record: dict[str, Any] = {
        "run_name": run_name, "phase": item["phase"], "index": item["index"],
        "order_index": item["order_index"], "mode": mode, "budget": budget,
        "scheduler_policy": scheduler_policy, "slo_ms": slo_ms,
        "repeat": repeat, "scenarios": scenarios,
        "server_config": config, "gpu_uuid": args.gpu,
        "profile": PROFILE_NAME, "status": "started", "errors": [],
        "server_started": False,
        "started_unix": time.time(),
        "prompt_lengths": {
            name: prompt["input_len"] for name, prompt in ctx.prompts.items()
            if isinstance(prompt, dict)
        },
    }
    spec = {
        "run_name": run_name, "phase": item["phase"], "item": item,
        "server_config": config, "gpu_uuid": args.gpu,
        "scheduler_policy": scheduler_policy, "slo_ms": slo_ms,
        "profile": PROFILE_NAME, "hardware_policy": GPU_POLICY,
        "repo_root": str(ctx.repo_root), "model_path": str(ctx.model_path),
        "server_script": str(ctx.server_script),
        "driver_sha256": _file_sha(Path(__file__).resolve()),
        "runtime_manifest": runtime_manifest(ctx.server_script),
        "prompts": {name: prompt_public_spec(prompt)
                    for name, prompt in ctx.prompts.items() if isinstance(prompt, dict)},
        "warmup_order": ["warmup_short", "warmup_long"],
        "warmup_max_tokens": {
            "warmup_short": WARMUP_SHORT_TOKENS,
            "warmup_long": WARMUP_LONG_OUTPUT_TOKENS,
        },
        "target_trigger_tokens": TARGET_TRIGGER_TOKENS,
        "target_max_tokens": TARGET_MAX_TOKENS,
        "single_long_output_tokens": SINGLE_LONG_OUTPUT_TOKENS,
        "concurrent_long_output_tokens": LONG_CONCURRENT_OUTPUT_TOKENS,
    }
    _write_json(run_dir / "spec.json", spec)
    free_mib = None
    run_baseline_used = baseline_used
    try:
        gpu = v04.nvidia_gpu_row(args.gpu)
        apps = nvidia_compute_apps_3060(args.gpu)
        record["gpu_before"] = gpu
        record["apps_before"] = apps
        free_mib = gpu.get("free_mib")
        run_baseline_used = int(gpu.get("used_mib") or 0)
        telemetry = None
        telemetry_error = None
        try:
            telemetry = gpu_telemetry(args.gpu)
        except Exception as exc:
            telemetry_error = f"{type(exc).__name__}: {exc}"
        _write_json(run_dir / "gpu_before.json", {
            "gpu": gpu, "apps": apps, "telemetry": telemetry,
            "telemetry_error": telemetry_error,
        })
    except Exception as exc:
        record["errors"].append(f"GPU 采样失败：{type(exc).__name__}: {exc}")
    visibility = check_gpu_visibility(
        args.gpu, env, sys.executable, ctx.repo_root)
    record["gpu_visibility"] = visibility
    if not visibility.get("ok"):
        record["errors"].extend(visibility.get("errors") or [])
        record["status"] = "failed_gpu_visibility"
        record["finished_unix"] = time.time()
        _write_json(run_dir / "run.json", record)
        return record
    port_state = v04.check_port_free(args.host, args.port)
    record["port_check"] = port_state
    if not port_state.get("free"):
        record["errors"].append(f"端口不可用：{port_state}")
        record["status"] = "failed_port_in_use"
        record["finished_unix"] = time.time()
        _write_json(run_dir / "run.json", record)
        return record
    command = build_server_command(
        sys.executable, ctx.server_script, str(ctx.model_path), config)
    record["server_command"] = command
    _write_json(run_dir / "spec.json", spec)
    proc = None
    log_handle = None
    monitor = None
    monitor_started = False
    stop_monitor = threading.Event()
    pgid = None
    rows: list[dict[str, Any]] = []
    measurements: dict[str, Any] = {}
    cleanup: dict[str, Any] | None = None
    old_handlers: dict[int, Any] = {}

    def _handle_signal(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt(f"signal {signum}")

    for sig in getattr(v04, "SIGNAL_NAMES", ()):
        try:
            old_handlers[sig] = signal.signal(sig, _handle_signal)
        except Exception:
            pass
    try:
        log_handle = (run_dir / "server.log").open("w", encoding="utf-8")
        proc = subprocess.Popen(
            command, cwd=str(ctx.repo_root), env=env,
            stdout=log_handle, stderr=subprocess.STDOUT, start_new_session=True,
        )
        pgid = proc.pid
        record["server_started"] = True
        monitor = threading.Thread(
            target=monitor_gpu,
            args=(run_dir, args.gpu, proc.pid, stop_monitor, time.perf_counter()),
            daemon=True,
        )
        monitor.start()
        monitor_started = True
        readiness = v04.wait_http_ready(
            args.host, args.port, timeout_s=float(args.startup_timeout),
            proc=proc, ready_path=run_dir / "ready.json", pgid=pgid)
        record["startup"] = readiness
        boot_events = _read_jsonl(run_dir / "scheduler.jsonl")["items"]
        boot = next((event for event in boot_events if event.get("e") == "boot"), None)
        record["boot"] = boot
        _write_json(run_dir / "spec.json", spec)

        # Warmups are deliberately not counted.  The long warmup exercises the
        # same chunked-prefill shape (and P1 skip path) as the measured long
        # prompt; the short warmup exercises streaming decode.
        for warm_name, max_tokens in (
                ("warmup_short", WARMUP_SHORT_TOKENS),
                ("warmup_long", WARMUP_LONG_OUTPUT_TOKENS)):
            prompt = ctx.prompts[warm_name]
            row = completion_request(
                args.host, args.port, prompt["prompt"], max_tokens,
                timeout_s=float(args.request_timeout))
            row.update({
                "warmup": True, "request_kind": "warmup",
                "counted": False, "warmup_name": warm_name,
                "input_len": prompt["input_len"], "key": prompt["key"],
            })
            rows.append(row)
            if row.get("error") or row.get("steps_delta") not in (0, -1):
                raise RuntimeError(
                    f"warmup {warm_name} 失败：{row.get('error')} "
                    f"steps_delta={row.get('steps_delta')}")

        for scenario in scenarios:
            scenario_entry: dict[str, Any] = {"scenario": scenario}
            if scenario == "single_long":
                prompt = ctx.prompts["single_long"]
                long_row = completion_request(
                    args.host, args.port, prompt["prompt"],
                    SINGLE_LONG_OUTPUT_TOKENS,
                    timeout_s=float(args.request_timeout))
                long_row.update({
                    "request_kind": "long", "counted": True,
                    "input_len": prompt["input_len"], "key": prompt["key"],
                })
                rows.append(long_row)
                _require_measurement_ok(long_row, "single_long")
                scenario_entry["long_row"] = long_row
            elif scenario == "concurrent_stream":
                target_prompt = ctx.prompts["target"]
                long_prompt = ctx.prompts["concurrent_long"]
                results: dict[str, Any] = {}

                def target_worker() -> None:
                    row = completion_request(
                        args.host, args.port, target_prompt["prompt"],
                        TARGET_MAX_TOKENS,
                        timeout_s=float(args.request_timeout))
                    row.update({
                        "request_kind": "target", "counted": True,
                        "input_len": target_prompt["input_len"],
                        "key": target_prompt["key"],
                    })
                    results["target"] = row

                def long_worker(trigger: dict[str, Any]) -> None:
                    row = completion_request(
                        args.host, args.port, long_prompt["prompt"],
                        LONG_CONCURRENT_OUTPUT_TOKENS,
                        timeout_s=float(args.request_timeout))
                    row.update({
                        "request_kind": "long", "counted": True,
                        "input_len": long_prompt["input_len"],
                        "key": long_prompt["key"],
                        "trigger": trigger,
                    })
                    results["long"] = row

                target_thread = threading.Thread(target=target_worker)
                target_thread.start()
                trigger = wait_for_target_token_event_robust(
                    run_dir / "scheduler.jsonl", target_prompt["key"],
                    TARGET_TRIGGER_TOKENS, timeout_s=120.0,
                )
                if not trigger.get("ok"):
                    raise RuntimeError(f"目标 token 触发失败：{trigger}")
                long_thread = threading.Thread(target=long_worker, args=(trigger,))
                long_thread.start()
                target_thread.join(timeout=float(args.request_timeout))
                long_thread.join(timeout=float(args.request_timeout))
                if target_thread.is_alive() or long_thread.is_alive():
                    raise RuntimeError("并发场景请求线程超时")
                if "target" not in results or "long" not in results:
                    raise RuntimeError(f"并发场景请求未完成：{sorted(results)}")
                target_row = results["target"]
                long_row = results["long"]
                _require_measurement_ok(target_row, "concurrent target")
                _require_measurement_ok(long_row, "concurrent long")
                rows.append(target_row)
                rows.append(long_row)
                target_times = [
                    event["t_ms"] for event in target_row.get("chunks", [])
                    if event.get("kind") == "chunk" and event.get("finish_reason") is None
                ]
                long_c0_rel = (long_row["c0_perf"] - target_row["c0_perf"]) * 1000.0
                long_end_rel = (
                    long_row["c0_perf"] + (long_row.get("e2e_ms") or 0.0) / 1000.0
                    - target_row["c0_perf"]) * 1000.0
                gaps = []
                for a, b in zip(target_times, target_times[1:]):
                    gaps.append({
                        "start_ms": a, "end_ms": b, "gap_ms": b - a,
                        "overlaps_long": a <= long_end_rel and b >= long_c0_rel,
                    })
                overlaps = [g["gap_ms"] for g in gaps if g["overlaps_long"]]
                scenario_entry.update({
                    "target_row": target_row, "long_row": long_row,
                    "trigger": trigger, "target_gaps": gaps,
                    "long_c0_rel_ms": long_c0_rel,
                    "long_window_end_rel_ms": long_end_rel,
                    "max_gap_in_long_window_ms": max(overlaps) if overlaps else None,
                })
            else:
                raise ValueError(f"未知 scenario：{scenario}")
            measurements[scenario] = scenario_entry
    except BaseException as exc:
        record["errors"].append(f"{type(exc).__name__}: {exc}")
        record["status"] = "failed"
    finally:
        for sig in old_handlers:
            try:
                signal.signal(sig, signal.SIG_IGN)
            except Exception:
                pass
        try:
            try:
                stop_monitor.set()
            except Exception as exc:
                record["errors"].append(
                    f"monitor_stop: {type(exc).__name__}: {exc}")
            # Always terminate our server process group before joining the
            # monitor thread.  A monitor start/join failure must never skip
            # GPU/process cleanup.
            if proc is not None and pgid is not None:
                try:
                    cleanup = _cleanup_process_and_gpu(
                        proc, pgid, args.gpu, run_baseline_used)
                except BaseException as exc:
                    cleanup = {
                        "released": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    record["errors"].append(
                        f"cleanup: {type(exc).__name__}: {exc}")
            record["cleanup"] = cleanup
            if monitor is not None and monitor_started:
                try:
                    monitor.join(timeout=5.0)
                except BaseException as exc:
                    record["errors"].append(
                        f"monitor_join: {type(exc).__name__}: {exc}")
                else:
                    if monitor.is_alive():
                        record["errors"].append(
                            "monitor_join: 监控线程 5 秒后仍在运行")
            if log_handle is not None:
                try:
                    log_handle.close()
                except Exception:
                    pass
            record["gpu_summary"] = _gpu_summary(run_dir)
            record["log_facts"] = _server_log_facts(run_dir)
            # Parse scheduler events after the server has stopped; this avoids
            # reading a partially flushed tail while also keeping measured
            # request timestamps and server events in separate clocks.
            scheduler_jsonl = _read_jsonl(run_dir / "scheduler.jsonl")
            events = scheduler_jsonl["items"]
            record["scheduler_jsonl"] = {
                "missing": scheduler_jsonl.get("missing"),
                "bad_lines": scheduler_jsonl.get("bad_lines"),
                "bad_detail": (scheduler_jsonl.get("bad_detail") or [])[:5],
            }
            for scenario, scenario_entry in measurements.items():
                role_rows = {
                    "long": scenario_entry.get("long_row"),
                    "target": scenario_entry.get("target_row"),
                }
                for role, row in role_rows.items():
                    if row is None:
                        continue
                    uid = row.get("uid")
                    stats = (parse_scheduler_events(events, int(uid))
                             if isinstance(uid, int) else {})
                    row["stats"] = stats
                    scenario_entry.setdefault(role, {})
                    scenario_entry[role] = dict(row)
                    scenario_entry[role]["metrics"] = _request_summary(
                        row, stats, int(budget))
                    record["errors"].extend(_validate_measurement_evidence(
                        row, stats, mode, int(budget), role,
                        fixed_chunks=(scheduler_policy != "slack_stealing")))
                if scenario == "concurrent_stream":
                    target_metrics = scenario_entry.get("target", {}).get("metrics")
                    long_metrics = scenario_entry.get("long", {}).get("metrics")
                    if target_metrics and long_metrics:
                        target_row = scenario_entry["target_row"]
                        long_row = scenario_entry["long_row"]
                        target_metrics["max_gap_in_long_window_ms"] = (
                            scenario_entry.get("max_gap_in_long_window_ms"))
                        target_metrics["long_c0_rel_ms"] = scenario_entry.get("long_c0_rel_ms")
                        target_metrics["long_window_end_rel_ms"] = (
                            scenario_entry.get("long_window_end_rel_ms"))
                        total_tokens = (
                            int(long_metrics.get("output_tokens") or 0)
                            + int(target_metrics.get("output_tokens") or 0))
                        wall_ms = max(
                            float(target_row.get("e2e_ms") or 0.0),
                            float(long_row.get("c0_perf") - target_row["c0_perf"]) * 1000.0
                            + float(long_row.get("e2e_ms") or 0.0))
                        target_metrics["aggregate_output_tps"] = (
                            total_tokens / (wall_ms / 1000.0) if wall_ms > 0 else None)
                        target_metrics["aggregate_output_tokens"] = total_tokens
                record["measurements"] = {
                    name: {
                        role: value for role, value in entry.items()
                        if role in ("long", "target", "trigger",
                                    "long_c0_rel_ms", "long_window_end_rel_ms",
                                    "max_gap_in_long_window_ms",
                                    "target_gaps")
                    }
                    for name, entry in measurements.items()
                }
            # rows.jsonl is a compact raw request log; per-role token IDs and
            # probe-derived stats are also in run.json.
            try:
                with (run_dir / "rows.jsonl").open("w", encoding="utf-8") as handle:
                    for row in rows:
                        handle.write(json.dumps(row, ensure_ascii=False,
                                                separators=(",", ":")) + "\n")
            except Exception as exc:
                record["errors"].append(f"rows_write: {type(exc).__name__}: {exc}")
            if record["status"] == "started":
                record["status"] = "done" if not record["errors"] else "done_with_errors"
            record["finished_unix"] = time.time()
            _write_json(run_dir / "run.json", record)
        except BaseException as cleanup_exc:
            record.setdefault("errors", []).append(
                f"cleanup: {type(cleanup_exc).__name__}: {cleanup_exc}")
            record["status"] = "failed"
            record["finished_unix"] = time.time()
            try:
                _write_json(run_dir / "run.json", record)
            except Exception:
                pass
        finally:
            for sig, handler in old_handlers.items():
                try:
                    signal.signal(sig, handler)
                except Exception:
                    pass
    is_ok = record["status"] == "done" and not record["errors"]
    if is_ok and record.get("cleanup") and not record["cleanup"].get("released"):
        record["status"] = "failed_cleanup"
        record["errors"].append("GPU/进程清理未确认释放")
        _write_json(run_dir / "run.json", record)
        is_ok = False
    record["_ok"] = is_ok
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--gpu", required=True, help="nvidia-smi GPU UUID")
        p.add_argument("--model", required=True, help="本地模型快照目录")
        p.add_argument("--out", required=True, help="实验根目录")
        p.add_argument("--repo-root", default=str(REPO_ROOT))
        p.add_argument("--minisgl-root", default=None)
        p.add_argument("--server-script", default=None)
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--port", type=int, default=1919)
        p.add_argument("--modes", default=",".join(MODES))
        p.add_argument("--budgets", default=",".join(str(b) for b in BUDGETS))
        p.add_argument("--repeat", type=int, default=3)
        p.add_argument("--long-tokens", type=int, default=3000)
        p.add_argument("--num-pages", type=int, default=SERVER_CONFIG_3060["num_pages"])
        p.add_argument("--max-seq-len", type=int, default=SERVER_CONFIG_3060["max_seq_len_override"])
        p.add_argument("--max-running-requests", type=int, default=SERVER_CONFIG_3060["max_running_requests"])
        p.add_argument("--startup-timeout", type=float, default=300.0)
        p.add_argument("--request-timeout", type=float, default=900.0)
        p.add_argument("--keep-going", action="store_true")
        p.add_argument("--only-first", action="store_true",
                       help="只执行计划中的第一项（用于快速 pilot）")
        p.add_argument("--resume", action="store_true",
                       help="继续同一 phase：跳过已有 done run，重跑失败/缺失项")

    for phase in ("capacity", "correctness", "performance"):
        p = sub.add_parser(phase)
        add_common(p)
    p_analyze = sub.add_parser("analyze")
    p_analyze.add_argument("--in", dest="input", required=True)

    args = parser.parse_args(argv)
    if args.phase == "analyze":
        return analyze(Path(args.input).resolve())

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    phase_dir = out / args.phase
    resume = bool(getattr(args, "resume", False))
    if phase_dir.exists() and any(phase_dir.iterdir()):
        if not resume:
            raise SystemExit(f"phase 目录已存在且非空，拒绝覆盖：{phase_dir}")
    phase_dir.mkdir(parents=True, exist_ok=True)
    _check_provenance(args, out)

    modes = tuple(part.strip() for part in args.modes.split(",") if part.strip())
    budgets = tuple(int(part.strip()) for part in args.budgets.split(",") if part.strip())
    if any(mode not in MODES for mode in modes):
        raise SystemExit(f"未知 mode：{modes}")
    if any(budget <= 0 for budget in budgets):
        raise SystemExit("budget 必须为正整数")

    ctx = ExperimentContext(args)
    ctx.load()
    # Record prompt/configuration facts once per phase.
    _write_json(phase_dir / "prompt_spec.json", {
        "long_tokens": args.long_tokens,
        "mode": modes,
        "budgets": budgets,
        "prompts": {
            name: prompt_public_spec(prompt)
            for name, prompt in ctx.prompts.items() if isinstance(prompt, dict)
        },
        "server_config": ctx.config,
    })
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
        plan = build_phase_plan(
            args.phase, modes, budgets, int(args.repeat), SCENARIOS)
        if args.only_first:
            plan = plan[:1]
        plan_payload = {
            "phase": args.phase,
            "profile": PROFILE_NAME,
            "config": ctx.config,
            "items": plan,
            "policy": {
                "warmup": "每个 server 先发 short+long 两个不计入测量的请求",
                "prefix_cache": "每个 measured prompt 的首 token 互异，并检查 match.matched==0",
                "interleaving": "性能阶段每轮按固定旋转顺序交错所有 mode/budget；"
                                "每轮重复独立启动 server；场景顺序交替",
                "scheduler": "scripts/v02_probe.py 记录 p1_skip/p1_skip_head 与 token ID",
            },
        }
        _write_json(existing_plan, plan_payload)
    # Baseline GPU state and idle check.
    gpu_before = v04.nvidia_gpu_row(args.gpu)
    apps_before = nvidia_compute_apps_3060(args.gpu)
    _write_json(phase_dir / "gpu_start.json", {
        "gpu": gpu_before, "apps": apps_before,
        "telemetry": gpu_telemetry(args.gpu), "t_unix": time.time(),
    })
    if apps_before:
        raise SystemExit(f"目标卡启动前已有计算进程，拒绝实验：{apps_before}")
    baseline_used = int(gpu_before.get("used_mib") or 0)
    results: list[dict[str, Any]] = []
    executed: list[dict[str, Any]] = []
    to_run: list[dict[str, Any]] = []
    for item in plan:
        if not resume:
            to_run.append(item)
            continue
        run_name = run_dir_name(item)
        run_json = phase_dir / run_name / "run.json"
        if run_json.exists():
            try:
                prior = json.loads(run_json.read_text(encoding="utf-8"))
            except Exception:
                prior = {}
            if prior.get("status") == "done" and not prior.get("errors"):
                continue
            # Preserve failed/incomplete evidence before re-running this item.
            old_dir = phase_dir / run_name
            target_dir = phase_dir / f"{run_name}.failed-{int(time.time())}"
            if old_dir.exists() and not target_dir.exists():
                old_dir.rename(target_dir)
        to_run.append(item)
    for item in to_run:
        result = run_item(item, ctx, phase_dir, baseline_used)
        executed.append(item)
        results.append(result)
        print(json.dumps({
            "run": result["run_name"], "status": result["status"],
            "errors": result.get("errors", [])[:3],
        }, ensure_ascii=False), flush=True)
        if not should_continue_after_failure(result, bool(args.keep_going)):
            break
    statuses: dict[str, str] = {}
    for item in plan:
        run_name = run_dir_name(item)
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
    _write_json(phase_dir / "phase.json", phase_payload)
    if args.phase == "correctness" and phase_payload["all_ok"]:
        correctness = correctness_summary(phase_dir, budgets, modes)
        _write_json(phase_dir / "correctness.json", correctness)
        if not correctness.get("ok"):
            print("TOKEN_ID_CORRECTNESS_FAILED", flush=True)
            return 2
        print("TOKEN_ID_CORRECTNESS_OK", flush=True)
    elif args.phase == "capacity":
        cap = capacity_summary(phase_dir)
        _write_json(phase_dir / "capacity.json", cap)
        print(json.dumps(cap, ensure_ascii=False), flush=True)
        if not cap.get("ok"):
            return 2
    phase_payload["all_ok"] = phase_payload["all_ok"]
    return 0 if phase_payload["all_ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
