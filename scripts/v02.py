"""AgentServe V0.2 基线实验驱动。

职责：在获授权的单张 GPU 上按固定参数启动探针版 Mini-SGLang 服务，运行固定
负载（多轮对话、并发、缓存压力），收集客户端原始记录、调度器探针事件和整卡
显存/利用率采样，然后调用 v02_analyze 生成 summary.json / summary.md。

用法（在实验机仓库根目录，venv 已就绪）：
    python scripts/v02.py run --gpu GPU-xxxx --out results/v02-server-<时间>-<后缀>
    python scripts/v02.py analyze --out <同一目录>   # 纯标准库，可在本地重算
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v01  # noqa: E402
from v02_analyze import analyze  # noqa: E402

ROOT = v01.ROOT
MAX_SEQ_LEN_OVERRIDE = 2560
PREFILL_BUDGET = 2048
MAX_RUNNING = 8
WARMUP = {"requests": 2, "context_tokens": 256, "max_tokens": 8, "seed": 900}


def _multiturn(seed: int) -> dict:
    return {"name": "S1-multiturn", "kind": "multiturn", "context_tokens": 1024,
            "turns": 5, "turn_tokens": 160, "max_tokens": 64, "seed": seed}


def _concurrent(seed: int, concurrency: int) -> dict:
    return {"name": f"S2-c{concurrency}", "kind": "concurrent", "context_tokens": 1024,
            "requests": 16, "concurrency": concurrency, "max_tokens": 64, "seed": seed}


def _arrivals(seed: int) -> dict:
    # 开环：每 250 ms 到达一个 1024 token 短请求，同时 4 个长输出请求在解码。
    # 用于检验持续 prefill 到达是否让正在 decode 的请求被持续推迟（上游 #195/#197）。
    return {"name": "S4-arrivals", "kind": "openloop", "arrivals": 20,
            "interval_s": 0.25, "short_input": 1024, "short_output": 16,
            "background": 4, "background_input": 64, "background_output": 512,
            "seed": seed}


BASE_SCENARIOS = [
    _multiturn(101),
    _concurrent(202, 1),
    _concurrent(203, 2),
    _concurrent(204, 4),
    _concurrent(205, 8),
    _arrivals(304),
]

# 同一个 1024 token prompt 连续出现 3 次、串行发送，页池足够大（16384 页）让整段
# 前缀留在缓存里。radix 档位的第 2、3 次应当整段命中，naive 档位每次都要重算；
# 两档的内部输出哈希是否稳定，是区分"缓存复用语义错误"与"kernel 数值抖动"的
# 关键对照（贪心解码下同一 prompt 若缓存正确，第 2、3 次应与第 1 次同文）。
REUSE_SCENARIOS = [
    {"name": "S3-reuse", "kind": "reuse", "contexts": 8, "context_tokens": 1024,
     "repeats": 3, "max_tokens": 64, "seed": 303},
]

PROFILES = {
    "radix": {"cache_type": "radix", "num_pages": 16384,
              "scenarios": BASE_SCENARIOS},
    "naive": {"cache_type": "naive", "num_pages": 16384,
              "scenarios": BASE_SCENARIOS},
    "reuse-radix": {"cache_type": "radix", "num_pages": 16384,
                    "scenarios": REUSE_SCENARIOS},
    "reuse-naive": {"cache_type": "naive", "num_pages": 16384,
                    "scenarios": REUSE_SCENARIOS},
    # 关闭 overlap 调度（MINISGL_DISABLE_OVERLAP_SCHEDULING=1）的对照档位：
    # 若关闭后 S4 的 decode 间隔与尾延迟明显改善，说明 overlap 掩盖/放大了调度饥饿。
    "radix-ns": {"cache_type": "radix", "num_pages": 16384,
                 "env": {"MINISGL_DISABLE_OVERLAP_SCHEDULING": "1"},
                 "scenarios": BASE_SCENARIOS},
    "pressure": {"cache_type": "radix", "num_pages": 2048,
                 "scenarios": [{"name": "S3-reuse", "kind": "reuse", "contexts": 8,
                                "context_tokens": 1024, "repeats": 3, "max_tokens": 64,
                                "seed": 303}]},
    # V0.3 候选改进档位（运行期注册，不改 third_party/mini-sglang）：
    # radix-set 增量维护可淘汰叶子集合但仍重建堆；radix-heap 再加持久化惰性堆。
    # 场景与 radix / pressure 完全一致，才能把差异归因到缓存实现本身。
    "radix-set": {"cache_type": "radix-set", "num_pages": 16384,
                  "scenarios": BASE_SCENARIOS},
    "radix-heap": {"cache_type": "radix-heap", "num_pages": 16384,
                   "scenarios": BASE_SCENARIOS},
    "pressure-set": {"cache_type": "radix-set", "num_pages": 2048,
                     "scenarios": [{"name": "S3-reuse", "kind": "reuse", "contexts": 8,
                                    "context_tokens": 1024, "repeats": 3,
                                    "max_tokens": 64, "seed": 303}]},
    "pressure-heap": {"cache_type": "radix-heap", "num_pages": 2048,
                      "scenarios": [{"name": "S3-reuse", "kind": "reuse", "contexts": 8,
                                     "context_tokens": 1024, "repeats": 3,
                                     "max_tokens": 64, "seed": 303}]},
}


def command(model: str, profile: dict) -> list[str]:
    return [sys.executable, "-m", "v02_server", "--model", model, "--dtype", "bfloat16",
            "--tp-size", "1", "--attn", "fi", "--page-size", "1",
            "--num-pages", str(profile["num_pages"]),
            "--max-seq-len-override", str(MAX_SEQ_LEN_OVERRIDE),
            "--max-prefill-length", str(PREFILL_BUDGET),
            "--max-running-requests", str(MAX_RUNNING),
            "--cuda-graph-max-bs", "0", "--cache-type", profile["cache_type"],
            "--host", v01.HOST, "--port", str(v01.PORT)]


def versions() -> dict:
    script = (
        "import json, platform, sys; "
        "import torch, transformers; "
        "print(json.dumps({'python': sys.version.split()[0], "
        "'platform': platform.platform(), 'torch': torch.__version__, "
        "'transformers': transformers.__version__, "
        "'torch_cuda': torch.version.cuda}))"
    )
    return json.loads(v01.check_output([str(v01.VENV / "bin" / "python"), "-c", script]))


def wait_ready(proc, monitor, ready_path: Path, model: str, timeout: float = 900.0) -> float:
    start = time.monotonic()
    deadline = start + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None or monitor.poll() is not None:
            raise RuntimeError("服务或显存采样提前退出，请检查 server.log")
        if ready_path.exists():
            try:
                info = v01.request("/v1/models")
            except (ConnectionError, TimeoutError, socket.timeout, OSError):
                time.sleep(1)
                continue
            ids = [entry["id"] for entry in info["data"]]
            if ids != [model]:
                raise RuntimeError(f"服务模型路径不匹配 {info}")
            return time.monotonic() - start
        time.sleep(0.5)
    raise TimeoutError("启动超过 900 秒，请检查 server.log")


def preflight_with_retry(uuid: str, attempts: int = 6, delay: float = 10.0) -> dict:
    """共享服务器上显卡可能被他人短时占用，空闲检查失败时重试一段时间再放弃。"""
    last: Exception | None = None
    for index in range(attempts):
        try:
            return v01.preflight(uuid)
        except RuntimeError as exc:
            last = exc
            print(f"[v02] 显卡空闲检查未通过（第 {index + 1}/{attempts} 次）：{exc}", flush=True)
            if index + 1 < attempts:
                time.sleep(delay)
    assert last is not None
    raise last


def run_bench(sdir: Path, spec: dict, env: dict, timeout: float = 1800.0) -> int:
    sdir.mkdir(parents=True, exist_ok=True)
    v01.write_json(sdir / "spec.json", spec)
    with (sdir / "bench.log").open("x") as log:
        completed = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "v02_bench.py"),
             "--spec", str(sdir / "spec.json")],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    return completed.returncode


def run_profile(out: Path, name: str, profile: dict, model: str, uuid: str,
                base: dict) -> dict:
    pdir = out / "profiles" / name
    pdir.mkdir(parents=True, exist_ok=False)
    env = dict(base)
    env["AGENTSERVE_V02_PROBE"] = str(pdir / "scheduler.jsonl")
    env["AGENTSERVE_V02_READY"] = str(pdir / "scheduler.ready")
    env.update(profile.get("env") or {})
    cmd = command(model, profile)
    info: dict = {
        "profile": name,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {"cache_type": profile["cache_type"], "num_pages": profile["num_pages"],
                   "max_seq_len_override": MAX_SEQ_LEN_OVERRIDE,
                   "max_prefill_length": PREFILL_BUDGET,
                   "max_running_requests": MAX_RUNNING,
                   "env": profile.get("env") or {},
                   "scenarios": [scenario["name"] for scenario in profile["scenarios"]]},
        "command": cmd,
        "scenarios": {},
        "bench_ok": True,
    }
    gpu = preflight_with_retry(uuid)
    info["gpu_before"] = gpu
    info["apps_before"] = v01.compute_apps(uuid)
    # 上一个 profile 服务退出后，监听端口上仍可能残留 TIME_WAIT 连接；不设
    # SO_REUSEADDR 时 bind 会直接报 EADDRINUSE，让后续 profile 全部失败。这里
    # 还留出最多 10 秒重试窗口，避免服务进程刚退出、端口尚未回收的竞态。
    for port in (v01.PORT, v01.PORT + 1):
        deadline = time.monotonic() + 10.0
        while True:
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    sock.bind((v01.HOST, port))
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.5)
    print(f"[v02] profile {name} 启动：{gpu}", flush=True)
    monitor = proc = None
    old_handlers = {sig: signal.signal(sig, v01._raise_on_signal)
                    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    error = None
    try:
        with (pdir / "gpu.csv").open("x") as csv, (pdir / "server.log").open("x") as server:
            monitor = subprocess.Popen(
                ["stdbuf", "-oL", "nvidia-smi", "-i", uuid,
                 "--query-gpu=timestamp,memory.total,memory.used,memory.free,utilization.gpu",
                 "--format=csv,noheader,nounits", "-lms", "250"],
                stdout=csv, stderr=subprocess.STDOUT, env=env)
            proc = subprocess.Popen(cmd, stdout=server, stderr=subprocess.STDOUT,
                                    start_new_session=True, env=env)
            ready_s = wait_ready(proc, monitor, pdir / "scheduler.ready", model)
            info["ready_s"] = round(ready_s, 3)
            print(f"[v02] profile {name} ready in {ready_s:.1f}s", flush=True)
            for scenario in profile["scenarios"]:
                started = time.perf_counter()
                spec = {
                    "host": v01.HOST, "port": v01.PORT, "model": model,
                    "tokenizer": model, "out": str(pdir / "scenarios" / scenario["name"]),
                    "timeout_s": 300, "seed": scenario["seed"],
                    "scenario": dict(scenario), "warmup": dict(WARMUP),
                }
                code = run_bench(pdir / "scenarios" / scenario["name"], spec, env)
                elapsed = time.perf_counter() - started
                bench_json = pdir / "scenarios" / scenario["name"] / "bench.json"
                bench = json.loads(bench_json.read_text(encoding="utf-8")) if bench_json.exists() else {}
                info["scenarios"][scenario["name"]] = {
                    "returncode": code, "elapsed_s": round(elapsed, 3),
                    "requests": bench.get("requests"), "errors": bench.get("errors"),
                }
                if code != 0:
                    info["bench_ok"] = False
                print(f"[v02] {name}/{scenario['name']} rc={code} wall={elapsed:.1f}s", flush=True)
                if proc.poll() is not None or monitor.poll() is not None:
                    raise RuntimeError("服务在场景执行期间退出，请检查 server.log")
    except BaseException as exc:  # 保留原始异常，同时确保资源清理与记录落盘
        error = exc
    finally:
        for sig in old_handlers:
            signal.signal(sig, signal.SIG_IGN)
        killed = True
        if proc is not None:
            killed = v01.stop_group(proc)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                killed = False
        if monitor is not None:
            monitor.terminate()
            try:
                monitor.wait(timeout=10)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait(timeout=10)
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        time.sleep(2)
        after = v01.check_gpu(uuid)
        apps_after = v01.compute_apps(uuid)
        new_pids = {app["pid"] for app in apps_after} - {app["pid"] for app in info["apps_before"]}
        released = killed and not new_pids and after["used_mib"] <= info["gpu_before"]["used_mib"] + 512
        info["cleanup"] = {
            "before_used_mib": info["gpu_before"]["used_mib"],
            "after_used_mib": after["used_mib"],
            "apps_after": apps_after, "new_pids": sorted(new_pids),
            "process_group_stopped": killed, "released": released,
        }
        info["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        info["error"] = None if error is None else f"{type(error).__name__}: {error}"
        v01.write_json(pdir / "profile.json", info)
        print(f"[v02] cleanup {name}: {info['cleanup']}", flush=True)
        if not released:
            raise RuntimeError(f"档位 {name} 未能确认资源释放，请核对 profile.json") from error
    if error is not None:
        raise error
    return info


def run(out: Path, uuid: str, profile_names: list[str], trace: bool = False) -> int:
    out.mkdir(parents=True, exist_ok=True)
    v01.verify_source(ROOT / "third_party" / "mini-sglang")
    commit = v01.verify_commit()
    gpu = preflight_with_retry(uuid)
    env = v01.base_env(uuid)
    # prepare 会加载 FlashInfer 算子并建立真实 CUDA 上下文，必须放在短暂子进程里完成；
    # 否则本进程残留显存会被调度器的空闲检查判定为"显卡被占用"。
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "v01.py"), "prepare",
         "--gpu", uuid, "--out", str(out)],
        cwd=ROOT, env=env, check=True)
    model = v01.prepared_model(out, uuid)
    run_info = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "commit": commit,
        "gpu_uuid": uuid,
        "gpu": gpu,
        "apps_before": v01.compute_apps(uuid),
        "host": socket.gethostname(),
        "model": model,
        "versions": versions(),
        "profiles": profile_names,
        "warmup": WARMUP,
        "status": "running",
    }
    v01.write_json(out / "run.json", run_info)
    env = v01.base_env(uuid)
    env["PYTHONPATH"] = str(ROOT / "scripts")
    failures = []
    for name in profile_names:
        profile = PROFILES[name]
        try:
            run_profile(out, name, profile, model, uuid, env)
        except BaseException as exc:  # 单个档位失败不阻塞其余档位，汇总后统一退出
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
            print(f"[v02] profile {name} 失败：{exc}", flush=True)
            continue
    run_info["status"] = "done" if not failures else "failed"
    run_info["failures"] = failures
    run_info["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    v01.write_json(out / "run.json", run_info)
    if trace:
        # Trace 适配只需要 tokenizer，与 GPU 档位无关；默认不放进基线运行，
        # 避免让 GPU 实验被一次数分钟的 CPU/网络操作拖长。用 `trace` 阶段单独跑，
        # 或由 main() 在 GPU 档位之前先执行；这里只负责在 run.json 里记录状态。
        trace_dir = out / "trace"
        if (trace_dir / "trace.json").exists():
            run_info["trace"] = "done"
        else:
            trace_dir.mkdir(parents=True, exist_ok=True)
            try:
                with (trace_dir / "trace.log").open("x") as log:
                    subprocess.run(
                        [sys.executable, str(ROOT / "scripts" / "v02.py"), "trace",
                         "--out", str(trace_dir), "--model", model],
                        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                        timeout=1800, check=True)
                run_info["trace"] = "done"
            except BaseException as exc:  # Trace 适配不阻塞基线；失败原因保留在 trace/error.txt
                (trace_dir / "error.txt").write_text(f"{type(exc).__name__}: {exc}\n",
                                                     encoding="utf-8")
                run_info["trace"] = "failed"
                print(f"[v02] Trace 适配失败（不影响主流程）：{exc}", flush=True)
    else:
        run_info["trace"] = "skipped"
    v01.write_json(out / "run.json", run_info)
    try:
        summary = analyze(out)
        (out / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        from v02_analyze import render_markdown
        (out / "summary.md").write_text(render_markdown(summary), encoding="utf-8")
        print("[v02] summary 已生成", flush=True)
    except BaseException as exc:
        failures.append(f"analyze: {type(exc).__name__}: {exc}")
        print(f"[v02] 分析失败：{exc}", flush=True)
    if failures:
        return 1
    return 0


def find_model_dir() -> Path:
    """在个人离线缓存里定位 Qwen3-0.6B 快照（Trace 阶段只需要 tokenizer）。"""
    bases = []
    if os.environ.get("HF_HOME"):
        bases.append(Path(os.environ["HF_HOME"]))
    bases += [Path.home() / ".cache" / "agentserve" / "hf-verified-c1899de2",
              Path.home() / ".cache" / "agentserve" / "hf"]
    for base in bases:
        snapshots = base / "hub" / "models--Qwen--Qwen3-0.6B" / "snapshots"
        if snapshots.is_dir():
            for candidate in sorted(snapshots.iterdir()):
                if (candidate / "config.json").exists():
                    return candidate
    raise SystemExit("找不到本地模型目录；请用 --model 指定，或按 V0.1 说明准备离线缓存")


def trace_stage(out: Path, model: Path | None, sample: int, scale: float) -> int:
    import v02_trace

    out.mkdir(parents=True, exist_ok=True)
    tokenizer = str(model) if model else str(find_model_dir())
    return v02_trace.main(["--out", str(out), "--tokenizer", tokenizer,
                           "--sample", str(sample), "--scale", str(scale), "--plan"])


def default_out() -> Path:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return ROOT / "results" / f"v02-server-{stamp}-{secrets.token_hex(4)}"


def main() -> int:
    parser = argparse.ArgumentParser(description="AgentServe V0.2 基线实验")
    parser.add_argument("stage", choices=("run", "analyze", "trace"))
    parser.add_argument("--gpu", help="已获授权的 GPU UUID，例如 GPU-...")
    parser.add_argument("--out", help="结果目录；默认 results/v02-server-<UTC 时间>-<后缀>")
    parser.add_argument("--profiles", default=",".join(PROFILES),
                        help="逗号分隔的档位，默认全部")
    parser.add_argument("--trace", action="store_true",
                        help="基线跑完后顺带执行 Trace 适配（默认只在 trace 阶段运行）")
    parser.add_argument("--model", help="Trace 阶段使用的模型目录（默认从离线缓存查找）")
    parser.add_argument("--sample", type=int, default=200, help="Trace 抽样请求数")
    parser.add_argument("--scale", type=float, default=0.1, help="Trace 到达时间轴缩放系数")
    args = parser.parse_args()
    os.umask(0o077)
    os.chdir(ROOT)
    out = Path(args.out) if args.out else default_out()
    if args.stage == "analyze":
        summary = analyze(out)
        (out / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        from v02_analyze import render_markdown
        (out / "summary.md").write_text(render_markdown(summary), encoding="utf-8")
        print("[v02] 重新分析完成", flush=True)
        return 0
    profile_names: list[str] = []
    if args.stage == "run":
        if not args.gpu or not v01.UUID_RE.fullmatch(args.gpu):
            raise SystemExit("--gpu 必须是 nvidia-smi 显示的 GPU UUID")
        profile_names = [item.strip() for item in args.profiles.split(",") if item.strip()]
        unknown = set(profile_names) - set(PROFILES)
        if unknown:
            raise SystemExit(f"未知档位：{sorted(unknown)}")
    py = v01.venv_python()
    if not py.exists():
        raise SystemExit("缺少 .venv-v01；先按 V0.1 说明准备环境")
    env = v01.base_env(args.gpu if args.stage == "run" else None)
    if Path(sys.prefix).resolve() != v01.VENV.resolve():
        if Path(sys.executable).absolute() == py.absolute():
            raise SystemExit("虚拟环境解释器未正确加载，请检查 pyvenv.cfg")
        argv = [str(py), str(Path(__file__).resolve()), args.stage, "--out", str(out)]
        if args.stage == "run":
            argv += ["--gpu", args.gpu, "--profiles", ",".join(profile_names)]
            if args.trace:
                argv.append("--trace")
        else:
            argv += ["--sample", str(args.sample), "--scale", str(args.scale)]
            if args.model:
                argv += ["--model", args.model]
        os.execve(str(py), argv, env)
    v01.require_python312(sys.implementation.name, sys.version_info)
    for key in ("PYTHONPATH", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"):
        os.environ.pop(key, None)
    os.environ.update(env)
    if args.stage == "trace":
        model = Path(args.model) if args.model else None
        return trace_stage(out, model, args.sample, args.scale)
    if args.trace:
        # Trace 适配只依赖 tokenizer 与网络，不占用 GPU；放在 GPU 档位之前先跑，
        # 这样即使显卡被他人占用导致基线失败，trace 的 CPU 结果也不会白跑。
        trace_dir = out / "trace"
        try:
            trace_stage(trace_dir, Path(args.model) if args.model else None,
                        args.sample, args.scale)
            print("[v02] Trace 适配完成", flush=True)
        except BaseException as exc:
            trace_dir.mkdir(parents=True, exist_ok=True)
            (trace_dir / "error.txt").write_text(f"{type(exc).__name__}: {exc}\n",
                                                 encoding="utf-8")
            print(f"[v02] Trace 适配失败（不影响主流程）：{exc}", flush=True)
    return run(out, args.gpu, profile_names, trace=args.trace)


if __name__ == "__main__":
    sys.exit(main())


if __name__ == "__main__":
    sys.exit(main())
