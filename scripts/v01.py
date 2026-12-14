"""AgentServe V0.1 单卡部署验证。面向共享 Ubuntu 服务器与个人 RTX 3060。"""
import argparse
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time

REPO = "Qwen/Qwen3-0.6B"
COMMIT = "9a91cfafe754aa85daee49998176275667eb58f2"
REV = "c1899de289a04d12100db370d81485cdf75e47ca"
WEIGHT_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
HOST, PORT = "127.0.0.1", 1919
PAGES = 2048
ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv-v01"
UUID_RE = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
# 与固定版 Mini-SGLang 同时期的组合；实测不兼容时先记录，再调整。
PINS = ("torch==2.9.0", "flashinfer-python==0.5.3", "sgl-kernel==0.3.17.post1",
        "transformers==4.57.3")


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def file_sha256(path):
    # hashlib.file_digest 需要 Python 3.11，服务器的系统解释器是 3.10。
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(*args, **kwargs):
    print("$", " ".join(map(str, args)), flush=True)
    return subprocess.run(args, check=True, **kwargs)


def check_output(*args, **kwargs):
    cmd = args[0] if len(args) == 1 and isinstance(args[0], (list, tuple)) else args
    return subprocess.check_output(cmd, text=True, **kwargs).strip()


def cuda_home():
    for candidate in (os.environ.get("AGENTSERVE_CUDA_HOME"), "/usr/local/cuda-12.4",
                      "/usr/local/cuda-12.6", "/usr/local/cuda"):
        if candidate and (Path(candidate) / "bin" / "nvcc").exists():
            return candidate
    raise RuntimeError("未找到 nvcc；请在个人环境中设置 AGENTSERVE_CUDA_HOME")


def base_env(uuid=None):
    """构建只影响当前进程树的个人环境，不修改任何系统文件。"""
    env = dict(os.environ)
    cache = Path.home() / ".cache" / "agentserve"
    cuda = cuda_home()
    paths = [str(ROOT / VENV / "bin"), str(Path(cuda) / "bin"),
             str(Path.home() / ".local" / "bin")]
    env["PATH"] = os.pathsep.join(paths + [env.get("PATH", "")])
    env.update(
        PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1",
        UV_PYTHON_DOWNLOADS="never", UV_CONCURRENT_DOWNLOADS="2",
        UV_HTTP_TIMEOUT=env.get("UV_HTTP_TIMEOUT", "180"),
        HF_HUB_DOWNLOAD_TIMEOUT=env.get("HF_HUB_DOWNLOAD_TIMEOUT", "180"),
        CUDA_HOME=cuda,
        HF_ENDPOINT=env.get("HF_ENDPOINT", "https://hf-mirror.com"),
        HF_HOME=env.get("HF_HOME", str(cache / "hf")),
        UV_CACHE_DIR=env.get("UV_CACHE_DIR", str(cache / "uv")),
        TVM_FFI_CACHE_DIR=env.get("TVM_FFI_CACHE_DIR", str(cache / "tvm-ffi")),
        FLASHINFER_WORKSPACE_BASE=env.get("FLASHINFER_WORKSPACE_BASE", str(cache / "flashinfer")),
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        MAX_JOBS=env.get("MAX_JOBS", "2"), GIT_TERMINAL_PROMPT="0",
    )
    if uuid:
        env["CUDA_VISIBLE_DEVICES"] = uuid
        env["NVIDIA_VISIBLE_DEVICES"] = uuid
    for name in ("PYTHONPATH", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"):
        env.pop(name, None)
    return env


def gpu_row(uuid, query="uuid,name,memory.total,memory.used,memory.free,driver_version,utilization.gpu"):
    out = check_output(["nvidia-smi", "-i", uuid, "--query-gpu=" + query,
                        "--format=csv,noheader,nounits"])
    return [item.strip() for item in out.splitlines()[0].split(",")]


def check_gpu(uuid):
    if not UUID_RE.fullmatch(uuid):
        raise ValueError("需要显式提供 nvidia-smi 中的 GPU UUID")
    uuid_seen, name, total, used, free, driver, utilization = gpu_row(uuid)
    if uuid_seen.lower() != uuid.lower():
        raise RuntimeError(f"GPU UUID 不匹配：{uuid_seen} != {uuid}")
    return {"uuid": uuid_seen, "name": name, "total_mib": int(total),
            "used_mib": int(used), "free_mib": int(free), "driver": driver,
            "utilization_pct": int(utilization)}


def preflight(uuid):
    # 实验机的同名命令输出进程列表。固定使用独立环境的 JSON 接口，不记录用户信息。
    cards = json.loads(check_output([str(VENV / "bin" / "gpustat"), "--json"]))["gpus"]
    card = next((c for c in cards if c["uuid"].lower() == uuid.lower()), None)
    if card is None:
        raise RuntimeError("gpustat 未找到指定显卡")
    gpu = check_gpu(uuid)
    print("GPU", gpu, flush=True)
    if gpu["free_mib"] < 8 * 1024:
        raise RuntimeError(f"显存不足：{gpu['free_mib']} MiB 空闲")
    # gpustat 也列出常驻的显示服务，用 nvidia-smi 的计算进程列表判断是否有其他任务。
    if card.get("utilization.gpu") != 0 or gpu["utilization_pct"] or compute_apps(uuid):
        raise RuntimeError("无法确认指定显卡空闲，请重新核对资源占用")
    return gpu


def compute_apps(uuid):
    out = check_output(["nvidia-smi", "-i", uuid,
                        "--query-compute-apps=pid,process_name,used_memory",
                        "--format=csv,noheader,nounits"])
    apps = []
    for line in out.splitlines():
        if line.strip():
            pid, name, used = [item.strip() for item in line.split(",", 2)]
            apps.append({"pid": int(pid), "name": name, "used_mib": int(used)})
    return apps


def verify_source(src):
    def git(*args):
        return check_output(["git", "-C", str(src), *args])

    print("Mini-SGLang", git("rev-parse", "HEAD"))
    git("fsck", "--full", "--strict")
    if git("rev-parse", "HEAD") != COMMIT or git("status", "--porcelain"):
        raise RuntimeError("上游版本或工作区与基线不符，保留现有文件并停止")


def verify_commit():
    head = check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    dirty = check_output(["git", "-C", str(ROOT), "status", "--porcelain"])
    if dirty:
        raise RuntimeError("工作区有未发布改动，服务器只运行已发布代码")
    return head


def kv_bytes(config):
    return 2 * config["num_hidden_layers"] * config["num_key_value_heads"] * config["head_dim"] * 2


def venv_python():
    return VENV / "bin" / "python"


def require_python312(implementation, version):
    if implementation != "cpython" or tuple(version[:2]) != (3, 12):
        raise RuntimeError("V0.1 推理需要 CPython 3.12，请检查解释器和 .venv-v01；不会自动降级或覆盖环境")


def ensure_venv(env):
    """只使用预先安装的 CPython 3.12。允许 uv 管理的解释器和系统解释器。"""
    probe = ("import json, sys; print(json.dumps([sys.implementation.name, "
             "list(sys.version_info[:3]), sys.prefix, sys.base_prefix]))")
    if not VENV.exists():
        target = env.get("AGENTSERVE_PYTHON") or "cpython@3.12"
        try:
            src = check_output("uv", "python", "find", "--no-project", "--system",
                               "--no-python-downloads", target, env=env)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError("未找到指定解释器，请先在个人目录安装 CPython 3.12，或设置 AGENTSERVE_PYTHON") from exc
        impl, version, _, _ = json.loads(check_output(src, "-I", "-c", probe, env=env))
        require_python312(impl, version)
        check("uv", "venv", "--no-python-downloads", "--python", src, str(VENV), env=env)
    py = str(venv_python())
    impl, version, prefix, base = json.loads(check_output(py, "-I", "-c", probe, env=env))
    require_python312(impl, version)
    if Path(prefix).resolve() != VENV.resolve() or Path(base).resolve() == VENV.resolve():
        raise RuntimeError("解释器未正确加载独立的 .venv-v01，停止安装")
    return py


def env_install(out, uuid):
    """建立独立 Python 环境并安装固定依赖，不触碰系统环境。"""
    if sys.platform != "linux":
        raise RuntimeError("共享服务器部署需要 Linux")
    env = base_env(uuid)
    gpu = check_gpu(uuid)
    print("GPU", gpu["name"], gpu["uuid"], "driver", gpu["driver"])
    for tool in ("uv", "git", "g++", "nvidia-smi", "nvcc"):
        if not shutil.which(tool, path=env["PATH"]):
            raise RuntimeError(f"缺少 {tool}，请核对 AGENTS.md 中的环境记录")
    if sys.version_info[:2] not in ((3, 10), (3, 11), (3, 12), (3, 13)):
        raise RuntimeError("需要 Python 3.10–3.13 的独立解释器")
    check("uv", "--version", env=env)
    check("nvidia-smi", "--version", env=env)
    py = ensure_venv(env)
    check("uv", "pip", "install", "--python", py, "-e", "third_party/mini-sglang", *PINS,
          "ninja", "gpustat==1.1.1", env=env)
    with (out / "dependencies.txt").open("w") as dep:
        subprocess.run(["uv", "pip", "freeze", "--python", py], stdout=dep, env=env, check=True)
    check("uv", "pip", "check", "--python", py, env=env)
    write_json(out / "env.json", {
        "measured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "commit": verify_commit(), "upstream": COMMIT, "upstream_source": "third_party/mini-sglang",
        "python": check_output([py, "--version"], env=env),
        "uv": check_output(["uv", "--version"], env=env),
        "cuda_home": env["CUDA_HOME"], "nvcc": check_output([env["CUDA_HOME"] + "/bin/nvcc", "--version"], env=env).splitlines()[-1],
        "gpu": gpu, "pins": list(PINS), "hf_endpoint": env["HF_ENDPOINT"],
        "caches": {"HF_HOME": env["HF_HOME"], "UV_CACHE_DIR": env["UV_CACHE_DIR"],
                   "TVM_FFI_CACHE_DIR": env["TVM_FFI_CACHE_DIR"],
                   "FLASHINFER_WORKSPACE_BASE": env["FLASHINFER_WORKSPACE_BASE"]},
    })
    print("environment ready", flush=True)


def visible_device(uuid):
    import torch

    if (os.environ.get("CUDA_VISIBLE_DEVICES") != uuid or not torch.cuda.is_available()
            or torch.cuda.device_count() != 1):
        raise RuntimeError("需要恰好一张可见的 CUDA GPU")
    props = torch.cuda.get_device_properties(0)
    actual = str(props.uuid).lower().removeprefix("gpu-")
    if actual != uuid.lower().removeprefix("gpu-"):
        raise RuntimeError("PyTorch 可见显卡与授权 UUID 不一致")
    if "4090" not in props.name and "3060" not in props.name:
        raise RuntimeError(f"未授权的设备型号 {props.name}")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前环境未报告 BF16 支持")
    return props


def smoke_ops(uuid):
    """用模型实际使用的算子完成一次真实 CUDA 计算，触发 JIT 编译。"""
    import torch
    props = visible_device(uuid)
    import flashinfer

    print("torch", torch.__version__, "cuda runtime", torch.version.cuda,
          "flashinfer", getattr(flashinfer, "__version__", "unknown"), flush=True)
    torch.manual_seed(42)
    x = torch.ones((16, 16), dtype=torch.bfloat16, device="cuda")
    if (x @ x).sum().item() != 4096:
        raise RuntimeError("BF16 矩阵乘法自检失败")
    dev = torch.device("cuda:0")
    config = json.loads((ROOT / "results/v01-host/qwen-config.json").read_text())
    a = torch.randn(32, config["hidden_size"], device=dev, dtype=torch.bfloat16)
    w = torch.randn(a.shape[-1], device=dev, dtype=torch.bfloat16)
    y = flashinfer.rmsnorm(a, w, 1e-6)
    expected = a.float() * torch.rsqrt(a.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()
    diff = (y.float() - expected).abs().max().item()
    print("flashinfer.rmsnorm max_abs_diff", diff, flush=True)
    if not math.isfinite(diff) or diff > 0.05:
        raise RuntimeError("FlashInfer rmsnorm 结果偏差过大")
    rms_diff = diff
    width = config["intermediate_size"]
    b = torch.randn(32, 2 * width, device=dev, dtype=torch.bfloat16)
    silu = flashinfer.silu_and_mul(b)
    ref = torch.nn.functional.silu(b[:, :width].float()) * b[:, width:].float()
    diff = (silu.float() - ref).abs().max().item()
    print("flashinfer.silu_and_mul max_abs_diff", diff, flush=True)
    if not math.isfinite(diff) or diff > 0.05:
        raise RuntimeError("FlashInfer silu_and_mul 结果偏差过大")
    return {"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "flashinfer": getattr(flashinfer, "__version__", "unknown"),
            "device_name": props.name, "rmsnorm_max_abs_diff": rms_diff,
            "silu_max_abs_diff": diff}


def prepare(out, uuid):
    gpu = preflight(uuid)
    ops = smoke_ops(uuid)
    from huggingface_hub import snapshot_download

    print(REPO, REV, flush=True)
    model = Path(snapshot_download(REPO, revision=REV, max_workers=2,
                                   allow_patterns=["*.json", "*.safetensors", "merges.txt"]))
    digest = file_sha256(model / "model.safetensors")
    print("model.safetensors SHA256", digest, flush=True)
    if digest != WEIGHT_SHA256 or len(list(model.glob("*.safetensors"))) != 1:
        raise ValueError("权重文件或校验和不符")
    config = json.loads((model / "config.json").read_text())
    baseline = json.loads((ROOT / "results/v01-host/qwen-config.json").read_text())
    if config != baseline:
        raise ValueError("模型配置与指定版本不符")
    per_token = kv_bytes(config)
    print("BF16 KV bytes/token", per_token, "KV bytes including dummy page",
          per_token * (PAGES + 1), flush=True)
    (out / "model-path.txt").write_text(str(model.resolve()) + "\n")
    write_json(out / "prepare.json", {
        "measured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "commit": verify_commit(), "model": REPO, "revision": REV,
        "model_path": str(model.resolve()), "weight_sha256": digest,
        "weight_bytes": (model / "model.safetensors").stat().st_size,
        "config": config, "kv_bytes_per_token": per_token,
        "pages": PAGES, "ops": ops, "gpu": gpu,
    })
    print("model ready", flush=True)


def command(model):
    return [sys.executable, "-m", "minisgl", "--model", model, "--dtype", "bfloat16",
            "--tp-size", "1", "--attn", "fi", "--page-size", "1", "--num-pages", str(PAGES),
            "--max-seq-len-override", "1024", "--max-prefill-length", "512",
            "--max-running-requests", "1", "--cuda-graph-max-bs", "0", "--cache-type", "radix",
            "--host", HOST, "--port", str(PORT)]


def request(path, payload=None):
    conn = http.client.HTTPConnection(HOST, PORT, timeout=3 if payload is None else 300)
    try:
        body = None if payload is None else json.dumps(payload).encode()
        conn.request("GET" if body is None else "POST", path, body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        raw = response.read().decode()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {raw[:2000]}")
        return json.loads(raw)
    finally:
        conn.close()


def smoke(model, log):
    # 每组先独立发送第一轮，再把真实回复带入追问。不同代号可检查串话。
    for case, code in enumerate(("731", "482", "965"), 1):
        history = []
        prompts = (
            f"Remember the code {code} for my next question. "
            "Reply with exactly two uppercase letters, without punctuation: OK\n/no_think",
            "What was the code? Reply with exactly three digits, without punctuation.\n/no_think",
        )
        for turn, prompt in enumerate(prompts, 1):
            history.append({"role": "user", "content": prompt})
            data = dict(model=model, messages=history, max_tokens=128, temperature=0,
                        top_k=1, top_p=1.0, stream=False)
            record = {"case": case, "turn": turn, "request": data, "start_unix": time.time()}
            try:
                response = request("/v1/chat/completions", data)
                record["response"] = response
                msg = response["choices"][0]["message"]
                text = msg["content"]
                expected = "OK" if turn == 1 else code
                answer = re.sub(r"^\s*<think>.*?</think>", "", text, flags=re.S).strip()
                print(f"case={case} turn={turn} answer={answer!r}")
                if msg["role"] != "assistant" or answer != expected:
                    raise ValueError(f"期望 {expected!r}，请复核原始回复")
            except Exception as exc:
                record["error"] = repr(exc)
                raise
            finally:
                record["end_unix"] = time.time()
                print(json.dumps(record, ensure_ascii=False), file=log, flush=True)
            history.append({"role": "assistant", "content": text})


def stop_group(proc, timeout=15.0):
    """只清理本次创建的服务进程组，返回是否在限时内退出。"""
    for sig, delay in ((signal.SIGTERM, timeout), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            proc.poll()
            return True
        deadline = time.monotonic() + delay
        while time.monotonic() < deadline:
            # 先回收已退出的组长，否则僵尸进程会让 killpg(0) 误判为仍在运行。
            proc.poll()
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                return True
            time.sleep(0.1)
    return False


def _raise_on_signal(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def prepared_model(out, uuid):
    record = json.loads((out / "prepare.json").read_text(encoding="utf-8"))
    model = (out / "model-path.txt").read_text().strip()
    if (record["commit"] != verify_commit() or record["gpu"]["uuid"].lower() != uuid.lower()
            or record["model_path"] != model or record["revision"] != REV
            or record["weight_sha256"] != WEIGHT_SHA256
            or file_sha256(Path(model) / "model.safetensors") != WEIGHT_SHA256):
        raise RuntimeError("prepare 记录与当前版本、显卡或权重不符")
    return model


def run(out, uuid):
    model = prepared_model(out, uuid)
    gpu = preflight(uuid)
    env = base_env(uuid)
    # 在短生命周期进程内验证，以免监控进程一直持有 CUDA 上下文。
    check(sys.executable, "-c", "import sys; from scripts.v01 import visible_device; "
          "visible_device(sys.argv[1])", uuid, env=env)
    before = gpu["used_mib"]
    apps_before = compute_apps(uuid)
    for port in (PORT, PORT + 1):
        with socket.socket() as sock:
            sock.bind((HOST, port))
    cmd = command(model)
    print("before", gpu, flush=True)
    print("apps before", apps_before, flush=True)
    monitor = proc = None
    old_handlers = {sig: signal.signal(sig, _raise_on_signal)
                    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        with (out / "gpu.csv").open("x") as csv, (out / "server.log").open("x") as server:
            monitor = subprocess.Popen(
                ["stdbuf", "-oL", "nvidia-smi", "-i", uuid,
                 "--query-gpu=timestamp,memory.total,memory.used,memory.free,utilization.gpu",
                 "--format=csv,noheader,nounits", "-lms", "250"],
                stdout=csv, stderr=subprocess.STDOUT, env=env)
            proc = subprocess.Popen(cmd, stdout=server, stderr=subprocess.STDOUT,
                                    start_new_session=True, env=env)
            deadline = time.monotonic() + 900
            while time.monotonic() < deadline:
                if proc.poll() is not None or monitor.poll() is not None:
                    raise RuntimeError("服务或显存采样提前退出，请检查 server.log")
                try:
                    info = request("/v1/models")
                except (ConnectionError, TimeoutError, http.client.RemoteDisconnected):
                    time.sleep(1)
                    continue
                if [entry["id"] for entry in info["data"]] != [model]:
                    raise RuntimeError(f"服务模型路径不匹配 {info}")
                break
            else:
                raise TimeoutError("启动超过 900 秒，请检查 server.log")
            print("ready", check_gpu(uuid), flush=True)
            with (out / "responses.jsonl").open("x", encoding="utf-8") as log:
                smoke(model, log)
            print("after requests", check_gpu(uuid), flush=True)
            if proc.poll() is not None or monitor.poll() is not None:
                raise RuntimeError("服务或显存采样异常退出")
    finally:
        for sig in old_handlers:
            signal.signal(sig, signal.SIG_IGN)
        killed = True
        if proc is not None:
            killed = stop_group(proc)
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
        after = check_gpu(uuid)
        apps_after = compute_apps(uuid)
        new_pids = {a["pid"] for a in apps_after} - {a["pid"] for a in apps_before}
        released = killed and not new_pids and after["used_mib"] <= before + 512
        write_json(out / "cleanup.json", {
            "measured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "commit": verify_commit(), "gpu_uuid": uuid,
            "before_used_mib": before, "after_used_mib": after["used_mib"],
            "apps_before": apps_before, "apps_after": apps_after, "new_pids": sorted(new_pids),
            "process_group_stopped": killed, "released": released,
        })
        print("cleanup", {"after_used_mib": after["used_mib"], "apps_after": apps_after,
                          "released": released}, flush=True)
        if not released:
            raise RuntimeError("未能确认资源释放，请核对 cleanup.json 中的进程组和整卡占用变化")
    if not has_gpu_sample(out / "gpu.csv"):
        raise RuntimeError("未记录有效显存和利用率样本，请检查 gpu.csv")


def has_gpu_sample(path):
    with path.open(encoding="utf-8") as samples:
        for line in samples:
            cols = [c.strip() for c in line.split(",")]
            if len(cols) == 5 and all(c.isdecimal() for c in cols[1:]):
                total, used, free, utilization = map(int, cols[1:])
                if total > 0 and used <= total and free <= total and utilization <= 100:
                    return True
    return False


def default_out():
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return ROOT / "results" / f"v01-server-{stamp}-{secrets.token_hex(4)}"


def main():
    parser = argparse.ArgumentParser(description="AgentServe V0.1 单卡部署验证")
    parser.add_argument("stage", choices=("env", "prepare", "run", "all"))
    parser.add_argument("--gpu", required=True, help="已获授权的 GPU UUID，例如 GPU-...")
    parser.add_argument("--out", help="结果目录；默认 results/v01-server-<UTC 时间>-<后缀>")
    args = parser.parse_args()
    if not UUID_RE.fullmatch(args.gpu):
        raise SystemExit("--gpu 必须是 nvidia-smi 显示的 GPU UUID")
    os.umask(0o077)
    os.chdir(ROOT)
    verify_source(ROOT / "third_party/mini-sglang")
    out = Path(args.out) if args.out else default_out()
    out.mkdir(parents=True, exist_ok=True)
    print("results", out, "commit", verify_commit(), flush=True)
    if args.stage in ("env", "all"):
        env_install(out, args.gpu)
        if args.stage == "env":
            return
    py = venv_python()
    if not py.exists():
        raise SystemExit("缺少 .venv-v01；先运行 env 阶段")
    env = base_env(args.gpu)
    flags = ["--gpu", args.gpu, "--out", str(out)]
    if args.stage == "all":
        # prepare 退出时释放算子测试持有的 CUDA 上下文，再启动服务。
        check(str(py), __file__, "prepare", *flags, env=env)
        os.execve(str(py), [str(py), __file__, "run", *flags], env)
        return
    # Linux venv 的 python 常为指向系统解释器的软链接，应比较环境目录。
    if Path(sys.prefix).resolve() != VENV.resolve():
        if Path(sys.executable).absolute() == py.absolute():
            raise SystemExit("虚拟环境解释器未正确加载，请检查 pyvenv.cfg")
        os.execve(str(py), [str(py), __file__, args.stage, *flags], env)
        return
    require_python312(sys.implementation.name, sys.version_info)
    for key in ("PYTHONPATH", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"):
        os.environ.pop(key, None)
    os.environ.update(env)
    (prepare if args.stage == "prepare" else run)(out, args.gpu)


if __name__ == "__main__":
    main()
