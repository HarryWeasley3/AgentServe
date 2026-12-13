"""AgentServe V0.1 单卡部署验证。面向共享 Ubuntu 服务器与个人 RTX 3060。"""
import argparse
import hashlib
import http.client
import json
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
        env.setdefault("NVIDIA_VISIBLE_DEVICES", uuid)
    for name in ("PYTHONPATH", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"):
        env.pop(name, None)
    return env


def gpu_row(uuid, query="uuid,name,memory.total,memory.used,memory.free,driver_version"):
    out = check_output(["nvidia-smi", "-i", uuid, "--query-gpu=" + query,
                        "--format=csv,noheader,nounits"])
    return [item.strip() for item in out.splitlines()[0].split(",")]


def check_gpu(uuid):
    if not UUID_RE.fullmatch(uuid):
        raise ValueError("需要显式提供 nvidia-smi 中的 GPU UUID")
    uuid_seen, name, total, used, free, driver = gpu_row(uuid)
    if uuid_seen.lower() != uuid.lower():
        raise RuntimeError(f"GPU UUID 不匹配：{uuid_seen} != {uuid}")
    return {"uuid": uuid_seen, "name": name, "total_mib": int(total),
            "used_mib": int(used), "free_mib": int(free), "driver": driver}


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


def env_install(out, uuid):
    """建立独立 Python 3.12 环境并安装固定依赖，不触碰系统环境。"""
    if sys.platform != "linux":
        raise RuntimeError("共享服务器部署需要 Linux")
    env = base_env(uuid)
    gpu = check_gpu(uuid)
    print("GPU", gpu["name"], gpu["uuid"], "driver", gpu["driver"])
    for tool in ("uv", "git", "g++", "nvidia-smi", "nvcc"):
        if not shutil.which(tool, path=env["PATH"]):
            raise RuntimeError(f"缺少 {tool}，请核对 AGENTS.md 中的环境记录")
    check("uv", "--version", env=env)
    check("nvidia-smi", "--version", env=env)
    if not VENV.exists():
        check("uv", "venv", "--python", "3.12", str(VENV), env=env)
    py = str(venv_python())
    check("uv", "pip", "install", "--python", py, "-e", "third_party/mini-sglang", *PINS,
          "ninja", env=env)
    check(py, "-c", "import sys; print(sys.version); sys.exit(sys.version_info[:2] != (3, 12))",
          env=env)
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


def smoke_ops(uuid):
    """用模型实际使用的算子完成一次真实 CUDA 计算，触发 JIT 编译。"""
    import torch
    import flashinfer

    print("torch", torch.__version__, "cuda runtime", torch.version.cuda,
          "flashinfer", getattr(flashinfer, "__version__", "unknown"), flush=True)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("需要恰好一张可见的 CUDA GPU")
    props = torch.cuda.get_device_properties(0)
    print("visible", props.name, "total_memory_bytes", props.total_memory,
          "uuid", getattr(props, "uuid", "n/a"), flush=True)
    if "4090" not in props.name and "3060" not in props.name:
        raise RuntimeError(f"未授权的设备型号 {props.name}")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前环境未报告 BF16 支持")
    x = torch.ones((16, 16), dtype=torch.bfloat16, device="cuda")
    if (x @ x).sum().item() != 4096:
        raise RuntimeError("BF16 矩阵乘法自检失败")
    dev = torch.device("cuda:0")
    a = torch.randn(4096, 512, device=dev, dtype=torch.bfloat16)
    w = torch.randn(4096, device=dev, dtype=torch.bfloat16)
    y = flashinfer.rmsnorm(a, w, 1e-6)
    expected = a.float() * torch.rsqrt(a.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()
    diff = (y.float() - expected).abs().max().item()
    print("flashinfer.rmsnorm max_abs_diff", diff, flush=True)
    if diff > 0.05:
        raise RuntimeError("FlashInfer rmsnorm 结果偏差过大")
    b = torch.randn(1024, 2048, device=dev, dtype=torch.bfloat16)
    silu = flashinfer.silu_and_mul(b)
    ref = torch.nn.functional.silu(b[:, :1024].float()) * b[:, 1024:].float()
    diff = (silu.float() - ref).abs().max().item()
    print("flashinfer.silu_and_mul max_abs_diff", diff, flush=True)
    if diff > 0.05:
        raise RuntimeError("FlashInfer silu_and_mul 结果偏差过大")
    return {"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "flashinfer": getattr(flashinfer, "__version__", "unknown"),
            "device_name": props.name}


def prepare(out, uuid):
    gpu = check_gpu(uuid)
    print("GPU", gpu, flush=True)
    ops = smoke_ops(uuid)
    from huggingface_hub import snapshot_download

    print(REPO, REV, flush=True)
    model = Path(snapshot_download(REPO, revision=REV,
                                   allow_patterns=["*.json", "*.safetensors", "merges.txt"]))
    with (model / "model.safetensors").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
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
        for turn, prompt in enumerate((f"Remember the code {code}. Reply only OK. /no_think",
                                       "What was the code? Reply with only the digits. /no_think"), 1):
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


def stop_group(pid, timeout=15.0):
    """只清理本次创建的服务进程组，返回是否在限时内退出。"""
    for sig, delay in ((signal.SIGTERM, 2.0), (signal.SIGKILL, 0.0)):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            return True
        deadline = time.monotonic() + (timeout if sig == signal.SIGTERM else 5.0)
        while time.monotonic() < deadline:
            try:
                os.killpg(pid, 0)
            except ProcessLookupError:
                return True
            time.sleep(0.1)
    return False


def _raise_on_signal(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def run(out, uuid):
    gpu = check_gpu(uuid)
    before = gpu["used_mib"]
    if gpu["free_mib"] < 8 * 1024:
        raise RuntimeError(f"显存不足：{gpu['free_mib']} MiB 空闲")
    apps_before = compute_apps(uuid)
    for port in (PORT, PORT + 1):
        with socket.socket() as sock:
            sock.bind((HOST, port))
    model = (out / "model-path.txt").read_text().strip()
    cmd = command(model)
    print("before", gpu, flush=True)
    print("apps before", apps_before, flush=True)
    env = base_env(uuid)
    monitor = proc = None
    old_handlers = {sig: signal.signal(sig, _raise_on_signal)
                    for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        with (out / "gpu.csv").open("x") as csv, (out / "server.log").open("x") as server:
            monitor = subprocess.Popen(
                ["stdbuf", "-oL", "nvidia-smi", "-i", uuid,
                 "--query-gpu=timestamp,memory.total,memory.used,memory.free",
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
        killed = True
        if proc is not None:
            killed = stop_group(proc.pid)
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
        apps_after = [app for app in compute_apps(uuid) if app not in apps_before]
        released = not apps_after and after["used_mib"] <= before + 512
        write_json(out / "cleanup.json", {
            "measured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "commit": verify_commit(), "gpu_uuid": uuid,
            "before_used_mib": before, "after_used_mib": after["used_mib"],
            "apps_before": apps_before, "apps_after": apps_after,
            "process_group_stopped": killed, "released": released,
        })
        print("cleanup", {"after_used_mib": after["used_mib"], "apps_after": apps_after,
                          "released": released}, flush=True)
        if not killed or apps_after:
            raise RuntimeError("服务或子进程未完全退出，请人工检查")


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
    os.chdir(ROOT)
    out = Path(args.out) if args.out else default_out()
    out.mkdir(parents=True, exist_ok=True)
    print("results", out, "commit", verify_commit(), flush=True)
    if args.stage == "env":
        env_install(out, args.gpu)
        return
    py = venv_python()
    if not py.exists():
        raise SystemExit("缺少 .venv-v01；先运行 env 阶段")
    env = base_env(args.gpu)
    if args.stage in ("prepare", "run"):
        if Path(sys.executable).resolve() != py.resolve():
            raise SystemExit(subprocess.call([str(py), __file__, args.stage,
                                              "--gpu", args.gpu, "--out", str(out)], env=env))
        (prepare if args.stage == "prepare" else run)(out, args.gpu)
        return
    code = 0
    for stage in ("env", "prepare", "run"):
        python = sys.executable if stage == "env" else str(py)
        code = subprocess.call([python, __file__, stage, "--gpu", args.gpu, "--out", str(out)],
                               env=env)
        if code:
            print(f"stage {stage} failed with {code}", flush=True)
            break
    raise SystemExit(code)


if __name__ == "__main__":
    main()
