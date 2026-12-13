"""AgentServe V0.1 单卡部署验证。准备阶段单独退出，避免占用推理显存。"""
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shlex
import signal
import shutil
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
SMI = ["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", ""), "--query-gpu=timestamp,name,memory.total,memory.used,memory.free",
       "--format=csv,noheader,nounits"]


def kv_bytes(config):
    return 2 * config["num_hidden_layers"] * config["num_key_value_heads"] * config["head_dim"] * 2


def verify_source(src):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(src), *args], text=True).strip()

    print("Mini-SGLang", git("rev-parse", "HEAD"))
    git("fsck", "--full", "--strict")
    if git("rev-parse", "HEAD") != COMMIT or git("status", "--porcelain"):
        raise RuntimeError("上游版本或工作区与基线不符，保留现有文件并停止")


def setup(out):
    def check(*args):
        print("$", shlex.join(map(str, args)), flush=True)
        subprocess.run(args, check=True)

    if sys.platform != "linux":
        raise RuntimeError("请在目标机的 WSL2 或 Linux 内运行")
    os.environ["PATH"] += ":/usr/lib/wsl/lib:/usr/local/cuda/bin"
    os.environ.update(PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1")
    os.environ.pop("PYTHONPATH", None)
    check("uname", "-srm")
    print(next((s for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")), "unknown CPU"), "logical CPUs", os.cpu_count())
    check("free", "-h")
    check("df", "-h", ".")
    src = Path("third_party/mini-sglang")
    if not src.exists():
        check("git", "clone", "--no-checkout", "https://github.com/sgl-project/mini-sglang.git", src)
        check("git", "-C", src, "checkout", "--detach", COMMIT)
    verify_source(src)
    for tool in ("nvidia-smi", "nvcc", "g++", "uv", "stdbuf"):
        if not shutil.which(tool):
            raise RuntimeError(f"缺少 {tool}，请核对 README.md")
    check("nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,memory.free", "--format=csv")
    for tool in ("nvcc", "g++", "uv"):
        check(tool, "--version")
    venv = Path(".venv-v01")
    if not venv.exists():
        check("uv", "venv", "--python", "3.12", venv)
    py = venv / "bin/python"
    os.environ["PATH"] = str(py.parent.resolve()) + os.pathsep + os.environ["PATH"]
    check(py, "-c", "import sys; print(sys.version); sys.exit(sys.version_info[:2] != (3, 12))")
    check("uv", "pip", "install", "--python", py, "-e", src, "ninja")
    with (out / "dependencies.txt").open("w") as dep:
        subprocess.run(["uv", "pip", "freeze", "--python", py, "--exclude-editable"], stdout=dep, check=True)
    check("uv", "pip", "check", "--python", py)
    check(py, __file__, "prepare", out)
    check(py, __file__, "run", out)


def prepare(out):
    import torch
    from huggingface_hub import snapshot_download

    print("PyTorch", torch.__version__, "CUDA runtime", torch.version.cuda)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("需要一张可见的 CUDA GPU")
    gpu = torch.cuda.get_device_properties(0)
    print(gpu, "total_memory_bytes", gpu.total_memory)
    if "RTX 3060" not in gpu.name or "3060 Ti" in gpu.name or not 5.5 < gpu.total_memory / 2**30 < 6.5:
        raise RuntimeError("CUDA:0 与目标 RTX 3060 6GB 不符")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("当前环境未报告原生 BF16 支持，请核对驱动和 CUDA 版本")
    x = torch.ones((16, 16), dtype=torch.bfloat16, device="cuda")
    if (x @ x).sum().item() != 4096:
        raise RuntimeError("BF16 矩阵乘法自检失败")
    print("BF16 CUDA check passed")
    print(REPO, REV)
    model = Path(snapshot_download(REPO, revision=REV, allow_patterns=["*.json", "*.safetensors", "merges.txt"]))
    with (model / "model.safetensors").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    print("model.safetensors SHA256", digest)
    if digest != WEIGHT_SHA256 or len(list(model.glob("*.safetensors"))) != 1:
        raise ValueError("权重文件或校验和不符")
    config = json.loads((model / "config.json").read_text())
    if config != json.loads(Path("results/v01-host/qwen-config.json").read_text()):
        raise ValueError("模型配置与指定版本不符")
    print("BF16 KV bytes/token", kv_bytes(config), "KV bytes including dummy page", kv_bytes(config) * (PAGES + 1))
    (out / "model-path.txt").write_text(str(model.resolve()))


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


def stop_group(pid):
    # 只清理本次创建的独立进程组，包括上游启动的调度和分词进程。
    for sig, delay in ((signal.SIGTERM, 2), (signal.SIGKILL, 0)):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            return
        time.sleep(delay)


def run(out):
    model = (out / "model-path.txt").read_text()
    cmd = command(model)
    print(shlex.join(cmd))
    for port in (PORT, PORT + 1):
        with socket.socket() as sock:
            sock.bind((HOST, port))
    print("before", subprocess.check_output(SMI, text=True).strip())
    with (out / "gpu.csv").open("x") as csv, (out / "server.log").open("x") as server:
        monitor = subprocess.Popen(["stdbuf", "-oL", *SMI, "-lms", "250"], stdout=csv)
        try:
            proc = subprocess.Popen(cmd, stdout=server, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                deadline = time.monotonic() + 900
                while time.monotonic() < deadline:
                    if proc.poll() is not None or monitor.poll() is not None:
                        raise RuntimeError("服务或显存采样提前退出，请检查日志")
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
                print("ready", subprocess.check_output(SMI, text=True).strip())
                with (out / "responses.jsonl").open("x", encoding="utf-8") as log:
                    smoke(model, log)
                print("after requests", subprocess.check_output(SMI, text=True).strip())
                if proc.poll() is not None or monitor.poll() is not None:
                    raise RuntimeError("服务或显存采样异常退出")
            finally:
                stop_group(proc.pid)
                proc.wait(timeout=10)
        finally:
            monitor.terminate()
            monitor.wait(timeout=10)
    samples = (out / "gpu.csv").read_text().splitlines()
    used = [int(row.split(",")[-2]) for row in samples if row.count(",") == 4]
    if not used:
        raise RuntimeError("缺少有效显存采样")
    print(f"6/6 requests passed; device memory.used sampled max={max(used)} MiB, samples={len(used)}")


def main():
    # 旧版仅供个人 3060，不能在共享节点上隐式选卡或安装依赖。
    if os.environ.get("AGENTSERVE_PERSONAL_3060") != "1" or not re.fullmatch(
        r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", SMI[2]
    ):
        raise SystemExit("此入口仅适用于个人 RTX 3060，禁止在共享服务器上使用。")
    os.chdir(Path(__file__).resolve().parents[1])
    if len(sys.argv) == 3:
        {"setup": setup, "prepare": prepare, "run": run}[sys.argv[1]](Path(sys.argv[2]))
        return
    if len(sys.argv) != 1:
        raise SystemExit("Usage: python3 scripts/v01.py")
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = Path("results") / f"v01-gpu-{stamp}-{os.getpid()}"
    out.mkdir(parents=True)
    print("Results:", out, flush=True)
    with (out / "run.log").open("x", encoding="utf-8") as log:
        with subprocess.Popen([sys.executable, "-X", "utf8", "-u", __file__, "setup", str(out)],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as child:
            for line in child.stdout:
                print(line, end="", flush=True)
                print(line, end="", file=log, flush=True)
            status = child.wait()
            print(f"exit={status}", file=log)
    raise SystemExit(status)


if __name__ == "__main__":
    main()
