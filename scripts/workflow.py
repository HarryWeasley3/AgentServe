"""Run CPU acceptance and optionally V0.1 from a clean, published local main."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time

if __package__:
    from .check_host import ALIAS, ROOT, ssh_options
    from . import v01
else:
    from check_host import ALIAS, ROOT, ssh_options
    import v01

ORIGIN = "https://github.com/HarryWeasley3/AgentServe.git"
DEPLOY = "git@github-agentserve:HarryWeasley3/AgentServe.git"
REMOTE = "projects/AgentServe"
OPTS = [*ssh_options(), "-o", "BatchMode=yes"]
REMOTE_CPU = r"""
set -eu
umask 077
export PATH="$HOME/.local/bin:$PATH" CUDA_VISIBLE_DEVICES='' GIT_TERMINAL_PROMPT=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MAX_JOBS=1
export UV_CACHE_DIR="$HOME/.cache/agentserve/uv" UV_CONCURRENT_DOWNLOADS=2
export GIT_SSH_COMMAND='ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ForwardAgent=no'
unset PYTHONPATH VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
repo="$HOME/projects/AgentServe"
mkdir -p "$HOME/projects"
if [ ! -e "$repo" ]; then
    git clone --branch main --single-branch "$3" "$repo"
fi
cd "$repo"
test "$(git rev-parse --show-toplevel)" = "$(pwd -P)"
test "$(git remote get-url origin)" = "$3"
test "$(git branch --show-current)" = main
test -z "$(git status --porcelain)" || { echo 'Remote checkout dirty; inspect it first.'; exit 2; }
# GitHub over HTTPS from the shared server is intermittently cut by the network
# (GnuTLS recv error / HTTP/2 stream reset). Retry with HTTP/1.1 before giving up.
if [ "$(git rev-parse HEAD)" != "$1" ]; then
    pulled=0
    for attempt in 1 2 3 4 5 6; do
        if git -c http.version=HTTP/1.1 pull --ff-only origin main; then pulled=1; break; fi
        echo "pull attempt $attempt failed; retrying"
        sleep 10
    done
    if [ "$pulled" -ne 1 ]; then echo 'Could not fetch the published commit'; exit 4; fi
fi
test "$(git rev-parse HEAD)" = "$1" || { echo 'Remote commit mismatch'; exit 3; }
echo "server HEAD=$1"
out="results/$2"
mkdir -p results
mkdir "$out"
set +e
(
    set -e
    git rev-parse HEAD
    uname -srm
    git --version
    uv --version
    uv sync --locked --offline --no-python-downloads --python python3
    .venv/bin/python --version
    .venv/bin/python scripts/upstream.py
    .venv/bin/python -m unittest discover -s tests -v
    test "$(git rev-parse HEAD)" = "$1"
    test -z "$(git status --porcelain)"
) >"$out/test.log" 2>&1
status=$?
set -e
cat "$out/test.log"
printf '%s\n' "$1" > "$out/commit.txt"
printf '%s\n' "$status" > "$out/exit.txt"
(cd "$out" && sha256sum test.log commit.txt exit.txt > SHA256SUMS)
exit "$status"
"""

REMOTE_V01 = r"""
set -eu
umask 077
cd "$HOME/projects/AgentServe"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
export PATH="$HOME/.local/bin:$PATH" CUDA_VISIBLE_DEVICES="$3"
export AGENTSERVE_CUDA_HOME=/usr/local/cuda-12.4 OMP_NUM_THREADS=1 MAX_JOBS=2
unset PYTHONPATH VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
out="results/$2"
mkdir "$out"
git rev-parse HEAD > "$out/commit.txt"
status=0
for stage in env prepare run; do
    echo "Starting $stage ($out)"
    python3 scripts/v01.py "$stage" --gpu "$3" --out "$out" >"$out/$stage.remote.log" 2>&1 || status=$?
    printf '%s\n' "$status" > "$out/$stage.exit"
    echo "$stage exit $status"
    if [ "$status" -ne 0 ]; then break; fi
done
printf '%s\n' "$status" > "$out/exit.txt"
(cd "$out" && sha256sum -- * > SHA256SUMS)
exit "$status"
"""


REMOTE_V02_CPU = r"""
set -eu
umask 077
cd "$HOME/projects/AgentServe"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
export PATH="$HOME/projects/AgentServe/.venv-v01/bin:$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
unset PYTHONPATH VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
out="results/$2"
mkdir "$out"
git rev-parse HEAD > "$out/commit.txt"
status=0
echo "Starting V0.2 CPU microbenchmark ($out)"
.venv-v01/bin/python scripts/v02_cpu.py --out "$out" >"$out/cpu.remote.log" 2>&1 || status=$?
printf '%s\n' "$status" > "$out/exit.txt"
echo "V02 CPU microbenchmark exit $status"
(cd "$out" && for f in *; do [ -f "$f" ] && sha256sum "$f"; done > SHA256SUMS)
exit "$status"
"""

REMOTE_V03_CPU = r"""
set -eu
umask 077
cd "$HOME/projects/AgentServe"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
export PATH="$HOME/projects/AgentServe/.venv-v01/bin:$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
unset PYTHONPATH VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
out="results/$2"
mkdir "$out"
git rev-parse HEAD > "$out/commit.txt"
status=0
echo "Starting V0.3 correctness verification ($out)"
verify_status=0
.venv-v01/bin/python scripts/v03_verify.py --out "$out" >"$out/verify.remote.log" 2>&1 || verify_status=$?
printf '%s\n' "$verify_status" > "$out/verify.exit"
echo "Starting V0.3 CPU microbenchmark ($out)"
cpu_status=0
.venv-v01/bin/python scripts/v03_cpu.py --out "$out" >"$out/cpu.remote.log" 2>&1 || cpu_status=$?
printf '%s\n' "$cpu_status" > "$out/cpu.exit"
if [ "$verify_status" -ne 0 ]; then status="$verify_status"; elif [ "$cpu_status" -ne 0 ]; then status="$cpu_status"; fi
printf '%s\n' "$status" > "$out/exit.txt"
echo "V03 correctness exit $verify_status; CPU exit $cpu_status"
(cd "$out" && for f in *; do [ -f "$f" ] && sha256sum "$f"; done > SHA256SUMS)
exit "$status"
"""


REMOTE_V02 = r"""
set -eu
umask 077
cd "$HOME/projects/AgentServe"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
export PATH="$HOME/.local/bin:$PATH" CUDA_VISIBLE_DEVICES="$3"
export AGENTSERVE_CUDA_HOME=/usr/local/cuda-12.4 OMP_NUM_THREADS=1 MAX_JOBS=2
unset PYTHONPATH VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
out="results/$2"
mkdir "$out"
git rev-parse HEAD > "$out/commit.txt"
status=0
echo "Starting V0.2 run ($out)"
.venv-v01/bin/python scripts/v02.py run --gpu "$3" --out "$out" --profiles "$4" >"$out/run.remote.log" 2>&1 || status=$?
if [ "$status" -eq 0 ] && [ "${5:-}" = "trace" ]; then
  echo "Starting V0.2 trace adaptation"
  trace_status=0
  .venv-v01/bin/python scripts/v02.py trace --out "$out/trace" \
      --model "$(cat "$out/model-path.txt")" >>"$out/run.remote.log" 2>&1 || trace_status=$?
  printf '%s\n' "$trace_status" > "$out/trace.exit"
  echo "V02 trace exit $trace_status"
fi
printf '%s\n' "$status" > "$out/exit.txt"
echo "V02 exit $status"
(cd "$out" && for f in *; do [ -f "$f" ] && sha256sum "$f"; done > SHA256SUMS)
exit "$status"
"""


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def published():
    if git("branch", "--show-current") != "main" or git("status", "--porcelain"):
        raise SystemExit("Local main must be clean. Inspect git status first.")
    head = git("rev-parse", "HEAD")
    if git("remote", "get-url", "origin") != ORIGIN:
        raise SystemExit("Unexpected local origin")
    if git("ls-remote", "--exit-code", "origin", "refs/heads/main").split()[0] != head:
        raise SystemExit("Local HEAD differs from GitHub main. Inspect before syncing.")
    return head


def fetch(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,100}", name):
        raise ValueError("Expected a single result directory name")
    dest = ROOT / "results" / "returned" / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists():
        raise FileExistsError(dest)
    temp = dest.with_name(name + ".partial-" + secrets.token_hex(3))
    subprocess.run(["scp", *OPTS, "-r", f"{ALIAS}:{REMOTE}/results/{name}", str(temp.relative_to(ROOT))],
                   cwd=ROOT, check=True)
    temp.rename(dest)
    print("Local results", dest)
    return dest


def verify(dest, head, status):
    manifest = (dest / "SHA256SUMS").read_text().splitlines()
    for file in ("commit.txt", "exit.txt", "test.log"):
        digest = hashlib.sha256((dest / file).read_bytes()).hexdigest()
        if f"{digest}  {file}" not in manifest:
            raise ValueError("Checksum mismatch: " + file)
    if (dest / "commit.txt").read_text().strip() != head or int((dest / "exit.txt").read_text()) != status:
        raise ValueError("Commit or exit status mismatch")


def verify_v01(dest, head, status, uuid):
    # 失败时也验证并保留已生成的文件，不要求后续阶段有结果。
    manifest = (dest / "SHA256SUMS").read_text().splitlines()
    expected = sorted(f"{v01.file_sha256(p)}  {p.name}" for p in dest.iterdir()
                      if p.name != "SHA256SUMS")
    if sorted(manifest) != expected:
        raise ValueError("V0.1 result checksum or file list mismatch")
    if (dest / "commit.txt").read_text().strip() != head or int((dest / "exit.txt").read_text()) != status:
        raise ValueError("V0.1 commit or exit status mismatch")
    for stage in ("env", "prepare", "run"):
        code = int((dest / f"{stage}.exit").read_text())
        if not (dest / f"{stage}.remote.log").is_file():
            raise ValueError(f"Missing {stage} log")
        if code:
            if code != status:
                raise ValueError("Stage exit status mismatch")
            return
    if status:
        raise ValueError("Missing failed stage")
    env, prep, cleanup = [json.loads((dest / name).read_text(encoding="utf-8"))
                          for name in ("env.json", "prepare.json", "cleanup.json")]
    if not re.fullmatch(r"Python 3\.12\.\d+", env.get("python", "")):
        raise ValueError("Expected Python 3.12.x in V0.1 environment")
    if (any(r["commit"] != head for r in (env, prep, cleanup))
            or any(id_.lower() != uuid.lower() for id_ in
                   (env["gpu"]["uuid"], prep["gpu"]["uuid"], cleanup["gpu_uuid"]))
            or env["upstream"] != v01.COMMIT or prep["revision"] != v01.REV
            or prep["weight_sha256"] != v01.WEIGHT_SHA256
            or not cleanup["released"] or not cleanup["process_group_stopped"]):
        raise ValueError("V0.1 identity, weights or cleanup mismatch")
    if not v01.has_gpu_sample(dest / "gpu.csv"):
        raise ValueError("Missing GPU sample")
    for name in ("dependencies.txt", "server.log"):
        if not (dest / name).stat().st_size:
            raise ValueError(f"Empty {name}")
    rows = [json.loads(line) for line in (dest / "responses.jsonl").read_text(encoding="utf-8").splitlines()]
    if ([(r["case"], r["turn"]) for r in rows] != [(i, t) for i in (1, 2, 3) for t in (1, 2)]
            or any("error" in r or not r.get("response") for r in rows)):
        raise ValueError("Incomplete V0.1 responses")


def run_v01(head, uuid, *, offline=False):
    name = time.strftime("v01-server-%Y%m%dT%H%M%SZ-", time.gmtime()) + secrets.token_hex(4)
    print("Remote V0.1 job", name, flush=True)
    script = REMOTE_V01
    if offline:
        # 仅复用这台机器上已校验的快照。prepare 仍会复核模型配置和权重。
        script = (
            f'export HF_HOME="$HOME/.cache/agentserve/hf-verified-{v01.REV[:8]}"\n'
            'export HF_HUB_CACHE="$HF_HOME/hub" HF_HUB_OFFLINE=1 UV_OFFLINE=1\n'
            + script
        )
    proc = subprocess.run(["ssh", *OPTS, "-o", "ServerAliveInterval=30", ALIAS,
                           f"bash -s -- {head} {name} {uuid}"], input=script.encode("ascii"))
    if proc.returncode == 255:
        raise SystemExit(f"SSH interrupted. Check remote results/{name} before retrying.")
    dest = fetch(name)
    verify_v01(dest, head, proc.returncode, uuid)
    if published() != head:
        raise SystemExit("Branch changed during deployment")
    print("Verified V0.1 transfer, commit and exit status", proc.returncode)
    return proc.returncode


def verify_v02(dest, head, status, uuid):
    # 远端清单只覆盖顶层文件；profiles/ 与 trace/ 由后面的结构检查保证。
    manifest = {}
    for line in (dest / "SHA256SUMS").read_text().splitlines():
        digest, _, name = line.partition("  ")
        if name:
            manifest[name] = digest
    manifest.pop("SHA256SUMS", None)
    present = sorted(p.name for p in dest.iterdir()
                     if p.is_file() and p.name != "SHA256SUMS")
    if sorted(manifest) != present:
        raise ValueError("V0.2 result file list mismatch")
    for name in present:
        if manifest[name] != v01.file_sha256(dest / name):
            raise ValueError(f"V0.2 checksum mismatch: {name}")
    if (dest / "commit.txt").read_text().strip() != head or int((dest / "exit.txt").read_text()) != status:
        raise ValueError("V0.2 commit or exit status mismatch")
    run = json.loads((dest / "run.json").read_text(encoding="utf-8"))
    prep = json.loads((dest / "prepare.json").read_text(encoding="utf-8"))
    if (run.get("commit") != head or prep.get("commit") != head
            or (run.get("gpu_uuid") or "").lower() != uuid.lower()
            or prep.get("revision") != v01.REV
            or prep.get("weight_sha256") != v01.WEIGHT_SHA256):
        raise ValueError("V0.2 identity, weights or GPU mismatch")
    for name in ("summary.json", "summary.md"):
        if not (dest / name).is_file() or not (dest / name).stat().st_size:
            raise ValueError(f"Missing or empty {name}")
    if (dest / "trace.exit").exists():
        if int((dest / "trace.exit").read_text()) != 0:
            raise ValueError("V0.2 trace adaptation failed")
        trace = json.loads((dest / "trace" / "trace.json").read_text(encoding="utf-8"))
        if (not trace.get("checks", {}).get("records")
                or not (trace.get("source", {}).get("sha256") or "").strip()
                or not trace.get("reconstruction", {}).get("shared_prefix")
                or not (dest / "trace" / "plan.json").is_file()):
            raise ValueError("V0.2 trace artifacts incomplete")
    profiles = sorted(p for p in (dest / "profiles").glob("*") if p.is_dir())
    if not profiles:
        raise ValueError("No V0.2 profiles")
    for pdir in profiles:
        info = json.loads((pdir / "profile.json").read_text(encoding="utf-8"))
        cleanup = info.get("cleanup") or {}
        if not cleanup.get("process_group_stopped") or not cleanup.get("released"):
            raise ValueError(f"{pdir.name} cleanup not verified")
        if not v01.has_gpu_sample(pdir / "gpu.csv"):
            raise ValueError(f"{pdir.name} missing GPU samples")
        if (pdir / "scheduler.jsonl").stat().st_size == 0:
            raise ValueError(f"{pdir.name} empty scheduler trace")
        scenarios = sorted(s for s in (pdir / "scenarios").glob("*") if s.is_dir())
        if not scenarios:
            raise ValueError(f"{pdir.name} has no scenarios")
        for sdir in scenarios:
            for name in ("client.jsonl", "bench.json", "spec.json"):
                if not (sdir / name).is_file():
                    raise ValueError(f"{pdir.name}/{sdir.name} missing {name}")
            bench = json.loads((sdir / "bench.json").read_text(encoding="utf-8"))
            if not bench.get("requests") or bench.get("errors"):
                raise ValueError(f"{pdir.name}/{sdir.name} incomplete or had errors")


def run_v03_cpu(head) -> int:
    name = time.strftime("v03-cpu-%Y%m%dT%H%M%SZ-", time.gmtime()) + secrets.token_hex(4)
    print("Remote V0.3 CPU job", name, flush=True)
    proc = subprocess.run(["ssh", *OPTS, "-o", "ServerAliveInterval=30", ALIAS,
                           f"bash -s -- {head} {name}"],
                          input=REMOTE_V03_CPU.encode("ascii"))
    if proc.returncode == 255:
        raise SystemExit(f"SSH interrupted. Check remote results/{name} before retrying.")
    dest = fetch(name)
    if proc.returncode:
        print("V0.3 CPU job exited", proc.returncode, "; results kept at", dest,
              file=sys.stderr)
        return proc.returncode
    verify_v03_cpu(dest, head, proc.returncode)
    if published() != head:
        raise SystemExit("Branch changed during V0.3 CPU job")
    print("Verified V0.3 CPU transfer, commit, checksums and payload")
    return 0


def verify_v03_cpu(dest, head, status):
    manifest = {}
    for line in (dest / "SHA256SUMS").read_text().splitlines():
        digest, _, name = line.partition("  ")
        if name:
            manifest[name] = digest
    manifest.pop("SHA256SUMS", None)
    present = sorted(p.name for p in dest.iterdir()
                     if p.is_file() and p.name != "SHA256SUMS")
    if sorted(manifest) != present:
        raise ValueError("V0.3 CPU result file list mismatch")
    for name in present:
        if manifest[name] != v01.file_sha256(dest / name):
            raise ValueError(f"V0.3 CPU checksum mismatch: {name}")
    if (dest / "commit.txt").read_text().strip() != head or int((dest / "exit.txt").read_text()) != status:
        raise ValueError("V0.3 CPU commit or exit status mismatch")
    verify = json.loads((dest / "verify.json").read_text(encoding="utf-8"))
    if not verify.get("passed") or not verify.get("differential", {}).get("passed"):
        raise ValueError("V0.3 correctness verification failed")
    cpu = json.loads((dest / "cpu.json").read_text(encoding="utf-8"))
    if (cpu.get("meta", {}).get("page_size") != 1
            or cpu.get("meta", {}).get("device") != "cpu"
            or not cpu.get("scale")):
        raise ValueError("Unexpected V0.3 CPU microbenchmark payload")
    for row in cpu["scale"]:
        if not row.get("impls", {}).get("orig", {}).get("evict_ms", {}).get("count"):
            raise ValueError("Incomplete V0.3 CPU microbenchmark row")
    if not (dest / "cpu.md").stat().st_size:
        raise ValueError("Empty V0.3 CPU microbenchmark markdown")


def run_cpu_bench(head) -> int:
    name = time.strftime("v02-cpu-%Y%m%dT%H%M%SZ-", time.gmtime()) + secrets.token_hex(4)
    print("Remote V0.2 CPU microbenchmark", name, flush=True)
    proc = subprocess.run(["ssh", *OPTS, "-o", "ServerAliveInterval=30", ALIAS,
                           f"bash -s -- {head} {name}"],
                          input=REMOTE_V02_CPU.encode("ascii"))
    if proc.returncode == 255:
        raise SystemExit(f"SSH interrupted. Check remote results/{name} before retrying.")
    dest = fetch(name)
    if proc.returncode:
        print("V0.2 CPU microbenchmark exited", proc.returncode, "; results kept at", dest,
              file=sys.stderr)
        return proc.returncode
    verify_cpu(dest, head, proc.returncode)
    if published() != head:
        raise SystemExit("Branch changed during CPU microbenchmark")
    print("Verified V0.2 CPU microbenchmark transfer, commit and checksums")
    return 0


def verify_cpu(dest, head, status):
    manifest = {}
    for line in (dest / "SHA256SUMS").read_text().splitlines():
        digest, _, name = line.partition("  ")
        if name:
            manifest[name] = digest
    manifest.pop("SHA256SUMS", None)
    present = sorted(p.name for p in dest.iterdir()
                     if p.is_file() and p.name != "SHA256SUMS")
    if sorted(manifest) != present:
        raise ValueError("V0.2 CPU result file list mismatch")
    for name in present:
        if manifest[name] != v01.file_sha256(dest / name):
            raise ValueError(f"V0.2 CPU checksum mismatch: {name}")
    if (dest / "commit.txt").read_text().strip() != head or int((dest / "exit.txt").read_text()) != status:
        raise ValueError("V0.2 CPU commit or exit status mismatch")
    cpu = json.loads((dest / "cpu.json").read_text(encoding="utf-8"))
    if (cpu.get("meta", {}).get("page_size") != 1
            or cpu.get("meta", {}).get("device") != "cpu"
            or not cpu.get("results")):
        raise ValueError("Unexpected CPU microbenchmark payload")
    for row in cpu["results"]:
        if not row.get("insert", {}).get("count") or not row.get("evictions"):
            raise ValueError("Incomplete CPU microbenchmark row")
    if not (dest / "cpu.md").stat().st_size:
        raise ValueError("Empty CPU microbenchmark markdown")


def run_v02(head, uuid, profiles, *, offline=False, trace=False):
    name = time.strftime("v02-server-%Y%m%dT%H%M%SZ-", time.gmtime()) + secrets.token_hex(4)
    print("Remote V0.2 job", name, flush=True)
    script = REMOTE_V02
    if offline:
        # 仅复用这台机器上已校验的快照；prepare 仍会复核模型配置和权重。
        script = (
            f'export HF_HOME="$HOME/.cache/agentserve/hf-verified-{v01.REV[:8]}"\n'
            'export HF_HUB_CACHE="$HF_HOME/hub" HF_HUB_OFFLINE=1 UV_OFFLINE=1\n'
            + script
        )
    proc = subprocess.run(["ssh", *OPTS, "-o", "ServerAliveInterval=30", ALIAS,
                           f"bash -s -- {head} {name} {uuid} {profiles} {'trace' if trace else ''}"],
                          input=script.encode("ascii"))
    if proc.returncode == 255:
        raise SystemExit(f"SSH interrupted. Check remote results/{name} before retrying.")
    dest = fetch(name)
    if proc.returncode:
        print("V0.2 run exited", proc.returncode, "; results kept at", dest, file=sys.stderr)
        print("See run.remote.log / profiles/*/server.log on the experiment machine.", file=sys.stderr)
        return proc.returncode
    verify_v02(dest, head, proc.returncode, uuid)
    if published() != head:
        raise SystemExit("Branch changed during deployment")
    print("Verified V0.2 transfer, commit, cleanup, checksums and summaries")
    return 0


def main():
    os.chdir(ROOT)
    args = argparse.ArgumentParser()
    mode = args.add_mutually_exclusive_group()
    mode.add_argument("--fetch", metavar="RESULT_DIRECTORY")
    mode.add_argument("--v01-gpu", metavar="GPU_UUID", help="Run V0.1 after CPU checks on this authorized GPU")
    mode.add_argument("--v02-gpu", metavar="GPU_UUID", help="Run V0.2 after CPU checks on this authorized GPU")
    mode.add_argument("--v02-cpu", action="store_true",
                      help="Run the V0.2 CPU prefix-cache microbenchmark after CPU checks")
    mode.add_argument("--v03-cpu", action="store_true",
                      help="Run the V0.3 correctness check and eviction microbenchmark after CPU checks")
    args.add_argument("--v01-offline", action="store_true",
                      help="Use the server's installed packages and verified model cache for V0.1")
    args.add_argument("--v02-offline", action="store_true",
                      help="Use the server's installed packages and verified model cache for V0.2")
    args.add_argument("--v02-profiles", default="radix,naive,radix-ns,pressure",
                      help="Comma-separated V0.2 profiles (default: all four)")
    args.add_argument("--v02-trace", action="store_true",
                      help="Also run the Mooncake trace adaptation after a successful V0.2 baseline")
    args.add_argument("--deploy-key", action="store_true", help="Use configured github-agentserve alias")
    opts = args.parse_args()
    if opts.v01_offline and not opts.v01_gpu:
        args.error("--v01-offline requires --v01-gpu")
    if opts.v02_offline and not opts.v02_gpu:
        args.error("--v02-offline requires --v02-gpu")
    if opts.v02_trace and not opts.v02_gpu:
        args.error("--v02-trace requires --v02-gpu")
    if opts.v01_gpu and not v01.UUID_RE.fullmatch(opts.v01_gpu):
        args.error("--v01-gpu requires one authorized GPU UUID")
    if opts.v02_gpu and not v01.UUID_RE.fullmatch(opts.v02_gpu):
        args.error("--v02-gpu requires one authorized GPU UUID")
    if opts.fetch:
        fetch(opts.fetch)
        return 0
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    head = published()
    print("Windows HEAD = GitHub main =", head, flush=True)
    subprocess.run(["uv", "sync", "--locked", "--offline", "--no-python-downloads"], check=True)
    for cmd in (["scripts/upstream.py"], ["-m", "unittest", "discover", "-s", "tests", "-v"]):
        subprocess.run(["uv", "run", "--frozen", "--no-sync", "--offline", "python", *cmd], check=True)
    name = time.strftime("cpu-%Y%m%dT%H%M%SZ-", time.gmtime()) + secrets.token_hex(4)
    url = DEPLOY if opts.deploy_key else ORIGIN
    print("Remote job", name, flush=True)
    proc = subprocess.run(["ssh", *OPTS, ALIAS, f"bash -s -- {head} {name} {url}"],
                          input=REMOTE_CPU.encode("ascii"))
    print("ssh exit", proc.returncode, flush=True)
    if proc.returncode == 255:
        return 255
    try:
        dest = fetch(name)
        verify(dest, head, proc.returncode)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print("Result retrieval or validation failed:", exc, file=sys.stderr)
        return proc.returncode or 1
    if published() != head:
        raise SystemExit("Branch changed during test")
    print("Verified commit, remote exit and SHA256. CPU exit", proc.returncode)
    if proc.returncode == 0 and opts.v01_gpu:
        return run_v01(head, opts.v01_gpu, offline=opts.v01_offline)
    if proc.returncode == 0 and opts.v02_cpu:
        return run_cpu_bench(head)
    if proc.returncode == 0 and opts.v03_cpu:
        return run_v03_cpu(head)
    if proc.returncode == 0 and opts.v02_gpu:
        return run_v02(head, opts.v02_gpu, opts.v02_profiles, offline=opts.v02_offline,
                       trace=opts.v02_trace)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
