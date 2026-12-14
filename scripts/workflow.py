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
git pull --ff-only origin main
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


def main():
    os.chdir(ROOT)
    args = argparse.ArgumentParser()
    mode = args.add_mutually_exclusive_group()
    mode.add_argument("--fetch", metavar="RESULT_DIRECTORY")
    mode.add_argument("--v01-gpu", metavar="GPU_UUID", help="Run V0.1 after CPU checks on this authorized GPU")
    args.add_argument("--v01-offline", action="store_true",
                      help="Use the server's installed packages and verified model cache for V0.1")
    args.add_argument("--deploy-key", action="store_true", help="Use configured github-agentserve alias")
    opts = args.parse_args()
    if opts.v01_offline and not opts.v01_gpu:
        args.error("--v01-offline requires --v01-gpu")
    if opts.v01_gpu and not v01.UUID_RE.fullmatch(opts.v01_gpu):
        args.error("--v01-gpu requires one authorized GPU UUID")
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
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
