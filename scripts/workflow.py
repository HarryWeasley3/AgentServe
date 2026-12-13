"""Run the CPU acceptance test from a clean, published local main branch."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time

from check_host import ALIAS, ROOT, ssh_options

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


def main():
    os.chdir(ROOT)
    args = argparse.ArgumentParser()
    args.add_argument("--fetch", metavar="RESULT_DIRECTORY")
    args.add_argument("--deploy-key", action="store_true", help="Use configured github-agentserve alias")
    opts = args.parse_args()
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
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
