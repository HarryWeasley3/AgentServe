"""Check the project SSH alias and remote CPU tools without using a GPU."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ALIAS = "agentserve-server"


def ssh_options():
    config = ROOT / ".local" / "ssh_config"
    opts = ["-F", str(config)] if config.is_file() else []
    return opts + ["-o", "StrictHostKeyChecking=yes", "-o", "ForwardAgent=no",
                   "-o", "ClearAllForwardings=yes", "-o", "ConnectTimeout=10"]


def main():
    probe = """set -eu
export PATH="$HOME/.local/bin:$PATH" CUDA_VISIBLE_DEVICES=''
uname -srm
git --version
if command -v uv >/dev/null; then uv --version; else echo uv-missing; fi
python3 --version
if test -e "$HOME/projects/AgentServe"; then
    echo directory-present
    git -C "$HOME/projects/AgentServe" status --short --branch
else
    echo directory-absent
fi
GIT_TERMINAL_PROMPT=0 GIT_SSH_COMMAND='ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10' git -c http.lowSpeedLimit=1 -c http.lowSpeedTime=12 ls-remote https://github.com/sgl-project/mini-sglang.git HEAD
"""
    # Do not capture authentication prompts, credentials or other users' data.
    res = subprocess.run(["ssh", *ssh_options(), ALIAS, probe])
    print("ssh exit", res.returncode)
    return res.returncode


if __name__ == "__main__":
    sys.exit(main())
