"""Enroll the existing Windows public key, install a user-only uv if needed."""
from pathlib import Path
import re
import subprocess
from check_host import ALIAS, ssh_options

# This bootstrap targets the lab's x86_64 Ubuntu host. No profile changes.
INSTALL = r"""
set -eu
umask 077
export CUDA_VISIBLE_DEVICES='' PATH="$HOME/.local/bin:$PATH"
test "$(uname -sm)" = 'Linux x86_64'
mkdir -p "$HOME/.ssh"
auth="$HOME/.ssh/authorized_keys"
test ! -L "$auth"
if ! test -e "$auth"; then touch "$auth"; fi
test -f "$auth" && test -O "$auth" || exit 1
if ! grep -Fq -- "$2" "$auth"; then
    printf '\n%s %s agentserve-workstation\n' "$1" "$2" >> "$auth"
fi
echo public-key-present
if ! command -v uv >/dev/null; then
    mkdir -p "$HOME/.local/bin" "$HOME/.cache"
    temp=$(mktemp -d "$HOME/.cache/agentserve-uv.XXXXXXXX")
    archive="$temp/uv.tar.gz"
    curl --fail --location --silent --show-error --connect-timeout 15 --max-time 180 \
        https://github.com/astral-sh/uv/releases/download/0.9.30/uv-x86_64-unknown-linux-gnu.tar.gz \
        -o "$archive"
    echo "8b3762374972daa7a74bbc6896cc73229ca69a07403dd9f9ea3805a51ffd7582  $archive" | sha256sum -c -
    tar -xzf "$archive" -C "$temp" --strip-components=1 uv-x86_64-unknown-linux-gnu/uv
    chmod 700 "$temp/uv"
    ln "$temp/uv" "$HOME/.local/bin/uv"
    rm -- "$archive" "$temp/uv"
    rmdir "$temp"
fi
uv --version
"""


def main():
    pub = (Path.home() / ".ssh" / "id_ed25519.pub").read_text(encoding="ascii").split()
    if len(pub) < 2 or pub[0] != "ssh-ed25519" or not re.fullmatch(r"[A-Za-z0-9+/=]+", pub[1]):
        raise SystemExit("Expected an existing Ed25519 public key")
    ssh = ["ssh", *ssh_options()]
    setup = subprocess.run([*ssh, ALIAS, "bash -s -- ssh-ed25519 " + pub[1]],
                           input=INSTALL.encode("ascii"))
    key = subprocess.run([*ssh, "-o", "BatchMode=yes", "-o", "PreferredAuthentications=publickey",
                          ALIAS, 'echo key-login-ok; export PATH="$HOME/.local/bin:$PATH"; uv --version'])
    print("setup exit", setup.returncode, "key/uv check exit", key.returncode)
    return setup.returncode or key.returncode


if __name__ == "__main__":
    raise SystemExit(main())
