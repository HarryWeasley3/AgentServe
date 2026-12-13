"""Materialize the pinned Mini-SGLang checkout without importing GPU packages."""
from pathlib import Path
import subprocess
import tempfile

from v01 import COMMIT, verify_source

URL = "https://github.com/sgl-project/mini-sglang.git"


def main():
    src = Path(__file__).resolve().parents[1] / "third_party" / "mini-sglang"
    if not src.exists():
        src.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=src.parent) as folder:
            tmp = Path(folder) / "source"

            def git(*args):
                subprocess.run(["git", "-C", str(tmp), *args], check=True)

            subprocess.run(["git", "init", "-q", str(tmp)], check=True)
            git("remote", "add", "origin", URL)
            git("fetch", "--depth=1", "origin", COMMIT)
            git("checkout", "--detach", COMMIT)
            verify_source(tmp)
            tmp.rename(src)
    verify_source(src)
    if subprocess.check_output(["git", "-C", str(src), "remote", "get-url", "origin"],
                               text=True).strip() != URL:
        raise SystemExit("Unexpected Mini-SGLang origin. Inspect the checkout.")


if __name__ == "__main__":
    main()
