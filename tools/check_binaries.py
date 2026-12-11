"""Fail if oversized or unlisted binary files are tracked in git.

Real instrument files (possibly proprietary) must stay out of the repository;
point ``RSWAVEFORM_TESTDATA`` at a local corpus instead. A file counts as binary
when its name has a listed suffix or when its first KiB contains a NUL byte. Binary
files are allowed only in ``ALLOWED_DIRS``, each up to ``--max-bytes`` and all
together up to ``--max-total-bytes``.

Usage: python tools/check_binaries.py [--max-bytes 1048576] [--max-total-bytes 8388608]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ALLOWED_DIRS = ("tests/data/", "tests/goldens/", "benchmarks/results/", "docs/")
BINARY_SUFFIXES = (".wv", ".iqw", ".tar", ".npz", ".npy", ".bin", ".float32")
SNIFF_BYTES = 1024


def tracked_files(root: Path) -> list:
    """Return the names of the files that git tracks in ``root``."""
    git = shutil.which("git")
    if git is None:
        raise SystemExit("git was not found on PATH")
    out = subprocess.run(  # noqa: S603 - fixed arguments, the git found on PATH
        [git, "ls-files", "-z"], cwd=root, check=True, capture_output=True
    ).stdout
    return [name for name in out.decode().split("\0") if name]


def _is_binary(name: str, path: Path) -> bool:
    if name.lower().endswith(BINARY_SUFFIXES):
        return True
    with path.open("rb") as handle:
        return b"\0" in handle.read(SNIFF_BYTES)


def violations(root: Path, max_bytes: int, max_total_bytes: int) -> list:
    """Return one message for each tracked binary file that breaks a rule."""
    problems = []
    allowed_total = 0
    for name in tracked_files(root):
        path = root / name
        if not path.is_file() or not _is_binary(name, path):
            continue
        size = path.stat().st_size
        if not name.startswith(ALLOWED_DIRS):
            problems.append(f"{name}: binary file outside the allowed folders")
            continue
        allowed_total += size
        if size > max_bytes:
            problems.append(f"{name}: {size} bytes exceeds {max_bytes}")
    if allowed_total > max_total_bytes:
        problems.append(
            f"allowed folders hold {allowed_total} bytes of binary data, "
            f"more than {max_total_bytes}"
        )
    return problems


def main() -> int:
    """Check the repository that holds this script; return the exit code."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-bytes", type=int, default=1048576)
    parser.add_argument("--max-total-bytes", type=int, default=8388608)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    problems = violations(root, args.max_bytes, args.max_total_bytes)
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
