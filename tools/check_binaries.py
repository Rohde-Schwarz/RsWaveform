"""Fail if oversized or unlisted binary files are tracked in git.

Real instrument files (possibly proprietary) must stay out of the repository;
point ``RSWAVEFORM_TESTDATA`` at a local corpus instead.

Usage: python tools/check_binaries.py [--max-bytes 1048576]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ALLOWED_DIRS = ("tests/data/", "tests/goldens/", "benchmarks/results/", "docs/")
BINARY_SUFFIXES = (".wv", ".iqw", ".tar", ".npz", ".npy", ".bin", ".float32")


def tracked_files(root: Path) -> list:
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True
    ).stdout
    return [name for name in out.decode().split("\0") if name]


def violations(root: Path, max_bytes: int) -> list:
    problems = []
    for name in tracked_files(root):
        path = root / name
        if not path.is_file():
            continue
        size = path.stat().st_size
        looks_binary = name.lower().endswith(BINARY_SUFFIXES)
        if looks_binary and not name.startswith(ALLOWED_DIRS):
            problems.append(f"{name}: binary file outside the allowed folders")
        elif looks_binary and size > max_bytes:
            problems.append(f"{name}: {size} bytes exceeds {max_bytes}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-bytes", type=int, default=1048576)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    problems = violations(root, args.max_bytes)
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
