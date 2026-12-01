"""Tests for the tracked-binary guard in ``tools/check_binaries.py``."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
GIT = shutil.which("git") or "git"
MAX_FILE = 1024
MAX_TOTAL = 4096


@pytest.fixture
def check_binaries(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    import check_binaries as module

    return module


def _tracked_repo(root: Path, files: dict) -> Path:
    subprocess.run([GIT, "init", "-q", str(root)], check=True)  # noqa: S603 - fixed args
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    subprocess.run([GIT, "-C", str(root), "add", "-A"], check=True)  # noqa: S603 - fixed args
    return root


def test_text_files_pass(check_binaries, tmp_path):
    root = _tracked_repo(
        tmp_path, {"src/notes.py": b"print('hi')\n", "README.md": b"#\n"}
    )

    assert check_binaries.violations(root, MAX_FILE, MAX_TOTAL) == []


def test_binary_without_a_known_suffix_is_flagged_outside_allowed_folders(
    check_binaries, tmp_path
):
    root = _tracked_repo(tmp_path, {"src/capture.iq": b"\x00\x01\x02" * 10})

    problems = check_binaries.violations(root, MAX_FILE, MAX_TOTAL)

    assert problems == ["src/capture.iq: binary file outside the allowed folders"]


def test_suffix_list_still_flags_text_named_as_binary(check_binaries, tmp_path):
    root = _tracked_repo(tmp_path, {"src/data.wv": b"plain text"})

    problems = check_binaries.violations(root, MAX_FILE, MAX_TOTAL)

    assert problems == ["src/data.wv: binary file outside the allowed folders"]


def test_small_binary_inside_allowed_folder_passes(check_binaries, tmp_path):
    root = _tracked_repo(tmp_path, {"tests/data/small.bin": b"\x00" * 100})

    assert check_binaries.violations(root, MAX_FILE, MAX_TOTAL) == []


def test_oversized_binary_inside_allowed_folder_is_flagged(check_binaries, tmp_path):
    root = _tracked_repo(tmp_path, {"tests/data/big.bin": b"\x00" * 2000})

    problems = check_binaries.violations(root, MAX_FILE, MAX_TOTAL)

    assert problems == ["tests/data/big.bin: 2000 bytes exceeds 1024"]


def test_total_size_of_allowed_folders_is_capped(check_binaries, tmp_path):
    root = _tracked_repo(
        tmp_path,
        {"tests/data/a.bin": b"\x00" * 1000, "docs/b.bin": b"\x00" * 1000},
    )

    problems = check_binaries.violations(root, MAX_FILE, max_total_bytes=1500)

    assert problems == [
        "allowed folders hold 2000 bytes of binary data, more than 1500"
    ]
