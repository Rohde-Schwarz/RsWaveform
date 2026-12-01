"""Tests for the golden-file generator in ``tools/``."""

from __future__ import annotations

from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"


@pytest.fixture
def make_goldens(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    import make_goldens as module

    return module


@pytest.mark.parametrize("version", ["0.5.0", "0.5.2"])
def test_check_version_accepts_a_05_release(make_goldens, version):
    make_goldens.check_version(version, allow_other=False)


@pytest.mark.parametrize("version", ["0.6.0", "0.5.1.dev61+g96bbb3da1", "unknown"])
def test_check_version_refuses_other_builds(make_goldens, version):
    with pytest.raises(SystemExit, match="0.5.0"):
        make_goldens.check_version(version, allow_other=False)


def test_check_version_allows_other_builds_with_the_flag(make_goldens):
    make_goldens.check_version("0.6.0", allow_other=True)
