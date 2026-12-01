"""Tests for the benchmark harness in ``benchmarks/``."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


@pytest.fixture
def scenarios(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    import scenarios as module

    return module


def test_build_leaves_the_working_directory_alone(scenarios, tmp_path):
    before = os.getcwd()

    scenarios.build(1_000, str(tmp_path))

    assert os.getcwd() == before


def test_workspace_runs_inside_a_temporary_folder_and_removes_it(scenarios):
    before = os.getcwd()

    with scenarios.workspace() as work:
        assert Path(os.getcwd()).resolve() == Path(work).resolve()

    assert os.getcwd() == before
    assert not Path(work).exists()


def test_workspace_restores_the_working_directory_after_an_error(scenarios):
    before = os.getcwd()

    with pytest.raises(RuntimeError):
        with scenarios.workspace():
            raise RuntimeError("benchmark failed")

    assert os.getcwd() == before
