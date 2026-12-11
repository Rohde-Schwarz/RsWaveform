"""Tests for the benchmark harness in ``benchmarks/``."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ._deprecated import allow_deprecated_name

# The scripts in `benchmarks/` read the old names of the legacy classes.
pytestmark = allow_deprecated_name("IqTar", "RsWaveform", "storage.Storage")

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


@pytest.fixture
def run_script(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    import run

    return run


def test_check_overwrite_refuses_existing_result_without_force(run_script, tmp_path):
    target = tmp_path / "before.json"
    target.write_text("{}", encoding="utf-8")

    with pytest.raises(FileExistsError, match="--force"):
        run_script.check_overwrite(target, force=False)


def test_check_overwrite_allows_existing_result_with_force(run_script, tmp_path):
    target = tmp_path / "before.json"
    target.write_text("{}", encoding="utf-8")

    run_script.check_overwrite(target, force=True)


def test_check_overwrite_allows_a_new_result_file(run_script, tmp_path):
    run_script.check_overwrite(tmp_path / "after.json", force=False)


def test_environment_records_the_version_and_machine(run_script):
    env = run_script.environment()

    assert {"rswaveform", "python", "numpy", "platform", "processor"} <= set(env)
