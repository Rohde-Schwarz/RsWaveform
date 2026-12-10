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


@pytest.fixture
def compare_script(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    import compare

    return compare


@pytest.fixture
def merge_script(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    import merge

    return merge


def _result(**seconds: float) -> dict:
    return {
        "label": "x",
        "samples": 10,
        "repeat": 3,
        "rswaveform": "1",
        "python": "3",
        "numpy": "2",
        "platform": "p",
        "seconds": seconds,
    }


def test_compare_reports_the_change_of_each_shared_scenario(compare_script):
    base = _result(wv_load=1.0, wv_save=2.0, only_base=1.0)
    new = _result(wv_load=1.04, wv_save=1.0, only_new=1.0)

    rows = compare_script.compare(base, new)

    assert [row.name for row in rows] == ["wv_load", "wv_save"]
    assert rows[0].change_percent == pytest.approx(4.0)
    assert rows[1].change_percent == pytest.approx(-50.0)


def test_slower_than_keeps_only_scenarios_above_the_limit(compare_script):
    rows = compare_script.compare(
        _result(a=1.0, b=1.0, c=1.0), _result(a=1.04, b=1.06, c=0.5)
    )

    slow = compare_script.slower_than(rows, 5.0)

    assert [row.name for row in slow] == ["b"]


def test_format_table_marks_the_slower_scenarios(compare_script):
    rows = compare_script.compare(_result(a=1.0, b=1.0), _result(a=1.2, b=0.9))

    lines = compare_script.format_table(rows, 5.0).splitlines()

    assert lines[1].endswith("SLOWER")
    assert lines[2].endswith("ok")


def test_compare_exit_status_follows_the_limit(compare_script, tmp_path, monkeypatch):
    import json

    base, new = tmp_path / "base.json", tmp_path / "new.json"
    base.write_text(json.dumps(_result(a=1.0)), encoding="utf-8")
    new.write_text(json.dumps(_result(a=1.10)), encoding="utf-8")

    def run(limit: str) -> int:
        monkeypatch.setattr(
            "sys.argv", ["compare", str(base), str(new), "--limit", limit]
        )
        return compare_script.main()

    assert run("5") == 1
    assert run("15") == 0


def test_merge_keeps_the_best_timing_of_each_scenario(merge_script):
    merged = merge_script.merge(
        [_result(a=3.0, b=1.0), _result(a=2.0, b=4.0), _result(a=5.0, b=2.0)], "m"
    )

    assert merged["seconds"] == {"a": 2.0, "b": 1.0}
    assert merged["rounds"] == 3
    assert merged["label"] == "m"


def test_merge_refuses_results_of_different_builds(merge_script):
    other = _result(a=1.0)
    other["rswaveform"] = "2"

    with pytest.raises(ValueError, match="rswaveform"):
        merge_script.merge([_result(a=1.0), other], "m")


def test_merge_refuses_results_with_different_scenarios(merge_script):
    with pytest.raises(ValueError, match="scenarios"):
        merge_script.merge([_result(a=1.0), _result(b=1.0)], "m")


def test_merge_refuses_an_empty_list(merge_script):
    with pytest.raises(ValueError, match="nothing"):
        merge_script.merge([], "m")


def test_the_typed_scenarios_run_without_warnings(scenarios, tmp_path):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        built = scenarios.build(1_000, str(tmp_path))
        for run in built.values():
            run()

    assert {"wv_load", "npz_save", "model_iqw_save", "model_npz_load"} <= set(built)


def _with_spread(median: dict, worst: dict, **seconds: float) -> dict:
    return {**_result(**seconds), "median_seconds": median, "worst_seconds": worst}


def test_merge_keeps_the_median_of_the_medians_and_the_worst_time(merge_script):
    merged = merge_script.merge(
        [
            _with_spread({"a": 3.0}, {"a": 9.0}, a=1.0),
            _with_spread({"a": 5.0}, {"a": 4.0}, a=2.0),
            _with_spread({"a": 4.0}, {"a": 6.0}, a=3.0),
        ],
        "m",
    )

    assert merged["seconds"] == {"a": 1.0}
    assert merged["median_seconds"] == {"a": 4.0}
    assert merged["worst_seconds"] == {"a": 9.0}


def test_merge_leaves_out_the_spread_if_one_input_lacks_it(merge_script):
    merged = merge_script.merge(
        [_with_spread({"a": 3.0}, {"a": 9.0}, a=1.0), _result(a=2.0)], "m"
    )

    assert "median_seconds" not in merged and "worst_seconds" not in merged


def test_compare_reports_the_change_of_the_medians(compare_script):
    base = _with_spread({"a": 2.0, "b": 1.0}, {}, a=1.0, b=1.0)
    new = _with_spread({"a": 2.2, "b": 0.5}, {}, a=1.0, b=1.0)

    rows = compare_script.compare(base, new)
    table = compare_script.format_table(rows, 5.0)

    assert rows[0].median_change_percent == pytest.approx(10.0)
    assert rows[1].median_change_percent == pytest.approx(-50.0)
    assert "median change" in table.splitlines()[0]


def test_compare_has_no_median_change_without_medians(compare_script):
    rows = compare_script.compare(_result(a=1.0), _result(a=1.0))

    assert rows[0].median_change_percent is None
    assert "median" not in compare_script.format_table(rows, 5.0)


def test_timings_returns_one_duration_for_each_call(scenarios, monkeypatch):
    # Start and stop reading of three calls: durations 3, 1 and 2 seconds.
    clock = iter([0.0, 3.0, 10.0, 11.0, 20.0, 22.0] * 2)
    monkeypatch.setattr(scenarios.time, "perf_counter", lambda: next(clock))

    assert scenarios.timings(lambda: None, repeat=3) == [3.0, 1.0, 2.0]
    assert scenarios.timeit(lambda: None, repeat=3) == 1.0
