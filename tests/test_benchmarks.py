"""Tests for the benchmark harness in ``benchmarks/``."""

from __future__ import annotations

import json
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


def test_timings_returns_one_duration_for_each_call(scenarios, monkeypatch):
    # Start and stop reading of three calls: durations 3, 1 and 2 seconds.
    clock = iter([0.0, 3.0, 10.0, 11.0, 20.0, 22.0] * 2)
    monkeypatch.setattr(scenarios.time, "perf_counter", lambda: next(clock))

    assert scenarios.timings(lambda: None, repeat=3) == [3.0, 1.0, 2.0]
    assert scenarios.timeit(lambda: None, repeat=3) == 1.0


def test_compare_reports_the_change_of_each_shared_scenario(compare_script):
    base = _result(wv_load=1.0, wv_save=2.0, only_base=1.0)
    new = _result(wv_load=1.04, wv_save=1.0, only_new=1.0)

    rows = compare_script.compare(base, new)

    assert [row.name for row in rows] == ["wv_load", "wv_save"]
    assert rows[0].change_percent == pytest.approx(4.0)
    assert rows[1].change_percent == pytest.approx(-50.0)
    assert compare_script.missing_in_new(base, new) == ["only_base"]
    assert compare_script.only_in_new(base, new) == ["only_new"]


def test_compare_reports_the_change_of_the_medians(compare_script):
    base = {**_result(a=1.0, b=1.0), "median_seconds": {"a": 2.0, "b": 1.0}}
    new = {**_result(a=1.0, b=1.0), "median_seconds": {"a": 2.2, "b": 0.5}}

    rows = compare_script.compare(base, new)

    assert rows[0].median_change_percent == pytest.approx(10.0)
    assert rows[1].median_change_percent == pytest.approx(-50.0)
    no_median = compare_script.compare(_result(a=1.0), _result(a=1.0))
    assert no_median[0].median_change_percent is None


def test_judge_passes_within_the_limit_and_fails_above_it(compare_script):
    rows = compare_script.compare(
        _result(a=1.0, b=1.0, c=1.0), _result(a=1.04, b=1.06, c=0.5)
    )

    verdicts = compare_script.judge(rows, [], 5.0)

    assert [(v.row.name, v.passed, v.judged_by) for v in verdicts] == [
        ("a", True, "full"),
        ("b", False, "none"),
        ("c", True, "full"),
    ]
    assert [v.direction for v in verdicts] == ["slower", "equal", "faster"]


def test_the_focused_rerun_decides_for_a_scenario_over_the_limit(compare_script):
    rows = compare_script.compare(_result(a=1.0, b=1.0), _result(a=1.10, b=1.10))
    focused = compare_script.compare(_result(a=1.0, b=1.0), _result(a=1.01, b=1.09))

    verdicts = compare_script.judge(rows, focused, 5.0)

    assert [(v.passed, v.judged_by) for v in verdicts] == [
        (True, "focused"),
        (False, "focused"),
    ]
    assert verdicts[0].judged_change == pytest.approx(1.0)
    assert verdicts[1].direction == "slower"


def test_a_focused_result_does_not_overrule_a_scenario_within_the_limit(
    compare_script,
):
    rows = compare_script.compare(_result(a=1.0), _result(a=1.01))
    focused = compare_script.compare(_result(a=1.0), _result(a=2.0))

    (verdict,) = compare_script.judge(rows, focused, 5.0)

    assert verdict.passed and verdict.judged_by == "full"


def test_incomparable_names_every_difference(compare_script):
    base = {**_result(a=1.0), "processor": "p1"}
    new = {**_result(a=1.0), "processor": "p2", "samples": 20}

    lines = compare_script.incomparable(base, new)

    assert len(lines) == 2
    assert any("samples" in line for line in lines)
    assert any("processor" in line for line in lines)
    assert compare_script.incomparable(base, dict(base)) == []


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def _run(compare_script, *arguments):
    return compare_script.main([str(argument) for argument in arguments])


def test_compare_exit_status_is_0_when_every_scenario_passes(
    compare_script, tmp_path, capsys
):
    base = _write(tmp_path / "base.json", _result(a=1.0))
    new = _write(tmp_path / "new.json", _result(a=1.04))

    assert _run(compare_script, base, new) == 0
    assert "result: PASS" in capsys.readouterr().out


def test_compare_exit_status_is_1_for_a_scenario_over_the_limit(
    compare_script, tmp_path, capsys
):
    base = _write(tmp_path / "base.json", _result(a=1.0))
    new = _write(tmp_path / "new.json", _result(a=1.10))

    assert _run(compare_script, base, new) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "no focused rerun" in out
    assert _run(compare_script, base, new, "--limit", "15") == 0


def test_compare_uses_the_focused_files_for_a_scenario_over_the_limit(
    compare_script, tmp_path, capsys
):
    base = _write(tmp_path / "b.json", _result(a=1.0, b=1.0))
    new = _write(tmp_path / "n.json", _result(a=1.10, b=1.0))
    focused_base = _write(tmp_path / "fb.json", _result(a=1.0))
    focused_new = _write(tmp_path / "fn.json", _result(a=1.02))

    status = _run(
        compare_script,
        base,
        new,
        "--focused-base",
        focused_base,
        "--focused-new",
        focused_new,
    )

    assert status == 0
    assert "focused rerun decides" in capsys.readouterr().out


def test_compare_wants_both_focused_files_or_neither(compare_script, tmp_path):
    one = _write(tmp_path / "one.json", _result(a=1.0))

    with pytest.raises(SystemExit):
        _run(compare_script, one, one, "--focused-base", one)


def test_compare_fails_for_a_scenario_that_the_new_file_lacks(
    compare_script, tmp_path, capsys
):
    base = _write(tmp_path / "base.json", _result(a=1.0, b=1.0))
    new = _write(tmp_path / "new.json", _result(a=1.0, c=1.0))

    assert _run(compare_script, base, new) == 1
    out = capsys.readouterr().out
    assert "b is in the base file and missing" in out
    assert "c is only in the new file" in out


def test_compare_refuses_files_of_different_machines(compare_script, tmp_path, capsys):
    base = _write(tmp_path / "base.json", _result(a=1.0))
    other = {**_result(a=1.0), "samples": 20}
    new = _write(tmp_path / "new.json", other)

    assert _run(compare_script, base, new) == 2
    assert "samples" in capsys.readouterr().err


def test_compare_refuses_a_focused_file_of_another_run_size(
    compare_script, tmp_path, capsys
):
    base = _write(tmp_path / "b.json", _result(a=1.0))
    other = {**_result(a=1.0), "samples": 20}
    focused = _write(tmp_path / "f.json", other)

    status = _run(
        compare_script, base, base, "--focused-base", focused, "--focused-new", focused
    )

    assert status == 2
    assert "full and focused" in capsys.readouterr().err


def test_merge_refuses_results_of_different_processors(merge_script):
    other = _result(a=1.0)
    other["processor"] = "p2"
    first = {**_result(a=1.0), "processor": "p1"}

    with pytest.raises(ValueError, match="processor"):
        merge_script.merge([first, other], "m")


def test_merge_stores_the_note(merge_script):
    assert merge_script.merge([_result(a=1.0)], "m", "load 80 percent")["note"] == (
        "load 80 percent"
    )
    assert "note" not in merge_script.merge([_result(a=1.0)], "m")


def test_the_committed_results_pass_the_gate(compare_script, capsys):
    results = Path(__file__).parent.parent / "benchmarks" / "results"
    names = ("0.6", "0.7", "0.6-focused", "0.7-focused")
    paths = [results / f"{name}.json" for name in names]

    status = _run(
        compare_script,
        paths[0],
        paths[1],
        "--focused-base",
        paths[2],
        "--focused-new",
        paths[3],
    )

    assert status == 0, capsys.readouterr().out
