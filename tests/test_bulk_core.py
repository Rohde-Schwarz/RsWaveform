"""Shared worker core and the bulk error classes."""

from __future__ import annotations

import pytest

import RsWaveform
from RsWaveform import errors
from RsWaveform.bulk import _run_many


@pytest.mark.parametrize("name", ["BulkError", "WriteManyError", "ReadManyError"])
def test_bulk_error_classes_are_exported_from_package_root(name):
    assert name in RsWaveform.__all__
    assert getattr(RsWaveform, name) is getattr(errors, name)


@pytest.mark.parametrize("cls", [errors.BulkError, errors.WriteManyError])
def test_bulk_errors_are_package_errors_and_value_errors(cls):
    assert issubclass(cls, errors.RsWaveformError)
    assert issubclass(cls, ValueError)


def test_write_and_read_errors_share_the_bulk_base():
    assert issubclass(errors.WriteManyError, errors.BulkError)
    assert issubclass(errors.ReadManyError, errors.BulkError)


@pytest.mark.parametrize("workers", [1, 4])
def test_run_many_returns_values_in_input_order(workers):
    values, failures = _run_many(range(6), lambda n: n * n, workers)
    assert values == [0, 1, 4, 9, 16, 25]
    assert failures == []


@pytest.mark.parametrize("workers", [1, 4])
def test_run_many_collects_failures_and_keeps_the_other_results(workers):
    def run(number):
        if number % 2:
            raise OSError(number)
        return number

    values, failures = _run_many(range(4), run, workers)

    assert values == [0, None, 2, None]
    assert [index for index, _ in failures] == [1, 3]
    assert all(isinstance(error, OSError) for _, error in failures)


@pytest.mark.parametrize("workers", [0, -1])
def test_run_many_rejects_workers_below_one_before_running(workers):
    calls = []
    with pytest.raises(ValueError, match="workers"):
        _run_many([1], lambda job: calls.append(job), workers)
    assert calls == []


def test_bulk_error_summary_names_the_action_and_first_failure():
    error = errors.BulkError([(2, "x.wv", OSError("disk"))], 5, "processed")
    assert "1 of 5 files could not be processed" in str(error)
    assert "item 2" in str(error) and "disk" in str(error)
    assert error.errors == [(2, "x.wv", error.errors[0][2])]


def test_read_many_error_keeps_the_successful_results():
    error = errors.ReadManyError([(1, "b.wv", OSError("gone"))], 2, ["a", None])
    assert error.results == ["a", None]
    assert "could not be read" in str(error)
