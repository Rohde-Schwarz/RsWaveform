"""The save warnings of ``write_many`` and ``convert`` come before a target is touched.

A filter that turns a warning into an error then makes the call raise and leaves every
target as it was, as it does for a single save.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pytest

import RsWaveform
from RsWaveform import WaveformItem
from RsWaveform.conversion import convert
from RsWaveform.errors import ClippingWarning, ClockNotStoredWarning
from RsWaveform.utility import file_handling
from RsWaveform.utility.file_handling import StagedFile

LOUD = np.array([1.5 + 0.0j, 0.2 + 2.0j, -0.1 - 0.1j])
QUIET = np.array([0.5 + 0.25j, -0.5 - 0.25j])


def item(array: np.ndarray, clock: float = 1e6) -> WaveformItem:
    return {"data": array.astype(np.complex64), "meta": {"clock": clock}}


def names(folder: Path) -> list[str]:
    """The names in ``folder``, hidden staging directories included."""
    return sorted(path.name for path in folder.iterdir())


def raising(category: type[Warning]):
    """Return a context in which ``category`` is an error."""
    context = warnings.catch_warnings()
    context.__enter__()
    warnings.simplefilter("ignore")
    warnings.simplefilter("error", category)
    return context


@pytest.fixture
def as_error():
    contexts = []

    def make(category):
        contexts.append(raising(category))

    yield make
    for context in reversed(contexts):
        context.__exit__(None, None, None)


# -- write_many ------------------------------------------------------------------------


@pytest.mark.parametrize("workers", [1, 3])
def test_write_many_with_an_error_filter_for_clipping_writes_no_file(
    tmp_path, as_error, workers
):
    items = [(tmp_path / f"{i}.wv", item(LOUD)) for i in range(4)]
    items.append((tmp_path / "quiet.wv", item(QUIET)))
    as_error(ClippingWarning)
    with pytest.raises(ClippingWarning):
        RsWaveform.write_many(items, workers=workers)
    assert names(tmp_path) == []


@pytest.mark.parametrize("workers", [1, 3])
def test_write_many_with_an_error_filter_for_the_clock_writes_no_file(
    tmp_path, as_error, workers
):
    items = [(tmp_path / f"{i}.iqw", item(QUIET, clock=2e6)) for i in range(3)]
    as_error(ClockNotStoredWarning)
    with pytest.raises(ClockNotStoredWarning):
        RsWaveform.write_many(items, workers=workers)
    assert names(tmp_path) == []


def test_write_many_with_an_error_filter_keeps_the_old_content(tmp_path, as_error):
    target = tmp_path / "old.wv"
    RsWaveform.write_many([(target, item(QUIET))])
    before = target.read_bytes()
    as_error(ClippingWarning)
    with pytest.raises(ClippingWarning):
        RsWaveform.write_many([(target, item(LOUD))])
    assert target.read_bytes() == before
    assert names(tmp_path) == ["old.wv"]


def test_write_many_without_a_warning_leaves_only_the_files(tmp_path):
    items = [(tmp_path / f"{i}.wv", item(QUIET)) for i in range(3)]
    paths = RsWaveform.write_many(items, workers=2)
    assert paths == [path for path, _ in items]
    assert names(tmp_path) == ["0.wv", "1.wv", "2.wv"]


def test_a_failing_item_does_not_stop_the_others_and_is_not_counted(tmp_path):
    bad = item(np.array([complex("nan"), 1]))
    items = [
        (tmp_path / "a.wv", item(LOUD)),
        (tmp_path / "bad.wv", bad),
        (tmp_path / "b.wv", item(QUIET)),
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(RsWaveform.WriteManyError) as raised:
            RsWaveform.write_many(items)
    assert [index for index, _, _ in raised.value.errors] == [1]
    clipping = [w for w in caught if issubclass(w.category, ClippingWarning)]
    assert len(clipping) == 1
    assert "files" not in str(clipping[0].message)
    assert names(tmp_path) == ["a.wv", "b.wv"]


def test_a_failing_item_and_an_error_filter_write_no_file(tmp_path, as_error):
    items = [
        (tmp_path / "a.wv", item(LOUD)),
        (tmp_path / "bad.wv", item(np.array([complex("nan"), 1]))),
    ]
    as_error(ClippingWarning)
    with pytest.raises(ClippingWarning):
        RsWaveform.write_many(items)
    assert names(tmp_path) == []


def test_a_failure_to_move_one_file_is_reported_and_the_others_are_written(
    tmp_path, monkeypatch
):
    real_replace = os.replace

    def replace(source, target):
        if Path(target).name == "stuck.wv":
            raise PermissionError("cannot replace")
        return real_replace(source, target)

    monkeypatch.setattr(file_handling.os, "replace", replace)
    items = [
        (tmp_path / "a.wv", item(QUIET)),
        (tmp_path / "stuck.wv", item(QUIET)),
        (tmp_path / "b.wv", item(QUIET)),
    ]
    with pytest.raises(RsWaveform.WriteManyError) as raised:
        RsWaveform.write_many(items, workers=2)
    ((index, target, error),) = raised.value.errors
    assert (index, target.name) == (1, "stuck.wv")
    assert isinstance(error, PermissionError)
    assert names(tmp_path) == ["a.wv", "b.wv"]


# -- convert ---------------------------------------------------------------------------


def test_convert_with_an_error_filter_for_clipping_writes_no_file(tmp_path, as_error):
    source = tmp_path / "loud.npz"
    RsWaveform.write_many([(source, item(LOUD))])
    as_error(ClippingWarning)
    # `raised` keeps the frames of `convert` alive: a staging directory that the
    # call did not remove itself would still be there.
    with pytest.raises(ClippingWarning) as raised:
        convert(source, tmp_path / "loud.wv")
    assert raised.value.__traceback__ is not None
    assert names(tmp_path) == ["loud.npz"]


def test_convert_with_an_error_filter_keeps_the_old_content(tmp_path, as_error):
    source = tmp_path / "loud.npz"
    RsWaveform.write_many([(source, item(LOUD))])
    target = tmp_path / "t.wv"
    RsWaveform.write_many([(target, item(QUIET))])
    before = target.read_bytes()
    as_error(ClippingWarning)
    # `raised` keeps the frames of `convert` alive: a staging directory that the
    # call did not remove itself would still be there.
    with pytest.raises(ClippingWarning) as raised:
        convert(source, target)
    assert raised.value.__traceback__ is not None
    assert target.read_bytes() == before
    assert names(tmp_path) == ["loud.npz", "t.wv"]


def test_convert_with_an_error_filter_for_the_clock_writes_no_file(tmp_path, as_error):
    source = tmp_path / "quiet.npz"
    RsWaveform.write_many([(source, item(QUIET, clock=2e6))])
    as_error(ClockNotStoredWarning)
    # `raised` keeps the frames of `convert` alive: a staging directory that the
    # call did not remove itself would still be there.
    with pytest.raises(ClockNotStoredWarning) as raised:
        convert(source, tmp_path / "quiet.iqw")
    assert raised.value.__traceback__ is not None
    assert names(tmp_path) == ["quiet.npz"]


def test_convert_without_a_warning_leaves_only_the_target(tmp_path):
    source = tmp_path / "quiet.npz"
    RsWaveform.write_many([(source, item(QUIET))])
    convert(source, tmp_path / "quiet.wv")
    assert names(tmp_path) == ["quiet.npz", "quiet.wv"]


# -- the staged file -------------------------------------------------------------------


def write_text(text: str):
    return lambda path: path.write_text(text)


def test_a_staged_file_touches_the_target_only_on_commit(tmp_path):
    target = tmp_path / "t.txt"
    target.write_text("old")
    staged = StagedFile(target, write_text("new"))
    assert target.read_text() == "old"
    staged.commit()
    assert target.read_text() == "new"
    assert names(tmp_path) == ["t.txt"]


def test_a_discarded_staged_file_leaves_the_target_and_no_directory(tmp_path):
    target = tmp_path / "t.txt"
    target.write_text("old")
    StagedFile(target, write_text("new")).discard()
    assert target.read_text() == "old"
    assert names(tmp_path) == ["t.txt"]


def test_a_failing_write_removes_the_directory_and_raises(tmp_path):
    def write(path: Path) -> None:
        path.write_text("partial")
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        StagedFile(tmp_path / "t.txt", write)
    assert names(tmp_path) == []


def test_the_staged_file_keeps_the_name_of_the_target(tmp_path):
    seen: list[str] = []

    def write(path: Path) -> None:
        seen.append(path.name)
        path.write_text("")

    StagedFile(tmp_path / "name.wv", write).discard()
    assert seen == ["name.wv"]


def test_a_failing_commit_removes_the_directory(tmp_path, monkeypatch):
    staged = StagedFile(tmp_path / "t.txt", write_text("new"))

    def replace(source, target):
        raise PermissionError("cannot replace")

    monkeypatch.setattr(file_handling.os, "replace", replace)
    with pytest.raises(PermissionError):
        staged.commit()
    assert names(tmp_path) == []


def test_replace_with_staged_moves_the_file_and_keeps_the_target_on_failure(tmp_path):
    target = tmp_path / "t.txt"
    target.write_text("old")

    def failing(path: Path) -> None:
        path.write_text("partial")
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        file_handling.replace_with_staged(target, failing)
    assert target.read_text() == "old"
    file_handling.replace_with_staged(target, write_text("new"))
    assert target.read_text() == "new"
    assert names(tmp_path) == ["t.txt"]
