"""The save warnings of ``write_many`` and ``convert`` come before a target is touched.

A filter that turns a warning into an error then makes the call raise and leaves every
target as it was, as it does for a single save.
"""

from __future__ import annotations

import gc
import os
import warnings
from pathlib import Path

import numpy as np
import pytest

import RsWaveform
from RsWaveform import WaveformItem, bulk
from RsWaveform.conversion import convert
from RsWaveform.errors import ClippingWarning, ClockNotStoredWarning
from RsWaveform.utility import file_handling
from RsWaveform.utility.file_handling import StagedBatch, StagedFile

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


def test_an_item_that_clips_and_then_fails_is_not_counted_in_the_warning(
    tmp_path, monkeypatch
):
    # The second file is encoded, and clipped, before its write fails.
    real = bulk._save_staged
    calls: list[int] = []

    def failing_after_encoding(name, staged, parent, options):
        real(name, staged, parent, options)
        calls.append(1)
        if len(calls) == 2:
            raise OSError("disk full")

    monkeypatch.setattr(bulk, "_save_staged", failing_after_encoding)
    items = [
        (tmp_path / "a.wv", item(LOUD)),
        (tmp_path / "late.wv", item(LOUD)),
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(RsWaveform.WriteManyError) as raised:
            RsWaveform.write_many(items)
    assert [index for index, _, _ in raised.value.errors] == [1]
    (clipping,) = [w for w in caught if issubclass(w.category, ClippingWarning)]
    assert "clipped 2 values" in str(clipping.message)
    assert "files" not in str(clipping.message)
    assert names(tmp_path) == ["a.wv"]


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


# -- an interrupt or any other exception ---------------------------------------------


class _Interrupt(BaseException):
    """Stands for ``KeyboardInterrupt``, which pytest would take as its own."""


def _no_resource_warning(caught: list[warnings.WarningMessage]) -> None:
    gc.collect()
    assert [w for w in caught if issubclass(w.category, ResourceWarning)] == []


@pytest.mark.parametrize("workers", [1, 3])
def test_an_interrupt_while_the_warnings_are_emitted_removes_the_staging(
    tmp_path, monkeypatch, workers
):
    items = [(tmp_path / f"{i}.wv", item(LOUD)) for i in range(4)]

    def interrupt(*args, **kwargs):
        raise _Interrupt

    monkeypatch.setattr("RsWaveform.bulk._emit_notices", interrupt)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(_Interrupt) as raised:
            RsWaveform.write_many(items, workers=workers)
        # The traceback keeps the frames alive; only an explicit cleanup removed them.
        assert raised.value.__traceback__ is not None
        assert names(tmp_path) == []
    _no_resource_warning(caught)


def test_an_interrupt_while_a_file_is_written_removes_the_staging(
    tmp_path, monkeypatch
):
    real = RsWaveform.bulk._save_staged
    calls: list[str] = []

    def save_staged(name, staged, parent, options):
        calls.append(staged.name)
        if len(calls) == 3:
            raise _Interrupt
        real(name, staged, parent, options)

    monkeypatch.setattr("RsWaveform.bulk._save_staged", save_staged)
    items = [(tmp_path / f"{i}.wv", item(QUIET)) for i in range(4)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(_Interrupt) as raised:
            RsWaveform.write_many(items)
        assert raised.value.__traceback__ is not None
        assert names(tmp_path) == []
    _no_resource_warning(caught)


def test_an_interrupt_while_the_files_are_moved_keeps_the_moved_and_drops_the_rest(
    tmp_path, monkeypatch
):
    real = StagedFile.commit
    moved: list[Path] = []

    def commit(self):
        if len(moved) == 2:
            raise _Interrupt
        real(self)
        moved.append(self._target)

    monkeypatch.setattr(StagedFile, "commit", commit)
    items = [(tmp_path / f"{i}.wv", item(QUIET)) for i in range(4)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(_Interrupt) as raised:
            RsWaveform.write_many(items)
        assert raised.value.__traceback__ is not None
        assert names(tmp_path) == ["0.wv", "1.wv"]
    _no_resource_warning(caught)


def test_a_batch_without_a_warning_format_moves_each_file_at_once(
    tmp_path, monkeypatch
):
    """An npz or iq.tar batch holds at most the file of one worker in staging."""
    seen: list[list[str]] = []
    real = StagedFile.commit

    def commit(self):
        seen.append([path.name for path in tmp_path.iterdir()])
        real(self)

    monkeypatch.setattr(StagedFile, "commit", commit)
    items = [(tmp_path / f"{i}.npz", item(QUIET)) for i in range(3)]
    RsWaveform.write_many(items)
    staging = [[n for n in listing if n.startswith(".rswaveform-")] for listing in seen]
    assert all(len(listing) == 1 for listing in staging)


def test_a_batch_with_a_warning_format_stages_every_file_first(tmp_path, monkeypatch):
    seen: list[list[str]] = []
    real = StagedFile.commit

    def commit(self):
        seen.append([path.name for path in tmp_path.iterdir()])
        real(self)

    monkeypatch.setattr(StagedFile, "commit", commit)
    items = [(tmp_path / f"{i}.wv", item(QUIET)) for i in range(3)]
    RsWaveform.write_many(items)
    staging = [[n for n in listing if n.startswith(".rswaveform-")] for listing in seen]
    assert len(staging[0]) == 3


@pytest.mark.parametrize("failing", ["emit", "commit"])
def test_convert_removes_the_staging_when_the_call_is_interrupted(
    tmp_path, monkeypatch, failing
):
    source = tmp_path / "quiet.npz"
    RsWaveform.write_many([(source, item(QUIET))])

    def interrupt(*args, **kwargs):
        raise _Interrupt

    if failing == "emit":
        monkeypatch.setattr(
            "RsWaveform.utility.save_notices.SaveNotices.emit", interrupt
        )
    else:
        monkeypatch.setattr(StagedFile, "commit", interrupt)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(_Interrupt) as raised:
            convert(source, tmp_path / "quiet.wv")
        assert raised.value.__traceback__ is not None
        assert names(tmp_path) == ["quiet.npz"]
    _no_resource_warning(caught)


# -- the batch ---------------------------------------------------------------------


def test_a_batch_discards_what_is_not_committed_when_the_block_is_left(tmp_path):
    with pytest.raises(RuntimeError):
        with StagedBatch(2) as batch:
            batch.stage(0, tmp_path / "a.txt", write_text("a"))
            batch.stage(1, tmp_path / "b.txt", write_text("b"))
            raise RuntimeError("stop")
    assert names(tmp_path) == []


def test_a_batch_commits_every_slot_and_reports_a_failed_move(tmp_path, monkeypatch):
    real = os.replace

    def replace(source, target):
        if Path(target).name == "b.txt":
            raise PermissionError("no")
        return real(source, target)

    monkeypatch.setattr(file_handling.os, "replace", replace)
    with StagedBatch(3) as batch:
        for index, name in enumerate(["a.txt", "b.txt", "c.txt"]):
            batch.stage(index, tmp_path / name, write_text(name))
        failures = batch.commit()
    assert [(index, type(error)) for index, error in failures] == [(1, PermissionError)]
    assert names(tmp_path) == ["a.txt", "c.txt"]


def test_a_batch_without_hold_moves_the_file_at_once(tmp_path):
    with StagedBatch(1) as batch:
        batch.stage(0, tmp_path / "a.txt", write_text("a"), hold=False)
        assert names(tmp_path) == ["a.txt"]
        assert batch.commit() == []


def test_a_failing_write_leaves_the_slot_empty(tmp_path):
    def write(path: Path) -> None:
        raise RuntimeError("stop")

    with StagedBatch(1) as batch:
        with pytest.raises(RuntimeError):
            batch.stage(0, tmp_path / "a.txt", write)
        assert batch.commit() == []
    assert names(tmp_path) == []


def test_an_interrupt_during_the_commit_of_a_batch_discards_the_rest(
    tmp_path, monkeypatch
):
    # No ``with`` block here: the commit alone must remove what it did not move.
    real = os.replace

    def replace(source, target):
        if Path(target).name == "b.txt":
            raise _Interrupt
        return real(source, target)

    monkeypatch.setattr(file_handling.os, "replace", replace)
    batch = StagedBatch(3)
    for index, name in enumerate(["a.txt", "b.txt", "c.txt"]):
        batch.stage(index, tmp_path / name, write_text(name))
    with pytest.raises(_Interrupt) as raised:
        batch.commit()
    assert raised.value.__traceback__ is not None
    assert names(tmp_path) == ["a.txt"]


def test_a_discard_that_fails_is_not_repeated_for_the_same_file(tmp_path, monkeypatch):
    calls: list[int] = []
    real = StagedFile.discard

    def discard(self):
        calls.append(1)
        real(self)
        if len(calls) == 1:
            raise OSError("busy")

    batch = StagedBatch(1)
    batch.stage(0, tmp_path / "a.txt", write_text("a"))
    monkeypatch.setattr(StagedFile, "discard", discard)
    with pytest.raises(OSError):
        batch.discard()
    batch.discard()
    assert calls == [1]
