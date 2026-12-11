"""read_many: ordered results, forced formats, options and collected errors."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

import RsWaveform
from RsWaveform import WaveformItem, bulk
from RsWaveform.errors import BulkError, ReadManyError
from RsWaveform.legacy.meta.defaults import DEFAULT_CLOCK_HZ
from RsWaveform.legacy.parent_storage import ParentStorage

FIXED_DATE = datetime(2026, 1, 2, 3, 4, 5)


def _iq(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.uniform(-0.8, 0.8, 32) + 1j * rng.uniform(-0.8, 0.8, 32)).astype(
        np.complex64
    )


def _item(samples: np.ndarray) -> WaveformItem:
    return {"data": samples, "meta": {"clock": DEFAULT_CLOCK_HZ, "date": FIXED_DATE}}


def _write_all(folder, suffixes, workers=1):
    folder.mkdir(exist_ok=True)
    items = [
        (folder / f"r{i}{suffix}", _item(_iq(i))) for i, suffix in enumerate(suffixes)
    ]
    RsWaveform.write_many(items, workers=workers)
    return [path for path, _ in items]


def test_read_many_returns_loaded_storages_in_input_order(tmp_path):
    paths = _write_all(tmp_path, [".wv", ".iqw", ".iq.tar", ".npz"])
    results = RsWaveform.read_many(list(reversed(paths)))
    assert all(isinstance(result, ParentStorage) for result in results)
    for result, index in zip(results, [3, 2, 1, 0], strict=True):
        np.testing.assert_allclose(result.storages[0].data, _iq(index), atol=2**-15)


def test_read_many_threads_keep_the_order(tmp_path):
    paths = _write_all(tmp_path, [".wv"] * 10)
    serial = RsWaveform.read_many(paths, workers=1)
    threaded = RsWaveform.read_many(paths, workers=4)
    for index, (left, right) in enumerate(zip(serial, threaded, strict=True)):
        np.testing.assert_array_equal(left.storages[0].data, right.storages[0].data)
        np.testing.assert_allclose(right.storages[0].data, _iq(index), atol=2**-15)


def test_read_many_of_nothing_returns_an_empty_list():
    assert RsWaveform.read_many([]) == []


def test_forced_format_reads_a_file_with_any_suffix(tmp_path):
    [path] = _write_all(tmp_path, [".wv"])
    renamed = path.rename(tmp_path / "capture.dat")
    [result] = RsWaveform.read_many([renamed], target_format="wv")
    np.testing.assert_allclose(result.storages[0].data, _iq(0), atol=2**-15)


def test_load_options_are_forwarded_to_every_loader(tmp_path):
    paths = _write_all(tmp_path, [".wv", ".iqw"])
    results = RsWaveform.read_many(paths, dtype=np.complex128)
    assert results[0].storages[0].data.dtype == np.complex128


def test_failed_items_are_collected_and_the_others_are_returned(tmp_path):
    good = _write_all(tmp_path, [".wv", ".iqw"])
    missing = tmp_path / "missing.iqw"
    with pytest.raises(ReadManyError) as info:
        RsWaveform.read_many([good[0], missing, good[1]], workers=2)
    error = info.value
    assert [(index, target) for index, target, _ in error.errors] == [(1, missing)]
    assert error.results[1] is None
    np.testing.assert_allclose(error.results[0].storages[0].data, _iq(0), atol=2**-15)
    np.testing.assert_array_equal(error.results[2].storages[0].data, _iq(1))


@pytest.mark.filterwarnings("ignore::RsWaveform.errors.WvSpecWarning")
def test_corrupt_file_is_a_collected_value_error(tmp_path):
    bad = tmp_path / "bad.wv"
    bad.write_bytes(b"not a waveform file")
    with pytest.raises(ReadManyError) as info:
        RsWaveform.read_many([bad])
    [(index, target, error)] = info.value.errors
    assert (index, target) == (0, bad)
    assert isinstance(error, ValueError)


def test_unknown_suffix_is_rejected_before_reading_anything(tmp_path):
    good = _write_all(tmp_path, [".wv"])[0]
    with pytest.raises(ValueError, match="x.bin"):
        RsWaveform.read_many([good, tmp_path / "x.bin"])


def test_unknown_forced_format_is_rejected(tmp_path):
    good = _write_all(tmp_path, [".wv"])[0]
    with pytest.raises(ValueError, match="nope"):
        RsWaveform.read_many([good], target_format="nope")


@pytest.mark.parametrize("workers", [0, -3])
def test_workers_below_one_is_rejected(tmp_path, workers):
    good = _write_all(tmp_path, [".wv"])[0]
    with pytest.raises(ValueError, match="workers"):
        RsWaveform.read_many([good], workers=workers)


def test_read_many_error_is_a_bulk_error_and_package_error():
    assert issubclass(ReadManyError, BulkError)
    assert issubclass(ReadManyError, RsWaveform.RsWaveformError)
    assert issubclass(ReadManyError, ValueError)


def test_read_many_is_exported_from_the_root_and_shares_the_core():
    assert RsWaveform.read_many is bulk.read_many
    assert "read_many" in RsWaveform.__all__
