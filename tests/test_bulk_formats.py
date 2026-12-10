"""Global write_many: every registered format, forced formats and mixed batches."""

from __future__ import annotations

import contextlib
import warnings
from datetime import datetime

import numpy as np
import pytest

import RsWaveform
from RsWaveform import WaveformItem, bulk, iqtar, iqw, npz, wv
from RsWaveform.errors import ClockNotStoredWarning, WriteManyError

from ._wvhelp import payload_codes

LOADERS: dict = {
    ".wv": wv.Load,
    ".iqw": iqw.Load,
    ".iq.tar": iqtar.Load,
    ".npz": npz.Load,
}
FIXED_DATE = datetime(2026, 1, 2, 3, 4, 5)


def losing_the_clock():
    """Expect the warning of a save to iqw with the clock of the items."""
    return pytest.warns(ClockNotStoredWarning, match="iqw stores no clock")


HALF_GAIN_CODES = [[16384, 0], [-16384, 0], [8192, -8192], [0, 0]]


def _iq(seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.uniform(-0.8, 0.8, 64) + 1j * rng.uniform(-0.8, 0.8, 64)).astype(
        np.complex64
    )


def _item(samples: np.ndarray, **meta) -> WaveformItem:
    return {"data": samples, "meta": {"clock": 1e6, **meta}}


def _suffix(name: str) -> str:
    return name[name.index(".") :]


def _load(path):
    return LOADERS[_suffix(path.name)]().load(str(path)).storages[0]


def _assert_round_trip(path, expected):
    # npz keeps complex64 exactly; wv quantizes to int16, iqw and iq.tar store float32
    if _suffix(path.name) == ".npz":
        np.testing.assert_array_equal(_load(path).data, expected)
    else:
        np.testing.assert_allclose(_load(path).data, expected, atol=2**-15)


@pytest.mark.parametrize("suffix", list(LOADERS))
def test_write_many_writes_each_registered_format(tmp_path, suffix):
    path = tmp_path / f"a{suffix}"
    data = _iq()
    lost = losing_the_clock() if suffix == ".iqw" else contextlib.nullcontext()
    with lost:
        [written] = RsWaveform.write_many([(path, _item(data, date=FIXED_DATE))])
    assert written == path and path.exists()
    _assert_round_trip(path, data)


def test_forced_format_overrides_the_suffix(tmp_path):
    path = tmp_path / "capture.dat"
    RsWaveform.write_many([(path, _item(_iq()))], target_format="wv")
    assert payload_codes(path.read_bytes()).shape == (64, 2)


def test_npz_target_keeps_the_requested_name(tmp_path):
    path = tmp_path / "out.dat"
    RsWaveform.write_many([(path, _item(_iq()))], target_format="npz")
    assert path.exists()
    assert not (tmp_path / "out.dat.npz").exists()


def test_mixed_formats_in_one_call_keep_input_order(tmp_path):
    names = ["m.wv", "m.iqw", "m.iq.tar", "m.npz"]
    items = [(tmp_path / name, _item(_iq(i))) for i, name in enumerate(names)]
    with losing_the_clock():
        written = RsWaveform.write_many(items, workers=3)
    assert [p.name for p in written] == names
    for i, name in enumerate(names):
        _assert_round_trip(tmp_path / name, _iq(i))


def test_unknown_suffix_is_rejected_before_any_write(tmp_path):
    items = [(tmp_path / "ok.wv", _item(_iq())), (tmp_path / "x.bin", _item(_iq()))]
    with pytest.raises(ValueError, match="x.bin"):
        RsWaveform.write_many(items)
    assert list(tmp_path.iterdir()) == []


def test_unknown_forced_format_is_rejected_before_any_write(tmp_path):
    with pytest.raises(ValueError, match="nope"):
        RsWaveform.write_many([(tmp_path / "a.wv", _item(_iq()))], target_format="nope")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("workers", [0, -1])
@pytest.mark.parametrize("suffix", list(LOADERS))
def test_workers_below_one_is_rejected_for_every_format(tmp_path, suffix, workers):
    with pytest.raises(ValueError, match="workers"):
        RsWaveform.write_many(
            [(tmp_path / f"a{suffix}", _item(_iq()))], workers=workers
        )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["d.npz", "d.iqw"])
def test_duplicate_targets_are_rejected_for_every_format(tmp_path, name):
    path = tmp_path / name
    with pytest.raises(ValueError, match="duplicate"):
        RsWaveform.write_many([(path, _item(_iq())), (str(path), _item(_iq()))])
    assert not path.exists()


def test_failed_iqtar_item_is_collected_and_the_others_are_written(tmp_path):
    ok, bad = tmp_path / "ok.iqw", tmp_path / "bad.iq.tar"
    items: list = [(ok, _item(_iq())), (bad, _item(_iq(), clock=0.0))]
    with losing_the_clock(), pytest.raises(WriteManyError) as info:
        RsWaveform.write_many(items)
    [(index, target, _)] = info.value.errors
    assert (index, target) == (1, bad)
    assert ok.exists() and not bad.exists()
    assert [p.name for p in tmp_path.iterdir()] == ["ok.iqw"]


def test_interrupted_npz_write_leaves_no_partial_file(tmp_path, monkeypatch):
    def broken_savez(file, **arrays):
        file.write(b"PK-partial")
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez_compressed", broken_savez)
    path = tmp_path / "half.npz"
    with pytest.raises(WriteManyError):
        RsWaveform.write_many([(path, _item(_iq()))])
    assert list(tmp_path.iterdir()) == []


def test_failed_iqtar_write_keeps_the_old_target(tmp_path, monkeypatch):
    path = tmp_path / "keep.iq.tar"
    RsWaveform.write_many([(path, _item(_iq(1)))])
    before = path.read_bytes()

    def broken_xml(self, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(iqtar.save.Save, "_build_xml", broken_xml)
    with pytest.raises(WriteManyError):
        RsWaveform.write_many([(path, _item(_iq(2)))])
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["keep.iq.tar"]


def test_iqw_ignores_gain_with_a_warning(tmp_path):
    path = tmp_path / "a.iqw"
    with losing_the_clock(), pytest.warns(UserWarning, match="stores no gain"):
        RsWaveform.write_many([(path, _item(_iq()))], gain=0.5)
    np.testing.assert_array_equal(_load(path).data, _iq())


def test_gain_reaches_wv_items_in_a_mixed_call(tmp_path):
    samples = np.array([1, -1, 0.5 - 0.5j, 0], dtype=np.complex64)
    wv_path, iqw_path = tmp_path / "g.wv", tmp_path / "g.iqw"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        RsWaveform.write_many(
            [(wv_path, _item(samples)), (iqw_path, _item(samples))], gain=0.5
        )
    np.testing.assert_array_equal(payload_codes(wv_path.read_bytes()), HALF_GAIN_CODES)


def test_threaded_and_serial_results_match_for_every_format(tmp_path):
    def run(folder, workers):
        folder.mkdir()
        items = [
            (folder / f"f{i}{s}", _item(_iq(i), date=FIXED_DATE))
            for i, s in enumerate(LOADERS)
        ]
        with losing_the_clock():
            return RsWaveform.write_many(items, workers=workers)

    serial = run(tmp_path / "serial", 1)
    threaded = run(tmp_path / "threaded", 4)
    assert [p.name for p in serial] == [p.name for p in threaded]
    for left, right in zip(serial, threaded, strict=True):
        np.testing.assert_array_equal(_load(left).data, _load(right).data)


def test_root_write_many_is_the_global_function():
    assert RsWaveform.write_many is bulk.write_many


def test_wv_alias_forces_wv_for_any_suffix(tmp_path):
    from RsWaveform.wv import write_many as wv_write_many

    path = tmp_path / "legacy.dat"
    wv_write_many([(path, _item(_iq()))])
    assert payload_codes(path.read_bytes()).shape == (64, 2)


def test_wv_alias_rejects_a_target_format_keyword_before_writing(tmp_path):
    from RsWaveform.wv import write_many as wv_write_many

    with pytest.raises(TypeError, match="target_format"):
        wv_write_many(
            [(tmp_path / "a.iqw", _item(_iq()))],
            target_format="iqw",  # ty: ignore[unknown-argument]
        )
    assert list(tmp_path.iterdir()) == []


def test_format_keyword_is_item_metadata(tmp_path):
    path = tmp_path / "meta.npz"
    RsWaveform.write_many([(path, _item(_iq(), format="complex"))])
    loaded = npz.Load().load(str(path))
    assert loaded.storages[0].meta["format"] == "complex"


def test_format_meta_does_not_change_the_format_from_the_suffix(tmp_path):
    path = tmp_path / "suffix.wv"
    RsWaveform.write_many([(path, _item(_iq(), format="npz"))])
    assert payload_codes(path.read_bytes()).shape == (64, 2)
