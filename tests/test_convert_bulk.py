"""Tests for format conversion (#16) and bulk writing (#37)."""

from __future__ import annotations

import re
from datetime import datetime

import numpy as np
import pytest

import RsWaveform
from RsWaveform import conversion as convert_module

from ._wvhelp import payload_codes


def _iq():
    rng = np.random.default_rng(2)
    return (rng.uniform(-0.8, 0.8, 200) + 1j * rng.uniform(-0.8, 0.8, 200)).astype(
        np.complex64
    )


def test_iqw_to_iqtar_to_wv_chain(tmp_path):
    iq = _iq()
    iqw_path = tmp_path / "a.iqw"
    w = RsWaveform.Iqw()
    w.data[0] = iq
    w.save(str(iqw_path))

    convert_module.iqw2iqtar(iqw_path, tmp_path / "a.iq.tar", clock=1e6)
    back_tar = RsWaveform.IqTar(file=str(tmp_path / "a.iq.tar"))
    np.testing.assert_array_equal(back_tar.data[0], iq)
    assert back_tar.meta[0]["clock"] == 1e6

    convert_module.iqtar2wv(tmp_path / "a.iq.tar", tmp_path / "a.wv")
    back_wv = RsWaveform.RsWaveform(file=str(tmp_path / "a.wv"))
    np.testing.assert_allclose(back_wv.data[0], iq, atol=2**-15)
    assert back_wv.meta[0]["clock"] == 1e6

    convert_module.wv2iqw(tmp_path / "a.wv", tmp_path / "b.iqw")
    again = RsWaveform.Iqw(file=str(tmp_path / "b.iqw"))
    np.testing.assert_allclose(again.data[0], iq, atol=2**-15)


def test_unknown_suffix_and_format():
    with pytest.raises(ValueError):
        convert_module.detect_format("x.bin")
    with pytest.raises(ValueError):
        convert_module.convert("a", "b", source_format="wv", target_format="nope")


def test_explicit_npz_target_keeps_the_requested_name(tmp_path):
    wf = RsWaveform.RsWaveform()
    wf.data[0] = _iq()
    wf.save(str(tmp_path / "a.wv"))

    target = tmp_path / "out.dat"
    convert_module.convert(tmp_path / "a.wv", target, target_format="npz", clock=1e6)

    assert target.exists()
    assert not (tmp_path / "out.dat.npz").exists()


def test_convert_missing_clock_for_iqw_source_raises(tmp_path):
    w = RsWaveform.Iqw()
    w.data[0] = _iq()
    w.save(str(tmp_path / "a.iqw"))
    with pytest.raises(ValueError):
        convert_module.iqw2wv(tmp_path / "a.iqw", tmp_path / "a.wv")


def test_write_many_threads_match_serial(tmp_path):
    items = [(tmp_path / f"w{i}.wv", _iq() * (i + 1) / 10) for i in range(8)]
    serial = RsWaveform.write_many(items, clock=1e6)
    threaded = RsWaveform.write_many(
        [(tmp_path / f"t{i}.wv", d) for i, (_, d) in enumerate(items)],
        workers=4,
        clock=1e6,
    )
    date_tag = rb"\{DATE:[^}]*\}"
    for left, right in zip(serial, threaded):
        # only the DATE tag may differ between the runs; every other byte must match
        assert re.sub(date_tag, b"", left.read_bytes()) == re.sub(
            date_tag, b"", right.read_bytes()
        )


def test_write_many_per_item_meta(tmp_path):
    path = tmp_path / "x.wv"
    RsWaveform.write_many([(path, _iq(), {"clock": 2e6})], clock=1e6)
    assert RsWaveform.RsWaveform(file=str(path)).meta[0]["clock"] == 2e6


FIXED_DATE = datetime(2020, 1, 2, 3, 4, 5)


def _date_tags(paths) -> set:
    tags = set()
    for path in paths:
        match = re.search(rb"\{DATE:([^}]*)\}", path.read_bytes())
        assert match, "no DATE tag"
        tags.add(match.group(1))
    return tags


def test_payload_codes_match_independent_quantization(tmp_path):
    data = _iq() * 0.9
    [path] = RsWaveform.write_many([(tmp_path / "q.wv", data)], clock=1e6)
    expected = np.stack(
        [np.round(data.real * 32767), np.round(data.imag * 32767)], axis=1
    ).astype("<i2")
    np.testing.assert_array_equal(payload_codes(path.read_bytes()), expected)


def test_write_many_returns_paths_in_input_order(tmp_path):
    names = [f"o{i}.wv" for i in range(6)]
    items = [(tmp_path / name, _iq()) for name in names]
    written = RsWaveform.write_many(items, workers=3, clock=1e6)
    assert [p.name for p in written] == names


@pytest.mark.parametrize("workers", [1, 3])
def test_failing_item_raises_value_error_in_both_modes(tmp_path, workers):
    items = [(tmp_path / "ok.wv", _iq()), (tmp_path / "bad.wv", _iq())]
    with pytest.raises(ValueError, match="Clock"):
        RsWaveform.write_many(
            [items[0], (items[1][0], items[1][1], {"clock": 0.0})],
            workers=workers,
        )


@pytest.mark.parametrize("item", [(("p.wv",)), ("p.wv", _iq(), {}, "extra")])
def test_malformed_item_is_rejected(tmp_path, item):
    bad = (tmp_path / item[0],) + tuple(item[1:])
    with pytest.raises(ValueError, match="item"):
        RsWaveform.write_many([bad], clock=1e6)


@pytest.mark.parametrize("workers", [0, -2])
def test_workers_below_one_is_rejected(tmp_path, workers):
    with pytest.raises(ValueError, match="workers"):
        RsWaveform.write_many([(tmp_path / "a.wv", _iq())], workers=workers, clock=1e6)


def test_duplicate_target_paths_are_rejected_before_writing(tmp_path):
    path = tmp_path / "dup.wv"
    items = [(path, _iq()), (str(path), _iq() * 0.5)]
    with pytest.raises(ValueError, match="duplicate"):
        RsWaveform.write_many(items, workers=2, clock=1e6)
    assert not path.exists()


def test_batch_files_share_one_date(tmp_path, monkeypatch):
    from RsWaveform import parent_storage as parent_module

    ticks = iter(range(1, 100))

    class _TickingClock:
        @staticmethod
        def now():
            return datetime(2020, 1, 1, 0, 0, next(ticks))

    monkeypatch.setattr(parent_module, "datetime", _TickingClock)
    items = [(tmp_path / f"d{i}.wv", _iq()) for i in range(3)]
    written = RsWaveform.write_many(items, clock=1e6)
    assert len(_date_tags(written)) == 1
