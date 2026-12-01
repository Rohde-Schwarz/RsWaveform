"""Tests for format conversion (#16) and bulk writing (#37)."""

from __future__ import annotations

import numpy as np
import pytest

import RsWaveform
from RsWaveform import conversion as convert_module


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
    items = [(tmp_path / f"w{i}.wv", _iq() * (i + 1) / 10) for i in range(6)]
    serial = RsWaveform.write_many(items, clock=1e6)
    first = [p.read_bytes() for p in serial]
    threaded = RsWaveform.write_many(
        [(tmp_path / f"t{i}.wv", d) for i, (_, d) in enumerate(items)],
        workers=3,
        clock=1e6,
    )
    for a, b in zip(first, (p.read_bytes() for p in threaded)):
        # only the DATE tag may differ between the runs
        assert a.split(b"{CLOCK")[1] == b.split(b"{CLOCK")[1]


def test_write_many_per_item_meta(tmp_path):
    path = tmp_path / "x.wv"
    RsWaveform.write_many([(path, _iq(), {"clock": 2e6})], clock=1e6)
    assert RsWaveform.RsWaveform(file=str(path)).meta[0]["clock"] == 2e6
