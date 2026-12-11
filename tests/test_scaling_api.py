"""Gain and the deprecated scale argument of the wv saving API."""

from __future__ import annotations

import inspect
import io
import warnings
from datetime import datetime

import numpy as np
import pytest

from RsWaveform import WaveformItem, WvWriter, convert, write_many
from RsWaveform.legacy import RsWaveform

from ._wvhelp import payload_codes

SAMPLES = np.array([1, -1, 0.5 - 0.5j, 0], dtype=np.complex64)
HALF_GAIN_CODES = [[16384, 0], [-16384, 0], [8192, -8192], [0, 0]]


def _wv(samples: np.ndarray = SAMPLES) -> RsWaveform:
    wv = RsWaveform()
    wv.data[0] = samples
    wv.meta[0]["clock"] = 1e6
    wv.meta[0]["date"] = datetime(2026, 1, 1, 12, 0, 0)
    return wv


def _bytes(wv: RsWaveform, **options) -> bytes:
    buf = io.BytesIO()
    wv.save(buf, **options)
    return buf.getvalue()


def test_gain_maps_samples_to_codes_with_fixed_full_scale_32767():
    codes = payload_codes(_bytes(_wv(), gain=0.5))
    np.testing.assert_array_equal(codes, HALF_GAIN_CODES)


def test_gain_one_is_byte_identical_to_default_save():
    assert _bytes(_wv(), gain=1.0) == _bytes(_wv())


@pytest.mark.parametrize("gain", [0.0, -0.5, 1.5, float("nan"), float("inf")])
def test_gain_outside_zero_to_one_is_rejected(gain):
    with pytest.raises(ValueError, match="gain"):
        _wv().save(io.BytesIO(), gain=gain)


def test_invalid_gain_does_not_create_the_file(tmp_path):
    path = tmp_path / "out.wv"
    with pytest.raises(ValueError, match="gain"):
        _wv().save(str(path), gain=0)
    assert not path.exists()


def test_scale_argument_emits_deprecation_warning():
    with pytest.warns(DeprecationWarning, match="scale"):
        _bytes(_wv(), scale=32767)


def test_scale_and_gain_together_are_rejected():
    with pytest.raises(ValueError, match="scale"):
        _wv().save(io.BytesIO(), scale=32768, gain=0.5)


def test_explicit_gain_one_with_scale_is_rejected():
    with pytest.raises(ValueError, match="scale"):
        _wv().save(io.BytesIO(), scale=32767, gain=1.0)


def test_gain_none_means_full_scale():
    assert _bytes(_wv(), gain=None) == _bytes(_wv())


def test_gain_defaults_to_none_in_the_signatures():
    from RsWaveform.wv.save import Save

    for func in (Save.save, WvWriter.__init__, write_many):
        assert inspect.signature(func).parameters["gain"].default is None


def test_default_save_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _bytes(_wv())


def test_writer_applies_gain(tmp_path):
    path = tmp_path / "writer.wv"
    with WvWriter(str(path), clock=1e6, gain=0.5) as writer:
        writer.write(SAMPLES)
    np.testing.assert_array_equal(payload_codes(path.read_bytes()), HALF_GAIN_CODES)


def test_writer_rejects_invalid_gain_without_leaving_files(tmp_path):
    path = tmp_path / "writer.wv"
    with pytest.raises(ValueError, match="gain"):
        WvWriter(str(path), clock=1e6, gain=2.0)
    assert not path.exists()
    assert not (tmp_path / "writer.wv.part").exists()


def test_writer_scale_argument_emits_deprecation_warning(tmp_path):
    path = tmp_path / "writer.wv"
    with pytest.warns(DeprecationWarning, match="scale"):
        with WvWriter(str(path), clock=1e6, scale=32767) as writer:
            writer.write(SAMPLES)


def _item(**meta) -> WaveformItem:
    return {"data": SAMPLES, "meta": {"clock": 1e6, **meta}}


def test_write_many_applies_gain(tmp_path):
    path = tmp_path / "many.wv"
    item = _item(date=datetime(2026, 1, 1, 12))
    write_many([(path, item)], gain=0.5)
    np.testing.assert_array_equal(payload_codes(path.read_bytes()), HALF_GAIN_CODES)


def test_write_many_rejects_invalid_gain_before_writing(tmp_path):
    paths = [tmp_path / "a.wv", tmp_path / "b.wv"]
    with pytest.raises(ValueError, match="gain"):
        write_many([(p, _item()) for p in paths], gain=-1.0)
    assert not any(p.exists() for p in paths)


def test_write_many_scale_argument_emits_deprecation_warning(tmp_path):
    with pytest.warns(DeprecationWarning, match="scale"):
        write_many([(tmp_path / "a.wv", _item())], scale=32767)


def test_convert_forwards_gain_to_wv_target(tmp_path):
    source = tmp_path / "source.wv"
    _wv().save(str(source))
    target = tmp_path / "target.wv"
    convert(source, target, save_options={"gain": 0.5})
    np.testing.assert_array_equal(payload_codes(target.read_bytes()), HALF_GAIN_CODES)
