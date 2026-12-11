"""iqw and iq.tar savers write samples unchanged; iq.tar writes scale as volts."""

from __future__ import annotations

import io
import tarfile
import warnings

import numpy as np
import pytest

from RsWaveform.legacy import IqTar, Iqw
from RsWaveform.legacy.meta.defaults import DEFAULT_CLOCK_HZ

IQ = np.array([0.5 + 0.25j, -0.75 + 0.1j], dtype=np.complex64)
FORMATS = [(Iqw, "a.iqw"), (IqTar, "a.iq.tar")]


def _waveform(cls):
    wf = cls()
    wf.data[0] = IQ
    wf.meta[0]["clock"] = DEFAULT_CLOCK_HZ
    return wf


def _xml_text(raw: bytes) -> str:
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        members = [m for m in tar.getmembers() if m.name.endswith(".xml")]
        stream = tar.extractfile(members[0])
        assert stream is not None
        return stream.read().decode("utf-8")


@pytest.mark.parametrize("cls,name", FORMATS)
def test_gain_is_ignored_with_one_warning(tmp_path, cls, name):
    path = tmp_path / name
    with pytest.warns(UserWarning, match="no gain") as record:
        _waveform(cls).save(str(path), gain=0.5)
    assert len(record) == 1
    np.testing.assert_allclose(cls(file=str(path)).data[0], IQ, atol=1e-6)


def test_iqw_scale_is_ignored_with_one_warning(tmp_path):
    path = tmp_path / "a.iqw"
    with pytest.warns(UserWarning, match="no gain") as record:
        _waveform(Iqw).save(str(path), scale=2.0)
    assert len(record) == 1
    np.testing.assert_allclose(Iqw(file=str(path)).data[0], IQ, atol=1e-6)


@pytest.mark.parametrize("cls,name", FORMATS)
def test_default_save_does_not_warn(tmp_path, cls, name):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _waveform(cls).save(str(tmp_path / name))


def test_iqtar_scale_is_written_as_full_scale_volts():
    buf = io.BytesIO()
    _waveform(IqTar).save(buf, scale=2.5)
    assert '<ScalingFactor unit="V">2.5</ScalingFactor>' in _xml_text(buf.getvalue())


def test_iqtar_scale_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _waveform(IqTar).save(io.BytesIO(), scale=2.0)


def test_iqtar_scale_round_trip_doubles_loaded_samples():
    buf = io.BytesIO()
    _waveform(IqTar).save(buf, scale=2.0)
    buf.seek(0)
    loaded = IqTar(file=buf)
    np.testing.assert_allclose(loaded.data[0], 2 * IQ, atol=1e-6)


def test_default_iqtar_keeps_scaling_factor_one():
    buf = io.BytesIO()
    _waveform(IqTar).save(buf)
    assert '<ScalingFactor unit="V">1</ScalingFactor>' in _xml_text(buf.getvalue())


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_iqtar_scale_must_be_positive_and_finite(value):
    with pytest.raises(ValueError, match="scale"):
        _waveform(IqTar).save(io.BytesIO(), scale=value)
