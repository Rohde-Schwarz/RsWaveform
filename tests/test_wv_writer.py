"""Tests for the streaming wv writer (issue #35)."""

from __future__ import annotations

import io

import numpy as np
import pytest

import RsWaveform
from RsWaveform.wv.writer import WvWriter

from ._wvhelp import payload_codes


def _chunks():
    rng = np.random.default_rng(5)
    data = (rng.uniform(-0.9, 0.9, 3000) + 1j * rng.uniform(-0.9, 0.9, 3000)).astype(
        np.complex64
    )
    return data, [data[:1000], data[1000:2500], data[2500:]]


def test_streamed_file_equals_one_shot_save(tmp_path):
    data, parts = _chunks()
    path = tmp_path / "s.wv"
    with WvWriter(str(path), clock=1e6) as writer:
        for part in parts:
            writer.write(part)
    one = RsWaveform.RsWaveform()
    one.data[0] = data
    one.meta[0]["clock"] = 1e6
    expected = one.tobytes()
    streamed = path.read_bytes()
    np.testing.assert_array_equal(payload_codes(streamed), payload_codes(expected))
    back = RsWaveform.RsWaveform(file=str(path))
    assert len(back.data[0]) == 3000
    assert back.meta[0]["samples"] == 3000


def test_level_offs_matches_one_shot_computation(tmp_path):
    data, parts = _chunks()
    path = tmp_path / "s.wv"
    with WvWriter(str(path), clock=1e6) as writer:
        for part in parts:
            writer.write(part)
    back = RsWaveform.RsWaveform(file=str(path))
    from RsWaveform.utility.dsp import calculate_peak, calculate_rms

    assert back.meta[0]["peak"] == pytest.approx(-calculate_peak(data), abs=1e-5)
    assert back.meta[0]["rms"] == pytest.approx(-calculate_rms(data), abs=1e-5)


class _Sink(io.RawIOBase):
    """Non-seekable, write-only target (pipe or socket stand-in)."""

    def __init__(self):
        super().__init__()
        self.chunks = []

    def writable(self):
        return True

    def write(self, b):
        self.chunks.append(bytes(b))
        return len(b)

    def getvalue(self):
        return b"".join(self.chunks)


def test_non_seekable_target_needs_declared_size():
    with pytest.raises(ValueError, match="samples"):
        WvWriter(_Sink(), clock=1e6)  # type: ignore[arg-type]


def test_non_seekable_target_needs_declared_levels():
    with pytest.raises(ValueError, match="rms"):
        WvWriter(_Sink(), clock=1e6, samples=10)  # type: ignore[arg-type]


def test_non_seekable_target_produces_loadable_file():
    data = np.array([0.5 + 0.25j, -0.5 - 0.25j, 1 + 0j, 0 - 1j], dtype=np.complex64)
    sink = _Sink()
    with WvWriter(
        sink, clock=1e6, samples=4, rms=3.0, peak=0.0  # type: ignore[arg-type]
    ) as writer:
        writer.write(data[:3])
        writer.write(data[3:])
    raw = sink.getvalue()
    assert b"{WAVEFORM-17:#" in raw
    back = RsWaveform.RsWaveform()
    back.frombytes(raw)
    assert back.meta[0]["samples"] == 4
    np.testing.assert_allclose(back.data[0], data, atol=1e-4)


def test_exception_in_with_block_does_not_finish_the_stream():
    buf = io.BytesIO()
    with pytest.raises(RuntimeError, match="boom"):
        with WvWriter(buf, clock=1e6, samples=4, rms=1.0, peak=1.0) as writer:
            writer.write(np.ones(2, dtype=np.complex64))
            raise RuntimeError("boom")
    assert not buf.closed
    assert not buf.getvalue().endswith(b"}")
    with pytest.raises(ValueError):
        writer.write(np.ones(2, dtype=np.complex64))


def test_declared_sample_count_is_enforced(tmp_path):
    with pytest.raises(ValueError):
        with WvWriter(str(tmp_path / "x.wv"), clock=1e6, samples=10) as writer:
            writer.write(np.zeros(4, dtype=np.complex64))


def test_clock_is_mandatory(tmp_path):
    with pytest.raises(ValueError):
        WvWriter(str(tmp_path / "x.wv"))


def test_stream_target_is_not_closed():
    buf = io.BytesIO()
    with WvWriter(buf, clock=1e6, samples=4, rms=1.0, peak=1.0) as writer:
        writer.write(np.ones(4, dtype=np.complex64))
    assert not buf.closed
    assert len(payload_codes(buf.getvalue())) == 4
