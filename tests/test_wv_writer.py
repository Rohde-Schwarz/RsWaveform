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
    one = RsWaveform.legacy.RsWaveform()
    one.data[0] = data
    one.meta[0]["clock"] = 1e6
    expected = one.tobytes()
    streamed = path.read_bytes()
    np.testing.assert_array_equal(payload_codes(streamed), payload_codes(expected))
    back = RsWaveform.legacy.RsWaveform(file=str(path))
    assert len(back.data[0]) == 3000
    assert back.meta[0]["samples"] == 3000


def test_empty_stream_writes_zero_level_offs_and_loads_back(tmp_path):
    path = tmp_path / "empty.wv"
    with WvWriter(str(path), clock=1e6):
        pass
    assert b"{LEVEL OFFS:0.000000,0.000000}" in path.read_bytes()
    back = RsWaveform.legacy.RsWaveform(file=str(path))
    assert len(back.data[0]) == 0


def test_level_offs_matches_one_shot_computation(tmp_path):
    data, parts = _chunks()
    path = tmp_path / "s.wv"
    with WvWriter(str(path), clock=1e6) as writer:
        for part in parts:
            writer.write(part)
    back = RsWaveform.legacy.RsWaveform(file=str(path))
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
        WvWriter(_Sink(), clock=1e6)  # ty: ignore[invalid-argument-type]


def test_non_seekable_target_needs_declared_levels():
    with pytest.raises(ValueError, match="rms"):
        WvWriter(_Sink(), clock=1e6, samples=10)  # ty: ignore[invalid-argument-type]


def test_non_seekable_target_produces_loadable_file():
    data = np.array([0.5 + 0.25j, -0.5 - 0.25j, 1 + 0j, 0 - 1j], dtype=np.complex64)
    sink = _Sink()
    with WvWriter(
        sink,  # ty: ignore[invalid-argument-type]
        clock=1e6,
        samples=4,
        rms=3.0,
        peak=0.0,
    ) as writer:
        writer.write(data[:3])
        writer.write(data[3:])
    raw = sink.getvalue()
    assert b"{WAVEFORM-17:#" in raw
    back = RsWaveform.legacy.RsWaveform()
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


def test_exception_in_with_block_leaves_no_file_at_target(tmp_path):
    path = tmp_path / "x.wv"
    with pytest.raises(RuntimeError, match="boom"):
        with WvWriter(str(path), clock=1e6) as writer:
            writer.write(np.ones(2, dtype=np.complex64))
            raise RuntimeError("boom")
    assert list(tmp_path.iterdir()) == []


def test_failed_write_keeps_a_previous_file(tmp_path):
    path = tmp_path / "x.wv"
    path.write_bytes(b"previous")
    with pytest.raises(RuntimeError):
        with WvWriter(str(path), clock=1e6) as writer:
            writer.write(np.ones(2, dtype=np.complex64))
            raise RuntimeError("boom")
    assert path.read_bytes() == b"previous"
    assert [p.name for p in tmp_path.iterdir()] == ["x.wv"]


def test_sample_count_mismatch_leaves_no_file_at_target(tmp_path):
    path = tmp_path / "x.wv"
    with pytest.raises(ValueError, match="declared"):
        with WvWriter(str(path), clock=1e6, samples=10) as writer:
            writer.write(np.zeros(4, dtype=np.complex64))
    assert list(tmp_path.iterdir()) == []


def test_successful_write_replaces_target_without_leftovers(tmp_path):
    path = tmp_path / "x.wv"
    path.write_bytes(b"previous")
    with WvWriter(str(path), clock=1e6) as writer:
        writer.write(np.ones(4, dtype=np.complex64))
    assert [p.name for p in tmp_path.iterdir()] == ["x.wv"]
    assert len(payload_codes(path.read_bytes())) == 4


def test_rejected_arguments_do_not_touch_the_target(tmp_path):
    path = tmp_path / "x.wv"
    path.write_bytes(b"previous")
    with pytest.raises(ValueError):
        WvWriter(str(path))  # no clock
    assert path.read_bytes() == b"previous"
    assert [p.name for p in tmp_path.iterdir()] == ["x.wv"]


@pytest.mark.parametrize(
    "meta",
    [
        {"encryption": "key"},
        {"encryption_flag": True},
        {"control_list": np.array([True, False])},
    ],
)
def test_unsupported_meta_is_rejected_not_dropped(tmp_path, meta):
    path = tmp_path / "x.wv"
    with pytest.raises(NotImplementedError, match="WvWriter"):
        WvWriter(str(path), clock=1e6, **meta)
    assert list(tmp_path.iterdir()) == []


def test_falsy_encryption_flag_is_accepted(tmp_path):
    with WvWriter(str(tmp_path / "x.wv"), clock=1e6, encryption_flag=False) as w:
        w.write(np.ones(2, dtype=np.complex64))


def test_level_offs_entry_counts_as_known_levels(tmp_path):
    data = np.array([0.5 + 0.25j, -0.5 - 0.25j, 1 + 0j, 0 - 1j], dtype=np.complex64)
    sink = _Sink()
    with WvWriter(
        sink,  # ty: ignore[invalid-argument-type]
        clock=1e6,
        samples=4,
        level_offs=(3.0, 0.0),
    ) as writer:
        writer.write(data)
    assert b"{LEVEL OFFS:3.000000,0.000000}" in sink.getvalue()


def test_level_offs_entry_is_kept_for_seekable_target(tmp_path):
    path = tmp_path / "x.wv"
    with WvWriter(str(path), clock=1e6, level_offs=(3.0, 0.0)) as writer:
        writer.write(np.ones(4, dtype=np.complex64))
    assert b"{LEVEL OFFS:3.000000,0.000000}" in path.read_bytes()


def test_writer_and_save_write_the_same_text_tags():
    """Both writers share one header layout, so their text tags must agree."""
    from datetime import datetime

    from RsWaveform.legacy.meta import Meta
    from RsWaveform.legacy.parent_storage import ParentStorage
    from RsWaveform.legacy.storage import Storage
    from RsWaveform.wv import Save
    from RsWaveform.wv._container import parse

    meta = {
        "type": "SMU-WV",
        "copyright": "R&S",
        "comment": "parity",
        "clock": 1e6,
        "reflevel": -10.0,
        "control_length": 4,
        "date": datetime(2020, 1, 2, 3, 4, 5),
        "level_offs": (-1.5, -2.5),
        "marker": {"marker_list_1": [[0, 1], [4, 0]]},
    }
    data = np.ones(16, dtype=np.complex64) * 0.5
    streamed = io.BytesIO()
    with WvWriter(streamed, samples=16, **meta) as writer:  # ty: ignore[invalid-argument-type]
        writer.write(data)
    storage = Storage()
    storage.data = data
    storage.meta = Meta()
    storage.meta.update(meta)
    parent = ParentStorage()
    parent.storages = [storage]
    one_shot = io.BytesIO()
    Save().save(one_shot, parent)

    def text_tags(raw: bytes) -> list:
        return [(t.name, t.value) for t in parse(raw) if not t.binary]

    assert text_tags(streamed.getvalue()) == text_tags(one_shot.getvalue())


def test_writing_more_than_declared_samples_raises(tmp_path):
    with pytest.raises(ValueError, match="more samples"):
        with WvWriter(str(tmp_path / "x.wv"), clock=1e6, samples=10) as writer:
            writer.write(np.zeros(8, dtype=np.complex64))
            writer.write(np.zeros(4, dtype=np.complex64))
    assert list(tmp_path.iterdir()) == []
