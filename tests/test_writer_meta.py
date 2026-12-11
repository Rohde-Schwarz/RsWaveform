"""Writer behavior for user metadata (issues #6, #7, #15, #22, #48)."""

from __future__ import annotations

import io
import re
from datetime import datetime

import numpy as np
import pytest

import RsWaveform


def _save(wf) -> bytes:
    buf = io.BytesIO()
    wf.save(buf)
    return buf.getvalue()


def _wave():
    wf = RsWaveform.legacy.RsWaveform()
    wf.data[0] = np.full(16, 0.5 + 0.0j, dtype=np.complex64)
    wf.meta[0]["clock"] = 1e6
    return wf


def test_user_date_is_written_and_readable_via_meta_date():
    wf = _wave()
    wf.meta[0]["date"] = datetime(2020, 1, 2, 3, 4, 5)
    out = _save(wf)
    assert b"{DATE:2020-01-02;03:04:05}" in out
    back = RsWaveform.legacy.RsWaveform()
    back.frombytes(out)
    assert back.meta[0].date == datetime(2020, 1, 2, 3, 4, 5)


@pytest.mark.parametrize("key", ["level_offs", "level offs"])
def test_level_offs_entry_is_honored(key):
    wf = _wave()
    wf.meta[0][key] = (3.0, 6.0)
    assert b"{LEVEL OFFS:3.000000,6.000000}" in _save(wf)


def test_explicit_rms_and_peak_win_over_computation():
    wf = _wave()
    wf.meta[0]["rms"], wf.meta[0]["peak"] = 1.5, 2.5
    assert b"{LEVEL OFFS:1.500000,2.500000}" in _save(wf)


def test_computed_level_offs_is_finite_for_all_zero_data():
    wf = RsWaveform.legacy.RsWaveform()
    wf.data[0] = np.zeros(8, dtype=np.complex64)
    wf.meta[0]["clock"] = 1e6
    out = _save(wf)
    assert b"inf" not in out and b"{LEVEL OFFS:0.000000,0.000000}" in out


def test_empty_data_writes_zero_level_offs_and_loads_back():
    wf = RsWaveform.legacy.RsWaveform()
    wf.data[0] = np.array([], dtype=np.complex64)
    wf.meta[0]["clock"] = 1e6
    out = _save(wf)
    assert b"{LEVEL OFFS:0.000000,0.000000}" in out and b"inf" not in out
    back = RsWaveform.legacy.RsWaveform()
    back.frombytes(out)
    assert len(back.data[0]) == 0
    assert back.meta[0]["clock"] == 1e6


def test_output_is_deterministic():
    wf = _wave()
    wf.meta[0]["date"] = datetime(2020, 1, 1)
    assert _save(wf) == _save(wf)


def test_dateless_waveform_writes_its_timestamp_as_date():
    wf = _wave()
    stamp = wf.parent_storage.timestamp

    out = _save(wf)

    assert f"{{DATE:{stamp:%Y-%m-%d;%H:%M:%S}}}".encode() in out
    assert _save(wf) == out


def test_waveform_payload_is_four_byte_aligned():
    out = _save(_wave())
    start = re.search(rb"\{WAVEFORM-\d+:#", out).end()  # ty: ignore[missing-union-attribute]
    assert start % 4 == 0


def test_mwv_segments_keep_their_order_and_mode_tags(tmp_path):
    wf = RsWaveform.legacy.RsWaveform()
    wf.parent_storage.storages = []
    for level in (0.1, 0.9):
        storage = RsWaveform.legacy.storage.Storage()
        storage.data = np.full(8, level + 0j, dtype=np.complex64)
        storage.meta["clock"] = 1e6
        wf.parent_storage.add_storage(storage)
    wf.meta[0]["mwv_segment_clock_mode"] = "HIGHEST"
    out = _save(wf)
    assert b"{MWV_SEGMENT_CLOCK_MODE:HIGHEST}" in out
    back = RsWaveform.legacy.RsWaveform()
    back.frombytes(out)
    assert back.data[0][0].real == pytest.approx(0.1, abs=1e-4)
    assert back.data[1][0].real == pytest.approx(0.9, abs=1e-4)
    assert back.meta[0]["mwv_segment_clock_mode"] == "HIGHEST"


def test_constructor_kwargs_populate_meta():
    wf = RsWaveform.legacy.RsWaveform(clock=1e9, comment="hello")
    assert wf.meta[0].clock == 1e9
    assert wf.meta[0]["comment"] == "hello"


def test_marker_key_with_spaces_is_accepted():
    wf = _wave()
    wf.meta[0].marker.update({"marker list 1": [[0, 1], [4, 0]]})
    assert b"{MARKER LIST 1: 0:1;4:0}" in _save(wf)


def test_default_meta_is_not_shared_between_instances():
    first = RsWaveform.legacy.RsWaveform()
    first.meta[0].marker.update({"marker_list_1": [[0, 1]]})
    assert RsWaveform.legacy.RsWaveform().meta[0].marker == {}


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("comment", "x}{CLOCK:1}{SAMPLES:0"),
        ("copyright", "line one\nline two"),
    ],
)
def test_text_meta_cannot_inject_tags(key, value):
    wf = _wave()
    wf.meta[0][key] = value
    with pytest.raises(ValueError, match=key):
        _save(wf)


def test_non_finite_levels_are_written_as_zero():
    wf = _wave()
    wf.meta[0]["rms"] = float("nan")
    wf.meta[0]["peak"] = float("inf")
    out = _save(wf)
    assert b"{LEVEL OFFS:0.000000,0.000000}" in out
    assert b"nan" not in out and b"inf" not in out
