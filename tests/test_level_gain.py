"""LEVEL OFFS and the MWV level list describe the samples as they are written.

With a gain below one the file holds gain times the samples, so the computed
levels shift by -20*log10(gain). Levels given by the caller are not changed.
"""

from __future__ import annotations

import io
import re
from datetime import datetime

import numpy as np
import pytest

from RsWaveform import WaveformItem, WvWriter, write_many
from RsWaveform.legacy import RsWaveform
from RsWaveform.legacy.parent_storage import ParentStorage
from RsWaveform.legacy.storage import Storage
from RsWaveform.utility.dsp import calculate_peak, calculate_rms
from RsWaveform.wv.save import Save

SAMPLES = np.array([0.8 + 0.6j, -0.2 + 0.1j, 0.5 - 0.5j, 0.0 + 0.3j], np.complex64)
GAIN = 0.5
TOLERANCE = 1e-5  # the levels are written with six decimals
# Every saved waveform carries this DATE. Without it a save takes the wall clock,
# and two saves that cross a second boundary write different bytes.
FIXED_DATE = datetime(2026, 1, 2, 3, 4, 5)


def _segment(samples: np.ndarray = SAMPLES, **meta) -> Storage:
    storage = Storage()
    storage.data = samples
    storage.meta.update({"clock": 1e6, "date": FIXED_DATE, **meta})
    return storage


def _single(**meta) -> ParentStorage:
    parent = ParentStorage()
    parent.storages = [_segment(**meta)]
    return parent


def _tag_values(content: bytes, name: bytes) -> list:
    match = re.search(rb"\{" + re.escape(name) + rb":([^}]*)\}", content)
    assert match, f"no {name!r} tag"
    return [float(value) for value in match.group(1).split(b",")]


def _save(parent: ParentStorage, **options) -> bytes:
    buf = io.BytesIO()
    Save().save(buf, parent, **options)
    return buf.getvalue()


def test_gain_shifts_the_computed_level_offs_by_minus_twenty_log_gain():
    content = _save(_single(), gain=GAIN)
    offset, peak = _tag_values(content, b"LEVEL OFFS")
    assert offset == pytest.approx(-calculate_rms(SAMPLES * GAIN), abs=TOLERANCE)
    assert peak == pytest.approx(-calculate_peak(SAMPLES * GAIN), abs=TOLERANCE)
    assert peak == pytest.approx(-calculate_peak(SAMPLES) + 6.0206, abs=1e-3)


def test_no_gain_keeps_the_level_offs_of_the_samples():
    content = _save(_single())
    offset, peak = _tag_values(content, b"LEVEL OFFS")
    assert offset == pytest.approx(-calculate_rms(SAMPLES), abs=TOLERANCE)
    assert peak == pytest.approx(-calculate_peak(SAMPLES), abs=TOLERANCE)


def test_gain_one_writes_the_same_level_offs_as_no_gain():
    assert _save(_single(), gain=1.0) == _save(_single())


def test_gain_shifts_each_mwv_segment_level_by_the_same_amount():
    parent = ParentStorage()
    parent.storages = [_segment(SAMPLES), _segment(SAMPLES * 0.25)]
    content = _save(parent, gain=GAIN)
    levels = _tag_values(content, b"MWV_SEGMENT_LEVEL_OFFS")
    expected_first = -calculate_peak(SAMPLES * GAIN)
    expected_second = -calculate_peak(SAMPLES * 0.25 * GAIN)
    assert levels[0] == pytest.approx(-calculate_rms(SAMPLES * GAIN), abs=TOLERANCE)
    assert levels[1] == pytest.approx(expected_first, abs=TOLERANCE)
    assert levels[3] == pytest.approx(expected_second, abs=TOLERANCE)


def test_caller_given_levels_are_not_shifted_by_gain():
    content = _save(_single(rms=1.5, peak=2.5), gain=GAIN)
    assert _tag_values(content, b"LEVEL OFFS") == [1.5, 2.5]


def test_stream_writer_levels_match_the_one_shot_save_with_gain(tmp_path):
    path = tmp_path / "gain.wv"
    with WvWriter(str(path), clock=1e6, gain=GAIN, date=FIXED_DATE) as writer:
        writer.write(SAMPLES[:2])
        writer.write(SAMPLES[2:])
    streamed = _tag_values(path.read_bytes(), b"LEVEL OFFS")
    one_shot = _tag_values(_save(_single(), gain=GAIN), b"LEVEL OFFS")
    assert streamed == pytest.approx(one_shot, abs=TOLERANCE)


def test_stream_writer_without_gain_keeps_the_full_scale_levels(tmp_path):
    path = tmp_path / "full.wv"
    with WvWriter(str(path), clock=1e6, date=FIXED_DATE) as writer:
        writer.write(SAMPLES)
    offset, peak = _tag_values(path.read_bytes(), b"LEVEL OFFS")
    assert peak == pytest.approx(-calculate_peak(SAMPLES), abs=TOLERANCE)
    assert offset == pytest.approx(-calculate_rms(SAMPLES), abs=TOLERANCE)


def test_write_many_levels_follow_the_gain(tmp_path):
    item: WaveformItem = {"data": SAMPLES, "meta": {"clock": 1e6, "date": FIXED_DATE}}
    write_many([(tmp_path / "many.wv", item)], gain=GAIN)
    _, peak = _tag_values((tmp_path / "many.wv").read_bytes(), b"LEVEL OFFS")
    assert peak == pytest.approx(-calculate_peak(SAMPLES * GAIN), abs=TOLERANCE)


def test_instance_save_with_gain_writes_shifted_levels():
    instance = RsWaveform()
    instance.data[0] = SAMPLES
    instance.meta[0]["clock"] = 1e6
    instance.meta[0]["date"] = FIXED_DATE
    buf = io.BytesIO()
    instance.save(buf, gain=GAIN)
    _, peak = _tag_values(buf.getvalue(), b"LEVEL OFFS")
    assert peak == pytest.approx(-calculate_peak(SAMPLES * GAIN), abs=TOLERANCE)
