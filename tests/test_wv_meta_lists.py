"""Damaged clock and level tags raise WvParseError, not IndexError or bare ValueError."""

from __future__ import annotations

import io

import numpy as np
import pytest

from RsWaveform.errors import WvParseError
from RsWaveform.wv.load import Load


def _mwv(
    clock: bytes = b"1e6,2e6",
    level_offs: bytes = b"0,0,0,0",
    single_clock: bytes = b"1e6",
    single_level: bytes = b"0,0",
) -> bytes:
    """Two-segment wv file with replaceable clock and level tag values."""
    header = (
        b"{TYPE: SMU-MWV}{DATE: 2020-01-01;00:00:00}"
        b"{CLOCK: " + single_clock + b"}{LEVEL OFFS: " + single_level + b"}"
        b"{SAMPLES: 4}{MWV_SEGMENT_COUNT: 2}{MWV_SEGMENT_LENGTH: 2,2}"
        b"{MWV_SEGMENT_CLOCK: " + clock + b"}"
        b"{MWV_SEGMENT_LEVEL_OFFS: " + level_offs + b"}"
    )
    body = np.arange(8, dtype="<i2").tobytes()
    return header + f"{{WAVEFORM-{len(body) + 1}:#".encode() + body + b"}"


def _load(content: bytes):
    return Load().load(io.BytesIO(content))


def test_intact_two_segment_file_loads():
    parent = _load(_mwv())
    assert [s.meta["clock"] for s in parent.storages] == [1e6, 2e6]


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(_mwv(clock=b"1e6"), id="short-clock-list"),
        pytest.param(_mwv(clock=b"1e6,abc"), id="non-numeric-clock-entry"),
        pytest.param(_mwv(level_offs=b"0,0"), id="short-level-offs-list"),
        pytest.param(_mwv(level_offs=b"0,0,0,x"), id="non-numeric-level-offs-entry"),
        pytest.param(_mwv(single_clock=b"abc"), id="non-numeric-clock"),
        pytest.param(_mwv(single_level=b"0,abc"), id="non-numeric-level-offs"),
        pytest.param(_mwv(single_level=b"0"), id="single-level-offs-value"),
    ],
)
def test_damaged_clock_or_level_tags_raise_wv_parse_error(content):
    with pytest.raises(WvParseError):
        _load(content)
