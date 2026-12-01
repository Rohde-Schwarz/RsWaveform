"""Header-announced counts must be bounded by what the file can hold."""

from __future__ import annotations

import io
import time

import numpy as np
import pytest

from RsWaveform.errors import WvParseError
from RsWaveform.npz import Load as NpzLoad
from RsWaveform.npz.save import FORMAT_ID
from RsWaveform.wv import Load as WvLoad

from ._wvhelp import make_wv_from_codes


def _mwv(count: str, lengths: str = "4", samples: str = "4") -> bytes:
    header = (
        f"{{TYPE: SMU-MWV}}{{CLOCK: 1e6}}{{LEVEL OFFS: 0,0}}{{SAMPLES: {samples}}}"
        f"{{MWV_SEGMENT_COUNT: {count}}}{{MWV_SEGMENT_LENGTH: {lengths}}}"
        "{WAVEFORM-17:#"
    ).encode()
    return header + bytes(16) + b"}"


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("count", ["99999999999", "30000", "5000000"])
def test_huge_segment_count_is_a_parse_error(count, strict):
    start = time.perf_counter()
    with pytest.raises(WvParseError, match="MWV_SEGMENT_COUNT"):
        WvLoad().load(io.BytesIO(_mwv(count)), strict=strict)
    assert time.perf_counter() - start < 2


def test_plausible_segment_count_still_loads():
    parent = WvLoad().load(io.BytesIO(_mwv("2", "2,2")))
    assert [len(s.data) for s in parent.storages] == [2, 2]


@pytest.mark.parametrize("tag", ["SAMPLES: 1e999", "SAMPLES: abc", "SAMPLES: nan"])
def test_unparsable_numbers_are_parse_errors(tag):
    raw = _mwv("1").replace(b"SAMPLES: 4", tag.encode())
    with pytest.raises(WvParseError, match="SAMPLES"):
        WvLoad().load(io.BytesIO(raw))


def _npz_with_count(count: int) -> io.BytesIO:
    buffer = io.BytesIO()
    np.savez(
        buffer,
        format=np.array(FORMAT_ID),
        count=np.array(count),
        i_0=np.zeros(4),
        q_0=np.zeros(4),
        meta_0=np.array("{}"),
    )
    buffer.seek(0)
    return buffer


def test_npz_count_is_checked_against_present_arrays():
    start = time.perf_counter()
    with pytest.raises(ValueError, match="announces"):
        NpzLoad().load(_npz_with_count(10**9))
    assert time.perf_counter() - start < 2


def test_npz_with_matching_count_loads():
    assert len(NpzLoad().load(_npz_with_count(1)).storages) == 1


@pytest.mark.parametrize("samples", ["-4", "-1"])
def test_negative_samples_is_a_parse_error(samples):
    raw = _mwv("1").replace(b"SAMPLES: 4", f"SAMPLES: {samples}".encode())
    with pytest.raises(WvParseError, match="SAMPLES"):
        WvLoad().load(io.BytesIO(raw))


def test_negative_segment_length_is_a_parse_error():
    with pytest.raises(WvParseError, match="MWV_SEGMENT_LENGTH"):
        WvLoad().load(io.BytesIO(_mwv("2", "2,-2")))


@pytest.mark.parametrize(("samples", "offset"), [(-1, 0), (2, -1)])
def test_negative_chunk_request_is_rejected_before_reading(samples, offset):
    codes = np.arange(8, dtype="<i2").reshape(-1, 2)
    wv = make_wv_from_codes(codes)
    with pytest.raises(ValueError, match="samples|offset"):
        WvLoad().load_in_chunks(io.BytesIO(wv), samples, offset)
