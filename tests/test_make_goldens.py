"""Tests for the golden-file generator in ``tools/``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def _wv_with_codes(codes: np.ndarray) -> bytes:
    """Return a minimal wv payload block laid out like RsWaveform writes it."""
    body = np.ascontiguousarray(codes, dtype="<i2").tobytes()
    return b"{TYPE: SMU-WV,0}{WAVEFORM-%d:#" % (len(body) + 1) + body + b"}"


@pytest.fixture
def make_goldens(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    import make_goldens as module

    return module


@pytest.mark.parametrize("version", ["0.5.0", "0.5.2"])
def test_check_version_accepts_a_05_release(make_goldens, version):
    make_goldens.check_version(version, allow_other=False)


@pytest.mark.parametrize("version", ["0.6.0", "0.5.1.dev61+g96bbb3da1", "unknown"])
def test_check_version_refuses_other_builds(make_goldens, version):
    with pytest.raises(SystemExit, match="0.5.0"):
        make_goldens.check_version(version, allow_other=False)


def test_check_version_allows_other_builds_with_the_flag(make_goldens):
    make_goldens.check_version("0.6.0", allow_other=True)


def test_payload_codes_reads_back_the_written_samples(make_goldens):
    codes = np.array([[1, -2], [32767, -32767], [0, 5]], dtype=np.int16)

    read_back = make_goldens.payload_codes(_wv_with_codes(codes))

    np.testing.assert_array_equal(read_back, codes)


def test_check_payload_accepts_matching_codes(make_goldens):
    codes = np.array([[1, -2], [3, 4]], dtype=np.int16)

    make_goldens.check_payload("single", codes, _wv_with_codes(codes))


def test_check_payload_rejects_a_one_lsb_difference(make_goldens):
    codes = np.array([[1, -2], [3, 4]], dtype=np.int16)
    off_by_one = codes.copy()
    off_by_one[1, 0] += 1

    with pytest.raises(RuntimeError, match="single"):
        make_goldens.check_payload("single", codes, _wv_with_codes(off_by_one))
