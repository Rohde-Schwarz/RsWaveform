"""Golden-file and round-trip tests for the int16 <-> complex mapping.

Spec: full scale +-1.0 corresponds to +-32767 (R&S wv convention).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import RsWaveform

from ._wvhelp import make_wv_from_codes, payload_codes

GOLDENS = Path(__file__).parent / "goldens"
NAMES = ["single", "single_odd"]

# Removed by RW-04/RW-05 once the symmetric 32767 mapping lands.
pytestmark = pytest.mark.xfail(reason="0.5.0 float16 and 32768 asymmetry", strict=True)


@pytest.mark.parametrize("name", NAMES)
def test_golden_decode_matches_codes(name):
    codes = np.load(GOLDENS / f"{name}.codes.npy")
    wf = RsWaveform.RsWaveform()
    wf.load(str(GOLDENS / f"{name}.wv"))
    expected = (codes[:, 0] + 1j * codes[:, 1]) / 32767.0
    np.testing.assert_allclose(wf.data[0], expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("name", NAMES)
def test_golden_roundtrip_is_byte_stable(name):
    codes = np.load(GOLDENS / f"{name}.codes.npy")
    wf = RsWaveform.RsWaveform()
    wf.load(str(GOLDENS / f"{name}.wv"))
    np.testing.assert_array_equal(payload_codes(wf.tobytes()), codes)


def test_all_codes_roundtrip():
    values = np.arange(-32767, 32768, dtype=np.int16)
    codes = np.stack([values, values[::-1]], axis=1)
    wf = RsWaveform.RsWaveform()
    wf.frombytes(make_wv_from_codes(codes))
    np.testing.assert_array_equal(payload_codes(wf.tobytes()), codes)


def test_codes_roundtrip_through_numpy_and_back():
    rng = np.random.default_rng(3)
    codes = rng.integers(-32767, 32768, size=(4096, 2), dtype=np.int16)
    first = RsWaveform.RsWaveform()
    first.frombytes(make_wv_from_codes(codes))
    second = RsWaveform.RsWaveform()
    second.data[0] = np.array(first.data[0])
    second.meta[0]["clock"] = 1e6
    np.testing.assert_array_equal(payload_codes(second.tobytes()), codes)

