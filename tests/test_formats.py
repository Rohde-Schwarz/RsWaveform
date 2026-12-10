"""Unit tests for the sample format layer."""

from __future__ import annotations

import numpy as np
import pytest

from RsWaveform.errors import ClippingWarning
from RsWaveform.formats import (
    FULL_SCALE,
    decode_float_iq,
    decode_int16_iq,
    encode_float_iq,
    encode_int16_iq,
)


def test_decode_scales_by_full_scale():
    raw = np.array([32767, -32767, 0, 16384], dtype="<i2").tobytes()
    out = decode_int16_iq(raw)
    assert out.dtype == np.complex64
    np.testing.assert_allclose(out, [1 - 1j, 1j * 16384 / 32767], atol=1e-7)


def test_decode_complex128_opt_in():
    out = decode_int16_iq(np.array([1, 2], dtype="<i2").tobytes(), np.complex128)
    assert out.dtype == np.complex128
    assert out[0] == complex(1 / FULL_SCALE, 2 / FULL_SCALE)


def test_decode_rejects_odd_value_count_and_real_dtype():
    with pytest.raises(ValueError):
        decode_int16_iq(np.zeros(3, dtype="<i2").tobytes())
    with pytest.raises(ValueError):
        decode_int16_iq(b"\0\0\0\0", np.float32)


def test_all_codes_roundtrip_exactly_for_both_precisions():
    values = np.arange(-32767, 32768, dtype=np.int16)
    raw = np.stack([values, values[::-1]], axis=1).astype("<i2")
    for dtype in (np.complex64, np.complex128):
        decoded = decode_int16_iq(raw.tobytes(), dtype)
        np.testing.assert_array_equal(encode_int16_iq(decoded), raw.reshape(-1))


def test_rounding_modes_on_ties():
    data = np.array([0.5, -0.5, 1.5, 2.5]) / FULL_SCALE
    assert encode_int16_iq(data, rounding="half_away").tolist()[::2] == [1, -1, 2, 3]
    assert encode_int16_iq(data, rounding="half_up").tolist()[::2] == [1, 0, 2, 3]
    assert encode_int16_iq(data, rounding="half_even").tolist()[::2] == [0, 0, 2, 2]


def test_clipping_and_validation():
    with pytest.warns(ClippingWarning, match="clipped 2 values"):
        out = encode_int16_iq(np.array([2.0 - 2.0j]))
    assert out.tolist() == [32767, -32768]
    with pytest.raises(ValueError):
        encode_int16_iq(np.array([np.nan + 0j]))
    with pytest.raises(ValueError):
        encode_int16_iq(np.zeros(1), rounding="bogus")  # ty: ignore[invalid-argument-type]


def test_legacy_scale_and_rounding_reproduce_0_5_output():
    rng = np.random.default_rng(0)
    data = rng.uniform(-1, 1, 1000) + 1j * rng.uniform(-1, 1, 1000)
    legacy = np.round(32768 * np.stack([data.real, data.imag], 1)).clip(-32768, 32767)
    out = encode_int16_iq(data, 32768, "half_even")
    np.testing.assert_array_equal(out, legacy.astype("<i2").reshape(-1))


def test_float_iq_roundtrip_multichannel():
    data = (np.arange(8) + 1j * np.arange(8, 16)).astype(np.complex64)
    raw = encode_float_iq(data).tobytes()
    one = decode_float_iq(raw)[0]
    np.testing.assert_array_equal(one, data)
    two = decode_float_iq(raw, channels=2)
    np.testing.assert_array_equal(two[0], data[0::2])
    np.testing.assert_array_equal(two[1], data[1::2])
    with pytest.raises(ValueError):
        decode_float_iq(raw, channels=3)


def test_float_iq_encode_widens_wider_complex_types():
    # np.clongdouble is 32 bytes per sample on Linux and macOS x86; viewing it as
    # float64 would emit four doubles per sample.
    data = np.array([1 + 2j, -3 + 0.5j], dtype=np.clongdouble)
    expected = encode_float_iq(data.astype(np.complex128), "<f8")
    np.testing.assert_array_equal(encode_float_iq(data, "<f8"), expected)
    assert encode_float_iq(data, "<f8").size == 4


def test_float_iq_decode_rejects_zero_channels_and_real_dtype():
    raw = np.zeros(4, dtype="<f4").tobytes()
    with pytest.raises(ValueError, match="channels"):
        decode_float_iq(raw, channels=0)
    with pytest.raises(ValueError, match="complex64 or complex128"):
        decode_float_iq(raw, dtype=np.float32)


@pytest.mark.parametrize("rounding", ["half_away", "half_up", "half_even"])
def test_value_just_below_tie_rounds_down(rounding):
    data = np.array([np.nextafter(np.float32(0.5), np.float32(0))], np.complex64)
    out = encode_int16_iq(data, scale=1.0, rounding=rounding)
    assert out.tolist() == [0, 0]


@pytest.mark.parametrize("rounding", ["half_away", "half_up", "half_even"])
def test_complex64_below_tie_rounds_down_at_full_scale(rounding):
    # float32(1.5 / 32767) times 32767 is just below 1.5 in float64, but the
    # float32 product would round up to exactly 1.5 and break the tie the wrong way.
    value = np.float32(4.577776417136192e-05)
    out = encode_int16_iq(
        np.array([value + 0j], np.complex64), scale=32767, rounding=rounding
    )
    assert out.tolist() == [1, 0]


@pytest.mark.parametrize(
    ("rounding", "expected"),
    [
        ("half_away", [1, 2, 3, -1, -2, -3]),
        ("half_up", [1, 2, 3, 0, -1, -2]),
        ("half_even", [0, 2, 2, 0, -2, -2]),
    ],
)
def test_ties(rounding, expected):
    ties = np.array([0.5, 1.5, 2.5, -0.5, -1.5, -2.5], np.float32)
    out = encode_int16_iq(ties.astype(np.complex64), scale=1.0, rounding=rounding)
    assert out[0::2].tolist() == expected
