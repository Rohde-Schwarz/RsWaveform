"""A wv save warns once when samples are clipped, and never changes the bytes.

The rule: a value is clipped when its code, after the scale and the rounding, lies
outside the int16 range [-32768, 32767]. A code at the limit is not clipped. The
count is of values, with the I and the Q value of a sample counted separately.
"""

from __future__ import annotations

import gc
import io
import subprocess
import sys
import textwrap
import tracemalloc
import warnings
from pathlib import Path

import numpy as np
import pytest

import RsWaveform
from RsWaveform import WaveformItem, errors, wv
from RsWaveform.conversion import convert, iqtar2wv, iqw2wv
from RsWaveform.errors import ClippingWarning
from RsWaveform.formats import encode_int16_iq
from RsWaveform.formats.int16_iq import ClipSummary, Rounding, collect_clipping
from RsWaveform.legacy import ParentStorage, Storage
from RsWaveform.wv import _model

from ._wvhelp import payload_codes

THIS_FILE = Path(__file__).resolve()
ROUNDINGS = ("half_away", "half_up", "half_even")


def where(warning: warnings.WarningMessage) -> Path:
    return Path(warning.filename).resolve()


def clipping_from(call) -> list[warnings.WarningMessage]:
    """Return the clipping warnings of ``call`` under the default filters of pytest."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [w for w in caught if issubclass(w.category, ClippingWarning)]


def silent(call):
    """Run ``call`` and fail on any warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return call()


def parent_of(*arrays: np.ndarray, clock: float = 1e6) -> ParentStorage:
    parent = ParentStorage()
    parent.storages = []
    for array in arrays:
        storage = Storage()
        storage.data = array.astype(np.complex64)
        storage.meta["clock"] = clock
        parent.storages.append(storage)
    return parent


LOUD = np.array([1.5 + 0.0j, 0.2 + 2.0j, -0.1 - 0.1j, 3.0 + 3.0j])
QUIET = np.array([0.5 + 0.25j, -0.5 - 0.25j])


# -- the rule, pinned at the boundaries ------------------------------------------------


def one_value(
    real: float, scale: float, rounding: Rounding
) -> list[warnings.WarningMessage]:
    """Encode a single real value, which has an imaginary part of zero."""
    samples = np.array([complex(real, 0.0)])
    return clipping_from(lambda: encode_int16_iq(samples, scale, rounding))


@pytest.mark.parametrize("rounding", ROUNDINGS)
@pytest.mark.parametrize("value", [1.0, -1.0, 0.0, 0.5, -0.5])
def test_values_up_to_full_scale_do_not_warn(value, rounding):
    assert one_value(value, 32767.0, rounding) == []


@pytest.mark.parametrize("rounding", ROUNDINGS)
@pytest.mark.parametrize(
    ("code", "clipped"),
    [
        (32767.0, False),
        (32767.4, False),  # rounds down to the limit
        (32767.6, True),
        (32768.0, True),
        (-32767.0, False),
        (-32768.0, False),  # the lowest code is a code, not a clip
        (-32768.4, False),
        (-32768.6, True),
        (-32769.0, True),
    ],
)
def test_the_rule_is_on_the_rounded_code(code, clipped, rounding):
    assert bool(one_value(code, 1.0, rounding)) is clipped


@pytest.mark.parametrize(
    ("rounding", "positive_tie", "negative_tie"),
    [
        ("half_away", True, True),  # 32767.5 -> 32768, -32768.5 -> -32769
        ("half_up", True, False),  # 32767.5 -> 32768, -32768.5 -> -32768
        ("half_even", True, False),  # 32767.5 -> 32768, -32768.5 -> -32768
    ],
)
def test_a_rounding_tie_is_decided_by_the_rounding_mode(
    rounding, positive_tie, negative_tie
):
    assert bool(one_value(32767.5, 1.0, rounding)) is positive_tie
    assert bool(one_value(-32768.5, 1.0, rounding)) is negative_tie


@pytest.mark.parametrize("rounding", ROUNDINGS)
def test_a_tie_below_the_limit_does_not_warn(rounding):
    assert one_value(32766.5, 1.0, rounding) == []
    assert one_value(-32767.5, 1.0, rounding) == []


def test_scale_32768_with_half_even_clips_only_what_leaves_the_range():
    # 1.0 maps to 32768 and is clipped to 32767; -1.0 maps to -32768 and is kept.
    assert len(one_value(1.0, 32768.0, "half_even")) == 1
    assert one_value(-1.0, 32768.0, "half_even") == []
    # 65535/65536 is the exact tie 32767.5, which half_even rounds to 32768.
    assert len(one_value(65535 / 65536, 32768.0, "half_even")) == 1
    # 65533/65536 is the tie 32766.5, which half_even rounds to 32766.
    assert one_value(65533 / 65536, 32768.0, "half_even") == []


def test_the_default_scale_clips_just_above_full_scale():
    just_above = 1.0 + 2 * (1 / 32767)
    assert one_value(1.0, 32767.0, "half_away") == []
    assert len(one_value(just_above, 32767.0, "half_away")) == 1


@pytest.mark.parametrize("rounding", ROUNDINGS)
def test_the_bytes_of_a_clipped_encode_are_the_limits(rounding):
    samples = np.array([2.0 + 0j, -2.0 - 2.0j, 0.5 + 0j])
    codes = silent_or_clipped(lambda: encode_int16_iq(samples, 32767.0, rounding))
    np.testing.assert_array_equal(
        codes, np.array([32767, 0, -32768, -32768, 16384, 0], dtype="<i2")
    )


def silent_or_clipped(call):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ClippingWarning)
        return call()


# -- the message -----------------------------------------------------------------------


def test_the_message_names_the_count_the_peak_and_the_remedy():
    (warning,) = clipping_from(lambda: encode_int16_iq(LOUD, 32767.0))
    text = str(warning.message)
    assert issubclass(warning.category, UserWarning)
    assert "clipped 4 values" in text  # 1.5, 2.0, 3.0 and 3.0
    assert "I and Q counted separately" in text
    assert "3 times full scale" in text
    assert "at least a factor of 3.00 before saving" in text
    assert "gain" in text
    assert "scale the waveform" in text


def test_the_peak_is_taken_over_the_clipped_values_only():
    # With ``half_up`` the code -32768.4 rounds to -32768, which is not clipped, and
    # 32767.6 rounds to 32768, which is. The peak must not come from the first.
    samples = np.array([-32768.4 + 32767.6j])
    (warning,) = clipping_from(lambda: encode_int16_iq(samples, 1.0, "half_up"))
    text = str(warning.message)
    assert "clipped 1 value " in text
    assert "1.00002 times full scale" in text


@pytest.mark.parametrize(
    ("peak", "factor"),
    [
        (1.0000153, "1.01"),
        (1.001, "1.01"),
        (1.5, "1.50"),
        (2.0, "2.00"),
        (2.001, "2.01"),
        (123.456, "123.46"),
        (1234.5, "1234.50"),
        (98765.4321, "98765.44"),
        (1.15, "1.15"),
    ],
)
def test_the_factor_is_rounded_up_and_never_printed_with_an_exponent(peak, factor):
    summary = ClipSummary()
    summary.add(1, peak)
    text = summary.message()
    assert f"at least a factor of {factor} before saving" in text
    assert float(factor) >= peak
    assert "e+" not in text
    assert "e-" not in text


def test_a_huge_peak_is_printed_without_an_exponent():
    summary = ClipSummary()
    summary.add(1, 3.5e9)
    text = summary.message()
    assert "3500000000 times full scale" in text
    assert "e+" not in text


def test_the_count_is_of_values_not_of_samples():
    # Four samples with eight values; the I value of one and the Q value of another
    # are out of range, and both values of the last one.
    samples = np.array([1.5 + 0.0j, 0.0 + 1.5j, 2.0 + 2.0j, 0.1 + 0.1j])
    (warning,) = clipping_from(lambda: encode_int16_iq(samples, 32767.0))
    assert "clipped 4 values" in str(warning.message)


def test_the_peak_is_the_largest_clipped_magnitude_in_full_scale_units():
    samples = np.array([1.25 + 0.0j, 0.0 - 1.75j, 0.9 + 0.9j])
    (warning,) = clipping_from(lambda: encode_int16_iq(samples, 32767.0))
    assert "1.75 times full scale" in str(warning.message)


def test_the_peak_counts_the_gain_that_was_applied():
    # 1.5 with a gain of 0.5 is 0.75 of full scale: nothing is clipped.
    samples = np.array([1.5 + 0.0j])
    assert clipping_from(lambda: encode_int16_iq(samples, 32767.0 * 0.5)) == []
    (warning,) = clipping_from(lambda: encode_int16_iq(samples, 32767.0 * 1.5))
    assert "2.25 times full scale" in str(warning.message)


def test_real_samples_are_counted_like_complex_ones():
    (warning,) = clipping_from(lambda: encode_int16_iq(np.array([2.0, 0.1]), 32767.0))
    assert "clipped 1 value" in str(warning.message)


def test_an_empty_array_does_not_warn():
    assert clipping_from(lambda: encode_int16_iq(np.empty(0, np.complex64))) == []


def test_the_warning_class_is_a_user_warning_that_the_root_exports():
    assert issubclass(ClippingWarning, UserWarning)
    assert RsWaveform.ClippingWarning is errors.ClippingWarning


def test_a_direct_call_of_the_encoder_points_at_its_caller():
    (warning,) = clipping_from(lambda: encode_int16_iq(LOUD))
    assert where(warning) == THIS_FILE


# -- multidimensional inputs -------------------------------------------------------
# The encoder searches for values beyond the range by their flat (C order) position,
# so the report must read the scaled values at those flat positions for every shape,
# not at rows of the first axis. The reference below applies the rule to every value.


def reference_encode(samples, scale=32767.0, rounding="half_away"):
    """Return the codes, the clipped count and the peak of the rule on every value."""
    array = np.asarray(samples)
    if not np.iscomplexobj(array):
        array = array.astype(np.complex128)
    if array.dtype not in (np.dtype(np.complex64), np.dtype(np.complex128)):
        array = array.astype(np.complex128)
    real_type = np.float32 if array.dtype == np.complex64 else np.float64
    flat = np.ascontiguousarray(array).view(real_type)
    scaled = flat.astype(np.float64) * scale
    rounded = rounded_codes(scaled, rounding)
    outside = (rounded > 32767) | (rounded < -32768)
    count = int(np.count_nonzero(outside))
    peak = float(np.abs(scaled[outside]).max()) / 32767 if count else 0.0
    codes = np.clip(rounded, -32768, 32767).astype("<i2")
    return codes, count, peak


def encode_and_warnings(samples, scale=32767.0, rounding="half_away"):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        codes = encode_int16_iq(samples, scale, rounding)
    clipping = [w for w in caught if issubclass(w.category, ClippingWarning)]
    return codes, clipping


def assert_matches_reference(samples, scale=32767.0, rounding="half_away"):
    codes, clipping = encode_and_warnings(samples, scale, rounding)
    expected_codes, count, peak = reference_encode(samples, scale, rounding)
    np.testing.assert_array_equal(codes, expected_codes)
    if count == 0:
        assert clipping == []
        return
    (warning,) = clipping
    summary = ClipSummary()
    summary.add(count, peak)
    assert str(warning.message) == summary.message()
    assert where(warning) == THIS_FILE


def loud_3d():
    samples = np.full((2, 2, 2), 0.1 + 0.1j, dtype=np.complex128)
    samples[1, 1, 1] = -4.0 + 0.5j
    samples[0, 0, 1] = 0.1 + 3.0j
    return samples


def sliced_2d():
    base = np.zeros((4, 4), dtype=np.complex128)
    base[::2, ::2] = np.array([[2.0, 0.1], [-3.0, 0.2]])
    return base[::2, ::2]


def sliced_3d():
    base = np.full((4, 2, 2), 0.1 + 0.1j, dtype=np.complex128)
    view = base[::2]
    view[1, 1, 1] = -4.0 + 0.5j
    view[0, 0, 1] = 0.1 + 3.0j
    return view


ND_CASES = [
    ("2d real", lambda: np.array([[2.0, 0.1], [-3.0, 0.2]])),
    (
        "2d complex64",
        lambda: np.array([[2.0 + 0.1j, 0.1], [-3.0 + 0.2j, 0.1]], dtype=np.complex64),
    ),
    ("3d", loud_3d),
    ("1n", lambda: np.array([[0.1, 0.1 + 2.0j, 0.1]], dtype=np.complex128)),
    ("n1 loud first", lambda: np.array([[0.1 + 5j], [0.1], [0.1], [0.1]])),
    ("n1 loud last", lambda: np.array([[0.1], [0.1], [0.1], [-6.0 + 0.1j]])),
    (
        "fortran 2d",
        lambda: np.asfortranarray(
            np.array([[2.0, 0.1], [-3.0, 0.2]], dtype=np.complex128)
        ),
    ),
    ("sliced 2d", sliced_2d),
    ("sliced 3d", sliced_3d),
    ("0d complex", lambda: np.array(2.0 + 0j)),
    ("0d real", lambda: np.array(-3.0)),
    ("quiet 2d", lambda: np.array([[0.1, 0.2], [0.3, 0.4]])),
    ("all clipped 2d", lambda: np.full((2, 3), 2.0 - 2.0j, dtype=np.complex128)),
    ("empty 2d", lambda: np.empty((0, 3), dtype=np.complex128)),
]


@pytest.mark.parametrize(
    ("label", "make"), ND_CASES, ids=[label for label, _ in ND_CASES]
)
def test_multidimensional_inputs_match_the_rule(label, make):
    assert_matches_reference(make())


@pytest.mark.parametrize("rounding", ROUNDINGS)
@pytest.mark.parametrize("scale", [32767.0, 1.0, -32767.0])
def test_multidimensional_inputs_match_the_rule_for_scales_and_roundings(
    scale, rounding
):
    assert_matches_reference(np.array([[2.0, 0.1], [-3.0, 0.2]]), scale, rounding)
    assert_matches_reference(loud_3d(), scale, rounding)
    boundary = np.array([[32767.6, -32768.6], [0.0, 32767.5]], dtype=np.complex128)
    if scale == 1.0:
        assert_matches_reference(boundary, scale, rounding)


def test_many_clipped_multidimensional_values_match_the_rule():
    # More candidates than one report chunk, but fewer than half of the values.
    samples = np.full((200, 100), 0.1 + 0.1j, dtype=np.complex128)
    samples.reshape(-1)[:9000] = 2.0 - 2.0j
    assert_matches_reference(samples)
    # Every value clipped: the report takes the copy of all values instead.
    assert_matches_reference(np.full((200, 100), 2.0 - 2.0j, dtype=np.complex128))


# -- the check against the rule on every value, and its cost ---------------------------


def rounded_codes(scaled: np.ndarray, rounding: Rounding) -> np.ndarray:
    """Round float64 codes as the encoder does, without the clip."""
    if rounding == "half_even":
        return np.rint(scaled)
    if rounding == "half_up":
        base = np.floor(scaled)
        return base + ((scaled - base) >= 0.5)
    base = np.trunc(scaled)
    return base + np.copysign((np.abs(scaled - base) >= 0.5).astype(float), scaled)


def clipped_by_the_rule(
    samples: np.ndarray, scale: float, rounding: Rounding
) -> tuple[int, float]:
    """Return the count and the peak that the rule gives, from every value."""
    flat = samples.astype(np.complex128).view(np.float64)
    if samples.dtype == np.complex64:
        flat = samples.view(np.float32).astype(np.float64)
    scaled = flat * scale
    codes = rounded_codes(scaled, rounding)
    outside = (codes > 32767) | (codes < -32768)
    if not outside.any():
        return 0, 0.0
    return int(outside.sum()), float(np.abs(scaled[outside]).max()) / 32767


def clipped_by_the_encoder(
    samples: np.ndarray, scale: float, rounding: Rounding
) -> tuple[int, float]:
    summary = ClipSummary()
    with collect_clipping(summary):
        encode_int16_iq(samples, scale, rounding)
    return summary.values, summary.peak


def near_the_limits(scale: float, dtype: type) -> np.ndarray:
    """Values a few float steps around each limit and around the rounding ties."""
    edges = [32767.0, 32767.5, 32768.0, -32768.0, -32768.5, -32769.0]
    real = np.float32 if dtype == np.complex64 else np.float64
    values = []
    for edge in edges:
        center = real(edge / scale)
        for steps in range(-3, 4):
            value = center
            direction = real(np.inf) if steps > 0 else real(-np.inf)
            for _ in range(abs(steps)):
                value = np.nextafter(value, direction)
            values.append(value)
    reals = np.array(values, dtype=real)
    return (reals + 1j * reals[::-1]).astype(dtype)


@pytest.mark.parametrize("rounding", ROUNDINGS)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("scale", [32767.0, 32768.0, 1.0, 12345.678, -32767.0])
def test_the_check_finds_what_the_rule_finds_on_every_value(rounding, dtype, scale):
    rng = np.random.default_rng(7)
    noise = (rng.standard_normal(4000) + 1j * rng.standard_normal(4000)) * 0.4
    samples = np.concatenate(
        [(noise * (32767.0 / abs(scale))).astype(dtype), near_the_limits(scale, dtype)]
    )
    expected = clipped_by_the_rule(samples, scale, rounding)
    assert expected[0] > 0
    assert clipped_by_the_encoder(samples, scale, rounding) == expected


@pytest.mark.parametrize("rounding", ROUNDINGS)
def test_the_check_finds_what_the_rule_finds_for_real_samples(rounding):
    samples = np.array([32767.4, 32767.5, 32767.6, -32768.5, -32768.6, 1e9, -1e9])
    expected = clipped_by_the_rule(samples.astype(np.complex128), 1.0, rounding)
    assert clipped_by_the_encoder(samples, 1.0, rounding) == expected


@pytest.mark.parametrize(
    ("samples", "scale"),
    [
        (np.array([0.1 + 0j, np.nan + 0j], dtype=np.complex64), 32767.0),
        (np.array([0.1 + 0j, 0.2 + 1j * np.nan], dtype=np.complex64), 32767.0),
        (np.array([np.inf + 0j, 0.1 + 0j], dtype=np.complex64), 32767.0),
        (np.array([0.1 - 1j * np.inf], dtype=np.complex128), 32767.0),
        (np.array([1e308 + 0j, 0.1 + 0j], dtype=np.complex128), 32767.0),
        (np.array([0.1 - 1e308j], dtype=np.complex128), -32767.0),
        (np.array([0.1 + 0.2j], dtype=np.complex64), float("nan")),
        (np.array([0j, 0j], dtype=np.complex64), float("inf")),
        (np.array([0j, 0.5 + 0j], dtype=np.complex64), float("inf")),
    ],
)
def test_every_non_finite_code_is_refused(samples, scale):
    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.raises(ValueError, match="finite"),
    ):
        encode_int16_iq(samples, scale)


@pytest.mark.parametrize(
    ("samples", "scale"),
    [
        (np.array([3e38 + 0j, -3e38 + 0j], dtype=np.complex64), 0.0),
        (np.array([3e38 + 1e-30j], dtype=np.complex64), 1e-300),
        (np.array([1e300 + 0j], dtype=np.complex128), 1e-300),
    ],
)
def test_finite_codes_are_accepted_whatever_the_scale(samples, scale):
    assert silent(lambda: encode_int16_iq(samples, scale)).size == 2 * samples.size


def peak_bytes(call) -> int:
    gc.collect()
    tracemalloc.start()
    try:
        call()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_a_clipping_encode_needs_no_more_memory_than_a_clean_one(dtype):
    rng = np.random.default_rng(3)
    clean = np.clip(rng.standard_normal(500_000), -0.9, 0.9).astype(dtype)
    loud = clean.copy()
    loud[::997] = 1.5 - 1.5j
    for samples in (clean, loud):
        clipped_by_the_encoder(samples, 32767.0, "half_away")  # warm-up
    clean_peak = peak_bytes(lambda: clipped_by_the_encoder(clean, 32767.0, "half_away"))
    loud_peak = peak_bytes(lambda: clipped_by_the_encoder(loud, 32767.0, "half_away"))
    # A copy of the scaled values would add 8 MB, about 25 percent here.
    assert loud_peak <= clean_peak * 1.03 + 64 * 1024


# -- every public path warns once, at the caller ---------------------------------------


def save_legacy(parent: ParentStorage) -> bytes:
    buffer = io.BytesIO()
    wv.Save().save(buffer, parent)
    return buffer.getvalue()


@pytest.mark.parametrize(
    "parent",
    [
        lambda: parent_of(LOUD),
        lambda: parent_of(LOUD, LOUD * 0.5),
        lambda: parent_of(QUIET, LOUD, LOUD),
    ],
    ids=["one segment", "two segments", "three segments"],
)
def test_save_warns_once_per_call_at_its_caller(parent):
    (warning,) = clipping_from(lambda: save_legacy(parent()))
    assert where(warning) == THIS_FILE


def test_a_multi_segment_save_counts_the_values_of_all_segments():
    (warning,) = clipping_from(lambda: save_legacy(parent_of(LOUD, LOUD)))
    assert "clipped 8 values" in str(warning.message)


def test_save_with_a_gain_that_avoids_the_clipping_is_silent():
    parent = parent_of(LOUD / 4)
    buffer = io.BytesIO()
    silent(lambda: wv.Save().save(buffer, parent))


def test_save_with_a_gain_that_does_not_avoid_it_warns():
    (warning,) = clipping_from(
        lambda: wv.Save().save(io.BytesIO(), parent_of(LOUD), gain=0.9)
    )
    assert where(warning) == THIS_FILE


def test_save_with_the_deprecated_scale_warns_about_clipping_too():
    def call():
        with pytest.warns(DeprecationWarning):
            wv.Save().save(io.BytesIO(), parent_of(LOUD), scale=32768)

    (warning,) = clipping_from(call)
    assert where(warning) == THIS_FILE


def test_save_in_range_is_silent():
    silent(lambda: save_legacy(parent_of(QUIET)))


def test_save_with_full_scale_samples_is_silent():
    full = np.array([1.0 + 1.0j, -1.0 - 1.0j])
    silent(lambda: save_legacy(parent_of(full)))


def test_a_subclass_that_wraps_save_is_the_location():
    lines: list[int] = []

    class Wrapping(wv.Save):
        def save(self, *args, **kwargs):
            lines.append(sys._getframe().f_lineno + 1)  # noqa: SLF001
            return super().save(*args, **kwargs)

    (warning,) = clipping_from(lambda: Wrapping().save(io.BytesIO(), parent_of(LOUD)))
    assert where(warning) == THIS_FILE
    assert warning.lineno == lines[0]


def test_the_adapter_warns_once_at_its_caller():
    from RsWaveform.model.waveform import Waveform

    model = Waveform(LOUD.astype(np.complex64), 1e6, {})
    (warning,) = clipping_from(lambda: _model.encode(io.BytesIO(), model))
    assert where(warning) == THIS_FILE


def test_the_legacy_class_warns_at_the_caller_of_save_and_of_tobytes():
    legacy = RsWaveform.legacy.RsWaveform()
    legacy.data[0] = LOUD.astype(np.complex64)
    legacy.meta[0]["clock"] = 1e6
    (by_save,) = clipping_from(lambda: legacy.save(io.BytesIO()))
    (by_bytes,) = clipping_from(legacy.tobytes)
    assert where(by_save) == THIS_FILE
    assert where(by_bytes) == THIS_FILE


def test_the_bytes_do_not_depend_on_the_warning():
    expected = np.array(
        [[32767, 0], [6553, 32767], [-3277, -3277], [32767, 32767]], dtype="<i2"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loud = save_legacy(parent_of(LOUD))
    np.testing.assert_array_equal(payload_codes(loud), expected)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ClippingWarning)
        with pytest.raises(ClippingWarning):
            save_legacy(parent_of(LOUD))


def test_an_error_filter_leaves_no_file_behind(tmp_path):
    target = tmp_path / "loud.wv"
    with warnings.catch_warnings():
        warnings.simplefilter("error", ClippingWarning)
        with pytest.raises(ClippingWarning):
            wv.Save().save(str(target), parent_of(LOUD))
    assert not target.exists()


def test_the_warning_can_be_silenced_with_the_filter_of_the_class():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", category=ClippingWarning)
        save_legacy(parent_of(LOUD))


# -- the streaming writer --------------------------------------------------------------


def test_the_writer_warns_once_for_all_chunks_when_it_closes(tmp_path):
    path = tmp_path / "stream.wv"

    def call():
        with wv.WvWriter(str(path), clock=1e6) as writer:
            writer.write(LOUD.astype(np.complex64))
            writer.write(QUIET.astype(np.complex64))
            writer.write(LOUD.astype(np.complex64))

    (warning,) = clipping_from(call)
    assert "clipped 8 values" in str(warning.message)
    assert where(warning) == THIS_FILE
    assert path.exists()


def test_the_writer_warns_at_the_with_line_not_at_the_last_line_of_the_body(tmp_path):
    lines: list[int] = []

    def call():
        lines.append(sys._getframe().f_lineno + 1)  # noqa: SLF001
        with wv.WvWriter(str(tmp_path / "w.wv"), clock=1e6) as writer:
            writer.write(LOUD.astype(np.complex64))
            writer.write(QUIET.astype(np.complex64))

    (warning,) = clipping_from(call)
    assert where(warning) == THIS_FILE
    assert warning.lineno == lines[0]


def test_the_writer_warns_at_the_close_call(tmp_path):
    lines: list[int] = []

    def call():
        writer = wv.WvWriter(str(tmp_path / "a.wv"), clock=1e6)
        writer.write(LOUD.astype(np.complex64))
        lines.append(sys._getframe().f_lineno + 1)  # noqa: SLF001
        writer.close()

    (warning,) = clipping_from(call)
    assert where(warning) == THIS_FILE
    assert warning.lineno == lines[0]


def test_a_writer_without_clipping_is_silent(tmp_path):
    def call():
        with wv.WvWriter(str(tmp_path / "q.wv"), clock=1e6) as writer:
            writer.write(QUIET.astype(np.complex64))

    silent(call)


def test_a_writer_with_a_gain_that_avoids_the_clipping_is_silent(tmp_path):
    def call():
        with wv.WvWriter(str(tmp_path / "g.wv"), clock=1e6, gain=0.25) as writer:
            writer.write(LOUD.astype(np.complex64) / 2)

    silent(call)


def test_the_writer_bytes_are_the_same_with_and_without_the_warning(tmp_path):
    expected = encode_int16_iq_silent(LOUD)
    path = tmp_path / "b.wv"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with wv.WvWriter(str(path), clock=1e6) as writer:
            writer.write(LOUD.astype(np.complex64))
    np.testing.assert_array_equal(payload_codes(path.read_bytes()).ravel(), expected)


def encode_int16_iq_silent(samples: np.ndarray) -> np.ndarray:
    return silent_or_clipped(lambda: encode_int16_iq(samples.astype(np.complex64)))


def test_an_error_filter_removes_the_part_file_of_a_writer(tmp_path):
    path = tmp_path / "e.wv"
    with warnings.catch_warnings():
        warnings.simplefilter("error", ClippingWarning)
        with pytest.raises(ClippingWarning):
            with wv.WvWriter(str(path), clock=1e6) as writer:
                writer.write(LOUD.astype(np.complex64))
    assert list(tmp_path.iterdir()) == []


def test_a_writer_that_fails_does_not_warn_about_clipping(tmp_path):
    def call():
        with pytest.raises(RuntimeError, match="boom"):
            with wv.WvWriter(str(tmp_path / "f.wv"), clock=1e6) as writer:
                writer.write(LOUD.astype(np.complex64))
                raise RuntimeError("boom")

    assert clipping_from(call) == []


def test_a_second_writer_warns_again(tmp_path):
    def call():
        for name in ("one.wv", "two.wv"):
            with wv.WvWriter(str(tmp_path / name), clock=1e6) as writer:
                writer.write(LOUD.astype(np.complex64))

    assert len(clipping_from(call)) == 2


# -- bulk write and conversion ---------------------------------------------------------


def item(array: np.ndarray) -> WaveformItem:
    return {"data": array.astype(np.complex64), "meta": {"clock": 1e6}}


@pytest.mark.parametrize("workers", [1, 3])
def test_write_many_warns_once_for_the_call_at_its_caller(tmp_path, workers):
    items = [(tmp_path / f"{i}.wv", item(LOUD)) for i in range(3)]
    items.append((tmp_path / "quiet.wv", item(QUIET)))
    (warning,) = clipping_from(lambda: RsWaveform.write_many(items, workers=workers))
    assert where(warning) == THIS_FILE
    assert "3 files" in str(warning.message)
    assert "clipped 12 values" in str(warning.message)
    assert all(path.exists() for path, _ in items)


def test_write_many_of_the_wv_alias_points_at_its_caller(tmp_path):
    (warning,) = clipping_from(lambda: wv.write_many([(tmp_path / "a.wv", item(LOUD))]))
    assert where(warning) == THIS_FILE
    assert "files" not in str(warning.message)


def test_write_many_without_clipping_is_silent(tmp_path):
    silent(lambda: RsWaveform.write_many([(tmp_path / "q.wv", item(QUIET))]))


def test_write_many_to_other_formats_does_not_warn_about_clipping(tmp_path):
    def call():
        RsWaveform.write_many(
            [(tmp_path / "a.npz", item(LOUD)), (tmp_path / "b.iq.tar", item(LOUD))]
        )

    assert clipping_from(call) == []


def test_write_many_keeps_the_bytes(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        RsWaveform.write_many([(tmp_path / "x.wv", item(LOUD))])
    expected = np.array(
        [[32767, 0], [6553, 32767], [-3277, -3277], [32767, 32767]], dtype="<i2"
    )
    np.testing.assert_array_equal(
        payload_codes((tmp_path / "x.wv").read_bytes()), expected
    )


def test_convert_to_wv_warns_once_at_its_caller(tmp_path):
    source = tmp_path / "loud.npz"
    RsWaveform.write_many([(source, item(LOUD))])
    (warning,) = clipping_from(lambda: convert(source, tmp_path / "loud.wv"))
    assert where(warning) == THIS_FILE


def test_the_shortcut_of_convert_points_at_its_caller(tmp_path):
    source = tmp_path / "loud.iq.tar"
    RsWaveform.write_many([(source, item(LOUD))])
    (warning,) = clipping_from(lambda: iqtar2wv(source, tmp_path / "loud.wv"))
    assert where(warning) == THIS_FILE


def test_convert_in_range_is_silent(tmp_path):
    source = tmp_path / "quiet.npz"
    RsWaveform.write_many([(source, item(QUIET))])
    silent(lambda: convert(source, tmp_path / "quiet.wv"))


def test_iqw_to_wv_conversion_warns_about_clipping(tmp_path):
    source = tmp_path / "loud.iqw"
    source.write_bytes(
        np.ascontiguousarray(
            np.stack([LOUD.real, LOUD.imag], axis=-1), dtype="<f4"
        ).tobytes()
    )
    (warning,) = clipping_from(lambda: iqw2wv(source, tmp_path / "t.wv", clock=1e6))
    assert where(warning) == THIS_FILE


# -- what a script sees ----------------------------------------------------------------


def run_script(body: str) -> str:
    script = textwrap.dedent(body)
    result = subprocess.run(  # noqa: S603 - runs the interpreter of the tests
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    return result.stderr


def test_a_script_sees_the_warning_with_the_default_filters():
    stderr = run_script(
        """
        import io
        import numpy as np
        from RsWaveform import wv
        from RsWaveform.legacy import ParentStorage

        parent = ParentStorage()
        parent.storages[0].data = np.array([1.5, 0.2], dtype=np.complex64)
        parent.storages[0].meta["clock"] = 1e6
        wv.Save().save(io.BytesIO(), parent)
        """
    )
    assert "ClippingWarning" in stderr
    assert "clipped 1 value" in stderr
    assert "<string>:" in stderr  # the line of the script, not of the library


def test_a_script_sees_the_warning_of_the_writer_with_the_default_filters():
    stderr = run_script(
        """
        import io
        import numpy as np
        from RsWaveform import WvWriter

        with WvWriter(io.BytesIO(), clock=1e6) as writer:
            writer.write(np.array([2.0], dtype=np.complex64))
        """
    )
    assert "ClippingWarning" in stderr
    assert "<string>:" in stderr


def test_a_script_can_silence_the_warning():
    stderr = run_script(
        """
        import io
        import warnings
        import numpy as np
        from RsWaveform import ClippingWarning, wv
        from RsWaveform.legacy import ParentStorage

        warnings.filterwarnings("ignore", category=ClippingWarning)
        parent = ParentStorage()
        parent.storages[0].data = np.array([1.5, 0.2], dtype=np.complex64)
        parent.storages[0].meta["clock"] = 1e6
        wv.Save().save(io.BytesIO(), parent)
        """
    )
    assert "ClippingWarning" not in stderr
