"""Int16 interleaved IQ sample format of the R&S wv file (full scale = 32767)."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import math
import typing
import warnings

import numpy as np

from ..errors import ClippingWarning

FULL_SCALE = 32767
"""Code that represents +1.0 (and -32767 represents -1.0)."""

_INT16_MIN = np.iinfo(np.int16).min
_INT16_MAX = np.iinfo(np.int16).max
_REAL_FOR = {np.dtype(np.complex64): np.float32, np.dtype(np.complex128): np.float64}
# Moves the clip limits toward zero for the search of candidates, by far more than the
# rounding of a limit to float32.
_INSIDE = 1 - 1e-3
# Number of values whose masks the clipping report builds at once. Reporting in
# chunks keeps its temporaries bounded when most values are clipped.
_REPORT_CHUNK = 8192

Rounding = typing.Literal["half_away", "half_up", "half_even"]


@dataclasses.dataclass
class ClipSummary:
    """What an encoder clipped: how many values, and how far out the worst one was.

    A value is clipped when its code, after the scale and the rounding, lies outside
    the int16 range. The I and the Q value of a sample are counted separately.

    Attributes:
        values: Number of clipped values.
        peak: Largest magnitude of a clipped value, before the rounding, in units of
            :data:`FULL_SCALE` (1.0 is full scale after the scale was applied).
        files: Number of summaries merged into this one (the saves that clipped).
    """

    values: int = 0
    peak: float = 0.0
    files: int = 0

    def add(self, values: int, peak: float) -> None:
        """Count ``values`` more clipped values whose worst magnitude is ``peak``."""
        self.values += values
        self.peak = max(self.peak, peak)

    def merge(self, other: ClipSummary) -> None:
        """Add the summary of another save to this one."""
        self.values += other.values
        self.peak = max(self.peak, other.peak)
        self.files += 1

    def message(self) -> str:
        """Return the text of the warning for what was clipped.

        The peak is shown with up to six significant digits and the factor to scale
        down by is rounded up to two decimals, so that a waveform that is scaled
        down by the factor shown is never clipped. Neither is printed with an
        exponent.
        """
        factor = math.ceil(self.peak * 100) / 100
        count = f"{self.values} value{'' if self.values == 1 else 's'}"
        where = f" in {self.files} files" if self.files > 1 else ""
        return (
            f"wv encoding clipped {count}{where} (I and Q counted separately); the "
            f"largest was {_plain(self.peak)} times full scale. The file holds the "
            "limit of the int16 range instead of these values, so the waveform is "
            "distorted. To avoid it, pass a gain below 1 or scale the waveform down "
            f"by at least a factor of {factor:.2f} before saving."
        )


def _plain(value: float) -> str:
    """Return ``value`` with up to six significant digits and no exponent."""
    text = f"{value:.6g}"
    return f"{value:.0f}" if "e" in text else text


_sink: contextvars.ContextVar[ClipSummary | None] = contextvars.ContextVar(
    "RsWaveform_clip_sink", default=None
)


@contextlib.contextmanager
def collect_clipping(summary: ClipSummary) -> typing.Generator[ClipSummary, None, None]:
    """Collect the clipping of every :func:`encode_int16_iq` call in the block.

    The calls add to ``summary`` and do not warn; the owner of the summary decides
    when to warn, so that one save of several encoder calls warns once. The scope
    belongs to the current thread or task.
    """
    token = _sink.set(summary)
    try:
        yield summary
    finally:
        _sink.reset(token)


def resolve_wv_scale(
    scale: float | None, gain: float | None, *, stacklevel: int = 3
) -> float:
    """Return the factor that maps a sample of 1.0 to a wv code.

    Samples are multiplied by ``gain`` and mapped with :data:`FULL_SCALE`, so
    the factor is ``FULL_SCALE * gain``. The explicit ``scale`` argument is
    deprecated and still works as before.

    Args:
        scale: Deprecated code of full scale, or None when it is not given.
        gain: Factor in (0, 1] that the samples are multiplied by, or None for 1.0.
        stacklevel: Where the ``DeprecationWarning`` for ``scale`` points; the default
            is the caller of the function that calls this one.

    Returns:
        The factor for :func:`encode_int16_iq`.

    Raises:
        ValueError: If ``gain`` is given and not in (0, 1], or if ``scale`` and
            ``gain`` are both given.
    """
    if scale is not None and gain is not None:
        raise ValueError("pass either scale or gain, not both")
    if scale is not None:
        warnings.warn(
            "the scale argument is deprecated and will be removed in 1.0; "
            "use gain instead, or omit both for full scale",
            DeprecationWarning,
            stacklevel=stacklevel,
        )
        return float(scale)
    if gain is None:
        return float(FULL_SCALE)
    if not 0 < gain <= 1:  # also rejects NaN
        raise ValueError(f"gain must satisfy 0 < gain <= 1, got {gain!r}")
    return FULL_SCALE * gain


def gain_level_shift_db(gain: float | None) -> float:
    """Return the dB change of the sample levels that ``gain`` causes (0 or below).

    The file holds ``gain`` times the samples, so a level measured on the samples
    is ``20*log10(gain)`` lower in the file. ``gain=None`` and 1 give 0.0.
    Call :func:`resolve_wv_scale` first, so that ``gain`` is known to be valid.
    """
    if gain is None or gain == 1:
        return 0.0
    return 20 * math.log10(gain)


def decode_int16_iq(
    buffer: typing.Any,
    dtype: type | str | np.dtype = np.complex64,
    scale: float = FULL_SCALE,
) -> np.ndarray:
    """Decode little-endian interleaved int16 I/Q bytes to complex samples.

    Args:
        buffer: Any object exposing the buffer protocol.
        dtype: Complex output type, ``complex64`` (default) or ``complex128``.
        scale: Code that represents 1.0.

    Raises:
        ValueError: If the byte count is not a multiple of four or ``dtype`` is
            not complex.
    """
    out_dtype = np.dtype(dtype)
    if out_dtype not in _REAL_FOR:
        raise ValueError("dtype must be complex64 or complex128")
    real_type = _REAL_FOR[out_dtype]
    raw = np.frombuffer(buffer, dtype="<i2")
    if raw.size % 2:
        raise ValueError("int16 IQ payload must contain an even number of values")
    out = np.empty(raw.size // 2, dtype=out_dtype)
    view = out.view(real_type)
    view[...] = raw
    view /= real_type(scale)
    return out


def encode_int16_iq(
    data: np.ndarray,
    scale: float = FULL_SCALE,
    rounding: Rounding = "half_away",
    *,
    stacklevel: int = 2,
) -> np.ndarray:
    """Encode complex (or real) samples to interleaved little-endian int16.

    A value whose code, after the scale and the rounding, lies outside -32768 to
    32767 is clipped to that range, and the call emits one
    :class:`~RsWaveform.errors.ClippingWarning` for all values of the call. A code at
    the limit is not clipped, so a sample of exactly +-1.0 with the default scale does
    not warn. The warning changes no byte of the result. A caller that encodes in
    several calls can collect them with :func:`collect_clipping` and warn once.

    Args:
        data: Samples; full scale is +-1.0.
        scale: Factor that maps 1.0 to a code. 32768 with ``rounding="half_even"``
            reproduces the 0.5.x output.
        rounding: Tie handling: ``half_away`` (default), ``half_up`` or
            ``half_even``.
        stacklevel: Where the warning points, as in :func:`warnings.warn`; the default
            is the caller of this function.

    Raises:
        ValueError: On non-finite samples or an unknown rounding mode.
    """
    samples = np.asarray(data)
    if not np.iscomplexobj(samples):
        samples = samples.astype(np.float64) + 0j
    if samples.dtype not in _REAL_FOR:
        samples = samples.astype(np.complex128)
    real_type = _REAL_FOR[samples.dtype]
    flat = np.ascontiguousarray(samples).view(real_type)
    factor = float(scale)
    # Scale in float64 so that the rounding ties are decided on the exact product.
    scaled = flat.astype(np.float64) * factor
    low, high = _scaled_extremes(flat, factor)
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ValueError("samples must be finite")
    # Only a value beyond the limits can be clipped by the rounding; keep the
    # positions and the unrounded values of those, for the report. The positions
    # are flat (C order) positions in ``flat``, so a multidimensional ``scaled``
    # is read through its flat view at them. ``ravel`` is a view of the contiguous
    # ``scaled`` (``flat`` comes from ``ascontiguousarray``), so this makes no
    # copy of the samples. When more than half of the values may clip, the
    # positions and their values cost more than one copy of all values, so keep
    # that copy instead and drop the positions before the rounding allocates.
    candidates = None
    unrounded = None
    full_report = False
    if high > _INT16_MAX or low < _INT16_MIN:
        found = _clip_candidates(flat, factor)
        if found.size * 2 > flat.size:
            unrounded = scaled.copy()
            full_report = True
            del found
        else:
            candidates = found
            unrounded = scaled.ravel()[candidates]
    if rounding == "half_even":
        np.rint(scaled, out=scaled)
    elif rounding == "half_up":
        base = np.floor(scaled)
        scaled = base + ((scaled - base) >= 0.5)
    elif rounding == "half_away":
        base = np.trunc(scaled)
        up = (np.abs(scaled - base) >= 0.5).astype(scaled.dtype)
        scaled = base + np.copysign(up, scaled)
    else:
        raise ValueError(f"unknown rounding mode {rounding!r}")
    if unrounded is not None:
        if full_report:
            _report_clipping(scaled.ravel(), unrounded.ravel(), None, stacklevel + 1)
        else:
            _report_clipping(scaled.ravel(), unrounded, candidates, stacklevel + 1)
    np.clip(scaled, _INT16_MIN, _INT16_MAX, out=scaled)
    return scaled.astype("<i2")


def _scaled_extremes(flat: np.ndarray, factor: float) -> tuple[float, float]:
    """Return the lowest and the highest value of ``flat * factor`` in float64.

    The product is monotonic in the value, so the extremes of ``flat`` give the
    extremes of the product exactly, from a pass over ``flat``, which is half the
    size of the float64 product for complex64 samples. A NaN in ``flat`` or in
    ``factor`` gives NaN, and every non-finite product shows up in the result, so
    the result is finite exactly when every product is. An empty ``flat`` gives zeros.
    """
    if not flat.size:
        return 0.0, 0.0
    first = float(np.min(flat)) * factor
    second = float(np.max(flat)) * factor
    if math.isnan(first) or math.isnan(second):
        return math.nan, math.nan
    return min(first, second), max(first, second)


def _clip_candidates(flat: np.ndarray, factor: float) -> np.ndarray:
    """Return the positions in ``flat`` whose product with ``factor`` may clip.

    The search compares ``flat`` itself with limits that lie a little inside
    the exact ones, so it finds every value beyond the int16 range and maybe a few
    close to it; :func:`_report_clipping` decides on the rounded codes. Call it only
    when a product lies beyond the range, so that ``factor`` is finite and not zero.
    """
    largest = float(np.finfo(flat.dtype).max)
    lower, upper = sorted((_INT16_MIN / factor, _INT16_MAX / factor))
    lower = max(lower * _INSIDE, -largest)
    upper = min(upper * _INSIDE, largest)
    return np.flatnonzero((flat < lower) | (flat > upper))


def _report_pairs(
    rounded: np.ndarray, unrounded: np.ndarray, candidates: np.ndarray | None
) -> typing.Generator[tuple[np.ndarray, np.ndarray], None, None]:
    """Yield aligned ``(rounded, unrounded)`` chunks in C order.

    With ``candidates``, ``rounded`` is every value in flat order and
    ``unrounded`` holds the values at the candidates, in candidate order. Without
    candidates, both hold every value in flat order.
    """
    if candidates is None:
        for start in range(0, rounded.size, _REPORT_CHUNK):
            stop = start + _REPORT_CHUNK
            yield rounded[start:stop], unrounded[start:stop]
    else:
        for start in range(0, candidates.size, _REPORT_CHUNK):
            stop = start + _REPORT_CHUNK
            yield rounded[candidates[start:stop]], unrounded[start:stop]


def _report_clipping(
    rounded: np.ndarray,
    unrounded: np.ndarray,
    candidates: np.ndarray | None,
    stacklevel: int,
) -> None:
    """Hand the clipped values to the collector, or warn if there is none.

    ``rounded`` holds the codes before the clip and ``unrounded`` the same values
    before the rounding, both in flat (C order); see :func:`_report_pairs` for how
    ``candidates`` selects the values. ``stacklevel`` counts from this function.
    """
    values = 0
    peak = 0.0
    for rounded_chunk, unrounded_chunk in _report_pairs(rounded, unrounded, candidates):
        outside = (rounded_chunk > _INT16_MAX) | (rounded_chunk < _INT16_MIN)
        values += int(np.count_nonzero(outside))
        clipped = unrounded_chunk[outside]
        if clipped.size:
            peak = max(peak, float(np.abs(clipped).max()) / FULL_SCALE)
    if not values:
        return
    sink = _sink.get()
    if sink is not None:
        sink.add(values, peak)
        return
    summary = ClipSummary()
    summary.add(values, peak)
    warnings.warn(summary.message(), ClippingWarning, stacklevel=stacklevel)
