"""One waveform segment, the common case of the lean model (ADR 0001).

``Waveform`` holds decoded samples, the sample rate and the metadata of one segment.
It does no file I/O. Its checks are the invariants that ADR 0001 names: ``iq`` is a
1-D complex array and ``clock`` is finite and greater than zero. The array is kept
without a copy, so a change to the caller's array is visible in the waveform.
"""

import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from .meta_types import WaveformMeta


def _empty_meta() -> WaveformMeta:
    """Return a new empty metadata dict for one instance."""
    return {}


@dataclass(repr=False, eq=False)
class Waveform:
    """One segment of decoded complex samples at one sample rate.

    The constructor checks the fields once. Later assignments are not checked.
    The class is mutable and unhashable.

    Attributes:
        iq: The samples: a one-dimensional array of any complex dtype. The array is
            stored as given, without a copy or a dtype conversion. An empty array is
            allowed.
        clock: The sample rate in hertz. It is validated and stored as given, so the
            object and its type are kept. For example, the ``DefaultClock`` of the
            legacy meta defaults keeps its type, which the savers use to warn that
            no clock was set.
        meta: The metadata of the segment, a plain dict. Each instance gets its own
            empty dict when no value is given. The keys are not checked.

    Equality compares the clock, the meta and the samples by value. Samples compare
    with ``numpy.array_equal(..., equal_nan=True)``, so two waveforms that hold NaN
    samples at the same positions are equal. Meta values compare with ``==``, except
    values that are arrays, which compare with ``numpy.array_equal``. Comparing
    never raises on arrays.

    Raises:
        TypeError: If ``iq`` is not a numpy array or is not complex, if ``clock`` is
            not a real number, or if ``meta`` is not a dict.
        ValueError: If ``iq`` is not one-dimensional, or if ``clock`` is not finite
            or not greater than zero.
    """

    iq: np.ndarray
    clock: float
    meta: WaveformMeta = field(default_factory=_empty_meta)

    def __post_init__(self) -> None:
        """Check the fields and store the clock as a float."""
        _check_iq(self.iq)
        _check_clock(self.clock)
        if not isinstance(self.meta, dict):
            raise TypeError(f"meta must be a dict, got {type(self.meta).__name__}")

    def __eq__(self, other: object) -> bool:
        """Compare by value; see the class docstring."""
        if not isinstance(other, Waveform):
            return NotImplemented
        return (
            self.clock == other.clock
            and _same_meta(self.meta, other.meta)
            and bool(np.array_equal(self.iq, other.iq, equal_nan=True))
        )

    def __repr__(self) -> str:
        """Show the dtype and shape of the samples, not the samples themselves."""
        return (
            f"{type(self).__name__}("
            f"iq=<{self.iq.dtype} array of shape {self.iq.shape}>, "
            f"clock={self.clock!r}, meta={self.meta!r})"
        )


def _check_iq(iq: object) -> None:
    """Raise if ``iq`` is not a one-dimensional complex numpy array."""
    if not isinstance(iq, np.ndarray):
        raise TypeError(f"iq must be a numpy.ndarray, got {type(iq).__name__}")
    if not np.issubdtype(iq.dtype, np.complexfloating):
        raise TypeError(f"iq must have a complex dtype, got {iq.dtype}")
    if iq.ndim != 1:
        raise ValueError(f"iq must be 1-D, got shape {iq.shape}")


def _check_clock(clock: object) -> None:
    """Raise if ``clock`` is not a real number that is finite and above zero.

    The value is checked, not converted: the caller keeps the object it gave.
    """
    if isinstance(clock, bool) or not isinstance(clock, numbers.Real):
        raise TypeError(f"clock must be a real number, got {type(clock).__name__}")
    try:
        number = float(clock)
    except OverflowError as exc:
        raise ValueError(
            f"clock must be finite and greater than 0, got {clock!r}"
        ) from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"clock must be finite and greater than 0, got {clock!r}")


def _same_meta(left: Mapping[str, object], right: Mapping[str, object]) -> bool:
    """Return True if both metadata dicts hold the same keys and equal values."""
    if left.keys() != right.keys():
        return False
    return all(_same_value(left[key], right[key]) for key in left)


def _same_value(left: object, right: object) -> bool:
    """Compare two metadata values; arrays compare element-wise without raising."""
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return (
            isinstance(left, np.ndarray)
            and isinstance(right, np.ndarray)
            and bool(np.array_equal(left, right))
        )
    return bool(left == right)
