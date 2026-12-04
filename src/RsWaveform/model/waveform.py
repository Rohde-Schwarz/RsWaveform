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
from typing import Any, SupportsFloat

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

    Equality compares the clock, the meta and the samples by value. The clocks compare
    as float64 values, ``float(a) == float(b)``, the same rule the channel check of
    ``MultiChannelWaveform`` uses. An int, a float, a numpy scalar and a
    ``DefaultClock`` with the same float64 value are equal. A float32 clock is compared
    with the float64 value it stores: ``np.float32(1e6 + 0.1)`` is not equal to
    ``1e6 + 0.1``, and integers above 2**53 that round to the same float64, such as
    ``10**17 + 1`` and ``1e17``, are equal. Arrays never make it raise, including arrays
    nested in dicts, lists, tuples or object arrays. NaN
    equals NaN in float, complex and numpy inexact scalars and in inexact arrays.
    Other NaN-like values, such as ``Decimal("NaN")`` or ``numpy.datetime64("NaT")``,
    compare with ``==``. An array equals only an array. Lists and tuples are equal
    only when they have the same concrete type, which is stricter than ``==`` for
    subclasses such as namedtuple. Other meta values compare with ``==``; if that
    comparison does not return a single truth value, equality raises. Comparing two
    distinct cyclic structures raises ``RecursionError``. Comparing large object arrays
    in meta is slow (about 1 s for 10**6 elements); meta is meant for metadata, not
    bulk data.

    Equality ignores the complex dtype when the values are equal: a ``complex64``
    and a ``complex128`` array with the same samples compare equal. Code and tests
    that depend on the dtype must check ``iq.dtype`` themselves.

    Raises:
        TypeError: If ``iq`` is not a numpy array or is not complex, or if ``meta``
            is not a dict.
        ValueError: If ``iq`` is not one-dimensional, or if ``clock`` is not a real
            number, is not finite or is not greater than zero. The check follows the
            legacy ``require_clock``.
    """

    iq: np.ndarray
    clock: float | np.floating[Any] | np.integer[Any]
    meta: WaveformMeta = field(default_factory=_empty_meta)

    def __post_init__(self) -> None:
        """Check the fields; the clock is stored as given."""
        _check_iq(self.iq)
        _check_clock(self.clock)
        if not isinstance(self.meta, dict):
            raise TypeError(f"meta must be a dict, got {type(self.meta).__name__}")

    def __eq__(self, other: object) -> bool:
        """Compare by value; see the class docstring."""
        if not isinstance(other, Waveform):
            return NotImplemented
        return (
            _same_clock(self.clock, other.clock)
            and _same_meta(self.meta, other.meta)
            and _same_array(self.iq, other.iq)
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
    if isinstance(iq, np.ma.MaskedArray):
        raise TypeError(
            "iq must not be a numpy masked array; the encoders drop the mask"
        )
    if not np.issubdtype(iq.dtype, np.complexfloating):
        raise TypeError(f"iq must have a complex dtype, got {iq.dtype}")
    if iq.ndim != 1:
        raise ValueError(f"iq must be 1-D, got shape {iq.shape}")


def _check_clock(clock: object) -> None:
    """Raise if ``clock`` is not a real number that is finite and above zero.

    The value is checked, not converted: the caller keeps the object it gave.
    """
    if isinstance(clock, bool) or not isinstance(clock, numbers.Real):
        raise ValueError(f"clock must be a finite number above zero, got {clock!r}")
    try:
        number = float(clock)
    except OverflowError as exc:
        raise ValueError(
            f"clock must be finite and greater than 0, got {clock!r}"
        ) from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"clock must be finite and greater than 0, got {clock!r}")


def _same_clock(left: SupportsFloat, right: SupportsFloat) -> bool:
    """Return True if two clocks hold the same float64 value.

    This is the one clock rule of the model: ``Waveform`` equality and the channel
    check of ``MultiChannelWaveform`` both call it. The float64 conversion makes a
    float32 clock compare with the value it stores, not with numpy's weak promotion.
    """
    return float(left) == float(right)


_SEQUENCE_TYPES = (list, tuple)


def _same_array(left: np.ndarray, right: np.ndarray) -> bool:
    """Return True if both arrays have the same shape and equal values.

    NaN equals NaN in inexact arrays. Object arrays compare element by element, so
    the elements may be containers or arrays themselves.
    """
    if left.shape != right.shape:
        return False
    if left.dtype == object or right.dtype == object:
        return all(
            _same_value(a, b) for a, b in zip(left.flat, right.flat, strict=True)
        )
    both_inexact = np.issubdtype(left.dtype, np.inexact) and np.issubdtype(
        right.dtype, np.inexact
    )
    return bool(np.array_equal(left, right, equal_nan=both_inexact))


def _same_meta(left: Mapping[Any, Any], right: Mapping[Any, Any]) -> bool:
    """Return True if both mappings hold the same keys and equal values.

    An identical mapping is equal to itself without comparing its values.
    """
    if left is right:
        return True
    if left.keys() != right.keys():
        return False
    return all(_same_value(left[key], right[key]) for key in left)


def _is_nan(value: object) -> bool:
    """Return True for a float, complex or numpy inexact scalar that is NaN."""
    return isinstance(value, (float, complex, np.inexact)) and bool(np.isnan(value))


def _same_value(left: object, right: object) -> bool:
    """Compare two metadata values, recursing into containers and arrays.

    An array equals only an array. Mappings compare by keys and values. Lists and
    tuples compare only with the same concrete type, which is stricter than ``==``
    for subclasses such as namedtuple. Two float, complex or numpy inexact NaN values
    are equal. Any other value compares with ``==``, which may raise if it does not
    return a truth value. An identical object is equal to itself without being
    compared.
    """
    if left is right:
        return True
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return (
            isinstance(left, np.ndarray)
            and isinstance(right, np.ndarray)
            and _same_array(left, right)
        )
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        return (
            isinstance(left, Mapping)
            and isinstance(right, Mapping)
            and _same_meta(left, right)
        )
    if isinstance(left, _SEQUENCE_TYPES) or isinstance(right, _SEQUENCE_TYPES):
        return (
            isinstance(left, _SEQUENCE_TYPES)
            and isinstance(right, _SEQUENCE_TYPES)
            and type(left) is type(right)
            and len(left) == len(right)
            and all(_same_value(a, b) for a, b in zip(left, right, strict=True))
        )
    if _is_nan(left) and _is_nan(right):
        return True
    return bool(left == right)
