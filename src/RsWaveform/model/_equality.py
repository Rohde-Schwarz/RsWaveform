"""Value equality of the model: the clock rule and the comparison of values.

``Waveform`` and the collections in ``multi`` compare with these functions, so both
agree on when two values are equal. The module is private and not part of the API.
"""

from collections.abc import Mapping
from typing import Any, SupportsFloat

import numpy as np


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
