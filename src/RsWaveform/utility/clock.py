"""Checks on the sampling clock before it is written."""

import math
import numbers
import typing

from ..meta.defaults import DefaultClock


def require_clock(value: typing.Any) -> typing.Any:
    """Return ``value`` if it is a finite number above zero, else raise ValueError.

    The value is returned unchanged so that the file keeps the text the caller
    gave for it. A missing clock, or the meta default that nobody set, is refused
    like a clock of None.

    Raises:
        ValueError: If the clock is missing, is the default, is not a real number
            (strings and booleans included), is not finite, or is not above zero.
    """
    if value is None or isinstance(value, DefaultClock):
        raise ValueError("Clock is a mandatory parameter!")
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"Clock must be a finite number above zero, got {value!r}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"Clock must be a finite number, got {value!r}") from exc
    if not (math.isfinite(number) and number > 0):
        raise ValueError(f"Clock must be a finite number above zero, got {value!r}")
    return value
