"""Checks on the sampling clock before it is written."""

import math
import numbers
import typing
import warnings

from ..legacy.meta.defaults import DefaultClock

DEFAULT_CLOCK_WARNING = "no clock set; writing the default 1 GHz clock"


def require_clock(value: typing.Any) -> typing.Any:
    """Return ``value`` if it is a finite number above zero, else raise ValueError.

    The value is returned unchanged so that the file keeps the text the caller
    gave for it. The meta default (see :class:`DefaultClock`) is a valid clock;
    use :func:`warn_default_clock` to tell the caller that nobody set it.

    Raises:
        ValueError: If the clock is missing or None, is not a real number
            (strings and booleans included), is not finite, or is not above zero.
    """
    if value is None:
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


def warn_default_clock(
    clocks: typing.Iterable[typing.Any], *, stacklevel: int = 3
) -> None:
    """Emit one ``UserWarning`` if any of ``clocks`` is the unset meta default.

    Call it once per save, after the clocks passed :func:`require_clock`. The default
    ``stacklevel`` points at the caller of the function that calls this one.
    """
    if any(isinstance(clock, DefaultClock) for clock in clocks):
        warnings.warn(DEFAULT_CLOCK_WARNING, UserWarning, stacklevel=stacklevel)
