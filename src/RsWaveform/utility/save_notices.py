"""Warnings of a save: clipped samples, a lost clock, values stored as 0.

The clock is one that a format cannot store, and the values stored as 0 are finite
nonzero values that an iq.tar save divided by ``full_scale_volts``. A save reports
each once per call. A caller that runs several saves, such as
``write_many`` with worker threads or ``convert``, opens a ``deferred_notices`` scope
around each save. The saves then hand their notices to the scope instead of
warning, and the caller emits them once from its own thread, so the warning points at
the code that called it.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import math
import typing
import warnings

import numpy as np

from ..errors import ClippingWarning, ClockNotStoredWarning, ZeroedSamplesWarning
from ..formats.int16_iq import ClipSummary
from ..legacy.meta.defaults import DEFAULT_CLOCK_HZ

__all__ = [
    "SaveNotices",
    "deferred_notices",
    "report_clipping",
    "report_iqw_clock",
    "report_zeroed",
]


@dataclasses.dataclass
class SaveNotices:
    """The notices of one or several saves that were not emitted yet.

    Attributes:
        clipping: What the saves clipped, merged over the saves.
        iqw_clocks: The clocks in hertz that iqw saves dropped, each once, in order.
        zeroed: The number of finite nonzero values that iq.tar saves stored as 0,
            for each ``(full_scale_volts, type)``, in order.
    """

    clipping: ClipSummary = dataclasses.field(default_factory=ClipSummary)
    iqw_clocks: list[float] = dataclasses.field(default_factory=list)
    zeroed: dict[tuple[float, str], int] = dataclasses.field(default_factory=dict)

    def merge(self, other: SaveNotices) -> None:
        """Add the notices of ``other`` to these."""
        if other.clipping.values:
            self.clipping.merge(other.clipping)
        for clock in other.iqw_clocks:
            self.add_iqw_clock(clock)
        for key, count in other.zeroed.items():
            self.add_zeroed(*key, count)

    def add_zeroed(self, full_scale_volts: float, dtype: str, count: int) -> None:
        """Note ``count`` values that a division by ``full_scale_volts`` made 0."""
        key = (full_scale_volts, dtype)
        self.zeroed[key] = self.zeroed.get(key, 0) + count

    def add_iqw_clock(self, clock: float) -> None:
        """Note a dropped clock; a clock that is noted already is not noted again."""
        if clock not in self.iqw_clocks:
            self.iqw_clocks.append(clock)

    def emit(self, stacklevel: int) -> None:
        """Warn once for the clipping, each dropped clock and the values stored as 0.

        ``stacklevel`` counts from this method: 1 is this method, 2 its caller.
        """
        if self.clipping.values:
            warnings.warn(
                self.clipping.message(), ClippingWarning, stacklevel=stacklevel
            )
        for clock in self.iqw_clocks:
            warnings.warn(
                iqw_clock_message(clock), ClockNotStoredWarning, stacklevel=stacklevel
            )
        if self.zeroed:
            warnings.warn(
                zeroed_message(self.zeroed),
                ZeroedSamplesWarning,
                stacklevel=stacklevel,
            )


_scope: contextvars.ContextVar[SaveNotices | None] = contextvars.ContextVar(
    "RsWaveform_save_notices", default=None
)


@contextlib.contextmanager
def deferred_notices(
    notices: SaveNotices | None = None,
) -> typing.Generator[SaveNotices, None, None]:
    """Hold the notices of the saves in the block instead of warning.

    The scope belongs to the current thread, so a worker thread opens its own.

    Args:
        notices: Where to collect; ``None`` makes a new one.

    Yields:
        The notices. Call :meth:`SaveNotices.emit` after the block to warn.
    """
    held = SaveNotices() if notices is None else notices
    token = _scope.set(held)
    try:
        yield held
    finally:
        _scope.reset(token)


def report_clipping(clipped: ClipSummary, stacklevel: int) -> None:
    """Warn about clipped values of one save, or hand them to the open scope.

    ``stacklevel`` counts from this function: 1 is this function, 2 its caller.
    """
    if not clipped.values:
        return
    held = _scope.get()
    if held is not None:
        held.clipping.merge(clipped)
        return
    warnings.warn(clipped.message(), ClippingWarning, stacklevel=stacklevel)


def zeroed_message(zeroed: dict[tuple[float, str], int]) -> str:
    """Return the text of the warning for values that iq.tar saves stored as 0."""
    total = sum(zeroed.values())
    if len(zeroed) == 1:
        ((full_scale_volts, dtype),) = zeroed
        what = f"full_scale_volts {full_scale_volts!r} are too small for {dtype}"
    else:
        what = (
            "full_scale_volts are too small for the stored type ("
            + ", ".join(
                f"{count} by {full_scale_volts!r} for {dtype}"
                for (full_scale_volts, dtype), count in zeroed.items()
            )
            + ")"
        )
    if total == 1:
        # A total of 1 has one entry, so ``what`` names its one factor and type.
        ((full_scale_volts, dtype),) = zeroed
        return (
            "1 finite nonzero sample value divided by "
            f"full_scale_volts {full_scale_volts!r} is too small for {dtype} "
            "and is stored as 0; it loads back as 0. "
            "Use a smaller full_scale_volts to keep it."
        )
    return (
        f"{total} finite nonzero sample values divided by {what} and are stored as 0; "
        "they load back as 0. Use a smaller full_scale_volts to keep them."
    )


def report_zeroed(
    full_scale_volts: float, dtype: str, count: int, stacklevel: int
) -> None:
    """Warn about values that one iq.tar save stored as 0, or hand them to the scope.

    ``stacklevel`` counts from this function: 1 is this function, 2 its caller.
    A count of zero does not warn and notes nothing.
    """
    if not count:
        return
    held = _scope.get()
    if held is not None:
        held.add_zeroed(full_scale_volts, dtype, count)
        return
    message = zeroed_message({(full_scale_volts, dtype): count})
    warnings.warn(message, ZeroedSamplesWarning, stacklevel=stacklevel)


def iqw_clock_message(clock: float) -> str:
    """Return the text of the warning for a clock that an iqw save drops."""
    return (
        f"iqw stores no clock: the clock of {clock:.12g} Hz is not written, and a "
        f"file that is loaded again has the default clock of {DEFAULT_CLOCK_HZ:.12g} "
        "Hz. Save to iq.tar or npz to keep the clock."
    )


# Types that ``float`` converts or warns about, but that are no clock: a bool, text,
# and a complex number, for which numpy warns that the imaginary part is dropped.
_NOT_A_CLOCK = (
    bool,
    np.bool_,
    str,
    bytes,
    bytearray,
    complex,
    np.complexfloating,
)


def _hertz_of(clock: typing.Any) -> float | None:
    """Return ``float(clock)`` if it is a finite number, else ``None``."""
    if clock is None or isinstance(clock, _NOT_A_CLOCK):
        return None
    if isinstance(clock, np.ndarray) and (clock.ndim or clock.dtype.kind not in "iuf"):
        return None
    try:
        hertz = float(clock)
    except Exception:  # the save must not fail on a strange clock
        return None
    return hertz if math.isfinite(hertz) else None


def report_iqw_clock(clock: typing.Any, stacklevel: int) -> None:
    """Warn if ``clock`` is lost by an iqw save, or hand it to the open scope.

    The clock is lost when ``float(clock)`` is a finite number that differs from
    ``DEFAULT_CLOCK_HZ``, which is the clock of a loaded iqw file. That covers ints,
    floats, numpy scalars and 0-d arrays, ``Fraction`` and ``Decimal``. Nothing is
    reported for a missing clock, the default clock, a NaN or infinite clock (the
    validation of the clock owns those), a ``bool``, a string or bytes (a clock is
    a number), a complex number, an array with dimensions or with another dtype than
    an integer or a float, and any other value that ``float`` cannot
    convert, such as an int beyond the float range. ``stacklevel`` counts from this
    function: 1 is this function, 2 its caller.
    """
    hertz = _hertz_of(clock)
    if hertz is None or hertz == DEFAULT_CLOCK_HZ:
        return
    held = _scope.get()
    if held is not None:
        held.add_iqw_clock(hertz)
        return
    warnings.warn(
        iqw_clock_message(hertz), ClockNotStoredWarning, stacklevel=stacklevel
    )
