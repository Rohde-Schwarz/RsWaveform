"""One waveform segment, the common case of the lean model (ADR 0001).

``Waveform`` holds decoded samples, the sample rate and the metadata of one segment.
Its checks are the invariants that ADR 0001 names: ``iq`` is a 1-D complex array and
``clock`` is finite and greater than zero. The array is kept without a copy, so a
change to the caller's array is visible in the waveform. The class holds no file
logic: ``load`` and ``save`` call ``RsWaveform.load`` and ``RsWaveform.save``.
"""

import math
import numbers
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

if sys.version_info >= (3, 11):
    from typing import Self
else:
    from typing_extensions import Self

from .._types import PathOrStream
from ..utility.stacklevel import transparent
from ._equality import _same_array, _same_clock, _same_meta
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
            empty dict when no value is given. The keys are not checked. The sample
            rate is the field ``clock``: the loaders put no ``clock`` key in ``meta``,
            and a saver writes the field, not a key of the same name.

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

    A subclass instance equals a ``Waveform`` with the same values, in either order;
    the subclass type is not compared. Collection subclasses are stricter: a subclass
    of ``MultiSegmentWaveform`` never equals its base class (see that class).

    Checks run at construction only. If ``clock`` is later set to a value that
    ``float()`` cannot convert, such as ``None``, comparing the waveform raises, even
    with itself: ``w == w`` has no identity shortcut.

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

    @property
    def parts(self) -> "Sequence[Waveform]":
        """The parts of this waveform: a tuple that holds only itself.

        This is the single-part case of ``WaveformLike``; a collection holds one part
        per segment or channel. The property is read-only.
        """
        return (self,)

    @classmethod
    def load(
        cls,
        source: PathOrStream,
        /,
        *,
        format: str | None = None,
        offset: int | None = None,
        count: int | None = None,
        **options: Any,
    ) -> Self:
        """Load a file that holds one waveform.

        The result is an instance of the class that is called. A file that holds
        several segments or channels raises ``RsWaveformError`` with a hint to
        ``MultiSegmentWaveform.load`` or ``MultiChannelWaveform.load``.

        A binary file-like object (an ``io.BytesIO``, a file opened with ``"rb"``) works
        as ``source`` for every format. It has no file name, so pass ``format``. wv and
        iqw can read a stream that cannot seek; iq.tar and npz cannot and raise
        ``io.UnsupportedOperation``, so read such data into an ``io.BytesIO`` first. An
        iqw file stores no clock; the loaded clock is 1 GHz unless you pass ``clock``.

        Args:
            source: A path or a binary stream, read from its current position.
            format: ``"wv"``, ``"iqw"``, ``"iqtar"`` or ``"npz"``. ``None`` takes it
                from the suffix of a path. A stream needs it: without it the call
                raises ``ValueError``.
            offset: The number of samples to skip. ``None`` means 0.
            count: The number of samples to read after ``offset``. ``None`` means all.
            **options: Options of the format, such as ``dtype``, ``strict`` or
                ``clock`` (iqw).

        Returns:
            The waveform.

        Raises:
            RsWaveformError: If the file holds several parts.

        See ``RsWaveform.load`` for the other errors and for the options.
        """
        from .._io import load

        return load(
            source, as_type=cls, format=format, offset=offset, count=count, **options
        )

    @transparent
    def save(
        self, target: PathOrStream, /, *, format: str | None = None, **options: Any
    ) -> None:
        """Save the waveform to a file.

        A binary file-like object (an ``io.BytesIO``, a file opened with ``"wb"``) works
        as ``target`` for every format. It has no file name, so pass ``format``. The
        bytes are those of a save to a path, except that an iq.tar archive names its
        members ``data...`` instead of after the file. A wv file stores int16 samples,
        so a round trip through wv is not sample-exact, and an iqw file stores no clock.

        Args:
            target: A path or a binary stream. A path is written atomically through a
                staged file; a stream is written in place, at its current position.
            format: ``"wv"``, ``"iqw"``, ``"iqtar"`` or ``"npz"``. ``None`` takes it
                from the suffix of a path. A stream needs it: without it the call
                raises ``ValueError``.
            **options: Options of the format, such as ``gain`` (wv).

        Warns:
            ClippingWarning: A wv save clipped samples beyond full scale.
            ClockNotStoredWarning: An iqw save got a clock other than 1 GHz, which iqw
                cannot store.
            ZeroedSamplesWarning: An iq.tar save without ``scale`` stored finite
                nonzero values as 0. All warnings point at the line that calls
                ``save``.

        See ``RsWaveform.save`` for the errors and for the options.
        """
        from .._io import save

        save(self, target, format=format, **options)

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
    # Exact arrays skip the masked check: touching ``np.ma`` would lazily
    # import the whole masked-array submodule on the first load of a file.
    if type(iq) is not np.ndarray and isinstance(iq, np.ma.MaskedArray):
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
