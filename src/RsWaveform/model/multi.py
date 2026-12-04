"""Collections of waveform parts: segments and channels (ADR 0001).

``MultiSegmentWaveform`` holds sequential segments, as a wv file does. Its segments
may differ in length and clock. ``MultiChannelWaveform`` holds parallel channels, as
an iq.tar file does. Its channels must share one length and one clock.

The collections do no file I/O. They keep the parts they are given, without copying
them, and they check the rules of their type when they are built.
"""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field

from typing_extensions import Self

from .meta_types import WaveformMeta
from .waveform import Waveform, _same_meta

# Metadata of the whole file: the keys that the container holds, not one part.
FileMeta = WaveformMeta


def _empty_meta() -> FileMeta:
    """Return a new empty metadata dict for one instance."""
    return {}


@dataclass(eq=False)
class _WaveformCollection:
    """Shared logic of the multi-part types: parts, sequence access and the meta merge.

    Attributes:
        parts_: The parts in order, a list of ``Waveform``. The list is stored as
            given; the parts are not copied.
        meta: The metadata of the whole file, a plain dict. Each instance gets its own
            empty dict when no value is given. The keys are not checked.

    The constructor checks the parts and the metadata. It raises ``TypeError`` if
    ``parts_`` is not a list, if a part is not a ``Waveform``, or if ``meta`` is not a
    dict. It raises ``ValueError`` if ``parts_`` is empty or the parts break the rules
    of the subclass. ``join()`` builds the collection through the same constructor. The
    checks run once, when the collection is built; later changes to ``parts_`` or to a
    part are not checked.

    Equality compares the file metadata and the parts in order, with the equality of
    ``Waveform``. Collections of different types are never equal, even with the same
    parts. The class is mutable and unhashable.
    """

    parts_: list[Waveform]
    meta: FileMeta = field(default_factory=_empty_meta)

    def __post_init__(self) -> None:
        """Check the fields and the rules of the collection type."""
        if not isinstance(self.parts_, list):
            raise TypeError(f"parts_ must be a list, got {type(self.parts_).__name__}")
        if not isinstance(self.meta, dict):
            raise TypeError(f"meta must be a dict, got {type(self.meta).__name__}")
        for index, part in enumerate(self.parts_):
            if not isinstance(part, Waveform):
                raise TypeError(
                    f"part {index} must be a Waveform, got {type(part).__name__}"
                )
        if not self.parts_:
            raise ValueError(f"{type(self).__name__} needs at least one part")
        self._check_parts()

    def _check_parts(self) -> None:
        """Check the rules of this collection type. Segments have none."""

    @classmethod
    def join(cls, parts: Iterable[Waveform], meta: FileMeta | None = None) -> Self:
        """Build a collection from parts in the given order.

        Args:
            parts: The parts. Any iterable of ``Waveform`` is accepted; it is read once.
            meta: The metadata of the whole file. The dict is stored as given. If it
                is None, the collection gets a new empty dict.

        Returns:
            A new collection of this class that holds the same part objects.

        Raises:
            TypeError: If a part is not a ``Waveform`` or ``meta`` is not a dict.
            ValueError: If there are no parts, or the parts break the rules of the
                class (channel length or clock for ``MultiChannelWaveform``).
        """
        return cls(list(parts), {} if meta is None else meta)

    def parts(self) -> Sequence[Waveform]:
        """Return the parts in order, as stored: their metadata is not merged.

        The sequence is a new tuple that holds the same part objects, so a
        ``Waveform`` subclass instance comes back as that subclass.
        """
        return tuple(self.parts_)

    def split(self) -> list[Waveform]:
        """Return one plain ``Waveform`` per part, with the file metadata merged in.

        The merge is shallow. Each returned part gets a new top-level dict that holds
        the file metadata, with the part's own keys on top, so a key the part already
        holds wins. Nested values (lists, dicts, arrays) are not copied: a returned
        part shares them with the collection's metadata and with the part's own
        metadata, and changing one changes all of them.

        The samples and the clock objects are the same objects as in the collection.
        Each returned object is a ``Waveform``, even when the part was a subclass.
        The collection itself does not change.

        Round trip: ``join(c.parts(), c.meta)`` rebuilds a collection equal to ``c``.
        ``join(c.split(), c.meta)`` does not: the merged file keys stay on the parts,
        so its parts differ from the original parts.
        """
        return [
            Waveform(part.iq, part.clock, {**self.meta, **part.meta})
            for part in self.parts_
        ]

    def __len__(self) -> int:
        """Return the number of parts."""
        return len(self.parts_)

    def __iter__(self) -> Iterator[Waveform]:
        """Iterate over the parts in order."""
        return iter(self.parts_)

    def __getitem__(self, index: int) -> Waveform:
        """Return the part at ``index``.

        Negative indices count from the end. An index out of range raises
        ``IndexError``. A ``bool`` index raises ``TypeError``; bool indices are
        removed in 1.0. Only an integer index is part of the contract: a slice
        currently returns a list of parts, and that behavior is not promised.
        """
        if isinstance(index, bool):
            raise TypeError("index must be an int, not bool")
        return self.parts_[index]

    def __eq__(self, other: object) -> bool:
        """Compare by type, file metadata and parts; see the class docstring."""
        if not isinstance(other, _WaveformCollection) or type(other) is not type(self):
            return NotImplemented
        return _same_meta(self.meta, other.meta) and self.parts_ == other.parts_


@dataclass(eq=False)
class MultiSegmentWaveform(_WaveformCollection):
    """Sequential segments of one file, such as the segments of a wv file.

    Segments may differ in length and clock. Their order is the order of ``parts_``.
    """


@dataclass(eq=False)
class MultiChannelWaveform(_WaveformCollection):
    """Parallel channels of one file, such as the channels of an iq.tar file.

    All channels must have the same number of samples and the same clock. Clocks are
    compared as float64 values, ``float(a) == float(b)``, not with the numpy promotion
    rules. An int, a float, a numpy scalar or a ``DefaultClock`` with the same float64
    value is equal to the others. A float32 clock is compared with the float64 value it
    stores: ``np.float32(1e6 + 0.1)`` stores 1000000.125, so it is not equal to the
    Python float ``1e6 + 0.1``.

    The channel rule and ``Waveform.__eq__`` disagree, in both directions, and this is
    open. ``Waveform.__eq__`` compares clocks with ``==``. Under numpy's weak promotion
    ``np.float32(1e6 + 0.1) == 1e6 + 0.1`` is True, so two waveforms the channel rule
    keeps apart compare equal. An integer above 2**53 is the other way round: ``10**17
    + 1`` and ``1e17`` round to the same float64, so the channel rule accepts them,
    while ``10**17 + 1 == 1e17`` is False in Python, so the waveforms compare unequal.
    The rule must be unified before the public API (R11).

    The constructor and ``join()`` raise ``ValueError`` when a channel differs from the
    first channel in length or clock. The message names the channel index. The first
    channel is the reference for all others.
    """

    def _check_parts(self) -> None:
        """Require every channel to match the first channel in length and clock."""
        first = self.parts_[0]
        for index, part in enumerate(self.parts_[1:], start=1):
            if len(part.iq) != len(first.iq):
                raise ValueError(
                    f"channel {index} has {len(part.iq)} samples, "
                    f"channel 0 has {len(first.iq)}"
                )
            if float(part.clock) != float(first.clock):
                raise ValueError(
                    f"channel {index} has clock {part.clock!r}, "
                    f"channel 0 has clock {first.clock!r}"
                )
