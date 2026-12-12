"""Collections of waveform parts: segments and channels (ADR 0001).

``MultiSegmentWaveform`` holds sequential segments, as a wv file does. Its segments
may differ in length and clock. ``MultiChannelWaveform`` holds parallel channels, as
an iq.tar file does. Its channels must share one length and one clock.

The collections keep the parts they are given, without copying them, and they check the
rules of their type when they are built. They hold no file logic: ``load`` and ``save``
call ``RsWaveform.load`` and ``RsWaveform.save``.
"""

import operator
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, SupportsIndex, cast

if sys.version_info >= (3, 11):
    from typing import Self
else:
    from typing_extensions import Self

from .._types import PathOrStream
from ..utility.stacklevel import transparent
from ._equality import _same_clock, _same_meta
from .meta_types import IqTarMeta, WvsMeta
from .waveform import Waveform

# Metadata of the whole file: the keys that the container holds, not one part. A
# multi-segment wv file holds WvsMeta keys and an iq.tar file holds IqTarMeta keys.
FileMeta = WvsMeta | IqTarMeta


def _merge_meta(file_meta: Mapping[str, Any], part_meta: Mapping[str, Any]) -> Any:
    """Return a new top-level dict of the file metadata with the part's keys on top.

    This is the merge rule of ``split()``: shallow, so nested values are shared, and a
    key that the part holds wins. It is a function so that other code that merges file
    and part metadata, for example in another key spelling, applies the same rule. The
    return type is ``Any`` because the keys are the caller's: typed metadata for
    ``split()``, legacy keys for the legacy view.
    """
    return {**file_meta, **part_meta}


def _empty_meta() -> FileMeta:
    """Return a new empty metadata dict for one instance."""
    return {}


@dataclass(eq=False)
class _WaveformCollection:
    """Shared logic of the multi-part types: parts, sequence access and the meta merge.

    Attributes:
        parts: The parts in order. The constructor takes a list or a tuple of
            ``Waveform`` and stores a tuple, so the attribute is read-only: assigning
            to it raises ``AttributeError``, and the collection cannot grow or shrink.
            The part objects are not copied. To get another collection, build one with
            ``join()`` or ``dataclasses.replace(collection, parts=...)``.
        meta: The metadata of the whole file, a plain dict. Each instance gets its own
            empty dict when no value is given. The keys are not checked.

    The constructor checks the parts and the metadata. It raises ``TypeError`` if
    ``parts`` is not a list or a tuple, if a part is not a ``Waveform``, or if ``meta``
    is not a dict. It raises ``ValueError`` if ``parts`` is empty or the parts break
    the rules of the subclass. ``join()`` builds the collection through the same
    constructor. Checks run at construction only: changing the clock or the length of
    a part later is not checked.

    Equality compares the file metadata and the parts in order, with the equality of
    ``Waveform``. The types must match exactly: a subclass of a collection never equals
    its base class, even with the same parts, and collections of different types are
    never equal. The class is mutable and unhashable.

    ``meta=None`` is not a valid field value: the constructor raises ``TypeError``.
    ``join()`` treats ``meta=None`` as "no file metadata" and stores an empty dict.

    Checks run at construction only. If a part's clock is later set to a value that
    ``float()`` cannot convert, such as ``None``, ``c == c`` still returns True,
    because both sides hold the same objects and the identity shortcut skips the
    values. Comparing ``c`` with a collection that holds a different part object
    raises, because the clock is converted with ``float()``. A value that ``float()``
    accepts, such as ``0`` or ``nan``, compares by value and does not raise.
    """

    parts: Final[Sequence[Waveform]]
    meta: FileMeta = field(default_factory=_empty_meta)

    def __post_init__(self) -> None:
        """Check the fields and the rules of the collection type."""
        if not isinstance(self.parts, (list, tuple)):
            raise TypeError(
                f"parts must be a list or a tuple, got {type(self.parts).__name__}"
            )
        if not isinstance(self.meta, dict):
            raise TypeError(f"meta must be a dict, got {type(self.meta).__name__}")
        for index, part in enumerate(self.parts):
            if not isinstance(part, Waveform):
                raise TypeError(
                    f"part {index} must be a Waveform, got {type(part).__name__}"
                )
        if not self.parts:
            raise ValueError(f"{type(self).__name__} needs at least one part")
        # A tuple of the same part objects: the collection cannot grow or shrink.
        # ``object.__setattr__`` skips the read-only guard of ``__setattr__``.
        object.__setattr__(self, "parts", tuple(self.parts))
        self._check_parts()

    def __setattr__(self, name: str, value: object) -> None:
        """Refuse to replace ``parts``; every other attribute is set as usual."""
        if name == "parts" and "parts" in self.__dict__:
            raise AttributeError(
                f"parts of a {type(self).__name__} is read-only; "
                "build a new collection with join()"
            )
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        """Refuse to delete ``parts``; every other attribute is deleted as usual."""
        if name == "parts":
            raise AttributeError(f"parts of a {type(self).__name__} is read-only")
        super().__delattr__(name)

    def _check_parts(self) -> None:
        """Check the rules of this collection type. Segments have none."""

    @classmethod
    def join(cls, parts: Iterable[Waveform], meta: FileMeta | None = None) -> Self:
        """Build a collection from parts in the given order.

        Args:
            parts: The parts. Any iterable of ``Waveform`` is accepted; it is read once.
                A ``MultiSegmentWaveform`` passed here is read as an iterable of its
                parts; the checks of the receiving class still run.
            meta: The metadata of the whole file. The dict is stored as given. If it
                is None, the collection gets a new empty dict: no file metadata. The
                constructor does not accept None.

        Returns:
            A new collection of this class that holds the same part objects.

        Raises:
            TypeError: If ``parts`` is not iterable, a part is not a ``Waveform``, or
                ``meta`` is not a dict.
            ValueError: If there are no parts, or the parts break the rules of the
                class (channel length or clock for ``MultiChannelWaveform``).
        """
        return cls(list(parts), {} if meta is None else meta)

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
        """Load a file as this collection type.

        The result is an instance of the class that is called. A file with one part
        loads as a collection with one part. The format decides where its metadata
        goes, as for a file with several parts: wv keeps ``comment``, ``rms`` and
        ``peak`` on the part and the other keys on the collection, npz keeps all of it
        on the part (unless the file was saved from a collection: then the file
        metadata is the metadata of the collection), and iq.tar keeps all of it on the
        collection. An npz file loads as the collection that is called, whatever it
        says about its parts. A format that cannot hold the type raises ``TypeError``:
        wv holds ``MultiSegmentWaveform``, iq.tar holds ``MultiChannelWaveform``, npz
        holds both and iqw holds neither.

        A binary file-like object (an ``io.BytesIO``, a file opened with ``"rb"``) works
        as ``source``. It has no file name, so pass ``format``. wv can read a stream
        that cannot seek; iq.tar and npz cannot and raise ``io.UnsupportedOperation``,
        so read such data into an ``io.BytesIO`` first.

        Args:
            source: A path or a binary stream, read from its current position.
            format: ``"wv"``, ``"iqw"``, ``"iqtar"`` or ``"npz"``. ``None`` takes it
                from the suffix of a path. A stream needs it: without it the call
                raises ``ValueError``.
            offset: The number of samples to skip in every part. ``None`` means 0.
            count: The number of samples to read after ``offset``. ``None`` means all.
            **options: Options of the format, such as ``dtype`` or ``strict``.

        Returns:
            The collection.

        Raises:
            TypeError: If the format cannot hold this type.
            ValueError: For ``MultiChannelWaveform``, if the entries of an npz file
                differ in length or clock.

        See ``RsWaveform.load`` for the other errors and for the options.
        """
        from .._io import load

        # ``cls`` is a subclass of one of the two concrete collections. The type
        # checker only knows the private base class, which ``load`` does not name.
        return load(
            source,
            as_type=cast("type[Any]", cls),
            format=format,
            offset=offset,
            count=count,
            **options,
        )

    @transparent
    def save(
        self, target: PathOrStream, /, *, format: str | None = None, **options: Any
    ) -> None:
        """Save the collection to a file.

        A binary file-like object (an ``io.BytesIO``, a file opened with ``"wb"``) works
        as ``target``. It has no file name, so pass ``format``. The bytes are those of
        a save to a path, except that an iq.tar archive names its members ``data...``
        instead of after the file. A wv file stores int16 samples, so a round trip
        through wv is not sample-exact.

        Args:
            target: A path or a binary stream. A path is written atomically through a
                staged file; a stream is written in place, at its current position.
            format: ``"wv"``, ``"iqw"``, ``"iqtar"`` or ``"npz"``. ``None`` takes it
                from the suffix of a path. A stream needs it: without it the call
                raises ``ValueError``.
            **options: Options of the format, such as ``gain`` (wv).

        Raises:
            TypeError: If the format cannot hold this type.

        Warns:
            ClippingWarning: A wv save clipped samples beyond full scale.
            ClockNotStoredWarning: An iqw save got a clock other than 1 GHz, which iqw
                cannot store.
            ZeroedSamplesWarning: An iq.tar save without ``scale`` stored finite
                nonzero values as 0. All warnings point at the line that calls
                ``save``.

        See ``RsWaveform.save`` for the other errors and for the options.
        """
        from .._io import save

        save(cast("Any", self), target, format=format, **options)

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

        Round trip: ``join(c.parts, c.meta)`` rebuilds a collection equal to ``c``.
        ``join(c.split(), c.meta)`` does not: the merged file keys stay on the parts,
        so its parts differ from the original parts.
        """
        return [
            Waveform(part.iq, part.clock, _merge_meta(self.meta, part.meta))
            for part in self.parts
        ]

    def __len__(self) -> int:
        """Return the number of parts."""
        return len(self.parts)

    def __iter__(self) -> Iterator[Waveform]:
        """Iterate over the parts in order."""
        return iter(self.parts)

    def __getitem__(self, index: SupportsIndex) -> Waveform:
        """Return the part at ``index``.

        Negative indices count from the end. An index out of range raises
        ``IndexError``. An index that is not an integer raises ``TypeError``: a
        ``bool`` (removed in 1.0), a slice, a float or a string. Integer types of
        numpy are accepted; they support ``__index__``, which the type hint names.
        """
        if isinstance(index, bool):
            raise TypeError("index must be an int, not bool")
        return self.parts[operator.index(index)]

    def __eq__(self, other: object) -> bool:
        """Compare by type, file metadata and parts; see the class docstring."""
        if not isinstance(other, _WaveformCollection) or type(other) is not type(self):
            return NotImplemented
        return _same_meta(self.meta, other.meta) and self.parts == other.parts


@dataclass(eq=False)
class MultiSegmentWaveform(_WaveformCollection):
    """Sequential segments of one file, such as the segments of a wv file.

    Segments may differ in length and clock. Their order is the order of ``parts``.
    """


@dataclass(eq=False)
class MultiChannelWaveform(_WaveformCollection):
    """Parallel channels of one file, such as the channels of an iq.tar file.

    All channels must have the same number of samples and the same clock. Clocks are
    compared with the same rule as ``Waveform`` equality: ``float(a) == float(b)``, a
    float64 comparison. An int, a float, a numpy scalar or a ``DefaultClock`` with the
    same float64 value is equal to the others. A float32 clock is compared with the
    float64 value it stores: ``np.float32(1e6 + 0.1)`` stores 1000000.125, so it is not
    equal to the Python float ``1e6 + 0.1``. Integers above 2**53 that round to the same
    float64, such as ``10**17 + 1`` and ``1e17``, are equal.

    The constructor and ``join()`` raise ``ValueError`` when a channel differs from the
    first channel in length or clock. The message names the channel index. The first
    channel is the reference for all others.
    """

    def _check_parts(self) -> None:
        """Require every channel to match the first channel in length and clock."""
        first = self.parts[0]
        for index, part in enumerate(self.parts[1:], start=1):
            if len(part.iq) != len(first.iq):
                raise ValueError(
                    f"channel {index} has {len(part.iq)} samples, "
                    f"channel 0 has {len(first.iq)}"
                )
            if not _same_clock(part.clock, first.clock):
                raise ValueError(
                    f"channel {index} has clock {part.clock!r}, "
                    f"channel 0 has clock {first.clock!r}"
                )
