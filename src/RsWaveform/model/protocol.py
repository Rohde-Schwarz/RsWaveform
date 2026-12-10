"""The structural type that every model waveform satisfies (ADR 0001).

``WaveformLike`` lets code accept a ``Waveform``, a ``MultiSegmentWaveform`` or a
``MultiChannelWaveform`` without naming each one. The protocol is structural: a class
satisfies it by having the methods, with no base class to inherit.
"""

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from .._types import PathOrStream
from .waveform import Waveform


@runtime_checkable
class WaveformLike(Protocol):
    """Anything that can hand out its parts as ``Waveform`` objects and save itself.

    ``Waveform``, ``MultiSegmentWaveform`` and ``MultiChannelWaveform`` satisfy this
    protocol. ``load`` is not a member: each class has its own classmethod, so the
    result of ``Waveform.load`` is a ``Waveform``, not a ``WaveformLike``.

    ``isinstance`` checks only that ``parts`` and ``save`` exist, not what they take
    or return. Do not use it to tell model objects from legacy objects or plain input;
    check the concrete model types (``Waveform``, ``MultiSegmentWaveform``,
    ``MultiChannelWaveform``) instead. ``RsWaveform.save`` accepts only those types.
    """

    @property
    def parts(self) -> Sequence[Waveform]:
        """The parts in order, read-only.

        A ``Waveform`` has a tuple that holds only itself. A collection has its
        segments or channels.
        """
        ...

    def save(self, target: PathOrStream, /, **options: Any) -> None:
        """Save to a path or a binary stream; see ``RsWaveform.save``."""
        ...
