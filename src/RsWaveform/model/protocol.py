"""The structural type that every model waveform satisfies (ADR 0001).

``WaveformLike`` lets code accept a ``Waveform``, a ``MultiSegmentWaveform`` or a
``MultiChannelWaveform`` without naming each one. The protocol is structural: a class
satisfies it by having the method, with no base class to inherit.
"""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from .waveform import Waveform


@runtime_checkable
class WaveformLike(Protocol):
    """Anything that can hand out its parts as ``Waveform`` objects.

    ``Waveform``, ``MultiSegmentWaveform`` and ``MultiChannelWaveform`` satisfy this
    protocol. ``save`` is deliberately not a member yet; it joins the protocol with the
    public save API.

    ``isinstance`` checks only that ``parts`` exists, not what it returns. Do not use it
    to tell model objects from legacy objects or plain input; check the concrete model
    types (``Waveform``, ``MultiSegmentWaveform``, ``MultiChannelWaveform``) instead.
    """

    def parts(self) -> Sequence[Waveform]:
        """Return the parts in order.

        A ``Waveform`` returns a tuple that holds only itself. A collection returns
        its segments or channels.
        """
        ...
