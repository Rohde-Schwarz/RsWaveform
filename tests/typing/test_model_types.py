"""Static check: the model types satisfy ``WaveformLike`` and ``join`` keeps its class.

``tox -e types`` runs ty over this file. Each ``ty: ignore`` comment must suppress an
error. If a declared type becomes looser, the comment is unused, ty reports it, and the
check fails. The wrong uses sit under ``TYPE_CHECKING``, which ty treats as true and
pytest does not execute, so the module imports at runtime.
"""

import typing
from collections.abc import Sequence

import numpy as np
from typing_extensions import assert_type

from RsWaveform.model.multi import MultiChannelWaveform, MultiSegmentWaveform
from RsWaveform.model.protocol import WaveformLike
from RsWaveform.model.waveform import Waveform

samples = np.zeros(4, dtype=np.complex64)
part = Waveform(samples, 1e6)
segments = MultiSegmentWaveform([part])
channels = MultiChannelWaveform([part, part])

# All three model types satisfy the protocol.
like_waveform: WaveformLike = part
like_segments: WaveformLike = segments
like_channels: WaveformLike = channels
like_all: list[WaveformLike] = [part, segments, channels]


def count_parts(waveform: WaveformLike) -> int:
    """Take any waveform-like object and read its parts."""
    parts: Sequence[Waveform] = waveform.parts()
    return len(parts)


counted: int = count_parts(channels)
assert_type(part.parts(), Sequence[Waveform])
assert_type(segments.parts(), Sequence[Waveform])
assert_type(channels.parts(), Sequence[Waveform])
assert_type(like_waveform.parts(), Sequence[Waveform])

# A collection built by ``join`` is revealed as the class that receives the call.
joined_channels = MultiChannelWaveform.join([part, part])
joined_segments = MultiSegmentWaveform.join(iter([part]), {"comment": "x"})
assert_type(joined_channels, MultiChannelWaveform)
assert_type(joined_segments, MultiSegmentWaveform)
joined_like: WaveformLike = MultiChannelWaveform.join([part])


class TaggedChannels(MultiChannelWaveform):
    """A subclass keeps its own type through ``join``."""


assert_type(TaggedChannels.join([part]), TaggedChannels)

if typing.TYPE_CHECKING:

    class NotWaveformLike:
        """Has no ``parts()``."""

    class WrongParts:
        """Has ``parts()`` with the wrong return type."""

        def parts(self) -> list[int]:
            """Return the wrong item type."""
            return [1]

    wrong_array: WaveformLike = samples  # ty: ignore[invalid-assignment]
    wrong_class: WaveformLike = NotWaveformLike()  # ty: ignore[invalid-assignment]
    wrong_parts: WaveformLike = WrongParts()  # ty: ignore[invalid-assignment]
    wrong_join: MultiSegmentWaveform = MultiChannelWaveform.join([part])  # ty: ignore[invalid-assignment]
    wrong_join_type = assert_type(joined_channels, MultiSegmentWaveform)  # ty: ignore[type-assertion-failure]
