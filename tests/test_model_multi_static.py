"""Static check: the collections return and accept the declared types.

``tox -e types`` runs ty over this file. Each ``ty: ignore`` comment must suppress an
error. If a declared type becomes looser, the comment is unused, ty reports it, and the
check fails. The wrong constructions sit under ``TYPE_CHECKING``, which ty treats as
true and pytest does not execute, so the module imports at runtime.

``join()`` returns ``Self``, so the class that receives the call is the type ty reveals.
"""

import typing
from collections.abc import Sequence

import numpy as np
from typing_extensions import assert_type

from RsWaveform.model.meta_types import WaveformMeta
from RsWaveform.model.multi import MultiChannelWaveform, MultiSegmentWaveform
from RsWaveform.model.waveform import Waveform

samples = np.zeros(4, dtype=np.complex64)
part = Waveform(samples, 1e6)

segments: MultiSegmentWaveform = MultiSegmentWaveform([part])
channels: MultiChannelWaveform = MultiChannelWaveform([part, part])
joined_segments = MultiSegmentWaveform.join([part])
joined_channels = MultiChannelWaveform.join(iter([part]), {"comment": "x"})
assert_type(joined_segments, MultiSegmentWaveform)
assert_type(joined_channels, MultiChannelWaveform)

first_part: Waveform = segments[0]
numpy_index_part: Waveform = segments[np.int64(0)]
last_part: Waveform = channels[-1]
for each_part in channels:
    assert_type(each_part, Waveform)
pieces: list[Waveform] = channels.split()
parts_view: Sequence[Waveform] = channels.parts()
count: int = len(channels)
segment_meta: WaveformMeta = segments.meta
segments.meta = {"copyright": "x"}
segments.parts_ = [part, part]

if typing.TYPE_CHECKING:
    wrong_part_type = MultiSegmentWaveform([samples])  # ty: ignore[invalid-argument-type]
    wrong_parts_container = MultiSegmentWaveform((part,))  # ty: ignore[invalid-argument-type]
    wrong_meta = MultiSegmentWaveform([part], [])  # ty: ignore[invalid-argument-type]
    wrong_join_items = MultiChannelWaveform.join([samples])  # ty: ignore[invalid-argument-type]
    wrong_index = segments["0"]  # ty: ignore[invalid-argument-type]
    wrong_float_index = segments[1.0]  # ty: ignore[invalid-argument-type]
    segments.parts_ = (part,)  # ty: ignore[invalid-assignment]
    wrong_file_key_type: int = segments.meta["mwv_segment_clock_mode"]  # ty: ignore[invalid-assignment]
    wrong_join_result = assert_type(joined_segments, MultiChannelWaveform)  # ty: ignore[type-assertion-failure]
