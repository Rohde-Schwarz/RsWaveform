"""Static check: the types that ``load`` and ``save`` reveal.

``tox -e types`` runs ty over this file. Each ``ty: ignore`` comment must suppress an
error. If a declared type becomes looser, the comment is unused, ty reports it, and the
check fails. The calls sit in functions that pytest never runs, so the module imports
at runtime without reading or writing a file.
"""

import io
from pathlib import Path

import numpy as np
from typing_extensions import assert_type

import RsWaveform
from RsWaveform import (
    MultiChannelWaveform,
    MultiSegmentWaveform,
    Waveform,
    WaveformLike,
)

Loaded = Waveform | MultiSegmentWaveform | MultiChannelWaveform


class TaggedWaveform(Waveform):
    """A subclass: its loader reveals the subclass."""


class TaggedSegments(MultiSegmentWaveform):
    """A subclass of a collection."""


def loading() -> None:
    """Every source type is accepted and the called class decides the result."""
    assert_type(RsWaveform.load("a.wv"), Loaded)
    assert_type(RsWaveform.load(Path("a.wv")), Loaded)
    assert_type(RsWaveform.load(io.BytesIO(b""), format="wv"), Loaded)
    assert_type(RsWaveform.load("a.iqw", clock=1e6, offset=1, count=2), Loaded)
    assert_type(RsWaveform.load("a.wv", as_type=None), Loaded)
    assert_type(RsWaveform.load("a.wv", as_type=Waveform), Waveform)
    assert_type(
        RsWaveform.load("a.wv", as_type=MultiSegmentWaveform), MultiSegmentWaveform
    )
    assert_type(
        RsWaveform.load("a.iq.tar", as_type=MultiChannelWaveform),
        MultiChannelWaveform,
    )

    assert_type(Waveform.load("a.wv"), Waveform)
    assert_type(Waveform.load(Path("a.wv"), format="wv", dtype=np.complex128), Waveform)
    assert_type(MultiSegmentWaveform.load("a.wv"), MultiSegmentWaveform)
    assert_type(
        MultiChannelWaveform.load(io.BytesIO(b""), format="iqtar"), MultiChannelWaveform
    )
    assert_type(TaggedWaveform.load("a.wv"), TaggedWaveform)
    assert_type(TaggedSegments.load("a.wv"), TaggedSegments)


def loaded_result_is_usable() -> None:
    """The union of ``load`` saves, satisfies the protocol and narrows."""
    result = RsWaveform.load("a.wv")
    RsWaveform.save(result, "b.wv")
    result.save("b.wv")
    metadata = result.meta
    del metadata
    like: WaveformLike = result
    del like
    if isinstance(result, Waveform):
        single: Waveform = result
    elif isinstance(result, MultiSegmentWaveform):
        segments: MultiSegmentWaveform = result
    else:
        channels: MultiChannelWaveform = result
        del channels
    del single, segments


def saving(
    waveform: Waveform,
    segments: MultiSegmentWaveform,
    channels: MultiChannelWaveform,
    anything: WaveformLike,
) -> None:
    """Every model type saves to every target type."""
    assert_type(RsWaveform.save(waveform, "a.wv"), None)
    assert_type(RsWaveform.save(segments, Path("a.wv"), gain=0.5), None)
    assert_type(RsWaveform.save(channels, io.BytesIO(), format="iqtar"), None)
    assert_type(waveform.save("a.wv"), None)
    assert_type(segments.save(Path("a.wv")), None)
    assert_type(channels.save(io.BytesIO(), format="iqtar"), None)
    assert_type(anything.save("a.wv"), None)


def wrong_uses(waveform: Waveform) -> None:
    """The calls that the signatures must reject."""
    Waveform.load(3)  # ty: ignore[invalid-argument-type]
    Waveform.load(None)  # ty: ignore[invalid-argument-type]
    RsWaveform.load("a.wv", as_type=int)  # ty: ignore[no-matching-overload]
    RsWaveform.load("a.wv", format=3)  # ty: ignore[invalid-argument-type]
    waveform.save(3)  # ty: ignore[invalid-argument-type]
    RsWaveform.save(np.zeros(3), "a.wv")  # ty: ignore[invalid-argument-type]
    RsWaveform.save(waveform, 3)  # ty: ignore[invalid-argument-type]
    wrong_type = assert_type(MultiChannelWaveform.load("a.iq.tar"), Waveform)  # ty: ignore[type-assertion-failure]
    wrong_any = assert_type(RsWaveform.load("a.wv"), Waveform)  # ty: ignore[type-assertion-failure]
    del wrong_type, wrong_any
    RsWaveform.load(source="a.wv")  # ty: ignore[no-matching-overload]
    Waveform.load(source="a.wv")  # ty: ignore[missing-argument]
    RsWaveform.save(waveform, target="a.wv")  # ty: ignore[missing-argument]
