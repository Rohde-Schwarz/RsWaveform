"""Static check: the types that ``read_many`` and ``write_many`` reveal.

``tox -e types`` runs ty over this file. Each ``ty: ignore`` comment must suppress an
error. If a declared type becomes looser, the comment is unused, ty reports it, and the
check fails. The calls sit in functions that pytest never runs, so the module imports
at runtime without reading or writing a file.
"""

from pathlib import Path

import numpy as np
from typing_extensions import assert_type

import RsWaveform
from RsWaveform import (
    MultiChannelWaveform,
    MultiSegmentWaveform,
    ParentStorage,
    Waveform,
    WaveformItem,
)

Loaded = Waveform | MultiSegmentWaveform | MultiChannelWaveform


class TaggedWaveform(Waveform):
    """A subclass: the result of ``as_type`` is a list of the subclass."""


def reading() -> None:
    """The legacy result stays; ``as_type`` decides the model result."""
    paths = ["a.wv", Path("b.npz")]
    assert_type(RsWaveform.read_many(paths), list[ParentStorage])
    assert_type(RsWaveform.read_many(paths, workers=2), list[ParentStorage])
    assert_type(RsWaveform.read_many(paths, dtype=np.complex128), list[ParentStorage])
    assert_type(RsWaveform.read_many(paths, as_type=None), list[Loaded])
    assert_type(RsWaveform.read_many(paths, as_type="auto"), list[Loaded])
    assert_type(RsWaveform.read_many(paths, as_type="auto", workers=2), list[Loaded])
    assert_type(RsWaveform.read_many(paths, as_type=Waveform), list[Waveform])
    assert_type(
        RsWaveform.read_many(paths, as_type=MultiSegmentWaveform),
        list[MultiSegmentWaveform],
    )
    assert_type(
        RsWaveform.read_many(paths, as_type=MultiChannelWaveform, target_format="npz"),
        list[MultiChannelWaveform],
    )
    assert_type(
        RsWaveform.read_many(paths, as_type=TaggedWaveform, dtype=np.complex64),
        list[TaggedWaveform],
    )


def reading_results_are_usable() -> None:
    """The union result narrows and its members can be saved."""
    for result in RsWaveform.read_many(["a.wv"], as_type="auto"):
        RsWaveform.save(result, "b.wv")
        if isinstance(result, Waveform):
            single: Waveform = result
            del single
        elif isinstance(result, MultiSegmentWaveform):
            segments: MultiSegmentWaveform = result
            del segments
        else:
            channels: MultiChannelWaveform = result
            del channels


def writing(
    waveform: Waveform,
    segments: MultiSegmentWaveform,
    channels: MultiChannelWaveform,
    loaded: Loaded,
    item: WaveformItem,
) -> None:
    """Model objects, legacy items and a mix of them are accepted."""
    assert_type(RsWaveform.write_many([("a.wv", waveform)]), list[Path])
    assert_type(RsWaveform.write_many([(Path("a.wv"), segments)]), list[Path])
    assert_type(RsWaveform.write_many({"a.iq.tar": channels}), list[Path])
    assert_type(RsWaveform.write_many([("a.npz", loaded)], gain=0.5), list[Path])
    assert_type(
        RsWaveform.write_many([("a.wv", waveform), ("b.wv", item)], workers=2),
        list[Path],
    )


def wrong_uses(waveform: Waveform) -> None:
    """The calls that the signatures must reject.

    A wrong ``as_type`` is not among them: ``read_many`` forwards unknown keywords to
    the loaders, so the overload without ``as_type`` also takes it. It raises
    ``TypeError`` at run time, before any file is read.
    """
    RsWaveform.read_many(["a.wv"], 1)  # ty: ignore[no-matching-overload]
    wrong_legacy = assert_type(RsWaveform.read_many(["a.wv"]), list[Waveform])  # ty: ignore[type-assertion-failure]
    wrong_auto = assert_type(  # ty: ignore[type-assertion-failure]
        RsWaveform.read_many(["a.wv"], as_type=Waveform), list[ParentStorage]
    )
    del wrong_legacy, wrong_auto
    RsWaveform.write_many([("a.wv", 3)])  # ty: ignore[invalid-argument-type]
    RsWaveform.write_many([("a.wv", waveform.iq)])  # ty: ignore[invalid-argument-type]
