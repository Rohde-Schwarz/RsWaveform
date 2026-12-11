"""Static check: the types that ``read_many`` and ``write_many`` reveal.

``tox -e types`` runs ty over this file. Each ``ty: ignore`` comment must suppress an
error. If a declared type becomes looser, the comment is unused, ty reports it, and the
check fails. The calls sit in functions that pytest never runs, so the module imports
at runtime without reading or writing a file.
"""

from pathlib import Path
from typing import Literal

import numpy as np
from typing_extensions import assert_type

import RsWaveform
from RsWaveform import (
    MultiChannelWaveform,
    MultiSegmentWaveform,
    Waveform,
    WaveformItem,
)
from RsWaveform.legacy import ParentStorage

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


def wrapper_with_an_optional_type(
    paths: list[str], as_type: type[Waveform] | None = None
) -> None:
    """A forwarded ``as_type`` that can be ``None`` gives model objects.

    An explicit ``None`` is not the default, so the legacy overload must not take it.
    """
    assert_type(RsWaveform.read_many(paths, as_type=as_type), list[Loaded])


def wrapper_with_auto_or_a_type(
    paths: list[str], as_type: Literal["auto"] | type[Waveform]
) -> None:
    """A forwarded ``"auto"`` or a type gives model objects."""
    assert_type(RsWaveform.read_many(paths, as_type=as_type), list[Loaded])


def wrapper_with_several_types(
    paths: list[str], as_type: type[Waveform] | type[MultiSegmentWaveform]
) -> None:
    """A union of model types gives the union of those types."""
    assert_type(
        RsWaveform.read_many(paths, as_type=as_type),
        list[Waveform | MultiSegmentWaveform],
    )


def wrapper_with_every_choice(
    paths: list[str],
    as_type: type[Loaded] | Literal["auto"] | None = None,
) -> None:
    """The whole range of the argument gives model objects, keywords included."""
    assert_type(
        RsWaveform.read_many(paths, as_type=as_type, workers=2, dtype=np.complex64),
        list[Loaded],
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
