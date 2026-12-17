"""Static check: ``register_format`` takes the types and callables it documents.

``tox -e types`` runs ty over this file. Each ``ty: ignore`` comment must suppress an
error; an unused one is reported and fails the check. The calls sit in a function that
pytest never runs, so importing this module registers nothing.
"""

import numpy as np
from typing_extensions import assert_type

from RsWaveform import registry
from RsWaveform.model.multi import MultiChannelWaveform, MultiSegmentWaveform
from RsWaveform.model.waveform import Waveform


def decode_segment(source: str) -> Waveform:
    """Read one segment."""
    return Waveform(np.zeros(2, dtype=np.complex64), 1e6)


def decode_channels(source: str) -> MultiChannelWaveform:
    """Read channels."""
    return MultiChannelWaveform([Waveform(np.zeros(2, dtype=np.complex64), 1e6)])


def decode_text(source: str) -> str:
    """Return the path, which is not a model object."""
    return source


def encode(target: str, waveform: Waveform) -> None:
    """Write one segment."""


def check_registration() -> None:
    """Never called: ty checks the calls, pytest never runs them."""
    result = registry.register_format(
        "typed",
        accepted_types=(Waveform,),
        decode=decode_segment,
        encode=encode,
    )
    assert_type(result, None)

    registry.register_format(
        "typed",
        accepted_types=(Waveform, MultiSegmentWaveform, MultiChannelWaveform),
        decode=decode_channels,
        encode=lambda target, waveform: None,
        replace=True,
    )

    registry.register_format(
        "wrong-types",
        accepted_types=(int,),  # ty: ignore[invalid-argument-type]
        decode=decode_segment,
        encode=encode,
    )
    registry.register_format(  # ty: ignore[missing-argument]
        "missing-encode",
        accepted_types=(Waveform,),
        decode=decode_segment,
    )
    registry.register_format(
        "wrong-decode",
        accepted_types=(Waveform,),
        decode=decode_text,  # ty: ignore[invalid-argument-type]
        encode=encode,
    )
    registry.register_format(
        "read-meta",
        accepted_types=(Waveform,),
        decode=decode_segment,
        encode=encode,
        read_meta=lambda source: {},  # ty: ignore[unknown-argument]
    )
    registry.register_format(
        name="keyword-name",  # ty: ignore[positional-only-parameter-as-kwarg]
        accepted_types=(Waveform,),
        decode=decode_segment,
        encode=encode,
    )
    registry.register_format(  # ty: ignore[missing-argument]
        "positional",
        (Waveform,),  # ty: ignore[too-many-positional-arguments]
        decode=decode_segment,
        encode=encode,
    )
