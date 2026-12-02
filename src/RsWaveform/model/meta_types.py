"""Typed metadata per waveform format.

The types are hints for type checkers. At runtime the metadata is a plain dict. Every
format accepts keys that its type does not name (``extra_items``), so unknown keys
survive a round trip.
"""

import datetime
from typing import Any

import numpy as np
from typing_extensions import TypedDict


class CommonMeta(TypedDict, total=False, extra_items=Any):
    """Metadata shared by all formats."""

    comment: str
    date: datetime.datetime


class WvMeta(CommonMeta, total=False, extra_items=Any):
    """Metadata of a wv file."""

    type: str
    copyright: str
    clock: float
    samples: int
    reflevel: float | None
    control_length: int | None
    control_list: np.ndarray | list[list[int]] | None
    marker: dict[str, list[list[int]]]
    encryption_flag: bool
    level_offs: tuple[float | None, float | None]
    mwv_segment_clock_mode: str
    mwv_segment_level_mode: str
    unknown_tags: list[tuple[str, bytes]]


class IqTarMeta(CommonMeta, total=False, extra_items=Any):
    """Metadata of an iq.tar file."""

    copyright: str
    clock: float
    samples: int
    center_frequency: float
    full_scale_volts: float | None
    datatype: str
    format: str
    name: str


class IqwMeta(CommonMeta, total=False, extra_items=Any):
    """Metadata of an iqw file."""

    clock: float
    samples: int


class NpzMeta(CommonMeta, total=False, extra_items=Any):
    """Metadata of an npz file."""

    copyright: str
    clock: float
    samples: int


WaveformMeta = WvMeta | IqTarMeta | IqwMeta | NpzMeta
