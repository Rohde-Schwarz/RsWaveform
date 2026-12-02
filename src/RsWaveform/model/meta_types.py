"""Typed metadata per waveform format.

The types are hints for type checkers. At runtime the metadata is a plain dict. Every
format accepts keys that its type does not name (``extra_items``), so unknown keys
survive a round trip. The types follow what the loaders and the legacy ``Meta`` objects
hold.

``DefaultedMeta`` names the keys that ``Meta`` objects hold through their defaults
(``META_WV_DEFAULTS`` and ``META_IQTAR_DEFAULTS``). The wv and iq.tar loaders build
their objects with those defaults, so the keys are present in a loaded storage whether
or not the file stores them.
"""

import datetime
from typing import Any

import numpy as np
from typing_extensions import TypedDict


class CommonMeta(TypedDict, total=False, extra_items=Any):
    """Metadata shared by all formats."""

    comment: str
    date: datetime.datetime | None


class DefaultedMeta(CommonMeta, total=False, extra_items=Any):
    """Metadata that a legacy ``Meta`` object holds through its defaults."""

    type: str | tuple[str, int]
    copyright: str
    clock: float
    samples: int | float
    reflevel: float | None
    control_length: int | None
    control_list: np.ndarray | list[list[int]] | None
    marker: dict[str, list[list[int]]]
    center_frequency: float


class WvMeta(DefaultedMeta, total=False, extra_items=Any):
    """Metadata of one wv segment.

    The keys of a multi-segment file that only exist there are in ``WvsMeta``.
    """

    encryption_flag: bool
    level_offs: tuple[float | None, float | None]
    vector_max: float
    marker_mode_1: str
    marker_mode_2: str
    marker_mode_3: str
    marker_mode_4: str
    scalingfactor: float
    unknown_tags: list[tuple[str, bytes]]


class WvsMeta(WvMeta, total=False, extra_items=Any):
    """Metadata of a multi-segment wv file: the segment keys plus the mode keys."""

    mwv_segment_clock_mode: str
    mwv_segment_level_mode: str


class IqTarMeta(DefaultedMeta, total=False, extra_items=Any):
    """Metadata of an iq.tar file."""

    full_scale_volts: float | None
    rms: float | None
    peak: float | None
    datatype: str
    format: str
    name: str


class IqwMeta(DefaultedMeta, total=False, extra_items=Any):
    """Metadata of an iqw file.

    The full iqw load stores no metadata. The keys come only from the defaults of
    ``load_in_chunks``.
    """

    scalingfactor: float
    rms: float | None
    peak: float | None


class NpzMeta(DefaultedMeta, total=False, extra_items=Any):
    """Metadata of an npz file.

    npz stores the metadata of each storage as it is. Keys of other formats pass
    through, typed by the format that produced them.
    """

    scalingfactor: float
    rms: float | None
    peak: float | None


# WvsMeta is a WvMeta, so every WvsMeta value already matches this union.
WaveformMeta = WvMeta | IqTarMeta | IqwMeta | NpzMeta
