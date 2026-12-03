"""Typed metadata per waveform format.

The types are hints for type checkers. At runtime the metadata is a plain dict. Every
type accepts keys that it does not name (``extra_items``), so unknown keys and leaked
default keys survive a round trip.

Each type names the keys that its own format produces: the keys its loader reads from
the file, or the keys its saver writes. Legacy ``Meta`` objects also hold default keys
(``META_WV_DEFAULTS`` and ``META_IQTAR_DEFAULTS``) that the loaders merge in, so a
storage of one format can hold keys of another. Those keys are not named here.
"""

import datetime
from typing import Any

import numpy as np
from typing_extensions import TypedDict


class CommonMeta(TypedDict, total=False, extra_items=Any):
    """Metadata shared by the formats: the comment and the date."""

    comment: str
    date: datetime.datetime | None


class WvMeta(CommonMeta, total=False, extra_items=Any):
    """Metadata of one wv segment.

    The keys of a multi-segment file that only exist there are in ``WvsMeta``.
    ``rms`` and ``peak`` are not named: the wv file stores them as ``level_offs``.
    """

    type: str | tuple[str, int]
    copyright: str
    samples: int | float
    clock: float
    reflevel: float | None
    vector_max: float
    level_offs: tuple[float | None, float | None]
    control_length: int | None
    control_list: np.ndarray | list[list[int]] | None
    marker: dict[str, list[list[int]]]
    marker_mode_1: str
    marker_mode_2: str
    marker_mode_3: str
    marker_mode_4: str
    encryption_flag: bool
    unknown_tags: list[tuple[str, bytes]]


class WvsMeta(WvMeta, total=False, extra_items=Any):
    """Metadata of a multi-segment wv file: the segment keys plus the mode keys."""

    mwv_segment_clock_mode: str
    mwv_segment_level_mode: str


class IqTarMeta(CommonMeta, total=False, extra_items=Any):
    """Metadata of an iq.tar file."""

    samples: int | float
    clock: float
    full_scale_volts: float | None
    center_frequency: float
    datatype: str
    format: str
    name: str


class IqwMeta(CommonMeta, total=False, extra_items=Any):
    """Metadata of an iqw file.

    The iqw file holds no metadata. The full load stores none, and the keys of
    ``load_in_chunks`` come only from the defaults. Only the common keys are named.
    """


class NpzMeta(CommonMeta, total=False, extra_items=Any):
    """Metadata of an npz file.

    npz stores the metadata of each storage as it is, under the legacy names. The keys
    named here are the ones the wv and iq.tar loaders produce under those names, and
    npz has no renames for them. Keys that only one of the other formats produces
    (for example ``type`` or ``center_frequency``) pass through unnamed.
    """

    samples: int | float
    clock: float
    scalingfactor: float
    rms: float | None
    peak: float | None


# WvsMeta is a WvMeta, so every WvsMeta value already matches this union.
WaveformMeta = WvMeta | IqTarMeta | IqwMeta | NpzMeta
