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
    ``rms`` and ``peak`` are the dB offsets from full scale of the file tag
    ``{LEVEL OFFS: RMS_dB,Peak_dB}``. The legacy ``level_offs`` tuple is an alias of
    them; see ``meta_mapping``. The values are kept as given: a typed ``rms`` or
    ``peak`` is not coerced to float, so a string stays a string. Only the alias entry
    is converted to float.
    ``samples`` is an int or None: the loader stores SAMPLES as an int, and the saver
    writes the length of the data.

    Manual tags that are not stored as keys: ``EMPTYTAG`` is dropped on load, and
    ``WAVEFORM`` is decoded into the samples. The list tags ``BURST LIST``,
    ``CW MODE LIST``, ``HOP LIST``, ``LEVATT LIST``, ``MAP LIST``, ``[TRACE] LIST``
    and ``MARKER LIST`` with an index other than 1 to 4 are kept verbatim in
    ``unknown_tags``. The saver does not write ``unknown_tags`` back. A tag name can
    repeat in a file, so ``unknown_tags`` stays a list of pairs. ``marker_mode``
    maps each ``MARKER MODE`` number (1 to 4) to its mode, the legacy keys
    ``marker_mode_1`` to ``marker_mode_4``. The manual defines 1 to 3; the entry for 4
    is kept because it is used when the mode is translated into marker settings.
    """

    type: str | tuple[str, int]
    copyright: str
    samples: int | None
    clock: float  # only in read_meta; a loaded waveform has the field clock
    reflevel: float | None
    vector_max: float
    rms: float | None
    peak: float | None
    control_length: int | None
    control_list: np.ndarray | list[list[int]] | None
    marker: dict[str, list[list[int]]]
    marker_mode: dict[int, str]
    encryption_flag: bool
    unknown_tags: list[tuple[str, bytes]]


class WvsMeta(WvMeta, total=False, extra_items=Any):
    """Metadata of a multi-segment wv file: the segment keys plus the mode keys.

    ``MWV_SEGMENT_CLOCK``, ``MWV_SEGMENT_LEVEL_OFFS`` and ``MWV_SEGMENTx_COMMENT`` are
    read per segment into ``clock``, ``rms``/``peak`` and ``comment``. Manual tags that
    are not stored: ``MWV_SEGMENT_COUNT`` (the number of storages),
    ``MWV_SEGMENT_START`` (computed from the segment lengths on save),
    ``MWV_SEGMENT_LENGTH`` (not kept as a list), and ``MWV_SEGMENT_DURATION`` and
    ``MWV_SEGMENT_SETTINGS_FILE`` (dropped on load). Each segment's ``samples`` holds
    the SAMPLES total, not the segment length, because the loader pops
    ``MWV_SEGMENT_LENGTH`` before it fills the segments.
    """

    mwv_segment_clock_mode: str  # MWV_SEGMENT_CLOCK_MODE; absent means UNCHANGED
    mwv_segment_level_mode: str  # MWV_SEGMENT_LEVEL_MODE; absent means UNCHANGED
    # MWV_SEGMENT_FILES, one name per segment. The saver writes it; the loader drops it.
    filename: str


class IqTarMeta(CommonMeta, total=False, extra_items=Any):
    """Metadata of an iq.tar file.

    The loader keeps these XML elements: ``Name``, ``Comment``, ``DateTime`` (as
    ``date``), ``Samples``, ``Clock``, ``Format``, ``DataType``, ``ScalingFactor`` (as
    ``scalingfactor``, typed as ``full_scale_volts``) and ``CenterFrequency`` under
    ``UserData`` (as ``center_frequency``). ``full_scale_volts`` is the legacy
    ``scalingfactor`` key of ``Meta``; ``NpzMeta`` names the same value as
    ``scalingfactor``. The legacy saver writes ``ScalingFactor`` from its ``scale``
    argument, not from this metadata. ``RsWaveform.save`` without ``scale`` writes
    ``full_scale_volts`` and stores the samples divided by it, so a load gives the
    same samples back within the precision of the stored samples.

    Not stored: ``NumberOfChannels`` (the loader uses it for the number of storages),
    ``DataFilename`` (the loader reads the member it names), ``PreviewData`` (not read)
    and ``FirmwareVersion``. The loader drops every ``UserData`` element except
    ``CenterFrequency``, so the optional ``Ch<n>_*`` keys of the VSE manual are not
    stored either: ``RefLevel[dBm]``, ``RefLevelOffset[dB]``, ``AttenuMech[dB]``,
    ``AttenuElecState``, ``AttenuElecValue[dB]``, ``PreampState``, ``PreampGain[dB]``,
    ``PreSelectorState``, ``PreSelectorType``, ``Impedance[Ohm]``, ``InputCoupling``,
    ``DeviceId``, ``DeviceOptions``, ``DeviceHwInfo``, ``DeviceVersions``,
    ``CalibrationState``, ``RefOscillatorInput``, ``RefOscillatorFreq[Hz]``,
    ``InputPath``, ``InputSelection``, ``HighPassFilterState``, ``YigPreSelectorState``,
    ``ExtMixerState``, ``MeasBandwidth[Hz]``, ``FilterSettings``, ``TrgSource``,
    ``TrgLevel[dB]``, ``TrgHysteresis[dB]``, ``TrgTpis[s]``, ``TrgOffset[s]``,
    ``TrgSlope``, ``TrgHoldoff[s]``, ``TrgDropOut[s]``, ``NumberOfPostSamples``,
    ``NumberOfPreSamples``.
    """

    samples: int | None
    clock: float  # only in read_meta; a loaded waveform has the field clock
    full_scale_volts: float | None
    center_frequency: float
    datatype: str
    format: str
    name: str


class IqwMeta(CommonMeta, total=False, extra_items=Any):
    """Metadata of an iqw file.

    The iqw file holds no metadata: it is raw interleaved float32 I and Q values with
    no header (the ReadIqw MATLAB example of the CMA180, CMP200, CMX500 and PVT360A
    manuals). The full load stores none, and the keys of ``load_in_chunks`` come only
    from the defaults. Only the common keys are named.
    """


class NpzMeta(CommonMeta, total=False, extra_items=Any):
    """Metadata of an npz file.

    npz stores the metadata of each storage as it is, under the legacy names. The keys
    named here are the ones the wv and iq.tar loaders produce under those names, and
    npz has no renames for them. Keys that only one of the other formats produces
    (for example ``type`` or ``center_frequency``) pass through unnamed.

    ``scalingfactor`` is the legacy name of ``IqTarMeta.full_scale_volts``: both hold
    the ScalingFactor in volts. npz keeps the legacy name. ``samples`` can be a float
    here because npz stores the value a caller gave it; the wv and iq.tar loaders
    never produce a float.
    """

    samples: int | float | None
    clock: float  # only in read_meta; a loaded waveform has the field clock
    scalingfactor: float | None
    rms: float | None
    peak: float | None


# WvsMeta is a WvMeta, so every WvsMeta value already matches this union.
WaveformMeta = WvMeta | IqTarMeta | IqwMeta | NpzMeta
