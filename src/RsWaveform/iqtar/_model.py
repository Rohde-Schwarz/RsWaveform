"""The iq.tar adapter of the typed model (ADR 0001).

``decode`` reads an iq.tar archive into a ``Waveform`` (one channel) or a
``MultiChannelWaveform`` (several channels), ``encode`` writes one of them, and
``read_meta`` returns the metadata without the samples. ``ADAPTER`` bundles the three
for the private format registry. The module does not register it.

The bytes of the archive are the bytes of the legacy ``Save``, and the samples are the
samples of the legacy ``Load``: both build on the same helpers, and tests compare the
results for the reference files.

The ``ScalingFactor`` element of the file is the ``full_scale_volts`` key of the
metadata. All metadata of an iq.tar file belongs to the whole file. It is the
``meta`` of a ``Waveform`` and the file ``meta`` of a ``MultiChannelWaveform``, whose
channels have empty metadata. Only the keys that the file holds are present: the
default keys of the legacy ``Meta`` are not added.

The module is internal. ``RsWaveform.load`` and ``RsWaveform.save`` import it on first
use. The package does not import it otherwise, and the legacy ``Load`` and ``Save`` do
not use it yet.
"""

from __future__ import annotations

import os
import sys
import typing
import warnings
from pathlib import Path

import numpy as np

from .._legacy_view import legacy_view
from .._registry import FormatAdapter
from .._window import checked_window
from ..errors import IqTarParseError, IqTarSpecWarning
from ..legacy.meta.defaults import META_IQTAR_DEFAULTS
from ..model.meta_types import IqTarMeta
from ..model.multi import MultiChannelWaveform, _merge_meta
from ..model.waveform import Waveform
from ..utility.file_handling import read_file_handle_tar
from .load import _LEGACY_WRITER_NAME, Load, _report
from .save import Save, _scaling_factor_text

__all__ = ["ADAPTER", "decode", "encode", "read_meta"]

_Window = tuple[int, int | None]

# The metadata keys of the model that the saver writes into the file.
_WRITTEN_KEYS = (
    "comment",
    "date",
    "name",
    "datatype",
    "center_frequency",
    "full_scale_volts",
)


def decode(
    source: str | typing.IO | Path,
    *,
    strict: bool = False,
    legacy_block_layout: bool = False,
    dtype: type | str | np.dtype = np.complex64,
    offset: int | None = None,
    count: int | None = None,
) -> Waveform | MultiChannelWaveform:
    """Read an iq.tar archive into the model.

    The archive is read in memory; nothing is extracted to disk. The samples are
    multiplied by the ``ScalingFactor``, as the legacy ``Load`` does.

    Args:
        source: Path or binary stream.
        strict: Raise ``IqTarParseError`` on spec deviations instead of warning.
        legacy_block_layout: Read multichannel data that are stored channel after
            channel (RsWaveform <= 0.5 wrote files like that). The specification
            interleaves the channels by time, which is the default.
        dtype: ``complex64`` (default) or ``complex128``.
        offset: Index of the first sample to read. Giving ``offset`` or ``count``
            reads only that window of a single-channel file. ``None`` means 0.
        count: Number of samples to read. ``None`` reads up to the end of the data;
            a window beyond the end is shorter.

    Returns:
        A ``Waveform`` for a file with one channel, else a ``MultiChannelWaveform``.
        With a window, the metadata is that of the whole file; ``samples`` stays the
        number announced in the file.

    Raises:
        IqTarParseError: If the XML or the archive structure is damaged (for example
            a missing data member), or if a spec deviation occurs in ``strict`` mode.
            A ``Clock`` that is not above zero always raises it, because a waveform
            cannot hold such a clock.
        tarfile.ReadError: If the input is not a tar archive. This is inherited from
            the legacy ``Load``, which raises it too.
        TypeError: If ``offset`` or ``count`` is a ``bool``, a float, a string or
            another value that is not an integer or ``None``.
        ValueError: If ``offset`` or ``count`` is negative, or too large for a file
            position (more than ``sys.maxsize`` bytes), or if a window is read from a
            file with several channels. numpy raises it as well if the data member
            holds a number of bytes that is not a multiple of the sample size, as
            with the legacy ``Load``.
    """
    window = _window(offset, count)
    with read_file_handle_tar(source) as tar:
        # These calls stay in this function: the stack level of their spec warnings
        # points to the caller of ``decode``.
        tags = Load()._split_data_via_tags(Load._read_xml(tar), strict)
        meta = Load._extract_meta(tags, strict)
        if meta.get("scalingfactor") == 0:
            _report("iq.tar ScalingFactor must not be zero", strict)
        channels = meta.pop("numberofchannels", 1)
        if window is not None and channels > 1:
            raise ValueError("Reading in chunks only supported for single channel!")
        content = _read_payload(tar, meta, window)
    if (
        channels > 1
        and not legacy_block_layout
        and str(meta.get("name", "")).startswith(_LEGACY_WRITER_NAME)
    ):
        warnings.warn(
            "this multichannel file was written by RsWaveform <= 0.5 with "
            "channels stored one after another; pass legacy_block_layout=True "
            "to read it that way",
            IqTarSpecWarning,
            stacklevel=2,
        )
    arrays = Load._decode(content, meta, channels, dtype, legacy_block_layout)
    announced = meta.get("samples")
    if (
        window is None
        and announced is not None
        and any(len(array) != announced for array in arrays)
    ):
        _report(
            f"iq.tar XML Samples is {announced} but the binary holds "
            f"{len(arrays[0])} samples per channel",
            strict,
        )
    return _build(arrays, meta)


def read_meta(source: str | typing.IO | Path, *, strict: bool = False) -> IqTarMeta:
    """Return the metadata of an iq.tar archive without reading the samples.

    The result is the ``meta`` that ``decode`` returns for the file. Only the XML is
    read: a damaged or missing data member does not matter.

    Args:
        source: Path or binary stream.
        strict: Raise ``IqTarParseError`` on spec deviations instead of warning.

    Raises:
        IqTarParseError: If the archive or its XML is damaged, or if a spec deviation
            occurs in ``strict`` mode.
        tarfile.ReadError: If the input is not a tar archive (as in the legacy
            ``Load``).
    """
    with read_file_handle_tar(source) as tar:
        xml = Load._read_xml(tar)
    meta = Load._extract_meta(Load()._split_data_via_tags(xml, strict), strict)
    meta.pop("datafilename", None)
    meta.pop("numberofchannels", None)
    return _typed_meta(meta)


def encode(
    target: str | typing.IO | Path,
    waveform: Waveform | MultiChannelWaveform,
    *,
    scale: float | None = None,
    legacy_block_layout: bool = False,
) -> None:
    """Write a ``Waveform`` or a ``MultiChannelWaveform`` as an iq.tar archive.

    The samples are written unchanged, and several channels are interleaved by time.
    The metadata keys that the file holds are those of the legacy ``Save``:
    ``comment``, ``date``, ``name``, ``datatype`` and ``center_frequency``. The clock
    is ``waveform.clock``, not a ``clock`` key. If ``date`` is missing or not a
    ``datetime`` (a string, for example), the time of the call is used, so the bytes
    depend on the clock time. Other keys are ignored, as the legacy ``Save`` ignores
    them. This includes the legacy name ``scalingfactor``: use ``full_scale_volts``.

    ``ScalingFactor``, the full-scale voltage, is ``scale`` if it is given, else the
    ``full_scale_volts`` metadata, else 1. A loader multiplies the samples by it.
    ``decode`` has already done that, so writing decoded samples with their own
    ``full_scale_volts`` applies the factor a second time on the next load; pass
    ``scale=1`` to avoid that. A ``bool`` is refused for both. Like the legacy
    ``Save``, the value goes through ``float()``, so a numeric text such as ``"2"``
    is accepted as 2 V.

    Args:
        target: Path or binary stream.
        waveform: A ``Waveform`` or ``MultiChannelWaveform``, or a subclass.
        scale: The ``ScalingFactor`` in volts, or ``None`` for the metadata value.
        legacy_block_layout: Store multichannel data channel after channel, as
            RsWaveform <= 0.5 did. Readers of the specification expect the
            time-interleaved default; use this only for 0.5.x tooling.

    Raises:
        TypeError: If ``waveform`` is not a ``Waveform`` or ``MultiChannelWaveform``,
            or if ``scale`` or ``full_scale_volts`` is a ``bool``.
        ValueError: If the scale or ``full_scale_volts`` is not a positive, finite
            number, if the channels differ in length, if a text holds characters that
            XML 1.0 cannot store, or if the metadata mapping finds a conflict (see
            ``meta_to_legacy``).
    """
    ADAPTER.check_accepts(waveform)
    view = legacy_view(_written_keys_only(waveform))
    declared = view.storages[0].meta.get("scalingfactor")
    _refuse_bool("full_scale_volts", declared)
    _refuse_bool("scale", scale)
    if scale is None:
        scale = 1 if declared is None else declared
    factor = _scaling_factor_text(scale)
    Save()._write(target, view, legacy_block_layout, factor)


ADAPTER = FormatAdapter(
    name="iqtar",
    accepted_types=(Waveform, MultiChannelWaveform),
    decode=decode,
    encode=encode,
    read_meta=read_meta,
)


def _written_keys_only(
    waveform: Waveform | MultiChannelWaveform,
) -> Waveform | MultiChannelWaveform:
    """Return ``waveform`` with only the metadata keys that the file holds.

    The saver reads the merged file and first-channel metadata, so that is all that is
    kept, on the first channel. Other keys are dropped before the typed-meta mapping,
    which refuses or rewrites keys of other formats (for example a malformed
    ``level_offs``) that the iq.tar saver ignores.
    """
    first = waveform.parts()[0]
    file_meta = waveform.meta if isinstance(waveform, MultiChannelWaveform) else {}
    merged = _merge_meta(file_meta, first.meta)
    kept = {key: merged[key] for key in _WRITTEN_KEYS if key in merged}
    if isinstance(waveform, Waveform):
        return Waveform(waveform.iq, waveform.clock, typing.cast(IqTarMeta, kept))
    parts = [Waveform(part.iq, part.clock) for part in waveform.parts()]
    parts[0].meta = typing.cast(IqTarMeta, kept)
    return MultiChannelWaveform(parts, {})


def _window(offset: object, count: object) -> _Window | None:
    """Return the checked `(offset, count)` of a window read, None for a full read."""
    window = checked_window(offset, count)
    return None if offset is None and count is None else window


def _read_payload(tar: typing.Any, meta: dict, window: _Window | None) -> bytes:
    """Return the bytes of the data member, or those of the window of samples."""
    name = meta.pop("datafilename", None)
    if name is None:
        raise IqTarParseError("the iq.tar XML has no DataFilename")
    with Load._open_member(tar, name) as handle:
        if window is None:
            return handle.read()
        wire, _bits, fmt = Load._sample_layout(meta)
        sample_bytes = np.dtype(wire).itemsize * (1 if fmt == "real" else 2)
        start, length = window
        _check_position("offset", start, sample_bytes)
        _check_position("count", length, sample_bytes)
        # Clamp to the member, so a window that reaches past the end is shorter and
        # a huge count does not reserve memory.
        end = handle.seek(0, os.SEEK_END)
        first = min(start * sample_bytes, end)
        handle.seek(first)
        wanted = end - first
        if length is not None:
            wanted = min(wanted, length * sample_bytes)
        return handle.read(wanted)


def _check_position(name: str, samples: int | None, sample_bytes: int) -> None:
    """Raise `ValueError` if `samples` samples are more bytes than a file holds.

    The clamp in `_read_payload` would make any such window an empty or shorter one.
    The error is kept for parity with the iqw adapter, which also refuses a window
    value that is too large: a position that no file can hold is a mistake of the
    caller, not a window beyond the end of the data.
    """
    if samples is not None and samples * sample_bytes > sys.maxsize:
        raise ValueError(f"{name} {samples} is too large for a file position")


def _refuse_bool(name: str, value: object) -> None:
    """Raise `TypeError` for a bool: `True` is not a voltage of 1 V."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a number, not {type(value).__name__}")


def _typed_meta(meta: dict[str, typing.Any]) -> IqTarMeta:
    """Return the typed metadata: ``scalingfactor`` is ``full_scale_volts``."""
    renamed = {
        ("full_scale_volts" if key == "scalingfactor" else key): value
        for key, value in meta.items()
    }
    return typing.cast(IqTarMeta, renamed)


def _build(arrays: list[np.ndarray], meta: dict) -> Waveform | MultiChannelWaveform:
    """Return the model object of the decoded channels and the file metadata."""
    # A file without Clock keeps the legacy default, so a saver still warns.
    clock = meta.get("clock", META_IQTAR_DEFAULTS["clock"])
    if not clock > 0:
        raise IqTarParseError(f"iq.tar XML clock must be above zero, got {clock}")
    file_meta = _typed_meta(meta)
    if len(arrays) == 1:
        return Waveform(arrays[0], clock, file_meta)
    return MultiChannelWaveform([Waveform(a, clock, {}) for a in arrays], file_meta)
