"""The iq.tar adapter of the typed model (ADR 0001).

``decode`` reads an iq.tar archive into a ``Waveform`` (one channel) or a
``MultiChannelWaveform`` (several channels), ``encode`` writes one of them, and
``read_meta`` returns the metadata without the samples. ``ADAPTER`` bundles the three
for the private format registry. The module does not register it.

This is the only place that decodes or encodes the samples of an iq.tar file. The
legacy ``Load`` and ``Save`` call ``decode`` and ``encode`` and wrap the result with
the legacy view, so the two interfaces cannot differ. The XML and archive helpers stay
in ``load.py`` and ``save.py``.

The ``ScalingFactor`` element of the file is the ``full_scale_volts`` key of the
metadata. ``decode`` multiplies the stored samples by it, and ``encode`` without
``scale`` divides by it, so a decoded waveform saves to a file that decodes to the
same samples within the precision of the stored samples. All metadata of an iq.tar
file belongs to the whole file. It is the
``meta`` of a ``Waveform`` and the file ``meta`` of a ``MultiChannelWaveform``, whose
channels have empty metadata. Only the keys that the file holds are present: the
default keys of the legacy ``Meta`` are not added. The legacy ``Load`` adds them.
The clock is the ``clock`` field of the waveform, not a ``clock`` key of ``meta``,
as for wv files. A file with one channel that is read as a collection (``as_type``
of ``RsWaveform.load``) has the same metadata split as a file with several channels:
all of it on the file.

The module is internal. ``RsWaveform.load`` and ``RsWaveform.save`` import it on first
use, and so do the legacy ``Load`` and ``Save`` when they run, and ``write_many`` for
an iq.tar target of a model object. The package does not import it otherwise.
"""

from __future__ import annotations

import io
import os
import re
import sys
import tarfile
import typing
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

from .._legacy_view import legacy_view
from .._registry import FormatAdapter
from .._window import checked_complex_dtype, checked_window
from ..errors import IqTarParseError, IqTarSpecWarning
from ..formats.float32_iq import encode_float_iq
from ..legacy.meta.defaults import META_IQTAR_DEFAULTS
from ..legacy.parent_storage import ParentStorage
from ..model.meta_types import IqTarMeta
from ..model.multi import MultiChannelWaveform, _merge_meta
from ..model.waveform import Waveform
from ..utility.clock import warn_default_clock
from ..utility.file_handling import read_file_handle_tar, write_file_handle_tar
from ..utility.save_notices import report_zeroed
from ..utility.stacklevel import logical_stacklevel
from .load import _LEGACY_WRITER_NAME, Load, _report
from .save import Save, _archive_mtime, _scaling_factor_text

__all__ = ["ADAPTER", "decode", "divides_by_more_than_one", "encode", "read_meta"]

_Window = tuple[int, int | None]

# The wire type of each DataType: numpy dtype and bit depth (0 for floating point).
_WIRE_TYPES = {
    "int8": ("<i1", 8),
    "int16": ("<i2", 16),
    "int32": ("<i4", 32),
    "float32": ("<f4", 0),
    "float64": ("<f8", 0),
}
# The DataTypes that the saver writes.
_FLOAT_TYPES = {"float32": "<f4", "float64": "<f8"}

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
    _from_legacy: bool = False,
    _loader: Load | None = None,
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
        _from_legacy: Internal. The legacy ``Load`` sets it. A ``Clock`` of zero or
            below then does not raise: the waveform keeps that clock, as the legacy
            ``Load`` returned it. The warning about a legacy multichannel file then
            points at the caller of ``Load.load``.
        _loader: Internal. The legacy ``Load`` passes itself, so that a subclass that
            overrides a helper of the XML or archive reading still controls the read.
            Defaults to a new ``Load``.

    Returns:
        A ``Waveform`` for a file with one channel, else a ``MultiChannelWaveform``.
        With a window, the metadata is that of the whole file; ``samples`` stays the
        number announced in the file.

    Raises:
        IqTarParseError: If the XML or the archive structure is damaged (for example
            a missing data member), or if a spec deviation occurs in ``strict`` mode.
            A ``Clock`` that is not above zero raises it too, because a waveform
            cannot hold such a clock (the legacy ``Load`` is the exception).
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
    loader = Load() if _loader is None else _loader
    with read_file_handle_tar(source) as tar:
        # These calls stay in this function: the stack level of their spec warnings
        # points to the caller of ``decode``.
        tags = loader._split_data_via_tags(loader._read_xml(tar), strict)
        meta = loader._extract_meta(tags, strict)
        if meta.get("scalingfactor") == 0:
            _report("iq.tar ScalingFactor must not be zero", strict)
        channels = meta.pop("numberofchannels", 1)
        if window is not None and channels > 1:
            raise ValueError("Reading in chunks only supported for single channel!")
        content = _read_payload(tar, meta, window, loader)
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
            stacklevel=3 if _from_legacy else 2,
        )
    arrays = _decode_samples(content, meta, channels, dtype, legacy_block_layout)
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
    return _build(arrays, meta, _from_legacy)


def read_meta(source: str | typing.IO | Path, *, strict: bool = False) -> IqTarMeta:
    """Return the metadata of an iq.tar archive without reading the samples.

    The result is the ``meta`` that ``decode`` returns for the file, plus the key
    ``clock`` (the sample rate that ``decode`` returns as the field ``clock``). Only the
    XML is read: a damaged or missing data member does not matter.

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
    _saver: Save | None = None,
) -> None:
    """Write a ``Waveform`` or a ``MultiChannelWaveform`` as an iq.tar archive.

    Several channels are interleaved by time. The metadata keys that the file holds
    are those of the legacy ``Save``: ``comment``, ``date``, ``name``, ``datatype``
    and ``center_frequency``. The clock is ``waveform.clock``, not a ``clock`` key.
    If ``date`` is missing or not a ``datetime`` (a string, for example), the time of
    the call is used, so the bytes depend on the clock time. Other keys are ignored,
    as the legacy ``Save`` ignores them. This includes the legacy name
    ``scalingfactor``: use ``full_scale_volts``.

    ``ScalingFactor``, the full-scale voltage, is ``scale`` if it is given, else the
    ``full_scale_volts`` metadata, else 1. A loader multiplies the samples by it.

    - Without ``scale`` the samples are taken as volts, as ``decode`` returns them:
      they are stored divided by ``full_scale_volts``, part by part at their own
      precision, so ``decode`` of the file gives the same ``full_scale_volts`` and
      the same samples back, within the precision of the stored samples (float32
      for float32 and integer payloads, which are written as float32). Saving a
      decoded waveform therefore writes the factor that the load applied without
      applying it a second time. The stored values of the new file can differ from
      those of the source file in the last bit. A ``full_scale_volts`` that is 0
      or infinite at the precision of the samples (for example above the float32
      maximum for ``complex64`` samples), or one so small that a finite sample
      divided by it overflows the type of the samples or the stored type, raises
      ``ValueError``. A large one stores small values as subnormals, with less
      precision, or as 0; finite nonzero values stored as 0 warn with
      ``ZeroedSamplesWarning`` before anything is written. ``complex128`` samples
      accept a factor beyond the float32 range; a load at ``complex64`` multiplies at
      float32 and gives inf or NaN for such a file, so load it at ``complex128``.
    - With ``scale`` the samples are written unchanged and ``scale`` is the factor,
      as the legacy ``Save`` does: the next load multiplies them by ``scale``.
      ``scale=1`` writes the samples as they are with a factor of 1. Passing the
      loaded ``full_scale_volts`` as ``scale`` therefore applies it a second time.

    A ``bool`` is refused for both with ``TypeError``. Like the legacy ``Save``, the
    value goes through ``float()``, so a numeric text such as ``"2"`` is accepted as
    2 V, and ``None`` means not set (a factor of 1). A text that is not a number raises
    ``ValueError``. Any other object that is not a real number (a complex number, a
    list, a tuple, a dict, an array with several elements) raises ``TypeError`` that
    names its type.

    Args:
        target: Path or binary stream.
        waveform: A ``Waveform`` or ``MultiChannelWaveform``, or a subclass.
        scale: The ``ScalingFactor`` in volts for samples that are written
            unchanged, or ``None`` for the metadata value with the samples stored
            relative to it.
        legacy_block_layout: Store multichannel data channel after channel, as
            RsWaveform <= 0.5 did. Readers of the specification expect the
            time-interleaved default; use this only for 0.5.x tooling.
        _saver: Internal. The legacy ``Save`` passes itself, so that a subclass that
            overrides a helper that writes the XML still controls the file. Defaults
            to a new ``Save``.

    Raises:
        TypeError: If ``waveform`` is not a ``Waveform`` or ``MultiChannelWaveform``,
            if ``scale`` or ``full_scale_volts`` is a ``bool``, or if
            ``full_scale_volts`` is neither a real number nor a text (a complex
            number, a list or another object).
        ValueError: If the scale or ``full_scale_volts`` is not a positive, finite
            number (this includes a text that is not a number), if
            ``full_scale_volts`` is 0 or infinite at the precision of the
            samples, if finite samples divided by it overflow, if the channels
            differ in length, if a text holds characters that XML 1.0 cannot store,
            or if the metadata mapping finds a conflict (see ``meta_to_legacy``).

    Warns:
        ZeroedSamplesWarning: Without ``scale``, finite nonzero values divided by
            ``full_scale_volts`` were too small for the stored type and are stored
            as 0. The message names the factor, the count and the type. It points
            at the caller and comes before anything is written.
    """
    ADAPTER.check_accepts(waveform)
    view = legacy_view(_written_keys_only(waveform))
    declared = view.storages[0].meta.get("scalingfactor")
    _refuse_bool("full_scale_volts", declared)
    _refuse_bool("scale", scale)
    from_meta = scale is None
    if scale is None:
        scale = 1 if declared is None else declared
    if from_meta and np.iscomplexobj(scale):
        raise TypeError(_not_a_real_number(scale))
    try:
        factor = _scaling_factor_text(scale)
    except TypeError as exc:
        if not from_meta:
            raise
        raise TypeError(_not_a_real_number(scale)) from exc
    except ValueError as exc:
        if not from_meta:
            raise
        raise ValueError(
            f"full_scale_volts must be a positive, finite number, got {scale!r}"
        ) from exc
    # The legacy savers always pass ``scale``: their samples must stay unchanged.
    divisor = float(scale) if from_meta else 1.0
    _write_archive(
        target,
        view,
        legacy_block_layout,
        factor,
        Save() if _saver is None else _saver,
        divisor,
    )


def divides_by_more_than_one(waveform: Waveform | MultiChannelWaveform) -> bool:
    """Return whether ``encode`` without ``scale`` divides the samples by more than 1.

    Only such a save can store finite nonzero values as 0 and warn. The factor is
    read as ``encode`` reads it; a value that ``encode`` refuses gives ``False``.
    """
    declared = (
        legacy_view(_written_keys_only(waveform)).storages[0].meta.get("scalingfactor")
    )
    if declared is None or isinstance(declared, (bool, np.bool_)):
        return False
    if np.iscomplexobj(declared):
        return False
    try:
        return float(declared) > 1
    except (TypeError, ValueError):
        return False


def check_load_options(
    *,
    dtype: type | str | np.dtype = np.complex64,
    offset: object = None,
    count: object = None,
    **_ignored: typing.Any,
) -> None:
    """Raise for a bad value of the load options, before the file is opened."""
    checked_window(offset, count)
    checked_complex_dtype(dtype)


ADAPTER = FormatAdapter(
    name="iqtar",
    accepted_types=(Waveform, MultiChannelWaveform),
    decode=decode,
    encode=encode,
    read_meta=read_meta,
    check_load=check_load_options,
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
    first = waveform.parts[0]
    file_meta = waveform.meta if isinstance(waveform, MultiChannelWaveform) else {}
    merged = _merge_meta(file_meta, first.meta)
    kept = {key: merged[key] for key in _WRITTEN_KEYS if key in merged}
    if isinstance(waveform, Waveform):
        return Waveform(waveform.iq, waveform.clock, typing.cast(IqTarMeta, kept))
    parts = [Waveform(part.iq, part.clock) for part in waveform.parts]
    parts[0].meta = typing.cast(IqTarMeta, kept)
    return MultiChannelWaveform(parts, {})


def _window(offset: object, count: object) -> _Window | None:
    """Return the checked `(offset, count)` of a window read, None for a full read."""
    window = checked_window(offset, count)
    return None if offset is None and count is None else window


def _read_payload(
    tar: typing.Any, meta: dict, window: _Window | None, loader: Load
) -> bytes:
    """Return the bytes of the data member, or those of the window of samples."""
    name = meta.pop("datafilename", None)
    if name is None:
        raise IqTarParseError("the iq.tar XML has no DataFilename")
    if window is not None:
        # The legacy chunk reader refused an unknown layout before it opened the member.
        wire, _bits, fmt = _sample_layout(meta)
        sample_bytes = np.dtype(wire).itemsize * (1 if fmt == "real" else 2)
    with loader._open_member(tar, name) as handle:
        if window is None:
            return handle.read()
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


def _not_a_real_number(value: object) -> str:
    return (
        "full_scale_volts must be a real number or a numeric text, "
        f"not {type(value).__name__}"
    )


def _refuse_bool(name: str, value: object) -> None:
    """Raise `TypeError` for a bool: `True` is not a voltage of 1 V."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a number, not {type(value).__name__}")


def _without_clock(meta: dict[str, typing.Any]) -> dict[str, typing.Any]:
    """Return a copy of ``meta`` without the ``clock`` key."""
    return {key: value for key, value in meta.items() if key != "clock"}


def _typed_meta(meta: dict[str, typing.Any]) -> IqTarMeta:
    """Return the typed metadata: ``scalingfactor`` is ``full_scale_volts``."""
    renamed = {
        ("full_scale_volts" if key == "scalingfactor" else key): value
        for key, value in meta.items()
    }
    return typing.cast(IqTarMeta, renamed)


def _build(
    arrays: list[np.ndarray], meta: dict, from_legacy: bool = False
) -> Waveform | MultiChannelWaveform:
    """Return the model object of the decoded channels and the file metadata.

    A waveform cannot hold a clock of zero or below. For the legacy ``Load`` (which
    returned such a clock) the waveform is built with a placeholder, and the parts
    then take the clock of the file.
    """
    # A file without Clock keeps the legacy default, so a saver still warns.
    clock = meta.get("clock", META_IQTAR_DEFAULTS["clock"])
    valid = clock > 0
    if not valid and not from_legacy:
        raise IqTarParseError(f"iq.tar XML clock must be above zero, got {clock}")
    # The clock is a field of the waveform, as in a wv file. The legacy ``Load`` needs
    # the key in its ``Meta``, at the position it has in the file.
    file_meta = _typed_meta(meta if from_legacy else _without_clock(meta))
    built_clock = clock if valid else 1.0
    if len(arrays) == 1:
        parts = [Waveform(arrays[0], built_clock, file_meta)]
        result: Waveform | MultiChannelWaveform = parts[0]
    else:
        parts = [Waveform(a, built_clock, {}) for a in arrays]
        result = MultiChannelWaveform(parts, file_meta)
    if not valid:
        for part in parts:
            part.clock = clock
    return result


def _sample_layout(meta: dict) -> tuple[str, int, str]:
    """Return the wire dtype, the bit depth and the format of the samples."""
    data_type = str(meta.get("datatype", "float32")).strip().lower()
    fmt = str(meta.get("format", "complex")).strip().lower()
    if data_type not in _WIRE_TYPES:
        raise IqTarParseError(f"unsupported DataType {data_type!r}")
    if fmt not in ("complex", "real", "polar"):
        raise IqTarParseError(f"unsupported Format {fmt!r}")
    wire, bits = _WIRE_TYPES[data_type]
    return wire, bits, fmt


def _decode_samples(
    content: bytes,
    meta: dict,
    channels: int,
    dtype: typing.Any = np.complex64,
    legacy_block_layout: bool = False,
) -> list[np.ndarray]:
    """Return one complex array per channel from the bytes of the data member."""
    wire, bits, fmt = _sample_layout(meta)
    raw = np.frombuffer(content, dtype=wire)
    per_sample = 1 if fmt == "real" else 2
    if raw.size % (per_sample * channels):
        raise IqTarParseError("the binary size does not match the channel layout")
    real_type = np.float32 if np.dtype(dtype) == np.complex64 else np.float64
    values: typing.Any = raw.astype(real_type)
    if bits:
        values /= real_type(2 ** (bits - 1))
    scaling = float(meta.get("scalingfactor", 1))
    # Polar samples carry the ScalingFactor in the magnitude column only.
    if fmt != "polar" and scaling != 1:
        values *= real_type(scaling)
    if legacy_block_layout:
        blocks = values.reshape(channels, -1, per_sample)
    else:
        blocks = values.reshape(-1, channels, per_sample).transpose(1, 0, 2)
    result = []
    for block in blocks:
        out = np.empty(block.shape[0], dtype=dtype)
        if fmt == "real":
            out.real, out.imag = block[:, 0], 0
        elif fmt == "polar":
            out[:] = block[:, 0] * real_type(scaling) * np.exp(1j * block[:, 1])
        else:
            view = out.view(real_type).reshape(-1, 2)
            view[...] = block
        result.append(out)
    return result


class _Zeroed(typing.NamedTuple):
    """The finite nonzero values that an encode stored as 0, and the type they left."""

    count: int
    dtype: str


def _encode_channels(
    data: ParentStorage, wire: str, legacy_block_layout: bool, divisor: float = 1.0
) -> tuple[bytes, _Zeroed]:
    """Encode the channels time-interleaved, or block by block if legacy.

    The samples are divided by ``divisor`` at their own precision, the inverse of the
    multiplication in ``_decode_samples``, so a decoded waveform encodes to samples
    that decode to the same values again, within the precision of the stored samples.
    Also returns the finite nonzero values that the division stored as 0 (see
    ``_zeroed``).

    Raises:
        ValueError: If ``divisor`` is 0 or infinite at the precision of the samples,
            or if the division makes a finite value infinite.
    """
    # The channels have the same length: a ``MultiChannelWaveform`` requires it.
    channels = [np.asarray(s.data) for s in data.storages]
    if legacy_block_layout:
        ordered = np.concatenate(channels)
    elif len(channels) > 1:
        ordered = np.stack(channels, axis=1)
    else:
        ordered = channels[0]
    if divisor == 1:
        return encode_float_iq(ordered.reshape(-1), wire).tobytes(), _Zeroed(0, "")
    real = _checked_divisor(divisor, ordered.real.dtype)
    # Part by part: a complex division by a real number is not the exact inverse.
    scaled = np.empty_like(ordered)
    with np.errstate(over="ignore"):
        scaled.real = ordered.real / real
        scaled.imag = ordered.imag / real
        encoded = encode_float_iq(scaled.reshape(-1), wire)
    if not np.isfinite(encoded).all() and _non_finite(encoded) != (
        _non_finite(ordered.real) + _non_finite(ordered.imag)
    ):
        # Division and cast keep a value that is not finite as it is, so equal
        # counts mean that no finite value was lost.
        _check_no_overflow(scaled, encoded, ordered, divisor, wire)
        # Values too large for ``wire`` even undivided overflow as without a factor.
        encoded = encode_float_iq(scaled.reshape(-1), wire)
    # Only a division by more than 1 makes a value smaller.
    zeroed = _zeroed(ordered, encoded, wire) if divisor > 1 else _Zeroed(0, "")
    return encoded.tobytes(), zeroed


def _checked_divisor(divisor: float, sample: np.dtype) -> np.floating:
    """Return ``divisor`` at the precision of the samples.

    Raises:
        ValueError: If ``divisor`` is 0 or infinite as ``sample``: the samples
            cannot be divided by it.
    """
    with np.errstate(over="ignore"):
        value = sample.type(divisor)
    if value == 0 or not np.isfinite(value):
        raise ValueError(
            f"full_scale_volts {divisor!r} does not fit {sample.name}, the type of the "
            f"samples: it would be {'0' if value == 0 else 'infinite'}"
        )
    return value


def _zeroed(ordered: np.ndarray, encoded: np.ndarray, wire: str) -> _Zeroed:
    """Return the finite nonzero values that the division stored as 0.

    A value that is 0 in ``wire`` even undivided is left out, as it is stored as 0
    without a factor too. The type is the narrower of the samples and ``wire``, the
    one in which such a value becomes 0.
    """
    sample, stored = ordered.real.dtype, np.dtype(wire)
    narrower = sample if sample.itemsize < stored.itemsize else stored
    # Division and cast keep 0 as 0, so equal counts mean that no value became 0.
    nonzero = np.count_nonzero(ordered.real) + np.count_nonzero(ordered.imag)
    if nonzero == np.count_nonzero(encoded):
        return _Zeroed(0, narrower.name)
    with np.errstate(over="ignore"):
        undivided = encode_float_iq(ordered.reshape(-1), wire)
    count = int(np.count_nonzero((undivided != 0) & (encoded == 0)))
    return _Zeroed(count, narrower.name)


def _non_finite(values: np.ndarray) -> int:
    return values.size - int(np.count_nonzero(np.isfinite(values)))


def _check_no_overflow(
    scaled: np.ndarray,
    encoded: np.ndarray,
    ordered: np.ndarray,
    divisor: float,
    wire: str,
) -> None:
    """Raise `ValueError` if the division made a finite value infinite.

    The message names the type in which the value overflowed: that of the samples
    if the division overflowed, else ``wire``. A value that is not finite before the
    division, or that does not fit ``wire`` even undivided, is left as it is.
    """
    in_division = np.isfinite(_parts(ordered)) & ~np.isfinite(_parts(scaled))
    if in_division.any():
        _raise_overflow(divisor, ordered.real.dtype, in_division)
    with np.errstate(over="ignore"):
        undivided = encode_float_iq(ordered.reshape(-1), wire)
    in_cast = np.isfinite(undivided) & ~np.isfinite(encoded)
    if in_cast.any():
        _raise_overflow(divisor, np.dtype(wire), in_cast)


def _parts(samples: np.ndarray) -> np.ndarray:
    """Return the real and imaginary parts of ``samples`` interleaved."""
    return np.ascontiguousarray(samples).reshape(-1).view(samples.real.dtype)


def _raise_overflow(divisor: float, dtype: np.dtype, lost: np.ndarray) -> None:
    raise ValueError(
        f"samples divided by full_scale_volts {divisor!r} do not fit {dtype.name}: "
        f"{int(np.count_nonzero(lost))} finite values would become infinite; use a "
        "larger full_scale_volts"
    )


def _write_archive(
    file: str | typing.IO | Path,
    data: ParentStorage,
    legacy_block_layout: bool,
    factor: str,
    saver: Save,
    divisor: float = 1.0,
) -> None:
    """Assemble the archive in memory and write it: binary member, then XML member.

    The XML comes from the ``_build_xml`` helper of ``saver``, the legacy saver. The
    samples are stored divided by ``divisor`` (see ``_encode_channels``). Finite
    nonzero values that the division stores as 0 are reported before anything is
    written (see ``report_zeroed``); the caller of ``encode`` is the location.
    """
    data_type = str(data.storages[0].meta.get("datatype") or "float32").lower()
    if data_type not in _FLOAT_TYPES:
        data_type = "float32"
    channels = data.number_of_storages()
    if isinstance(file, (str, Path)):
        stem = re.sub(r"\.iq\.tar$", "", Path(file).name, flags=re.IGNORECASE)
    else:
        stem = "data"
    binary_name = f"{stem}.complex.{channels}ch.{data_type}"
    xml_name = f"{stem}.xml"
    binary, zeroed = _encode_channels(
        data, _FLOAT_TYPES[data_type], legacy_block_layout, divisor
    )
    # Build the XML first: a save that fails here must not warn about values
    # stored as 0 in a file that is never written.
    xml = saver._build_xml(data, data_type, binary_name, factor)
    # The warning comes now, before the archive is written, so that with the
    # filter set to ``error`` the save raises before anything is written. A
    # failure while writing the archive itself therefore still leaves this
    # warning emitted for a file that was never written; that is by design,
    # because the warning cannot be retracted at that point.
    if zeroed.count:
        # This function, ``encode`` and its caller.
        report_zeroed(
            divisor, zeroed.dtype, zeroed.count, logical_stacklevel(4, skip=1)
        )
    warn_default_clock([data.storages[0].meta.get("clock")])
    date = data.storages[0].meta.get("date")
    mtime = _archive_mtime(date if isinstance(date, datetime) else data.timestamp)
    with write_file_handle_tar(file) as tar:
        for name, payload in ((binary_name, binary), (xml_name, xml)):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            info.mtime = mtime
            tar.addfile(info, io.BytesIO(payload))
