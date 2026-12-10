"""Write wv files: the header tags, the payload quantizer and the file layout.

This is the one place that encodes a wv file. The adapter in ``_model`` calls it,
and the legacy ``Save`` class and ``WvWriter`` reach it through the adapter or use
its tag writers. The write functions take a saver, an instance of ``Save`` or of a
subclass, and call every protected helper (``_prepare``, ``_prepare_data``,
``_write_marker``, ``_write_waveform`` and so on) through it, so an override in a
subclass takes effect as it always did. The module is private.
"""

from __future__ import annotations

import inspect
import io
import re
import typing
from datetime import datetime

import numpy as np

from ..codecs import get_codec
from ..formats.int16_iq import (
    FULL_SCALE,
    ClipSummary,
    collect_clipping,
    encode_int16_iq,
)
from ..legacy.meta.defaults import META_WV_DEFAULTS as META_DEFAULTS
from ..legacy.parent_storage import ParentStorage
from ..legacy.storage import Storage
from ..utility.clock import require_clock, warn_default_clock
from ..utility.dsp import calculate_peak, calculate_rms
from ..utility.file_handling import write_file_handle
from ..utility.samples import require_one_dimensional
from ..utility.save_notices import report_clipping
from ._validate import logical_stacklevel, transparent
from .utility.array_to_bytes import pack_bool_array_to_bytes

if typing.TYPE_CHECKING:
    from pathlib import Path

    from .save import Save

_WRITE_BLOCK = 1 << 26  # 64 MiB per write call keeps single writes below 2 GiB
_UNSAFE_TEXT = re.compile(r"[\x00-\x1f}]")


def _accepts_keyword(func: typing.Callable, name: str) -> bool:
    """Return True if ``func`` takes keyword ``name`` (or any keyword)."""
    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):  # signature unknown: assume it accepts
        return True
    return name in parameters or any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in parameters.values()
    )


def _payload_view(payload: typing.Any) -> memoryview:
    """Return the payload bytes: codec output as is, samples as little-endian int16."""
    if isinstance(payload, bytes):
        return memoryview(payload)
    packed = np.ascontiguousarray(payload, dtype="<i2")
    return memoryview(typing.cast(typing.Any, packed)).cast("B")


def _finite_level(value: typing.Any) -> float:
    """Return a level as a finite float; missing or non-finite values become 0.0."""
    if value is None:
        return 0.0
    number = float(value)
    return number if np.isfinite(number) else 0.0


def _text(name: str, value: typing.Any) -> str:
    """Return a text tag value; `}` and control characters would end the tag."""
    text = str(value)
    if _UNSAFE_TEXT.search(text):
        raise ValueError(f"{name} must not contain '}}' or control characters")
    return text


@transparent
def prepare(
    saver: Save, storage: Storage, scale: float, rounding: str
) -> tuple[typing.Any, bool]:
    """Quantize a storage; honors a ``_prepare_data`` override of ``saver``.

    This is the body of ``Save._prepare``. It returns the int16 data and whether the
    payload is encrypted. The flag is read after quantizing because legacy subclasses
    set it inside ``_prepare_data``.
    """
    cls = type(saver)
    prepared: typing.Any
    if rounding == "half_away":
        prepared = saver._prepare_data(storage, scale)
    else:
        if not _accepts_keyword(cls._prepare_data, "rounding"):
            raise TypeError(
                f"{cls.__name__} overrides _prepare_data without a "
                f"'rounding' parameter; rounding={rounding!r} is not supported"
            )
        prepared = saver._prepare_data(storage, scale, rounding=rounding)
    meta = storage.meta
    encrypted = bool(meta.get("encryption_flag", False) or meta.get("encryption"))
    if encrypted and cls._prepare_data is _stock_save()._prepare_data:
        codec = get_codec("WWAVEFORM")
        prepared = bytes(
            codec.encode(prepared.tobytes(), typing.cast(typing.Any, meta))
        )
    return prepared, encrypted


def _stock_save() -> type[Save]:
    """Return the ``Save`` class. It imports this module, so it is imported late."""
    from .save import Save

    return Save


def _write_common_header(
    file: typing.IO,
    data: ParentStorage,
    storage: Storage,
    *,
    level: bool = True,
    level_shift_db: float = 0.0,
):
    """Write the tags shared by Save and WvWriter, in file order.

    ``level=False`` leaves out LEVEL OFFS, for writers that compute the levels
    after the payload is written. ``level_shift_db`` is the gain shift of the
    computed levels (see :func:`~RsWaveform.formats.int16_iq.gain_level_shift_db`).
    """
    _write_type(file, storage)
    _write_copyright(file, storage)
    _write_comment(file, storage)
    if level:
        _write_level_offset(file, storage, level_shift_db)
    _write_date(file, data, storage)
    _write_clock(file, storage)
    _write_samples(file, storage)
    _write_reflevel(file, storage)
    _write_control_length(file, storage)


@transparent
def write_single(
    saver: Save,
    file: str | typing.IO | Path,
    data: ParentStorage,
    scale: float = FULL_SCALE,
    rounding: str = "half_away",
    level_shift_db: float = 0.0,
) -> None:
    """Write the only storage of ``data`` as a wv file with one segment.

    This is the body of ``Save._write``. ``scale`` is the code of full scale and
    ``level_shift_db`` the gain shift of the computed levels.
    """
    storage = data.storages[0]
    require_one_dimensional(storage.data)
    clipped = ClipSummary()
    with collect_clipping(clipped):
        payload, encrypted = saver._prepare(storage, scale, rounding)
    view = _payload_view(payload)
    with io.BytesIO() as header:
        saver._write_common_header(header, data, storage, level_shift_db=level_shift_db)
        saver._write_control_list(header, storage)
        saver._write_marker(header, storage)
        head = header.getvalue()
    warn_default_clock(
        [storage.meta.get("clock")], stacklevel=logical_stacklevel(3, skip=1)
    )
    report_clipping(clipped, logical_stacklevel(4, skip=1))
    with write_file_handle(file) as fp:
        fp.write(head)
        saver._write_empty_tag(fp, len(head), len(view), encrypted)
        saver._write_waveform(fp, view, encrypted)


@transparent
def write_multi(
    saver: Save,
    file: str | typing.IO | Path,
    datas: ParentStorage,
    scale: float = FULL_SCALE,
    rounding: str = "half_away",
    level_shift_db: float = 0.0,
) -> None:
    """Write the storages of ``datas`` as one multi-segment wv file.

    This is the body of ``Save._write_mwv``; the arguments are those of
    ``write_single``.
    """
    for segment in datas.storages:
        require_one_dimensional(segment.data)
    tmp_storage = Storage()
    tmp_storage.data = np.concatenate([np.asarray(d.data) for d in datas.storages])
    # first storage used as reference
    tmp_storage.meta.update(datas.storages[0].meta)
    tmp_storage.meta["type"] = "SMU-MWV"
    clipped = ClipSummary()
    with collect_clipping(clipped):
        payload, encrypted = saver._prepare(tmp_storage, scale, rounding)
    view = _payload_view(payload)
    with io.BytesIO() as header:
        saver._write_type(header, tmp_storage)
        saver._write_copyright(header, tmp_storage)
        saver._write_date(header, datas, datas.storages[0])
        saver._write_samples(header, tmp_storage)
        saver._write_reflevel(header, tmp_storage)

        saver._write_mwv_segment_count(header, datas)
        saver._write_mwv_segment_length(header, datas.storages)
        saver._write_mwv_segment_start(header, datas.storages)
        first_meta = datas.storages[0].meta
        saver._write_mwv_clock_mode(
            header, str(first_meta.get("mwv_segment_clock_mode") or "UNCHANGED")
        )
        saver._write_mwv_level_mode(
            header, str(first_meta.get("mwv_segment_level_mode") or "UNCHANGED")
        )

        saver._write_mwv_clock(header, datas.storages)
        saver._write_mwv_segment_level_offs(header, datas.storages, level_shift_db)
        saver._write_mwv_segment_comment(header, datas.storages)
        saver._write_mwv_segment_files(header, datas.storages)
        head = header.getvalue()
    warn_default_clock(
        (segment.meta.get("clock") for segment in datas.storages),
        stacklevel=logical_stacklevel(3, skip=1),
    )
    report_clipping(clipped, logical_stacklevel(4, skip=1))
    with write_file_handle(file) as fp:
        fp.write(head)
        saver._write_empty_tag(fp, len(head), len(view), encrypted)
        saver._write_waveform(fp, view, encrypted)


def stock_prepare_data(
    data: Storage,
    scale: float = FULL_SCALE,
    rounding: str = "half_away",
) -> np.ndarray:
    """Quantize the samples to interleaved little-endian int16.

    A save that collects the clipping reports it once. Called on its own, the warning
    points at the caller of ``Save._prepare_data``.
    """
    return encode_int16_iq(
        data.data,
        scale,
        rounding,  # ty: ignore[invalid-argument-type]
        stacklevel=4,
    )


def _write_type(file: typing.IO, data: Storage):
    type_data = data.meta.get("type", META_DEFAULTS["type"])
    if isinstance(type_data, tuple):
        type_data = type_data[0]
    line = f"{{TYPE:{_text('type', type_data)}}}"
    file.write(line.encode("utf-8"))


def _write_copyright(file: typing.IO, data: Storage):
    copyright_text = _text(
        "copyright", data.meta.get("copyright", META_DEFAULTS["copyright"])
    )
    line = f"{{COPYRIGHT:{copyright_text}}}"
    file.write(line.encode("utf-8"))


def _write_comment(file: typing.IO, data: Storage):
    comment = _text("comment", data.meta.get("comment", META_DEFAULTS["comment"]))
    line = f"{{COMMENT:{comment}}}"
    file.write(line.encode("utf-8"))


def _write_date(file: typing.IO, data: ParentStorage, storage: Storage | None = None):
    date = None
    if storage is not None:
        date = storage.meta.get("date")
    if not isinstance(date, datetime):
        date = data.timestamp
    line = f"{{DATE:{date.strftime('%Y-%m-%d;%H:%M:%S')}}}"
    file.write(line.encode("utf-8"))


def _level_offs_from_meta(meta: typing.Any) -> tuple[typing.Any, typing.Any]:
    """Return (rms, peak) from ``rms``/``peak`` or a ``level_offs`` entry."""
    rms, peak = meta.get("rms"), meta.get("peak")
    explicit = meta.get("level_offs", meta.get("level offs"))
    if explicit is not None:
        if isinstance(explicit, (str, bytes)):
            text = explicit.decode() if isinstance(explicit, bytes) else explicit
            explicit = text.split(",")
        from_entry_rms, from_entry_peak = (float(v) for v in explicit)
        rms = from_entry_rms if rms is None else rms
        peak = from_entry_peak if peak is None else peak
    return rms, peak


def _write_level_offset(file: typing.IO, data: Storage, level_shift_db: float = 0.0):
    def invert_values(value: typing.Any) -> typing.Any:
        if not np.isfinite(value):
            return 0.0
        if value != 0.0:
            value = value * -1
        return value

    rms, peak = _level_offs_from_meta(data.meta)
    if len(data.data) == 0:  # nothing to measure; zero keeps the file loadable
        rms = 0.0 if rms is None else rms
        peak = 0.0 if peak is None else peak
    if peak is None:
        peak = invert_values(calculate_peak(data.data) + level_shift_db)
    if rms is None:
        rms = invert_values(calculate_rms(data.data) + level_shift_db)
    line = f"{{LEVEL OFFS:{_finite_level(rms):.6f},{_finite_level(peak):.6f}}}"
    file.write(line.encode("utf-8"))


def _write_clock(file: typing.IO, data: Storage):
    clock = require_clock(data.meta.get("clock"))
    line = f"{{CLOCK:{clock}}}"
    file.write(line.encode("utf-8"))


def _write_samples(file: typing.IO, data: Storage):
    line = f"{{SAMPLES:{len(data.data)}}}"
    file.write(line.encode("utf-8"))


def _write_reflevel(file: typing.IO, data: Storage):
    reflevel = data.meta.get("reflevel")
    if reflevel:
        line = f"{{REFLEVEL:{reflevel:.6f}}}"
        file.write(line.encode("utf-8"))


def _write_marker(file: typing.IO, data: Storage):
    markers = data.meta.get("marker", {})
    for key in markers:
        name = str(key).lower().replace(" ", "_")  # accept "marker list 1" too
        if not name.startswith("marker_list"):
            continue
        marker_string = ";".join(
            ":".join(str(el) for el in entry) for entry in markers[key]
        )
        line = f"{{{name.replace('_', ' ').upper()}: {marker_string}}}"
        file.write(line.encode("utf-8"))


def _write_control_length(file: typing.IO, data: Storage):
    control_length = data.meta.get("control_length")
    if not control_length:
        return
    line = f"{{CONTROL LENGTH:{control_length}}}"
    file.write(line.encode("utf-8"))


def _write_control_list(file: typing.IO, data: Storage):
    control_list = data.meta.get("control_list")
    if control_list is None:
        return
    if isinstance(control_list, list):
        control_list = np.array(control_list)
    list_bytes = pack_bool_array_to_bytes(control_list)
    line = f"{{CONTROL LIST WIDTH4-{len(list_bytes) + 1}:#"
    file.write(line.encode())
    file.write(list_bytes)
    file.write(b"}")


def _write_empty_tag(
    file: typing.IO,
    header_length: int = 0,
    payload_bytes: int = 0,
    encryption_flag: bool = False,
):
    """Pad with a deterministic EMPTYTAG so the waveform payload is 4-aligned."""
    prefix = "W" if encryption_flag else ""
    opening = len(f"{{{prefix}WAVEFORM-{payload_bytes + 1}:#")
    pad = 0
    tag_open = ""
    for pad in range(0, 64):
        tag_open = f"{{EMPTYTAG-{pad + 1}:#" if pad else ""
        total = header_length + len(tag_open) + pad + (1 if pad else 0) + opening
        if total % 4 == 0:
            break
    if not pad:
        return
    file.write(tag_open.encode("utf-8"))
    file.write(b" " * pad)
    file.write(b"}")


def _write_waveform(file: typing.IO, view: memoryview, encryption_flag: bool = False):
    prefix = "W" if encryption_flag else ""
    line = f"{{{prefix}WAVEFORM-{len(view) + 1}:#"
    file.write(line.encode())
    for start in range(0, len(view), _WRITE_BLOCK):
        file.write(view[start : start + _WRITE_BLOCK])
    file.write(b"}")


def _write_mwv_segment_count(file: typing.IO, datas: ParentStorage):
    line = f"{{MWV_SEGMENT_COUNT:{datas.number_of_storages()}}}"
    file.write(line.encode("utf-8"))


def _write_mwv_segment_length(file: typing.IO, datas: list[Storage]):
    segment_length = []
    for data in datas:
        segment_length.append(str(len(data.data)))
    line = f"{{MWV_SEGMENT_LENGTH:{','.join(segment_length)}}}"
    file.write(line.encode("utf-8"))


def _write_mwv_segment_start(file: typing.IO, datas: list[Storage]):
    segment_start = []
    start_segment = 0
    for data in datas:
        segment_start.append(str(start_segment))
        start_segment += len(data.data)
    line = f"{{MWV_SEGMENT_START:{','.join(segment_start)}}}"
    file.write(line.encode("utf-8"))


def _write_mwv_clock(file: typing.IO, datas: list[Storage]):
    max_clock: float = 0.0
    all_clocks = []
    for data in datas:
        clock = require_clock(data.meta.get("clock"))
        if float(clock) > max_clock:
            max_clock = float(clock)
        all_clocks.append(str(clock))
    line = f"{{CLOCK:{max_clock}}}"
    file.write(line.encode("utf-8"))
    line = f"{{MWV_SEGMENT_CLOCK:{','.join(all_clocks)}}}"
    file.write(line.encode("utf-8"))


def _write_mwv_segment_level_offs(
    file: typing.IO, datas: list[Storage], level_shift_db: float = 0.0
):
    level_offs = []
    for data in datas:
        rms, peak = _level_offs_from_meta(data.meta)
        if (rms is None or peak is None) and len(data.data):
            if peak is None:
                peak = calculate_peak(data.data) + level_shift_db
                peak = -peak if np.isfinite(peak) else 0.0
            if rms is None:
                rms = calculate_rms(data.data) + level_shift_db
                rms = -rms if np.isfinite(rms) else 0.0
        level_offs.append(str(_finite_level(rms)))
        level_offs.append(str(_finite_level(peak)))
    line = f"{{MWV_SEGMENT_LEVEL_OFFS:{','.join(level_offs)}}}"
    file.write(line.encode("utf-8"))


def _write_mwv_clock_mode(file: typing.IO, mode: str = "UNCHANGED"):
    line = f"{{MWV_SEGMENT_CLOCK_MODE:{mode}}}"
    file.write(line.encode())


def _write_mwv_level_mode(file: typing.IO, mode: str = "UNCHANGED"):
    line = f"{{MWV_SEGMENT_LEVEL_MODE:{mode}}}"
    file.write(line.encode())


def _write_mwv_segment_comment(file: typing.IO, datas: list[Storage]):
    for index, data in enumerate(datas):
        comment = _text("segment comment", data.meta.get("comment"))
        line = f"{{MWV_SEGMENT{index}_COMMENT:{comment}}}"
        file.write(line.encode("utf-8"))


def _write_mwv_segment_files(file: typing.IO, datas: list[Storage]):
    file_names = []
    for data in datas:
        if "filename" in data.meta:
            file_names.append(_text("filename", data.meta.get("filename", "")))
    if file_names:
        line = f"{{MWV_SEGMENT_FILES:{','.join(file_names)}}}"
        file.write(line.encode("utf-8"))
