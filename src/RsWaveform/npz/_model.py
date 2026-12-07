"""npz adapter: read and write npz files on the typed model.

An npz file holds one entry per part: the samples and the metadata of that part under
the legacy key names. It does not say whether the parts are sequential segments or
parallel channels, so the adapter reads several entries as a ``MultiSegmentWaveform``
unless the caller asks for another type. It writes all three model types.

The module is private and not used by the legacy ``Load`` and ``Save`` classes yet. It
is not registered in the format registry on import; ``ADAPTER`` is ready to be
registered. The functions give the same values and the same file content as the legacy
classes, with these differences:

- An entry that the loader cannot read (it has no I values, or its I and Q values
  differ in length) is skipped with a warning, as before, but it is dropped. The
  legacy loader keeps a placeholder storage of 1024 zeros in its place.
- The loaded entries must satisfy the invariants of ``Waveform``: one-dimensional
  samples and a clock that is finite and above zero.
"""

from __future__ import annotations

import logging
import re
import typing
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import numpy.typing as npt

from .._registry import FormatAdapter
from .._window import checked_window
from ..legacy.meta.defaults import DefaultClock
from ..legacy.save_interface import warn_gain_and_scale_ignored
from ..model.meta_mapping import meta_to_legacy
from ..model.meta_types import WaveformMeta
from ..model.multi import MultiChannelWaveform, MultiSegmentWaveform
from ..model.waveform import Waveform
from . import meta_json
from .npz_inteface import checked_dtype

# Complex samples in one array per entry (``iq_<n>``); the default layout.
FORMAT_ID = "rswaveform-npz-3"
# Split samples in ``i_<n>`` and ``q_<n>``; written when the dtype is a real float.
FORMAT_ID_SPLIT = "rswaveform-npz-2"
FORMAT_IDS = (FORMAT_ID, FORMAT_ID_SPLIT)

# The logger of the legacy loader, so that existing log filters keep working.
LOGGER = logging.getLogger("RsWaveform.npz.load")

Source = str | Path | typing.IO[bytes]
Target = str | Path | typing.IO[bytes]
Model = Waveform | MultiSegmentWaveform | MultiChannelWaveform

_STORED_COMPLEX = (np.dtype(np.complex64), np.dtype(np.complex128))
# Stands in for the sample arrays when only the metadata is read.
_NO_SAMPLES = np.empty(0)
_NO_SAMPLES.flags.writeable = False


def decode(
    source: Source,
    *,
    allow_pickle: bool = False,
    dtype: npt.DTypeLike | None = None,
    offset: int = 0,
    count: int | None = None,
    as_type: type[Model] | None = None,
) -> Model:
    """Read an npz file into the model object it holds.

    Files written by RsWaveform 0.6 and newer hold plain arrays and JSON metadata and
    need no pickle. Files from older versions store their metadata as pickled
    objects. Unpickling can execute arbitrary code, so it is off by default.

    With ``dtype`` unset, the samples keep the precision they were stored with:
    complex64 or float16/float32 pairs load as complex64, float64 pairs and complex128
    samples as complex128. Samples of a pickled file that are not complex become
    complex with at least the precision of complex64.

    The metadata of each part is the dict stored in the file, with the legacy key
    names, as it is. The clock of a part is its ``clock`` key. A file that holds no
    clock gives a ``DefaultClock`` of 1 GHz and no ``clock`` key, so ``encode`` writes
    the file back without one.

    Args:
        source: A path or a binary stream.
        allow_pickle: Allow unpickling object arrays of files written by older
            versions. Only enable it for files you trust.
        dtype: A complex or real float dtype for the samples. ``None`` keeps the
            stored precision.
        offset: The number of samples to skip in every entry.
        count: The number of samples to keep in every entry after ``offset``, or None
            to keep all samples from ``offset`` on. The window must lie inside every
            entry. A window is copied, so the result does not keep the whole entry.
        as_type: The type to build: ``Waveform``, ``MultiSegmentWaveform``,
            ``MultiChannelWaveform`` or a subclass of one of them. If it is None, a
            file with one entry gives a ``Waveform`` and a file with several entries
            gives a ``MultiSegmentWaveform``.

    Returns:
        The model object. A collection has an empty file metadata dict, because an
        npz file holds only the metadata of its entries.

    Raises:
        TypeError: If ``as_type`` is not a model type, or ``offset`` or ``count`` is
            not an integer.
        ValueError: If the file is an old file that needs pickle and ``allow_pickle``
            is False, if it does not match the schema, if no entry can be read, if an
            entry has a clock or samples that ``Waveform`` rejects, if ``dtype`` is
            neither complex nor float, if the window lies outside an entry, if
            ``offset`` or ``count`` is negative, if ``as_type`` is a ``Waveform``
            type and the file holds several entries, or if the entries break the
            rules of ``MultiChannelWaveform``.
        FileNotFoundError: If a path does not exist.
    """
    wanted = _checked_type(as_type)
    target = checked_dtype(dtype)
    offset, count = checked_window(offset, count)
    entries = _read_objects(source, allow_pickle, with_samples=True)
    parts = [
        _part(samples, obj, index, source, target, offset, count)
        for index, obj, samples in _readable(entries, source)
    ]
    if not parts:
        raise ValueError(f"File {source} holds no readable entry.")
    return _build(parts, wanted, source)


def encode(
    target: Target,
    waveform: Model,
    *,
    scale: float = 1.0,
    gain: float | None = None,
    dtype: npt.DTypeLike | None = None,
) -> None:
    """Write a model object to an npz file.

    The file holds plain arrays and the metadata of each part as JSON text
    (``meta_<n>``), so it loads without pickle. The samples of each part are one
    complex array ``iq_<n>``, or ``i_<n>`` and ``q_<n>`` when ``dtype`` is a real
    float. A collection is written as one entry per part, with the file metadata
    merged into each part and the keys of the part on top.

    The metadata is stored under the legacy key names, so a typed ``WvMeta`` or
    ``IqTarMeta`` key is renamed as ``meta_to_legacy`` does it (``full_scale_volts``
    becomes ``scalingfactor`` and a ``marker_mode`` dict becomes ``marker_mode_<n>``
    keys). The clock of the part is stored as its ``clock`` key, replacing a value
    that the metadata holds. A ``DefaultClock`` that the metadata does not hold is not
    written, because nobody chose it.

    Args:
        target: A path or a binary stream. numpy appends ``.npz`` to a path without
            that suffix.
        waveform: The object to write.
        scale: Ignored, because npz stores no gain. A value other than 1.0 emits a
            ``UserWarning``.
        gain: Ignored for the same reason. A value other than 1.0 emits a
            ``UserWarning``.
        dtype: ``None`` stores complex64 and complex128 samples as they are. A complex
            dtype casts the samples to it. A real float dtype writes the split layout
            of format ``rswaveform-npz-2``.

    Raises:
        TypeError: If ``waveform`` is not a model object, or a metadata value cannot
            be stored without pickle. Nothing is written.
        ValueError: If ``dtype`` is neither complex nor float, if the metadata holds
            two spellings of one value, or if a metadata text array is too large.
            Nothing is written.
    """
    ADAPTER.check_accepts(waveform)
    stored = checked_dtype(dtype)
    warn_gain_and_scale_ignored("npz", scale, gain)
    split = stored is not None and stored.kind == "f"
    parts = [waveform] if isinstance(waveform, Waveform) else waveform.split()
    arrays: dict[str, typing.Any] = {
        "format": np.array(FORMAT_ID_SPLIT if split else FORMAT_ID),
        "count": np.array(len(parts)),
    }
    for index, part in enumerate(parts):
        samples = np.asarray(part.iq)
        if split:
            arrays[f"i_{index}"] = np.real(samples).astype(stored)
            arrays[f"q_{index}"] = np.imag(samples).astype(stored)
        else:
            arrays[f"iq_{index}"] = _complex_samples(samples, stored)
        arrays[f"meta_{index}"] = np.array(meta_json.dumps(_stored_meta(part)))
    np.savez_compressed(target, **arrays)


def read_meta(
    source: Source, *, allow_pickle: bool = False
) -> list[dict[str, typing.Any]]:
    """Return the metadata of the parts of an npz file, in file order.

    The samples of a file written by RsWaveform 0.6 or newer are not read. An entry
    that ``decode`` would skip is left out; the one case that only ``decode`` finds is
    an entry of such a file whose I and Q arrays differ in length. The dicts are the
    stored metadata as it is, the same as ``Waveform.meta`` of the decoded parts.

    Args:
        source: A path or a binary stream.
        allow_pickle: Allow unpickling object arrays of files written by older
            versions, which are read completely. Only enable it for files you trust.

    Raises:
        ValueError: For the files that ``decode`` refuses because of their schema,
            their pickle or their metadata, and if no entry can be read.
        FileNotFoundError: If a path does not exist.
    """
    entries = _read_objects(source, allow_pickle, with_samples=False)
    metas = [dict(obj.get("meta", {})) for _, obj, _ in _readable(entries, source)]
    if not metas:
        raise ValueError(f"File {source} holds no readable entry.")
    return metas


def _checked_type(as_type: object) -> type[Model] | None:
    if as_type is None:
        return None
    if isinstance(as_type, type) and issubclass(as_type, ADAPTER.accepted_types):
        return typing.cast("type[Model]", as_type)
    raise TypeError(
        "as_type must be Waveform, MultiSegmentWaveform, MultiChannelWaveform or a "
        f"subclass of one of them, got {as_type!r}"
    )


def _read_objects(
    source: Source, allow_pickle: bool, *, with_samples: bool
) -> list[dict[str, typing.Any]]:
    """Return the entries of the file and close the archive, also after an error."""
    content = np.load(file=source, allow_pickle=allow_pickle)
    if not isinstance(content, np.lib.npyio.NpzFile):
        raise ValueError(f"File {source} is not an npz archive.")
    with content:
        if "format" in content:
            entries = _read_entries(content, source, with_samples)
        else:
            entries = _read_legacy_entries(content, source, allow_pickle)
    if entries is None or len(entries) == 0:
        raise ValueError(f"File {source} is not compliant to data schema.")
    return list(entries)


def _read_entries(
    content: typing.Any, source: Source, with_samples: bool
) -> list[dict[str, typing.Any]]:
    """Read the pickle-free layouts: ``iq_<n>`` or ``i_<n>``/``q_<n>``, and meta."""
    if str(content["format"]) not in FORMAT_IDS:
        raise ValueError(f"File {source} has an unknown npz format.")
    count = int(content["count"])
    present = {
        match.group(1)
        for name in content.files
        if (match := re.fullmatch(r"(?:iq|i|q|meta)_(\d+)", name))
    }
    if not 0 <= count <= len(present):
        raise ValueError(
            f"File {source} announces {count} entries but holds {len(present)}."
        )
    entries = []
    for index in range(count):
        entry: dict[str, typing.Any] = {}
        for name in ("iq", "i", "q"):
            if f"{name}_{index}" in content:
                entry[name] = _samples_of(content, name, index, source, with_samples)
        if f"meta_{index}" in content:
            entry["meta"] = meta_json.loads(str(content[f"meta_{index}"]))
        entries.append(entry)
    return entries


def _samples_of(
    content: typing.Any, name: str, index: int, source: Source, with_samples: bool
) -> np.ndarray:
    """Return an array of an entry, or the stand-in when only the meta is read."""
    if not with_samples:
        return _NO_SAMPLES
    values = content[f"{name}_{index}"]
    if name == "iq" and values.dtype.kind != "c":
        raise ValueError(
            f"File {source} entry {index} holds iq values of dtype {values.dtype}, "
            "not complex values."
        )
    return values


def _read_legacy_entries(
    content: typing.Any, source: Source, allow_pickle: bool
) -> typing.Any:
    """Read the layout of RsWaveform <= 0.5 (a pickled list of dicts).

    Returns None if the file holds no ``storages`` array.
    """
    try:
        return content.get("storages")
    except ValueError as exc:
        if allow_pickle:
            raise
        raise ValueError(
            f"File {source} was written by RsWaveform 0.5 or older and stores "
            "pickled objects. Pass allow_pickle=True "
            '(load_options={"allow_pickle": True} for convert) only if you '
            "trust the file."
        ) from exc


def _readable(
    entries: list[dict[str, typing.Any]], source: Source
) -> Iterator[tuple[int, dict[str, typing.Any], np.ndarray]]:
    """Yield ``(index, entry, samples)`` of the entries that have samples.

    An entry without I values, or with I and Q values of different lengths, is
    skipped with a warning.
    """
    for index, obj in enumerate(entries):
        samples = _entry_samples(obj, index, source)
        if samples is not None:
            yield index, obj, samples


def _entry_samples(
    obj: dict[str, typing.Any], index: int, source: Source
) -> np.ndarray | None:
    """Return the complex samples of one entry, or None if it is skipped."""
    if obj.get("iq") is not None:
        return obj["iq"]
    i_values = obj.get("i")
    q_values = obj.get("q")
    if i_values is None:
        LOGGER.warning(
            "Skipping index %s of file %s content because no i values are in it.",
            index,
            str(source),
        )
        return None
    if q_values is None:
        q_values = np.zeros_like(i_values)
    if len(i_values) != len(q_values):
        LOGGER.warning(
            "Skipping index %s of file %s content because i value and q value "
            "lengths are not identical.",
            index,
            str(source),
        )
        return None
    return _combine(i_values, q_values)


def _combine(i_values: np.ndarray, q_values: np.ndarray) -> np.ndarray:
    """Join split i and q values into complex samples at their stored precision."""
    out_type = np.result_type(i_values.dtype, q_values.dtype, np.complex64)
    out = np.empty(i_values.shape, dtype=out_type)
    out.real = i_values
    out.imag = q_values
    return out


def _part(
    samples: np.ndarray,
    obj: dict[str, typing.Any],
    index: int,
    source: Source,
    dtype: np.dtype | None,
    offset: int,
    count: int | None,
) -> Waveform:
    """Return the ``Waveform`` of one entry."""
    iq = _window(_as_dtype(samples, dtype), offset, count, index, source)
    meta = dict(obj.get("meta", {}))
    clock = meta["clock"] if "clock" in meta else DefaultClock(1e9)
    try:
        return Waveform(iq, clock, typing.cast(WaveformMeta, meta))
    except ValueError as exc:
        raise ValueError(f"File {source} entry {index}: {exc}") from exc


def _as_dtype(samples: np.ndarray, dtype: np.dtype | None) -> np.ndarray:
    """Return complex samples: cast to ``dtype``, or at least complex64 if None.

    Without a ``dtype`` complex samples stay as they are. Real samples, which only a
    pickled file holds, become complex with the precision of their type.
    """
    if dtype is not None:
        return samples.astype(dtype if dtype.kind == "c" else _widen(dtype))
    if samples.dtype.kind == "c":
        return samples
    return samples.astype(_widen(samples.dtype))


def _widen(dtype: np.dtype) -> np.dtype:
    """Return the complex dtype of at least complex64 that holds ``dtype``."""
    return np.result_type(dtype, np.complex64)


def _window(
    iq: np.ndarray, offset: int, count: int | None, index: int, source: Source
) -> np.ndarray:
    """Return ``count`` samples after ``offset`` as a copy; all samples if no window."""
    if offset == 0 and count is None:
        return iq
    length = len(iq)
    stop = None if count is None else offset + count
    if (offset if stop is None else stop) > length:
        wanted = "" if count is None else f" and sample count {count}"
        raise ValueError(
            f"Could not load chunks for index {index} of file {source} because "
            f"offset {offset}{wanted} is greater than length of available data "
            f"{length}. "
        )
    return iq[offset:stop].copy()


def _build(parts: list[Waveform], as_type: type[Model] | None, source: Source) -> Model:
    """Return the object of the wanted type that holds ``parts``."""
    if as_type is None:
        as_type = Waveform if len(parts) == 1 else MultiSegmentWaveform
    if not issubclass(as_type, Waveform):
        return as_type.join(parts, {})
    if len(parts) != 1:
        raise ValueError(
            f"File {source} holds {len(parts)} entries, but {as_type.__name__} "
            "holds exactly one"
        )
    if as_type is Waveform:
        return parts[0]
    return as_type(parts[0].iq, parts[0].clock, parts[0].meta)


def _stored_meta(part: Waveform) -> dict[str, typing.Any]:
    """Return the metadata to store for ``part``, under the legacy key names."""
    meta = dict(part.meta)
    if "clock" in meta or not isinstance(part.clock, DefaultClock):
        meta["clock"] = part.clock
    return dict(meta_to_legacy(typing.cast(WaveformMeta, meta)).items())


def _complex_samples(samples: np.ndarray, dtype: np.dtype | None) -> np.ndarray:
    """Return the samples as one complex array, without rounding them.

    Args:
        samples: The samples of one part.
        dtype: A complex dtype to cast to, or None to keep the precision: complex64
            and complex128 stay as they are, other complex input becomes complex128
            and real input becomes complex64.
    """
    if dtype is not None:
        return samples.astype(dtype)
    if samples.dtype in _STORED_COMPLEX:
        return samples
    return samples.astype(np.complex128 if samples.dtype.kind == "c" else np.complex64)


ADAPTER = FormatAdapter(
    name="npz",
    accepted_types=(Waveform, MultiSegmentWaveform, MultiChannelWaveform),
    decode=decode,
    encode=encode,
    read_meta=read_meta,
)
