"""npz adapter: read and write npz files on the typed model.

An npz file holds one entry per part: the samples and the metadata of that part under
the legacy key names. It writes all three model types.

File format
-----------

An npz file is a zip archive of arrays. These members make a file:

- ``format``: the text ``rswaveform-npz-3`` (complex samples) or ``rswaveform-npz-2``
  (split samples).
- ``count``: the number of entries.
- ``iq_<n>``, or ``i_<n>`` and ``q_<n>``: the samples of entry ``n``, from 0.
- ``meta_<n>``: the metadata of entry ``n`` as JSON text (``meta_json``).
- ``layout`` (optional): the text ``segments`` or ``channels``. It says what the
  entries of a collection are. A file without it, and every file written before the
  member existed, has no layout.
- ``file_meta`` (optional): the file metadata of a collection as JSON text, written
  with the same encoding as ``meta_<n>``. It is read only together with a known
  ``layout``.

A ``Waveform`` is written without ``layout`` and ``file_meta``, as plain entries. A
collection is written with both, and its entries hold only the metadata of their own
parts. ``decode`` uses ``layout`` as the default type: ``segments`` gives a
``MultiSegmentWaveform`` and ``channels`` a ``MultiChannelWaveform``, also for a file
with one entry, and ``file_meta`` is the metadata of the collection. A file without a
known ``layout`` gives a ``Waveform`` for one entry and a ``MultiSegmentWaveform`` for
several, and every key is on the entry it was stored with. A value of ``layout`` that
is not known (a file of a newer version) gives a ``UserWarning`` and reads as a file
without a layout. An explicit ``as_type`` always wins over ``layout``.

Releases from before the two members existed ignore them and read the entries as
before: the samples and the clocks are the same, but they cannot tell channels from
segments and do not see the file metadata. The legacy loader of this version, which
``decode_entries`` and ``read_meta`` serve, restores what an older file held: with a
known ``layout`` it merges ``file_meta`` into every entry, the keys of the entry on
top and without a ``clock`` key of the file, so ``convert``, ``read_many`` and the
legacy classes see the metadata of the collection. The legacy ``Save`` does not write
the members, so its files stay byte for byte what they were.

The module is private. The legacy ``Load`` and ``Save`` classes run on it and wrap the
result in legacy storages. It is not registered in the format registry on import;
``ADAPTER`` is ready to be registered. The functions give the same values and the same
file content as the legacy classes, with these differences:

- ``decode`` raises ``ValueError`` for an entry that it cannot read (it has no I
  values, its I and Q values differ in length, or they hold no numbers), and names
  the entry. The legacy loader warns and keeps a placeholder storage of 1024 zeros in
  its place, except for I and Q values that hold no numbers: it raises there. ``decode``
  never drops an entry, because that would shift the index of every later entry. A
  caller that wants the legacy behavior uses ``decode_entries``, which reports every
  entry by its index, with its ``Waveform`` or the reason it could not be read, the
  entry as the file holds it, and the warning of the legacy loader.
- The loaded entries must satisfy the invariants of ``Waveform``: one-dimensional
  complex samples and a clock that is finite and above zero. An entry that breaks
  them is unreadable. A file whose clock is 0 or null loads with the legacy loader
  but not here.
- The metadata of a part is stored and returned as it is. The adapter renames no key.
  The one exception is ``clock``: it is the field of the part, and ``decode`` leaves
  the key out of ``Waveform.meta``, as for wv files. ``encode`` writes the field.
"""

from __future__ import annotations

import copy
import enum
import logging
import re
import typing
import warnings
from pathlib import Path

import numpy as np
import numpy.typing as npt

from .._registry import FormatAdapter
from .._window import checked_window
from ..legacy.meta.defaults import DEFAULT_CLOCK_HZ, DefaultClock
from ..legacy.save_interface import warn_gain_and_scale_ignored
from ..model.meta_types import WaveformMeta
from ..model.multi import (
    FileMeta,
    MultiChannelWaveform,
    MultiSegmentWaveform,
    _merge_meta,
)
from ..model.waveform import Waveform
from . import meta_json
from .npz_inteface import checked_dtype

# Complex samples in one array per entry (``iq_<n>``); the default layout.
FORMAT_ID = "rswaveform-npz-3"
# Split samples in ``i_<n>`` and ``q_<n>``; written when the dtype is a real float.
FORMAT_ID_SPLIT = "rswaveform-npz-2"
FORMAT_IDS = (FORMAT_ID, FORMAT_ID_SPLIT)

# The optional members of a collection: what its entries are, and its file metadata.
LAYOUT_KEY = "layout"
FILE_META_KEY = "file_meta"
LAYOUT_SEGMENTS = "segments"
LAYOUT_CHANNELS = "channels"
LAYOUTS = (LAYOUT_SEGMENTS, LAYOUT_CHANNELS)
_MAX_LAYOUT_ITEMSIZE = 64  # bytes of a text array: 16 unicode characters
_MAX_FILE_META_ITEMSIZE = 256 * 2**20  # bytes of the text array: 64 Mi characters

# The logger of the legacy loader, so that existing log filters keep working.
LOGGER = logging.getLogger("RsWaveform.npz.load")

Source = str | Path | typing.IO[bytes]
Target = str | Path | typing.IO[bytes]
Model = Waveform | MultiSegmentWaveform | MultiChannelWaveform

_STORED_COMPLEX = (np.dtype(np.complex64), np.dtype(np.complex128))


class StoredEntry(typing.NamedTuple):
    """An entry as the file holds it, which need not be valid for ``Waveform``.

    The legacy loader keeps exactly this for every entry that has samples: the samples
    with the requested dtype and window, and the metadata dict with no key added. They
    can break the rules of ``Waveform``: the samples may have two dimensions, or the
    ``clock`` key may be 0, null or a string. Do not build model objects from it
    without checking.

    Attributes:
        iq: The samples after the dtype and the window of the call. Without a dtype
            they keep the stored dtype, so the samples of a pickled file may be real.
            If the samples are complex, this is the same array as ``waveform.iq`` of
            the entry result (no second copy of the samples is made), so write to
            neither of them. Real samples are widened for the ``Waveform``, which
            makes ``waveform.iq`` another array.
        meta: A deep copy of the stored metadata dict. It shares nothing with
            ``waveform.meta``.
    """

    iq: np.ndarray
    meta: dict[str, typing.Any]


class SkipReason(enum.Enum):
    """Why an entry has no usable samples, as a code that a caller can test.

    The legacy loader treats the first two as a skip with a warning and the third as a
    crash. A thin wrapper around ``decode_entries`` reproduces that: it keeps a
    placeholder for the first two and raises ``TypeError`` for the third.
    """

    NO_I_VALUES = "no_i_values"
    """The entry holds neither ``iq`` nor ``i`` values. The legacy loader skips it."""

    LENGTH_MISMATCH = "length_mismatch"
    """The ``i`` and ``q`` arrays differ in length. The legacy loader skips it."""

    NOT_NUMBERS = "not_numbers"
    """The ``i`` or ``q`` array holds no numbers (object, text, datetime or another
    dtype that is not bool, integer, float or complex) and the lengths match. The
    legacy loader raises ``TypeError`` (a ``DTypePromotionError`` for datetime) while
    it joins the arrays. The adapter skips the entry with this code instead."""


class EntryResult(typing.NamedTuple):
    """The outcome of reading one entry of an npz file.

    Attributes:
        index: The position of the entry in the file, from 0.
        waveform: The entry as a ``Waveform``, or None if it could not be read as one.
        error: The reason the entry could not be read as a ``Waveform``, or None if
            it was read. Exactly one of ``waveform`` and ``error`` is None.
        stored: The entry as the file holds it, or None if it has no usable samples
            (``reason`` is then set). It is set for every entry that the legacy
            loader loads, also when ``waveform`` is None because the model rejects
            the entry, so no data is lost: see ``StoredEntry``.
        warning: The warning that the legacy loader logs for a skipped entry, or
            None. It is set exactly when the legacy loader logs a warning: for the
            reasons ``NO_I_VALUES`` and ``LENGTH_MISMATCH``.
        reason: The code of the skip, or None. It is set exactly when ``stored`` is
            None. See ``SkipReason``.
    """

    index: int
    waveform: Waveform | None
    error: str | None
    stored: StoredEntry | None = None
    warning: str | None = None
    reason: SkipReason | None = None


def decode_entries(
    source: Source,
    *,
    allow_pickle: bool = False,
    dtype: npt.DTypeLike | None = None,
    offset: int | None = 0,
    count: int | None = None,
) -> list[EntryResult]:
    """Read every entry of an npz file and report each one by its index.

    This is the entry-level form of ``decode``. It never drops an entry and never
    raises for an entry that cannot be read, so the position of every entry stays
    known: the result has one item per entry of the file, in file order. A caller
    that needs a placeholder for an unreadable entry can build it from the index.
    All entries of a file may be unreadable; the result then holds only errors.

    There are two kinds of entry that give no ``Waveform``, and the result tells them
    apart:

    - The entry has no usable samples: ``stored`` is None and ``reason`` is a
      ``SkipReason``. For ``NO_I_VALUES`` and ``LENGTH_MISMATCH`` the legacy loader
      skips the entry; ``warning`` holds the text that it logs, and the same warning
      is logged. For ``NOT_NUMBERS`` (the ``i`` or ``q`` array holds no numbers and
      the lengths match) the legacy loader raises ``TypeError`` instead of skipping.
      The adapter skips the entry, logs nothing and sets no ``warning``, so a thin
      wrapper that must behave like the legacy loader raises ``TypeError`` for this
      code. The check for the dtype comes after the check for the length, as in the
      legacy loader, so an entry with both problems is a ``LENGTH_MISMATCH``.
    - The legacy loader keeps the entry, but ``Waveform`` rejects it: a clock that is
      0, null or a string, or samples that are not one-dimensional or not complex.
      ``stored`` holds the samples and the metadata as the legacy loader keeps them,
      ``error`` the reason, and nothing is logged. This also holds for a hand-made
      pickled entry whose samples cannot be widened to complex (a datetime or
      structured dtype, or a plain list).

    A thin wrapper can therefore rebuild the legacy result without a second decode: a
    storage from ``stored`` where it is set, a placeholder at the index where it is
    None, and a ``TypeError`` for ``NOT_NUMBERS``. A load of a window (the legacy
    ``load_in_chunks``) must also apply the window to the placeholders, which this
    function does not do. ``stored.iq`` shares its memory with ``waveform.iq`` of the
    same result when the samples are complex; see ``StoredEntry``. The arguments and
    their meaning are those of ``decode``.

    The entries are those of the legacy view of the file. If the file has a known
    ``layout``, its ``file_meta`` is merged into the metadata of every entry (the keys
    of the entry on top, no ``clock`` key of the file), which is what an older version
    stored for a collection; ``decode`` does not merge, it returns the file metadata on
    the collection. A ``layout`` that is not known is logged as a warning and ignored.

    Returns:
        One ``EntryResult`` per entry, in file order.

    Raises:
        TypeError: If ``offset`` or ``count`` is not an integer or None.
        ValueError: For a problem of the whole file or of the call: an old file that
            needs pickle while ``allow_pickle`` is False, a file that does not match
            the schema, a stored ``iq`` array that is not complex, a ``dtype`` that is
            neither complex nor float, a negative ``offset`` or ``count``, or a
            window that lies outside an entry that can be read.
        FileNotFoundError: If a path does not exist.
    """
    return _entries(
        source, allow_pickle, dtype, offset, count, with_samples=True, log=True
    )


def decode(
    source: Source,
    *,
    allow_pickle: bool = False,
    dtype: npt.DTypeLike | None = None,
    offset: int | None = 0,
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
    names, as it is, without the key ``clock``. The clock of a part is its field
    ``clock``. A file that holds no clock gives a ``DefaultClock`` of 1 GHz, so
    ``encode`` writes the file back without one.

    Args:
        source: A path or a binary stream.
        allow_pickle: Allow unpickling object arrays of files written by older
            versions. Only enable it for files you trust.
        dtype: A complex or real float dtype for the samples. ``None`` keeps the
            stored precision.
        offset: The number of samples to skip in every entry. None means 0.
        count: The number of samples to keep in every entry after ``offset``, or None
            to keep all samples from ``offset`` on. The window must lie inside every
            entry. A window is copied, so the result does not keep the whole entry.
        as_type: The type to build: ``Waveform``, ``MultiSegmentWaveform``,
            ``MultiChannelWaveform`` or a subclass of one of them. It wins over the
            ``layout`` of the file. If it is None, the member ``layout`` decides: a
            file of a collection gives that collection, also with one entry. A file
            without a known ``layout`` gives a ``Waveform`` for one entry and a
            ``MultiSegmentWaveform`` for several entries.

    Returns:
        The model object. A file with a known ``layout`` gives a collection with the
        metadata of ``file_meta`` (an empty dict if there is none) and entries that
        hold only their own metadata, with every collection type. If ``as_type`` is
        a ``Waveform`` type, the file metadata is merged into the entry as in
        ``split()``, and a key of the entry wins; a ``clock`` key of the file
        metadata is left out, because the clock is the field of the waveform. A
        collection keeps every key of ``file_meta``, also ``clock``, as stored. A file
        without a known ``layout`` has no file metadata: a collection has an empty
        metadata dict, and also a file with one entry that is read with a collection
        type keeps its metadata on the part, as a file with several entries does.

    Warns:
        UserWarning: If the member ``layout`` holds a value that this version does not
            know. The file is then read as a file without a layout.

    Raises:
        TypeError: If ``as_type`` is not a model type, or ``offset`` or ``count`` is
            not an integer.
        ValueError: If the file is an old file that needs pickle and ``allow_pickle``
            is False, if it does not match the schema, if an entry cannot be read
            (the message names its index; see ``decode_entries`` for the cases), if
            ``file_meta`` is not valid metadata, if ``dtype`` is neither complex nor
            float, if the window lies outside an entry, if ``offset`` or ``count`` is
            negative, if ``as_type`` is a ``Waveform`` type and the file holds
            several entries, or if the entries break the rules of
            ``MultiChannelWaveform``.
        FileNotFoundError: If a path does not exist.
    """
    wanted = _checked_type(as_type)
    target = checked_dtype(dtype)
    start, length = checked_window(offset, count)
    archive = _read_objects(source, allow_pickle, with_samples=True)
    results = _results(archive.entries, source, target, start, length, True, False)
    layout = archive.layout
    if layout is not None and layout not in LAYOUTS:
        warnings.warn(_unknown_layout_text(layout, source), UserWarning, stacklevel=2)
    return _build(_waveforms(results, source), wanted, source, layout, archive.meta)


def encode(
    target: Target,
    waveform: Model,
    *,
    scale: float = 1.0,
    gain: float | None = None,
    dtype: npt.DTypeLike | None = None,
    _without_layout: bool = False,
) -> None:
    """Write a model object to an npz file.

    The file holds plain arrays and the metadata of each part as JSON text
    (``meta_<n>``), so it loads without pickle. The samples of each part are one
    complex array ``iq_<n>``, or ``i_<n>`` and ``q_<n>`` when ``dtype`` is a real
    float. A ``Waveform`` is written as one plain entry. A collection is written as
    one entry per part, and two more members say what it is: ``layout`` (``segments``
    for a ``MultiSegmentWaveform`` and ``channels`` for a ``MultiChannelWaveform``,
    also for a subclass) and ``file_meta`` (the file metadata, encoded as
    ``meta_<n>``). The entries then hold only the metadata of their own parts, so
    ``decode`` returns the collection as it was written. Readers that do not know
    the two members ignore them; they see the entries without the file metadata.

    The metadata is stored as it is, the same as the legacy saver does it: no key is
    renamed or folded, so ``level offs`` or ``full_scale_volts`` stay what the caller
    wrote. A caller that holds metadata of another format under typed names (a
    ``WvMeta`` or ``IqTarMeta``) maps it to the legacy names first, with
    ``meta_to_legacy``. The clock of the part is stored as its ``clock`` key. If the
    metadata holds a ``clock`` key too, the field wins and replaces it. A
    ``DefaultClock`` that the metadata does not hold is not written, because nobody
    chose it.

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
        _without_layout: Internal. The legacy ``Save`` sets it. It writes a collection
            as it was written before ``layout`` existed: no ``layout`` and no
            ``file_meta``, and the file metadata merged into each part, with the keys
            of the part on top. The file is the same, byte for byte.

    Raises:
        TypeError: If ``waveform`` is not a model object, or a metadata value cannot
            be stored without pickle, or a key of a metadata dict is not a string
            (a typed ``marker_mode`` dict has int keys). Nothing is written.
        ValueError: If ``dtype`` is neither complex nor float, or if a metadata text
            array is too large. Nothing is written.
    """
    ADAPTER.check_accepts(waveform)
    stored = checked_dtype(dtype)
    warn_gain_and_scale_ignored("npz", scale, gain)
    split = stored is not None and stored.kind == "f"
    parts, extra = _parts_and_members(waveform, _without_layout)
    arrays: dict[str, typing.Any] = {
        "format": np.array(FORMAT_ID_SPLIT if split else FORMAT_ID),
        "count": np.array(len(parts)),
        **extra,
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


def _parts_and_members(
    waveform: Model, without_layout: bool
) -> tuple[list[Waveform], dict[str, typing.Any]]:
    """Return the entries to write and the members that describe the collection."""
    if isinstance(waveform, Waveform):
        return [waveform], {}
    if without_layout:
        return waveform.split(), {}
    layout = (
        LAYOUT_CHANNELS
        if isinstance(waveform, MultiChannelWaveform)
        else LAYOUT_SEGMENTS
    )
    members = {
        LAYOUT_KEY: np.array(layout),
        FILE_META_KEY: np.array(meta_json.dumps(dict(waveform.meta))),
    }
    return list(waveform.parts), members


def read_meta(
    source: Source, *, allow_pickle: bool = False
) -> list[dict[str, typing.Any]]:
    """Return the metadata of the parts of an npz file, in file order.

    The samples of a file written by RsWaveform 0.6 or newer are not read: only the
    header of each array is, which gives its shape and dtype. The file is checked as
    ``decode`` checks it, with the same entry rules and the same errors; only a window
    error cannot occur, because there is no window. The dicts are the stored metadata
    as it is, with the key ``clock`` if the file holds one. ``decode`` returns that
    clock as the field ``clock`` of the part, not in ``Waveform.meta``. The file
    metadata of a collection (``file_meta``) is merged into each dict as in
    ``decode_entries``.

    Args:
        source: A path or a binary stream.
        allow_pickle: Allow unpickling object arrays of files written by older
            versions, which are read completely. Only enable it for files you trust.

    Raises:
        ValueError: For every file that ``decode`` refuses without a window: because
            of its schema, its pickle, an entry that cannot be read or the clock of
            an entry.
        FileNotFoundError: If a path does not exist.
    """
    results = _entries(
        source, allow_pickle, None, None, None, with_samples=False, log=False
    )
    _waveforms(results, source)  # the checks of ``decode``
    return [dict(typing.cast(StoredEntry, result.stored).meta) for result in results]


def _entries(
    source: Source,
    allow_pickle: bool,
    dtype: npt.DTypeLike | None,
    offset: object,
    count: object,
    *,
    with_samples: bool,
    log: bool,
) -> list[EntryResult]:
    """Return the result of every entry, in file order.

    Args:
        source: A path or a binary stream.
        allow_pickle: Allow unpickling object arrays of files of older versions.
        dtype: The dtype option of ``decode``.
        offset: The offset option of ``decode``.
        count: The count option of ``decode``.
        with_samples: If False, only the header of each array is read and a read-only
            array of the same shape and dtype stands in for the samples.
        log: Log a warning for an entry that is skipped, as the legacy loader does.
    """
    target = checked_dtype(dtype)
    start, length = checked_window(offset, count)
    archive = _read_objects(source, allow_pickle, with_samples=with_samples)
    if _known_layout(archive.layout, source, log=log) and archive.meta:
        _merge_file_meta(archive.entries, archive.meta)
    return _results(archive.entries, source, target, start, length, with_samples, log)


def _known_layout(layout: str | None, source: Source, *, log: bool) -> bool:
    """Return True for a known ``layout``; log an unknown one if ``log`` is set."""
    if layout in LAYOUTS:
        return True
    if layout is not None and log:
        LOGGER.warning(_unknown_layout_text(layout, source))
    return False


def _unknown_layout_text(layout: str, source: Source) -> str:
    return (
        f"File {source} has an unknown layout {layout!r}; reading it as a file "
        "without a layout."
    )


def _merge_file_meta(
    entries: list[dict[str, typing.Any]], file_meta: dict[str, typing.Any]
) -> None:
    """Put the file metadata of a collection into every entry, under its own keys.

    An older version stored a collection this way: the file metadata merged into each
    entry, the keys of the entry on top. The key ``clock`` is not merged: the clock of
    an entry is its own.
    """
    shared = {key: value for key, value in file_meta.items() if key != "clock"}
    for entry in entries:
        entry["meta"] = {**shared, **entry.get("meta", {})}


def _results(
    stored: list[dict[str, typing.Any]],
    source: Source,
    dtype: np.dtype | None,
    offset: int,
    count: int | None,
    with_samples: bool,
    log: bool,
) -> list[EntryResult]:
    """Return the result of every stored entry, in file order."""
    return [
        _entry(index, obj, source, dtype, offset, count, with_samples, log)
        for index, obj in enumerate(stored)
    ]


def _waveforms(results: list[EntryResult], source: Source) -> list[Waveform]:
    """Return the waveforms of ``results``, or raise for an unreadable entry."""
    waveforms = []
    for result in results:
        if result.waveform is None:
            raise ValueError(
                f"File {source} entry {result.index} cannot be read: {result.error}"
            )
        waveforms.append(result.waveform)
    return waveforms


def _checked_type(as_type: object) -> type[Model] | None:
    if as_type is None:
        return None
    if isinstance(as_type, type) and issubclass(as_type, ADAPTER.accepted_types):
        return typing.cast("type[Model]", as_type)
    raise TypeError(
        "as_type must be Waveform, MultiSegmentWaveform, MultiChannelWaveform or a "
        f"subclass of one of them, got {as_type!r}"
    )


class _Archive(typing.NamedTuple):
    """What an npz file holds: its entries and, if asked for, the collection members."""

    entries: list[dict[str, typing.Any]]
    layout: str | None = None
    """The text of the member ``layout``, or None if the file has none."""
    meta: dict[str, typing.Any] | None = None
    """The metadata of ``file_meta``; None unless ``layout`` is a known value."""


def _read_objects(
    source: Source, allow_pickle: bool, *, with_samples: bool
) -> _Archive:
    """Return the entries of the file and close the archive, also after an error.

    ``file_meta`` is read only for a known ``layout``.
    """
    content = np.load(file=source, allow_pickle=allow_pickle)
    if not isinstance(content, np.lib.npyio.NpzFile):
        raise ValueError(f"File {source} is not an npz archive.")
    layout = meta = None
    with content:
        if "format" in content:
            entries = _read_entries(content, source, with_samples)
            layout = _layout_of(content, source)
            if layout in LAYOUTS:
                meta = _file_meta_of(content, source)
        else:
            entries = _read_legacy_entries(content, source, allow_pickle)
    if entries is None or len(entries) == 0:
        raise ValueError(f"File {source} is not compliant to data schema.")
    return _Archive(list(entries), layout, meta)


def _has_member(content: typing.Any, key: str, source: Source) -> bool:
    """Return True if the archive holds the array member ``key`` (``<key>.npy``).

    ``NpzFile`` also finds a zip member that is named ``key`` without the suffix and
    prefers it to the array. Such a member is not an array: it raises ``ValueError``.
    The members ``layout`` and ``file_meta`` are always read from ``<key>.npy``, so the
    member that the size check looks at is the member that is read.
    """
    if f"{key}.npy" in content.zip.namelist():
        return True
    if key in content:
        raise ValueError(f"File {source} holds a member {key!r} that is not an array.")
    return False


def _layout_of(content: typing.Any, source: Source) -> str | None:
    """Return the text of the member ``layout``, or None if the file has none.

    A member that is not one short text value (an array, a number, a long text) gives
    a description of it that is not a known layout, and is not read. That keeps the
    memory for a damaged or hostile member small.
    """
    if not _has_member(content, LAYOUT_KEY, source):
        return None
    shape, dtype = _array_header(content, LAYOUT_KEY)
    if shape != () or dtype.kind != "U" or dtype.itemsize > _MAX_LAYOUT_ITEMSIZE:
        return f"<array of shape {shape} and dtype {dtype}>"
    return str(_read_member(content, LAYOUT_KEY))


def _file_meta_of(content: typing.Any, source: Source) -> dict[str, typing.Any] | None:
    """Return the file metadata of a collection, or None if the file has none."""
    if not _has_member(content, FILE_META_KEY, source):
        return None
    try:
        _check_file_meta_header(content)
        return meta_json.loads(str(_read_member(content, FILE_META_KEY)))
    except ValueError as exc:
        raise ValueError(
            f"File {source} holds {FILE_META_KEY} that cannot be read: {exc}"
        ) from exc


def _check_file_meta_header(content: typing.Any) -> None:
    """Raise ``ValueError`` unless ``file_meta`` is one text value of a bounded size.

    Only the header is read. A forged shape or dtype would otherwise make numpy
    allocate what the header claims before it finds that the data is not there. An
    object array passes: reading it raises the error about pickle.
    """
    shape, dtype = _array_header(content, FILE_META_KEY)
    if dtype.hasobject:
        return
    if shape != () or dtype.kind != "U" or dtype.itemsize > _MAX_FILE_META_ITEMSIZE:
        raise ValueError(
            f"it is not one text value of at most {_MAX_FILE_META_ITEMSIZE // 4} "
            f"characters (shape {shape}, dtype {dtype})"
        )


def _read_member(content: typing.Any, key: str) -> np.ndarray:
    """Read the array ``<key>.npy``, never unpickling."""
    with content.zip.open(f"{key}.npy") as handle:
        return np.lib.format.read_array(handle, allow_pickle=False)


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
    """Return an array of an entry, or a stand-in of its shape and dtype.

    Only the header of the array is read for the stand-in: a read-only view of one
    value that has the shape and the dtype of the stored array.
    """
    key = f"{name}_{index}"
    if with_samples:
        values = content[key]
        shape, dtype = values.shape, values.dtype
    else:
        shape, dtype = _array_header(content, key)
        values = np.broadcast_to(np.empty((), dtype), shape)
    if name == "iq" and dtype.kind != "c":
        raise ValueError(
            f"File {source} entry {index} holds iq values of dtype {dtype}, "
            "not complex values."
        )
    return values


def _array_header(content: typing.Any, key: str) -> tuple[tuple[int, ...], np.dtype]:
    """Return the shape and the dtype of a stored array without reading its data."""
    with content.zip.open(f"{key}.npy") as handle:
        version = np.lib.format.read_magic(handle)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(handle)
            return shape, dtype
        if version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(handle)
            return shape, dtype
    with content.zip.open(f"{key}.npy") as handle:  # a newer header version: read it
        values = np.lib.format.read_array(handle, allow_pickle=content.allow_pickle)
    return values.shape, values.dtype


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


def _entry(
    index: int,
    obj: dict[str, typing.Any],
    source: Source,
    dtype: np.dtype | None,
    offset: int,
    count: int | None,
    with_samples: bool,
    log: bool,
) -> EntryResult:
    """Return the ``Waveform`` of one entry, or the reason it cannot be read."""
    found = _entry_samples(obj, with_samples)
    if isinstance(found, tuple):
        reason, text = found
        warning = None
        if reason is not SkipReason.NOT_NUMBERS:  # the legacy loader raises there
            warning = f"Skipping index {index} of file {source} content because {text}."
            if log:
                LOGGER.warning(warning)
        return EntryResult(index, None, text, None, warning, reason)
    kept = _window(_stored_samples(found, dtype), offset, count, index, source)
    meta = dict(obj.get("meta", {}))
    stored = StoredEntry(kept, copy.deepcopy(meta))
    clock = meta["clock"] if "clock" in meta else DefaultClock(DEFAULT_CLOCK_HZ)
    try:
        iq = np.asarray(kept)
        if iq.dtype.kind != "c":
            iq = iq.astype(_widen(iq.dtype))
        # The clock is the field of the waveform, not a key of its metadata.
        part_meta = {key: value for key, value in meta.items() if key != "clock"}
        waveform = Waveform(iq, clock, typing.cast(WaveformMeta, part_meta))
    except (TypeError, ValueError) as exc:
        return EntryResult(index, None, str(exc), stored)
    return EntryResult(index, waveform, None, stored)


def _entry_samples(
    obj: dict[str, typing.Any], with_samples: bool
) -> np.ndarray | tuple[SkipReason, str]:
    """Return the samples of one entry, or ``(code, text)`` if it has none.

    The checks run in the order of the legacy loader, so an entry with several
    problems gets the reason that the legacy loader meets first.
    """
    if obj.get("iq") is not None:
        return obj["iq"]
    i_values = obj.get("i")
    q_values = obj.get("q")
    if i_values is None:
        return SkipReason.NO_I_VALUES, "no i values are in it"
    if q_values is None:
        q_values = np.zeros_like(i_values) if with_samples else i_values
    if len(i_values) != len(q_values):
        return (
            SkipReason.LENGTH_MISMATCH,
            "i value and q value lengths are not identical",
        )
    for name, values in (("i", i_values), ("q", q_values)):
        if values.dtype.kind not in "biufc":
            return (
                SkipReason.NOT_NUMBERS,
                f"{name} values have dtype {values.dtype}, not numbers",
            )
    return _combine(i_values, q_values, with_samples)


def _combine(
    i_values: np.ndarray, q_values: np.ndarray, with_samples: bool
) -> np.ndarray:
    """Join split i and q values into complex samples at their stored precision.

    Without samples, a read-only stand-in of the same shape and dtype is returned.
    """
    out_type = np.result_type(i_values.dtype, q_values.dtype, np.complex64)
    if not with_samples:
        return np.broadcast_to(np.empty((), out_type), i_values.shape)
    out = np.empty(i_values.shape, dtype=out_type)
    out.real = i_values
    out.imag = q_values
    return out


def _stored_samples(samples: np.ndarray, dtype: np.dtype | None) -> np.ndarray:
    """Return the samples as the legacy loader keeps them.

    Without a ``dtype`` they stay as stored, so the samples of a pickled file may be
    real. A ``dtype`` casts them: a complex one as it is, a real one to the complex
    type of at least complex64 that holds it.
    """
    if dtype is None:
        return samples
    return samples.astype(_widen(dtype))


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


def _build(
    parts: list[Waveform],
    as_type: type[Model] | None,
    source: Source,
    layout: str | None,
    file_meta: dict[str, typing.Any] | None,
) -> Model:
    """Return the object of the wanted type that holds ``parts``.

    Args:
        parts: The entries of the file.
        as_type: The type that the caller asked for, or None.
        source: The file, for messages.
        layout: The text of ``layout``, or None for a file without one. A value that
            is not known acts like None.
        file_meta: The metadata of the collection, or None if the file has no known
            ``layout``.
    """
    if as_type is None:
        as_type = _default_type(len(parts), layout)
    if not issubclass(as_type, Waveform):
        return as_type.join(parts, typing.cast("FileMeta | None", file_meta))
    if len(parts) != 1:
        raise ValueError(
            f"File {source} holds {len(parts)} entries, but {as_type.__name__} "
            "holds exactly one"
        )
    part = parts[0]
    if file_meta:
        # The clock of the entry is its field; a ``clock`` key of the file is not
        # copied into the metadata of the waveform.
        shared = {key: value for key, value in file_meta.items() if key != "clock"}
        part = Waveform(part.iq, part.clock, _merge_meta(shared, part.meta))
    if as_type is Waveform:
        return part
    return as_type(part.iq, part.clock, part.meta)


def _default_type(count: int, layout: str | None) -> type[Model]:
    """Return the type of a file when the caller names none."""
    if layout == LAYOUT_CHANNELS:
        return MultiChannelWaveform
    if layout == LAYOUT_SEGMENTS or count != 1:
        return MultiSegmentWaveform
    return Waveform


def _stored_meta(part: Waveform) -> dict[str, typing.Any]:
    """Return the metadata to store for ``part``: its own keys, and its clock."""
    meta = dict(part.meta)
    if "clock" in meta or not isinstance(part.clock, DefaultClock):
        meta["clock"] = part.clock
    return meta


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


def check_load_options(
    *,
    dtype: npt.DTypeLike | None = None,
    offset: object = None,
    count: object = None,
    **_ignored: typing.Any,
) -> None:
    """Raise for a bad value of the load options, before the file is opened."""
    checked_window(offset, count)
    checked_dtype(dtype)


ADAPTER = FormatAdapter(
    name="npz",
    accepted_types=(Waveform, MultiSegmentWaveform, MultiChannelWaveform),
    decode=decode,
    encode=encode,
    read_meta=read_meta,
    check_load=check_load_options,
)
