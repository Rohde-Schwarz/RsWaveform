"""The wv adapter of the typed model.

``decode`` reads a wv file into a ``Waveform`` (one segment) or a
``MultiSegmentWaveform``. ``encode`` writes either of them. ``read_meta`` reads the
metadata alone. ``ADAPTER`` bundles the three for the format registry.

The adapter is the only place that decodes and encodes wv files. The parser and the
payload decoder are in ``_decode``, the tag writers and the payload quantizer in
``_encode``; both are helpers of this module. The legacy classes ``wv.Load`` and
``wv.Save`` are thin wrappers: they call the functions at the end of this module
(``load_parent``, ``load_window_parent``, ``load_meta_parent`` and ``save_parent``) and
pass themselves along, as ``loader`` or ``saver``. The helpers call every protected
method (``_parse``, ``_extract_meta``, ``_write_marker`` and so on) through that
object, so an override in a subclass takes effect as it always did. A file decodes to
the same samples and encodes to the same bytes as it did with the old code of the
classes, for every option. The payload codec lookup (``get_codec``) is in the helpers:
the adapter never looks a codec up itself and never caches one.

The hooks ``extract_iq``, ``extract_iq_chunks`` and ``prepare_data`` replace the
payload decode and encode, as an override of ``Load._extract_iq``,
``Load._extract_iq_chunks`` or ``Save._prepare_data`` does in a subclass. The adapter
puts a hook on a throw-away subclass, so the legacy contract of the hooks holds
unchanged:

- ``extract_iq(tags)`` is called with the tag dictionary, and with ``dtype=`` only when
  the dtype is not ``complex64``. A hook that replaces the stock one skips the codec,
  so it must decrypt an encrypted payload itself. It must return a one-dimensional
  numpy array of complex numbers. The legacy ``Load`` took any return value; here
  ``Waveform`` rejects a result that is not such an array (``TypeError`` for a list or
  a real array, ``ValueError`` for an array that is not one-dimensional).
- ``extract_iq_chunks(tags, count, 0)`` replaces the decoder of a window of samples
  (a ``count`` is given). It is the 0.5.x hook ``Load._extract_iq_chunks`` and wins
  over ``extract_iq`` for a window. It gets the window as ``tags["waveform"]``.
- ``prepare_data(data, scale)`` is called with a legacy ``Storage`` that holds the
  samples and the metadata, and with ``rounding=`` only when it is not
  ``"half_away"``. A hook that does not take ``rounding`` or ``**kwargs`` makes a
  call with another rounding mode raise ``TypeError``. A hook that replaces the stock
  one skips the codec, so it must encrypt the payload itself. The storage shares
  the samples (``data.data`` is the ``iq`` array of the waveform) and the nested
  metadata values with the waveform, so a hook that changes them in place changes the
  waveform. The metadata mapping itself is a copy: a key that the hook adds or removes
  does not reach the waveform.

The legacy entry points keep the legacy behavior where the model is stricter: a clock
that is zero, negative, NaN or infinite loads (``Waveform`` itself needs a valid
clock, so ``decode`` raises ``WvParseError``), a hook may return any array, and the
window of ``load_window_parent`` takes its values as given (a negative value is a
``ValueError`` that names ``samples``, a float offset is not rejected up front). The
metadata of a legacy load is the ``Meta`` that the reader built, so its key order and
its pickle bytes are the ones of the old loader. Saving goes straight from the
legacy storages to the encoder: the legacy metadata reaches the payload codec and the
hooks as it is, without the renames of the typed mapping.

The module is private. ``RsWaveform.load`` and ``RsWaveform.save`` call it, and so do
the legacy ``Load`` and ``Save``.
"""

from __future__ import annotations

import typing
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .._legacy_view import legacy_view
from .._registry import FormatAdapter
from .._window import checked_complex_dtype, checked_window
from ..errors import WvParseError
from ..formats.int16_iq import gain_level_shift_db, resolve_wv_scale
from ..legacy import ParentStorage, Storage
from ..model._equality import _same_value
from ..model.meta_mapping import meta_from_legacy
from ..model.meta_types import WvMeta
from ..model.multi import MultiSegmentWaveform
from ..model.waveform import Waveform, _check_clock
from ._decode import read_meta_parent, read_parent, read_window_parent
from ._validate import logical_stacklevel, transparent

if typing.TYPE_CHECKING:
    from .load import Load
    from .save import Save

__all__ = [
    "ADAPTER",
    "decode",
    "encode",
    "load_meta_parent",
    "load_parent",
    "load_window_parent",
    "read_meta",
    "save_parent",
]

# The keys that belong to one segment. Every other key of a multi-segment file is read
# from a tag of the whole file and lives on the container.
_SEGMENT_KEYS = frozenset({"clock", "comment", "rms", "peak"})


def decode(
    source: str | typing.IO | Path,
    *,
    dtype: type | str | np.dtype = np.complex64,
    strict: bool = False,
    offset: int | None = None,
    count: int | None = None,
    extract_iq: Callable[..., np.ndarray] | None = None,
    extract_iq_chunks: Callable[..., np.ndarray] | None = None,
    as_type: type[MultiSegmentWaveform] | None = None,
    _loader: Load | None = None,
) -> Waveform | MultiSegmentWaveform:
    """Read a wv file into the model.

    A file with one segment gives a ``Waveform``. A file with several segments gives a
    ``MultiSegmentWaveform``. With ``as_type`` a file with one segment gives a
    collection of that class too, and its metadata is split as in a file with several
    segments (see below). The samples are the ones ``wv.Load`` returns. The
    metadata is the legacy metadata under the typed keys, with these differences:

    - The clock is ``Waveform.clock`` and is not in ``meta``. A file without a CLOCK
      tag gives the ``DefaultClock`` of the legacy defaults.
    - ``marker_mode_1`` to ``marker_mode_4`` are the ``marker_mode`` dict.
    - In a collection the keys of the whole file (``type``, ``copyright``, ``date``,
      ``samples`` and so on) are in the ``meta`` of the collection. A segment holds
      only ``comment``, ``rms`` and ``peak`` (the clock is its field); ``split()``
      merges the file keys back into each part. A file with one segment read with
      ``as_type`` splits the same way, so it looks like a file with several segments.

    Args:
        source: A path or a binary stream.
        dtype: ``complex64`` (default) or ``complex128``.
        strict: Raise ``WvParseError`` on a deviation from the file specification
            instead of a ``WvSpecWarning``.
        offset: Number of samples to skip. ``None`` means 0.
        count: Number of samples to read. ``None`` means all samples after ``offset``.
            Both are integers that are not negative; a ``bool`` or a float is
            rejected (``Load.load_in_chunks`` accepted ``True`` and a float offset).
            With a ``count`` the window is clamped to the file as in
            ``Load.load_in_chunks``: a ``count`` larger than the file gives the whole
            file, and a window that reaches past the end moves back to the last
            ``count`` samples. A window with a ``count`` is decoded as ``complex64``
            only, for a file with one segment that is not encrypted, and its
            metadata is the one the chunk reader gives. With an ``offset`` alone the
            whole file is decoded and the first ``offset`` samples are cut, so the
            result is ``decode(source).iq[offset:]`` with the metadata of the full
            decode (``samples`` is the count of the file). That works for any
            ``dtype`` and for an encrypted file; a multi-segment file raises
            ``ValueError``. An offset past the end gives no samples.
        extract_iq: A replacement for ``Load._extract_iq``; see the module docstring.
            ``None`` uses the stock decoder and the payload codec.
        extract_iq_chunks: A replacement for ``Load._extract_iq_chunks``, used for a
            window with a ``count``; see the module docstring. ``None`` uses the
            stock decoder. It has no effect without a ``count``.
        as_type: ``MultiSegmentWaveform`` or a subclass of it, to get a collection
            also for a file with one segment. ``None`` gives a ``Waveform`` for one
            segment.
        _loader: Internal. A ``Load`` object whose protected helpers do the work;
            ``extract_iq`` and ``extract_iq_chunks`` cannot be combined with it.

    Returns:
        The decoded ``Waveform`` or ``MultiSegmentWaveform``. With ``as_type``, an
        instance of that class.

    Raises:
        WvParseError: If the parser finds a structural fault (a missing mandatory tag,
            a size that does not match the payload, a malformed tag list and so on),
            or if the clock is not a finite number above zero. ``strict`` adds the
            specification deviations. A value that does not parse as the legacy
            ``Load`` expects it, such as a non-numeric MARKER LIST entry, a bad DATE
            or bytes that are not text in a tag, raises the ``ValueError`` of that
            conversion (``UnicodeDecodeError`` is one) as ``Load`` does.
        TypeError: If ``offset`` or ``count`` is not an integer or None, if
            ``as_type`` is not ``MultiSegmentWaveform`` or a subclass, or if an
            ``extract_iq`` hook returns a result that is not a complex numpy array.
        ValueError: If ``offset`` or ``count`` is negative, if a window with a
            ``count`` is asked for with another dtype, if a window is asked for in a
            multi-segment file, or if an ``extract_iq`` hook returns an array that is
            not one-dimensional.
        EncryptionNotSupportedError: If a window with a ``count`` is asked for in an
            encrypted file.
        CodecNotFoundError: If the payload is encrypted and no codec serves it.
    """
    collection = _checked_collection(as_type)
    offset, count = checked_window(offset, count)
    loader = _loader_of(_loader, extract_iq, extract_iq_chunks)
    if count is None:
        # "To the end" reads the whole file and cuts the samples here. The window
        # reader needs a count, moves a window back into the file and leaves
        # metadata out.
        parent = read_parent(loader, source, strict=strict, dtype=dtype)
        if offset:
            _cut_samples(parent, offset)
    elif np.dtype(dtype) != np.dtype(np.complex64):
        raise ValueError("a window of samples is decoded as complex64 only")
    else:
        parent = read_window_parent(loader, source, count, offset, strict=strict)
    return _model_of(parent, lenient=False, collection=collection)


def _checked_collection(
    as_type: object,
) -> type[MultiSegmentWaveform] | None:
    """Return ``as_type`` if it is None or a segment collection, else raise."""
    if as_type is None:
        return None
    if isinstance(as_type, type) and issubclass(as_type, MultiSegmentWaveform):
        return as_type
    raise TypeError(
        f"as_type must be MultiSegmentWaveform or a subclass of it, got {as_type!r}"
    )


def _model_of(
    parent: ParentStorage,
    *,
    lenient: bool,
    collection: type[MultiSegmentWaveform] | None = None,
) -> Waveform | MultiSegmentWaveform:
    """Return the model object of the storages that the reader produced.

    With ``lenient`` the clock and the samples are not checked, so the result holds
    what the legacy loader returned for a clock of zero, a negative or an infinite
    clock, or a hook that returns something other than a complex array. It is meant
    for the legacy view only. With ``collection`` a file with one segment gives a
    collection of that class, with the metadata split as for several segments.
    """
    fmt = "wv" if len(parent.storages) == 1 else "wvs"
    metas = [_typed_meta(storage, fmt) for storage in parent.storages]
    clocks = [meta.pop("clock") for meta in metas]
    build = _unchecked_waveform if lenient else Waveform
    if not lenient:
        for index, clock in enumerate(clocks):
            _require_valid_clock(
                clock, None if fmt == "wv" and collection is None else index
            )
    if fmt == "wv" and collection is None:
        return build(parent.storages[0].data, clocks[0], metas[0])  # ty: ignore[invalid-argument-type]
    file_meta, part_metas = _file_and_part_meta(metas)
    parts = [
        build(storage.data, clock, part_meta)  # ty: ignore[invalid-argument-type]
        for storage, clock, part_meta in zip(
            parent.storages, clocks, part_metas, strict=True
        )
    ]
    return (collection or MultiSegmentWaveform).join(parts, file_meta)  # ty: ignore[invalid-argument-type]


def _unchecked_waveform(
    iq: typing.Any, clock: typing.Any, meta: dict[str, typing.Any]
) -> Waveform:
    """Return a ``Waveform`` that holds the values as given, without the checks."""
    waveform = Waveform.__new__(Waveform)
    waveform.iq = iq
    waveform.clock = clock
    waveform.meta = meta  # ty: ignore[invalid-assignment]
    return waveform


def encode(
    target: str | typing.IO | Path,
    waveform: Waveform | MultiSegmentWaveform,
    *,
    scale: float | None = None,
    gain: float | None = None,
    rounding: str = "half_away",
    prepare_data: Callable[..., typing.Any] | None = None,
    _saver: Save | None = None,
) -> None:
    """Write a ``Waveform`` or a ``MultiSegmentWaveform`` as a wv file.

    The bytes are the ones ``wv.Save`` writes for the same samples and metadata. A
    ``MultiSegmentWaveform`` with one part is written as a file with one segment, as
    ``wv.Save`` does for one storage. The file metadata of a collection applies to
    every segment, and a key the segment holds wins. The typed keys ``rms``, ``peak``
    and ``marker_mode`` are written as their legacy spelling does. ``encode`` does not
    change the waveform. A ``prepare_data`` hook shares the samples and the nested
    metadata values with it (see the module docstring), so only a hook that changes
    those in place can.

    A clock that is the ``DefaultClock`` of the legacy defaults is written as 1 GHz
    with a ``UserWarning``, as ``wv.Save`` does. Samples beyond full scale are written
    as the limit of the int16 range; the save emits one
    :class:`~RsWaveform.errors.ClippingWarning` that points at the caller of
    ``encode``, as ``wv.Save.save`` does.

    Args:
        target: A path or a binary stream. A failing save leaves no partial file.
        waveform: What to write.
        scale: Deprecated code of full scale, as in ``Save.save``; it emits a
            ``DeprecationWarning`` and cannot be combined with ``gain``.
        gain: Factor in (0, 1] that the samples are multiplied by before they map to
            codes at the fixed full scale of 32767. ``None`` means 1.0.
        rounding: ``half_away`` (default), ``half_up`` or ``half_even``.
        prepare_data: A replacement for ``Save._prepare_data``; see the module
            docstring. ``None`` uses the stock encoder and the payload codec.
        _saver: Internal. A ``Save`` object whose protected helpers do the work;
            ``prepare_data`` cannot be combined with it.

    Raises:
        TypeError: If ``waveform`` is not a ``Waveform`` or ``MultiSegmentWaveform``
            (the message names the accepted types), or if ``rounding`` is not
            ``half_away`` and the hook accepts no ``rounding``.
        ValueError: If ``gain`` is outside (0, 1], if ``scale`` and ``gain`` are both
            given, if ``rounding`` is unknown, if the samples are not finite, or if
            the metadata does not map to the legacy keys.
        CodecNotFoundError: If the metadata asks for encryption and no codec serves
            the tag.
    """
    ADAPTER.check_accepts(waveform)
    saver = _saver_of(_saver, prepare_data)
    save_parent(
        target,
        legacy_view(waveform),
        scale=scale,
        gain=gain,
        rounding=rounding,
        saver=saver,
    )


def read_meta(source: str | typing.IO | Path, *, _loader: Load | None = None) -> WvMeta:
    """Read the metadata of a wv file without decoding the samples.

    The result is the metadata of the first segment as ``Load.load_meta`` reads it,
    under the typed keys of ``decode``. Unlike the metadata of a decoded ``Waveform``
    it holds the ``clock``, because no waveform carries it.

    Args:
        source: A path or a binary stream.
        _loader: Internal. A ``Load`` object whose protected helpers do the work.

    Raises:
        WvParseError: If the parser finds a structural fault in the header.
        ValueError: If a header value does not convert, as in ``decode``.
    """
    parent = read_meta_parent(_loader_of(_loader, None, None), source)
    return typing.cast(WvMeta, _typed_meta(parent.storages[0], "wv"))


def _loader_of(
    loader: Load | None,
    extract_iq: Callable[..., typing.Any] | None,
    extract_iq_chunks: Callable[..., typing.Any] | None,
) -> Load:
    """Return ``loader``, or a ``Load`` that has the hooks as its own methods."""
    from .load import Load

    if loader is None:
        return _hooked(
            Load, {"_extract_iq": extract_iq, "_extract_iq_chunks": extract_iq_chunks}
        )()
    if extract_iq is not None or extract_iq_chunks is not None:
        raise TypeError("pass a loader or hooks, not both")
    return loader


def _saver_of(
    saver: Save | None, prepare_data: Callable[..., typing.Any] | None
) -> Save:
    """Return ``saver``, or a ``Save`` that has the hook as its own method."""
    from .save import Save

    if saver is None:
        return _hooked(Save, {"_prepare_data": prepare_data})()
    if prepare_data is not None:
        raise TypeError("pass a saver or a hook, not both")
    return saver


def _hooked(base: type, hooks: dict[str, Callable[..., typing.Any] | None]) -> type:
    """Return ``base``, or a subclass of it that has the given hooks as methods.

    A hook is stored as a staticmethod, the form of the legacy hooks, so the base
    class sees an override and skips the codec. A hook that is the stock function
    itself is no override.
    """
    given = {name: staticmethod(hook) for name, hook in hooks.items() if hook}
    if not given:
        return base
    return type(f"_Hooked{base.__name__}", (base,), given)


def _cut_samples(parent: ParentStorage, offset: int) -> None:
    """Drop the first ``offset`` samples of the only segment of ``parent``."""
    if len(parent.storages) != 1:
        raise ValueError(
            "a window of samples is not available for a multi segment file"
        )
    storage = parent.storages[0]
    storage.data = storage.data[offset:]


def _typed_meta(
    storage: Storage, fmt: typing.Literal["wv", "wvs"]
) -> dict[str, typing.Any]:
    """Return a new typed metadata dict of a legacy storage."""
    return dict(meta_from_legacy(storage.meta, fmt))


def _require_valid_clock(clock: typing.Any, segment: int | None) -> None:
    """Raise ``WvParseError`` if a clock read from the file is not a valid clock."""
    try:
        _check_clock(clock)
    except ValueError as exc:
        where = "" if segment is None else f"segment {segment}: "
        raise WvParseError(f"{where}invalid CLOCK in the file: {exc}") from exc


def _file_and_part_meta(
    metas: list[dict[str, typing.Any]],
) -> tuple[dict[str, typing.Any], list[dict[str, typing.Any]]]:
    """Split the metadata of the segments into the file keys and the part keys.

    A key moves to the file metadata when it is not a segment key (``clock``,
    ``comment``, ``rms`` or ``peak``) and every segment holds an equal value for it.
    Everything else stays on its part, so merging the file keys back into a part gives
    the metadata the segment had.
    """
    first = metas[0]
    file_meta = {
        key: value
        for key, value in first.items()
        if key not in _SEGMENT_KEYS
        and all(key in other and _same_value(value, other[key]) for other in metas[1:])
    }
    parts = [
        {key: value for key, value in meta.items() if key not in file_meta}
        for meta in metas
    ]
    return file_meta, parts


@transparent
def load_parent(
    source: str | typing.IO | Path,
    *,
    strict: bool = False,
    dtype: type | str | np.dtype = np.complex64,
    loader: Load | None = None,
) -> ParentStorage:
    """Read a wv file for ``Load.load``: the legacy ``ParentStorage`` of the model.

    The file is decoded to the model and wrapped by ``legacy_view``, so the samples
    of each storage are the ``iq`` array of the segment, without a copy. The
    metadata is the legacy ``Meta`` that the reader built, with its default keys. A
    clock that the model would refuse loads as it did before, and the ``_extract_iq``
    hook may return any array.

    Args:
        source: A path or a binary stream.
        strict: Raise ``WvParseError`` on a deviation from the file specification.
        dtype: ``complex64`` (default) or ``complex128``.
        loader: The ``Load`` object whose protected helpers do the work; ``None``
            means a stock ``Load``.
    """
    parent = read_parent(
        _loader_of(loader, None, None), source, strict=strict, dtype=dtype
    )
    return _legacy_parent(parent)


@transparent
def load_window_parent(
    source: str | typing.IO | Path,
    samples: int,
    offset: int,
    *,
    strict: bool = False,
    loader: Load | None = None,
) -> ParentStorage:
    """Read a window of samples for ``Load.load_in_chunks``.

    The values of ``samples`` and ``offset`` are used as given; the shared window
    rule of ``decode`` does not apply. A negative value is a ``ValueError`` that
    names ``samples`` and ``offset``. The result is built as in ``load_parent``.

    Args:
        source: A path or a binary stream.
        samples: Number of samples to read.
        offset: Index of the first sample to read.
        strict: Raise ``WvParseError`` on a deviation from the file specification.
        loader: The ``Load`` object whose protected helpers do the work; ``None``
            means a stock ``Load``.
    """
    parent = read_window_parent(
        _loader_of(loader, None, None), source, samples, offset, strict=strict
    )
    return _legacy_parent(parent)


@transparent
def load_meta_parent(
    source: str | typing.IO | Path, *, loader: Load | None = None
) -> ParentStorage:
    """Read the metadata of a wv file for ``Load.load_meta``.

    The result is a ``ParentStorage`` with one storage that has no samples.
    """
    return read_meta_parent(_loader_of(loader, None, None), source)


@transparent
def save_parent(
    target: str | typing.IO | Path,
    parent: ParentStorage,
    *,
    scale: float | None = None,
    gain: float | None = None,
    rounding: str = "half_away",
    saver: Save | None = None,
) -> None:
    """Write legacy storages as a wv file; the entry point of ``Save.save``.

    One storage gives a file with one segment, several give a multi-segment file.
    The storages go to the encoder as they are, so the payload codec and the hooks
    see the legacy metadata that the caller built.

    Args:
        target: A path or a binary stream. A failing save leaves no partial file.
        parent: The storages to write.
        scale: Deprecated code of full scale, as in ``Save.save``.
        gain: Factor in (0, 1], as in ``Save.save``.
        rounding: ``half_away`` (default), ``half_up`` or ``half_even``.
        saver: The ``Save`` object whose protected helpers do the work; ``None``
            means a stock ``Save``.

    Raises:
        ValueError: If ``gain`` is outside (0, 1] or ``scale`` and ``gain`` are both
            given.
    """
    saver = _saver_of(saver, None)
    code = resolve_wv_scale(scale, gain, stacklevel=logical_stacklevel(3, skip=1))
    shift = gain_level_shift_db(gain)
    if parent.number_of_storages() == 1:
        saver._write(target, parent, code, rounding, shift)
    else:
        saver._write_mwv(target, parent, code, rounding, shift)


def _legacy_parent(parent: ParentStorage) -> ParentStorage:
    """Return the legacy view of the model of ``parent``.

    The samples of each storage are the ``iq`` array of the model, without a copy. The
    metadata stays the ``Meta`` object that the reader built for the storage. A rebuilt
    ``Meta`` would hold the same values, but not in the same order, and the order shows
    in ``list(meta)``, ``repr``, pickles, the meta that a payload codec receives and
    the files that a conversion writes. The reader's ``Meta`` also keeps the values of
    the segments apart, which the model shares for the keys of the whole file.
    """
    view = legacy_view(_model_of(parent, lenient=True), filename=parent.filename)
    for storage, original in zip(view.storages, parent.storages, strict=True):
        storage.meta = original.meta
    return view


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
    if count is not None and np.dtype(dtype) != np.dtype(np.complex64):
        raise ValueError("a window of samples is decoded as complex64 only")


ADAPTER = FormatAdapter(
    name="wv",
    accepted_types=(Waveform, MultiSegmentWaveform),
    decode=decode,
    encode=encode,
    read_meta=read_meta,
    internal_options=frozenset({"extract_iq", "extract_iq_chunks", "prepare_data"}),
    check_load=check_load_options,
)
