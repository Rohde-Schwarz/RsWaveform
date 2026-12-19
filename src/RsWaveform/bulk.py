"""Bulk read and write of waveform files on one shared worker core.

The format of each file comes from its suffix, as in :func:`RsWaveform.convert`,
or from the ``target_format`` argument. The savers come from the same registry.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import os
import typing
import warnings
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np

from .errors import ReadManyError, WriteManyError
from .formats.int16_iq import gain_level_shift_db, resolve_wv_scale
from .iqw.save import check_single_segment
from .legacy.parent_storage import ParentStorage
from .legacy.save_interface import warn_gain_and_scale_ignored, warn_gain_ignored
from .legacy.storage import Storage
from .model.multi import MultiChannelWaveform, MultiSegmentWaveform
from .model.waveform import Waveform
from .utility.file_handling import StagedBatch
from .utility.samples import require_one_dimensional
from .utility.save_notices import SaveNotices, deferred_notices
from .utility.stacklevel import logical_stacklevel

if typing.TYPE_CHECKING:
    from .legacy import RsWaveform

Job = typing.TypeVar("Job")
Failure = tuple[int, Exception]

_MODEL_TYPES = (Waveform, MultiSegmentWaveform, MultiChannelWaveform)
ModelObject: typing.TypeAlias = Waveform | MultiSegmentWaveform | MultiChannelWaveform
"""What a file can hold: one of the three model types."""
_Model = typing.TypeVar("_Model", bound=ModelObject)


class _LegacyResult:
    """The default of ``read_many(as_type=)``: keep the 0.6 return type."""

    def __repr__(self) -> str:
        return "<legacy result>"


_LEGACY_RESULT = _LegacyResult()

# The start of the message of the deprecated wv ``scale`` warning, see
# ``resolve_wv_scale``; a test pins that a call emits it once.
_SCALE_WARNING = "the scale argument is deprecated"

# The formats whose save can warn: wv about clipping, iqw about the lost clock
# and iq.tar about values stored as 0 (the last only for a division by more
# than 1 without ``scale``, see ``_divides_iqtar``).
_WARNING_FORMATS = frozenset({"wv", "iqw"})


class _WaveformItemData(typing.TypedDict):
    """The key every :class:`WaveformItem` holds."""

    data: np.ndarray


class WaveformItem(_WaveformItemData, total=False):
    """One segment to write: its samples and, optionally, its meta data.

    Attributes:
        data: The complex or real samples, a numpy array. They become one segment.
        meta: Meta data of the segment, for example ``{"clock": 1e6}``. Values must
            be storable by the saver of the target format (JSON-like for npz).
            Without a ``date`` entry the segment gets the start time of the call.
    """

    meta: typing.Mapping[str, typing.Any]


WriteItem = typing.Union[
    WaveformItem,
    "RsWaveform",
    ParentStorage,
    Waveform,
    MultiSegmentWaveform,
    MultiChannelWaveform,
]
"""A :class:`WaveformItem`, a waveform instance (RsWaveform or ParentStorage) or a
model object (``Waveform``, ``MultiSegmentWaveform`` or ``MultiChannelWaveform``)."""

WriteItems = (
    typing.Iterable[tuple[str | Path, WriteItem]]
    | typing.Mapping[str | Path, WriteItem]
)
"""Pairs of ``(path, item)``, or a mapping from path to item."""


def write_many(
    items: WriteItems,
    *,
    workers: int = 1,
    target_format: str | None = None,
    scale: float | None = None,
    gain: float | None = None,
    rounding: str = "half_away",
) -> list[Path]:
    """Write waveforms to files, one file per target, in any format.

    Each item is either a :class:`WaveformItem` (one segment with its meta data),
    a waveform instance: an :class:`RsWaveform` (also ``Iqw`` and ``IqTar``) or a
    :class:`ParentStorage`, or a model object: a :class:`~RsWaveform.Waveform`, a
    :class:`~RsWaveform.MultiSegmentWaveform` or a
    :class:`~RsWaveform.MultiChannelWaveform`. The kinds can be mixed in one call.
    An instance is saved as it is, with all of its segments, channels and meta data;
    a ``DATE`` tag it holds is kept. A :class:`WaveformItem` without a ``date`` gets
    the start time of the call, so all such files of one call share one DATE tag.

    A model object is encoded by the encoder that :func:`RsWaveform.save` uses, so a
    file has the bytes that a single ``save`` of the object writes. Its warnings (a
    clipped wv file, a clock that iqw drops, finite nonzero values that an iq.tar
    save stores as 0) are held and emitted once for the call,
    as for the other items. The start time of the call is not added to it: wv and
    iq.tar write the time of the save when the object holds no ``date``, as ``save``
    does, so each such file gets its own time.

    npz files differ by kind of item. A legacy item (a :class:`WaveformItem`, an
    :class:`RsWaveform` or a :class:`ParentStorage`) is written by the legacy saver as
    plain entries, byte for byte as before, with no ``layout`` and no ``file_meta``
    member. A model object is written by the typed ``save``: a
    ``MultiSegmentWaveform`` or ``MultiChannelWaveform`` gets both members, so
    ``read_many(..., as_type="auto")`` returns the same collection type, and a
    ``Waveform`` is written as plain entries. One mixed call can therefore write npz
    files with and without the members.

    A format can hold only some of the model types: wv holds ``Waveform`` and
    ``MultiSegmentWaveform``, iq.tar holds ``Waveform`` and
    ``MultiChannelWaveform``, iqw holds ``Waveform`` and npz holds all three. For a
    model object, ``scale`` and ``gain`` have the meaning they have in ``save``: an
    iq.tar file without ``scale`` takes the ``full_scale_volts`` of the object and
    stores the samples divided by it, so ``read_many`` gives them back within the
    precision of the stored samples. The
    deprecated wv ``scale`` warns once for the call, whatever the number of items.

    The bulk functions support the built-in formats only in 1.0: a format registered
    with ``RsWaveform.registry`` is refused with ``ValueError``.

    Args:
        items: Iterable of ``(path, item)`` pairs, or a mapping from path to item.
        workers: Number of threads, at least 1. Threads can overlap the writes;
            measure before relying on a speed-up.
        target_format: ``wv``, ``iqw``, ``iqtar`` or ``npz`` for every item, in
            lower case: unlike ``format`` of ``load`` and ``save``, it is
            case-sensitive, for every kind of item. If omitted, each file's format
            comes from its suffix.
        scale: Per format: the deprecated full scale for wv, the full-scale voltage
            (``ScalingFactor``, positive and finite) for iq.tar. iqw and npz store
            neither and ignore it with a warning.
        gain: Factor in (0, 1] for wv (see :meth:`wv.Save.save`). iqw, iq.tar and npz
            store no gain and ignore it with a warning.
        rounding: Tie handling of wv samples. Other formats ignore it with a
            warning.

    Returns:
        The written paths in input order.

    Warns:
        ClippingWarning: Samples of wv files were beyond full scale and clipped. The
            call warns once for all files, with the count and the peak of all of
            them, and names the number of files if more than one clipped.
        ClockNotStoredWarning: An iqw file got a clock other than 1 GHz, which iqw
            cannot store. The call warns once for each such clock.
        ZeroedSamplesWarning: iq.tar saves of model objects without ``scale``
            stored finite nonzero values as 0, because divided by
            ``full_scale_volts`` they are too small for the stored type. The call
            warns once for all files. The warnings point at the caller of
            ``write_many`` and change no byte of a file. All files are written to
            staging directories first. The warnings are emitted from the calling
            thread, also with ``workers`` above 1, after that and before any file
            is moved to its target. With the filter ``error`` the call raises and
            no target is touched. Silence one with
            ``warnings.filterwarnings("ignore", category=ClippingWarning)``, or
            this one with
            ``warnings.filterwarnings("ignore", category=ZeroedSamplesWarning)``.

    Note:
        Disk use. When any target is a wv or an iqw file, or an iq.tar file of a
        model object without ``scale`` whose ``full_scale_volts`` is above 1 (only
        such a save can store values as 0), the call stages every file before it
        moves the first one, so it needs room for a second copy of all files until
        the call ends, on the file system of each target (an overwritten target is
        kept until its replacement is moved). Any other batch of iq.tar and npz
        targets only moves each file as soon as it is written and needs no extra
        room for the other files.

        Interruption. When the call is stopped (``KeyboardInterrupt`` or any other
        exception), every staging directory is removed before the exception leaves
        the call, so no staged file stays behind. A file that was already moved to its
        target stays written; a file that was not yet moved is not written, and its
        target keeps the content it had. The moves are not atomic as a group.

    Raises:
        TypeError: An unknown keyword argument is given, or the format of a target
            cannot hold the model type of its item (the message names the target,
            the format and the types it holds). Nothing is written in this case.
        ValueError: ``workers`` is below 1, ``target_format`` or a suffix is unknown,
            ``target_format`` names a format registered with
            ``RsWaveform.registry`` (the bulk functions support the built-in formats
            only in 1.0), a pair is not ``(path, item)``, an item is neither a
            ``WaveformItem``, a waveform instance nor a model object (or has
            unknown or missing keys), two items name the same path, ``gain`` (wv) is
            outside (0, 1] or given with ``scale``, ``scale`` for an iq.tar target is
            not positive and finite, or an iqw target gets a waveform with more than
            one segment. These cases are checked before the first file is written,
            so nothing is written in them. Errors found while writing a file are
            reported as ``WriteManyError``.
        WriteManyError: One or more items could not be written. Every item is still
            processed and the successful files stay written. A failed target gets no
            partial file and keeps the content it had before, if any. ``errors``
            lists ``(index, target, exception)`` for each failure.
    """
    _check_workers(workers)
    pairs = _pairs_of(items)
    targets = [_target_of(path) for path, _ in pairs]
    _check_duplicates(targets)
    names = _format_names(targets, target_format)
    options = _write_options(names, scale, gain, rounding)
    batch_date = datetime.now()
    sources = [_source_of(item, batch_date) for _, item in pairs]
    _check_iqw_segments(targets, names, sources)
    _check_model_types(targets, names, sources)

    notices = [SaveNotices() for _ in pairs]
    # Only a wv or an iqw save, or an iq.tar save that divides by more than 1, can
    # warn. Without such a target, each file can be moved as soon as it is written,
    # so the call needs no room for all staged files.
    hold = any(name in _WARNING_FORMATS for name in names) or any(
        _divides_iqtar(name, source, options)
        for name, source in zip(names, sources, strict=True)
    )

    with StagedBatch(len(pairs)) as batch:

        def one(index: int) -> Path:
            with deferred_notices(notices[index]):
                batch.stage(
                    index,
                    targets[index],
                    _writer_of(names[index], sources[index], options),
                    hold=hold,
                )
            return targets[index]

        with _scale_warning_once(options, names, sources):
            _, failures = _run_many(range(len(pairs)), one, workers)
        _emit_notices(notices, {index for index, _ in failures})
        failures = sorted(failures + batch.commit())
    if failures:
        errors = [(index, targets[index], error) for index, error in failures]
        raise WriteManyError(errors, len(pairs))
    return targets


def _divides_iqtar(
    name: str, source: ParentStorage | ModelObject, options: _WriteOptions
) -> bool:
    """Return whether an iq.tar save divides ``source`` by more than 1."""
    if name != "iqtar" or not isinstance(source, (Waveform, MultiChannelWaveform)):
        return False
    if options.given_scale is not None:
        return False
    from .iqtar import _model

    return _model.divides_by_more_than_one(source)


def _emit_notices(notices: list[SaveNotices], failed: set[int]) -> None:
    """Warn once for the files of a ``write_many`` call that were written.

    The worker threads only note what they clipped or dropped. The warnings come
    from the calling thread, so they point at the caller of ``write_many``, with one
    message for the clipping of all files and one for each dropped clock.
    """
    total = SaveNotices()
    for index, held in enumerate(notices):
        if index not in failed:
            total.merge(held)
    # The level counts this function and ``write_many`` between the warning and the
    # caller; the alias in the wv package is transparent.
    total.emit(logical_stacklevel(4, skip=1))


@typing.overload
def read_many(
    paths: typing.Iterable[str | Path],
    *,
    as_type: type[_Model],
    workers: int = 1,
    target_format: str | None = None,
    **load_options: typing.Any,
) -> list[_Model]: ...


@typing.overload
def read_many(
    paths: typing.Iterable[str | Path],
    *,
    as_type: type[ModelObject] | typing.Literal["auto"] | None,
    workers: int = 1,
    target_format: str | None = None,
    **load_options: typing.Any,
) -> list[ModelObject]: ...


@typing.overload
def read_many(
    paths: typing.Iterable[str | Path],
    *,
    workers: int = 1,
    target_format: str | None = None,
    **load_options: typing.Any,
) -> list[ParentStorage]: ...


def read_many(
    paths: typing.Iterable[str | Path],
    *,
    workers: int = 1,
    target_format: str | None = None,
    as_type: typing.Any = _LEGACY_RESULT,
    **load_options: typing.Any,
) -> typing.Any:
    """Load waveform files of any format, one loader per file.

    Without ``as_type`` the loaders are the legacy ones and the result is a list of
    :class:`ParentStorage`, as in 0.6. With ``as_type`` (also ``None``) each file is
    read by :func:`RsWaveform.load` and the result is a list of model objects.

    The bulk functions support the built-in formats only in 1.0: a format registered
    with ``RsWaveform.registry`` is refused with ``ValueError``.

    Args:
        paths: Files to load. The format of each comes from its suffix, or from
            ``target_format``.
        workers: Number of threads, at least 1.
        target_format: ``wv``, ``iqw``, ``iqtar`` or ``npz`` for every file, in
            lower case: unlike ``format`` of ``load``, it is case-sensitive, with and
            without ``as_type``. If omitted, each file's format comes from its
            suffix.
        as_type: Not given: return the legacy :class:`ParentStorage` objects. A model
            type (``Waveform``, ``MultiSegmentWaveform``, ``MultiChannelWaveform`` or
            a subclass of one of them): every file is loaded as an instance of
            exactly that class, as ``load(path, as_type=...)`` does. ``"auto"`` or
            ``None``: every file gives what it holds, one of the three model types,
            as ``load(path)`` does. Passing ``None`` explicitly is not the same as
            leaving ``as_type`` out. For an npz file, ``"auto"`` and ``None`` follow
            its ``layout`` member (written by the typed ``save`` and by ``write_many``
            for a model object): ``segments`` gives a ``MultiSegmentWaveform`` and
            ``channels`` a ``MultiChannelWaveform``; a file without one gives a
            ``Waveform`` for one entry and a ``MultiSegmentWaveform`` for several.
            A model type always wins over ``layout`` and is checked (channels need
            equal lengths and clocks). The argument is keyword-only.
        **load_options: Keyword options forwarded to every loader, for example
            ``dtype=np.complex128``. Loaders take different options, so pass only
            options that all files of the call accept. With ``as_type`` they are the
            options of :func:`RsWaveform.load` (``dtype``, ``offset``, ``count``,
            ``strict``, ``clock`` and so on) and are checked for each format before
            the first file is read. ``format`` is not an option; use
            ``target_format``.

    Returns:
        Without ``as_type``, one :class:`ParentStorage` per file, in input order, as
        the single-file loaders return it. With ``as_type``, one model object per
        file, in input order: an instance of ``as_type``, or with ``"auto"`` or
        ``None`` a ``Waveform``, ``MultiSegmentWaveform`` or ``MultiChannelWaveform``
        according to the file.

    Raises:
        TypeError: With ``as_type``: it is neither a model type, ``"auto"`` nor
            ``None``, the format of a file cannot hold it, or a load option is not
            known to the format of a file. The message names the file or the format.
        ValueError: ``workers`` is below 1 or ``target_format`` or a suffix is
            unknown, ``target_format`` names a format registered with
            ``RsWaveform.registry`` (the bulk functions support the built-in formats
            only in 1.0), or (with ``as_type``) the value of a load option is
            invalid. Nothing is read in these cases.
        ReadManyError: One or more files could not be read. Every file is still
            processed. ``errors`` lists ``(index, path, exception)`` for each failure,
            and ``results`` holds the loaded objects with ``None`` at each failed
            index. With ``as_type=Waveform`` a file that holds several segments or
            channels is such a failure (``RsWaveformError``).
    """
    _check_workers(workers)
    wanted = None if as_type is _LEGACY_RESULT else _checked_as_type(as_type)
    listed = [Path(path) for path in paths]
    names = _format_names(listed, target_format)
    if as_type is not _LEGACY_RESULT:
        _check_load_call(listed, names, wanted, load_options)

    def one(index: int) -> typing.Any:
        if as_type is _LEGACY_RESULT:
            loader = _convert_formats()[names[index]][0]()
            return loader.load(str(listed[index]), **load_options)
        return _public_io().load(
            str(listed[index]), as_type=wanted, format=names[index], **load_options
        )

    values, failures = _run_many(range(len(listed)), one, workers)
    if failures:
        errors = [(index, listed[index], error) for index, error in failures]
        raise ReadManyError(errors, len(listed), values)
    return values


def _public_io() -> typing.Any:
    """Return the module of the public ``load`` and ``save``.

    The import is deferred: that module loads the format adapters, which import the
    legacy classes, and the wv package imports this module.
    """
    from . import _io  # lazy: see the docstring

    return _io


def _checked_as_type(as_type: object) -> type[ModelObject] | None:
    """Return the model type ``as_type`` names, or None for ``"auto"`` and ``None``.

    Raises:
        TypeError: If ``as_type`` is anything else.
    """
    if as_type is None or (isinstance(as_type, str) and as_type == "auto"):
        return None
    if isinstance(as_type, type) and issubclass(as_type, _MODEL_TYPES):
        return as_type
    raise TypeError(
        "as_type must be Waveform, MultiSegmentWaveform, MultiChannelWaveform, a "
        f"subclass of one of them, 'auto' or None, got {as_type!r}"
    )


def _check_load_call(
    listed: list[Path],
    names: list[str],
    wanted: type[ModelObject] | None,
    options: dict[str, typing.Any],
) -> None:
    """Refuse a type or an option that a file cannot take, before any file is read.

    Raises:
        TypeError: If a format cannot hold ``wanted`` (the message names the first
            such file), if an option is unknown to a format, or if ``format`` is given.
        ValueError: If the value of an option is invalid.
    """
    if "format" in options:
        raise TypeError(
            "format is not an option of read_many; use target_format to name the "
            "format of every file"
        )
    public = _public_io()
    for path, name in zip(listed, names, strict=True):
        adapter = public._adapter(name)
        if wanted is not None:
            try:
                public._check_holds_type(adapter, wanted)
            except TypeError as error:
                raise TypeError(f"{path}: {error}") from error
    for name in dict.fromkeys(names):
        adapter = public._adapter(name)
        public._check_options(adapter, "load", options)
        public._check_values(adapter, dict(options))


@dataclasses.dataclass(frozen=True)
class _WriteOptions:
    """Save options checked once per call, before any file is written."""

    code: float  # wv factor from resolve_wv_scale; unused by other formats
    scale: float  # full scale or ScalingFactor for iqw and iq.tar
    gain: float | None
    rounding: str
    given_scale: float | None = None  # as passed; a model object reads None as unset


def _write_options(
    names: list[str],
    scale: float | None,
    gain: float | None,
    rounding: str,
) -> _WriteOptions:
    """Validate the options for the formats of one call and warn about ignored ones."""
    code = resolve_wv_scale(scale, gain) if "wv" in names else 1.0
    full_scale = 1.0 if scale is None else float(scale)
    if "iqtar" in names and not (math.isfinite(full_scale) and full_scale > 0):
        raise ValueError("iq.tar scale must be a positive, finite number")
    if "npz" in names:
        warn_gain_and_scale_ignored("npz", full_scale, gain)
    if rounding != "half_away" and any(name != "wv" for name in names):
        warnings.warn(
            "rounding applies to wv files only; the other formats ignore it",
            UserWarning,
            stacklevel=3,
        )
    return _WriteOptions(code, full_scale, gain, rounding, scale)


@contextlib.contextmanager
def _scale_warning_once(
    options: _WriteOptions, names: list[str], sources: list[ParentStorage | ModelObject]
) -> typing.Generator[None, None, None]:
    """Hide the repeats of the deprecated wv ``scale`` warning during the writes.

    :func:`_write_options` has warned once for the call. Each wv model object is
    saved with ``scale`` and would warn again, so while the files are written the
    warning is filtered out. The filter is set here, in the calling thread, before
    the worker threads start and removed after they have finished, so threads never
    change the filters. It matches that one message only; other warnings pass.
    """
    repeats = options.given_scale is not None and any(
        name == "wv" and not isinstance(source, ParentStorage)
        for name, source in zip(names, sources, strict=True)
    )
    if not repeats:
        yield
        return
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=_SCALE_WARNING, category=DeprecationWarning
        )
        yield


def _model_options(name: str, options: _WriteOptions) -> dict[str, typing.Any]:
    """Return the options of ``save`` that the options of a call mean for a format.

    Options that the call has already checked or warned about once for all files
    (the npz and rounding warnings) are left out, so they do not repeat per file.
    """
    found: dict[str, typing.Any] = {}
    if name == "iqtar":  # the adapter has no gain: warn as the legacy saver does
        warn_gain_ignored("iq.tar", options.gain)
    elif name in ("wv", "iqw"):  # iqw: the adapter warns about an ignored value
        if options.gain is not None:
            found["gain"] = options.gain
    if name in ("wv", "iqw", "iqtar") and options.given_scale is not None:
        found["scale"] = options.given_scale
    if name == "wv":
        found["rounding"] = options.rounding
    return found


def _writer_of(
    name: str, source: ParentStorage | ModelObject, options: _WriteOptions
) -> typing.Callable[[Path], None]:
    """Return the function that writes ``source`` to a staged path as ``name``.

    A legacy storage is written by the legacy saver of the format. A model object is
    encoded by the adapter of the format (see ``encode_staged`` of the public
    ``save`` module), into the staged path of the batch and without a staging of its
    own, so a warning of the save is noted for the batch like one of a legacy save.
    """
    if isinstance(source, ParentStorage):
        return lambda staged: _save_staged(name, staged, source, options)

    def write_model(staged: Path) -> None:
        _public_io().encode_staged(
            source, staged, name, **_model_options(name, options)
        )

    return write_model


def _save_staged(
    name: str, staged: Path, parent: ParentStorage, options: _WriteOptions
) -> None:
    """Call the saver of one format with the options it accepts."""
    saver = _convert_formats()[name][1]()
    if name == "wv":
        _save_wv(saver, staged, parent, options)
    elif name == "npz":  # numpy appends .npz to bare paths, so pass a stream
        with open(staged, "wb") as stream:
            saver.save(stream, parent)
    else:  # iqw and iqtar take the full scale and warn about an ignored gain
        saver.save(str(staged), parent, options.scale, gain=options.gain)


def _pairs_of(items: typing.Any) -> list[tuple[typing.Any, typing.Any]]:
    """Return the ``(path, item)`` pairs of a call, checking their shape first."""
    if isinstance(items, Mapping):
        return list(items.items())
    pairs = list(items)
    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(
                "each write_many item must be a (path, item) pair, got "
                f"{_describe(pair)}"
            )
    return [(pair[0], pair[1]) for pair in pairs]


def _describe(value: typing.Any) -> str:
    """Name a value for an error message without printing its contents."""
    if isinstance(value, (tuple, list)):
        return f"a {type(value).__name__} of {len(value)} elements"
    return f"a {type(value).__name__}"


def _target_of(path: typing.Any) -> Path:
    """Return the target as a path; anything else is refused before any write."""
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError(f"target must be a path, got {_describe(path)}")
    return Path(path)


def _check_duplicates(targets: list[Path]) -> None:
    """Reject two items that name the same file, before any file is written."""
    seen: set[str] = set()
    for target in targets:
        key = os.path.normcase(os.path.abspath(target))
        if key in seen:
            raise ValueError(f"duplicate target path {target}")
        seen.add(key)


def _check_iqw_segments(
    targets: list[Path],
    names: list[str],
    sources: list[ParentStorage | ModelObject],
) -> None:
    """Reject a multi-segment waveform for an iqw target before any file is written.

    A model object is not checked here: :func:`_check_model_types` does it.
    """
    for target, name, source in zip(targets, names, sources, strict=True):
        if name != "iqw" or not isinstance(source, ParentStorage):
            continue
        try:
            check_single_segment(source)
        except ValueError as error:
            raise ValueError(f"{target}: {error}") from error


def _check_model_types(
    targets: list[Path],
    names: list[str],
    sources: list[ParentStorage | ModelObject],
) -> None:
    """Reject a model object that its target format cannot hold, before any write.

    Raises:
        TypeError: With the target, the format and the types the format holds.
    """
    for target, name, source in zip(targets, names, sources, strict=True):
        if isinstance(source, ParentStorage):
            continue
        try:
            _public_io()._adapter(name).check_accepts(source)
        except TypeError as error:
            raise TypeError(f"{target}: {error}") from error


def _source_of(item: typing.Any, batch_date: datetime) -> ParentStorage | ModelObject:
    """Return what the saver of an item takes: a model object as it is, else storage."""
    if isinstance(item, _MODEL_TYPES):
        return item
    return _parent_of(item, batch_date)


def _parent_of(item: typing.Any, batch_date: datetime) -> ParentStorage:
    """Return the ParentStorage that the saver of an item takes.

    Raises:
        ValueError: If the item is neither a WaveformItem, a waveform instance nor a
            model object, or if its keys or values are malformed.
    """
    from .legacy import RsWaveform  # lazy: the package imports this module first

    if isinstance(item, ParentStorage):
        parent = item
    elif isinstance(item, RsWaveform):
        parent = item.parent_storage
    elif isinstance(item, Mapping):
        return _parent_of_item(item, batch_date)
    else:
        raise ValueError(
            "item must be a WaveformItem dict, an RsWaveform, a ParentStorage or a "
            "model object (Waveform, MultiSegmentWaveform or MultiChannelWaveform), "
            f"got {_describe(item)}"
        )
    if parent.number_of_storages() == 0:
        raise ValueError("waveform instance has no segment to write")
    for segment in parent.storages:
        require_one_dimensional(segment.data)
    return parent


def _parent_of_item(
    item: typing.Mapping[str, typing.Any], batch_date: datetime
) -> ParentStorage:
    """Wrap the samples and meta of one WaveformItem in a single-segment storage."""
    unknown = sorted(str(key) for key in item if key not in ("data", "meta"))
    if unknown:
        raise ValueError(
            f"WaveformItem has unknown key(s) {', '.join(unknown)}; "
            "use 'data' and 'meta'"
        )
    if "data" not in item:
        raise ValueError("WaveformItem needs a 'data' entry with the samples")
    samples = item["data"]
    if not isinstance(samples, np.ndarray):
        raise ValueError(
            f"WaveformItem 'data' must be a numpy array, got {_describe(samples)}"
        )
    require_one_dimensional(samples)
    meta = item.get("meta", {})
    if not isinstance(meta, Mapping):
        raise ValueError(
            f"WaveformItem 'meta' must be a mapping, got {_describe(meta)}"
        )
    storage = Storage()
    storage.data = samples
    storage.meta.update({"date": batch_date, **meta})
    parent = ParentStorage()
    parent.storages = [storage]
    return parent


def _save_wv(
    saver: typing.Any, staged: Path, parent: ParentStorage, options: _WriteOptions
) -> None:
    """Write a wv file: one segment as a plain wv, several as a multi-segment file.

    The wv saver's ``save`` takes the scale that the options already resolved, so
    the single-segment and multi-segment writers are called directly with it.
    """
    shift = gain_level_shift_db(options.gain)
    if parent.number_of_storages() == 1:
        saver._write(str(staged), parent, options.code, options.rounding, shift)
    else:
        saver._write_mwv(str(staged), parent, options.code, options.rounding, shift)


def _format_names(targets: list[Path], target_format: str | None) -> list[str]:
    """Return the format name of each target; raise before any file is touched."""
    from .conversion import _registered_names, detect_format  # lazy: see above

    registry = _convert_formats()
    names = []
    for target in targets:
        name = detect_format(target) if target_format is None else target_format
        if name not in registry:
            raise _unsupported_format(name, _registered_names())
        names.append(name)
    return names


def _unsupported_format(name: typing.Any, registered: frozenset[str]) -> ValueError:
    """Return the error for a format name that the bulk functions cannot use.

    A name that was registered with ``RsWaveform.registry.register_format`` is a
    known format that these functions do not support yet; any other name is unknown.
    """
    if isinstance(name, str) and name.lower() in registered:
        return ValueError(
            f"format {name!r} was registered with RsWaveform.registry; read_many and "
            "write_many support the built-in formats only in 1.0"
        )
    return ValueError(f"unknown format {name!r}")


def _convert_formats() -> dict[str, tuple[typing.Any, typing.Any]]:
    """Return the format table of :func:`RsWaveform.convert` (``_FORMATS``).

    The import is deferred: the conversion module loads the format packages, and
    the wv package imports this module through its ``write_many`` alias.
    """
    from .conversion import _FORMATS  # lazy: see the docstring

    return _FORMATS


def _check_workers(workers: int) -> None:
    """Reject a worker count below one before any work starts."""
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")


def _run_many(
    jobs: typing.Iterable[Job],
    run: typing.Callable[[Job], typing.Any],
    workers: int,
) -> tuple[list[typing.Any], list[Failure]]:
    """Run ``run`` on every job, serially or on a thread pool.

    Every job is attempted, also after a failure. The result of job ``i`` is at
    index ``i`` of the returned values, or ``None`` if it raised.

    Args:
        jobs: The inputs, processed in order when ``workers`` is 1.
        run: Function applied to one job.
        workers: Number of threads, at least 1.

    Returns:
        ``(values, failures)``; ``failures`` holds ``(index, exception)`` in input
        order.

    Raises:
        ValueError: ``workers`` is below 1. Nothing runs in this case.
    """
    _check_workers(workers)
    job_list = list(jobs)
    if workers == 1:
        outcomes = [_attempt(run, job) for job in job_list]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outcomes = list(pool.map(partial(_attempt, run), job_list))
    values = [value for value, _ in outcomes]
    failures: list[Failure] = [
        (index, error) for index, (_, error) in enumerate(outcomes) if error is not None
    ]
    return values, failures


def _attempt(
    run: typing.Callable[[Job], typing.Any], job: Job
) -> tuple[typing.Any, Exception | None]:
    """Run one job and return its value, or the error it raised."""
    try:
        return run(job), None
    except Exception as error:  # collected and raised once by the caller
        return None, error
