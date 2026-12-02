"""Bulk read and write of waveform files on one shared worker core.

The format of each file comes from its suffix, as in :func:`RsWaveform.convert`,
or from the ``target_format`` argument. The savers come from the same registry.
"""

from __future__ import annotations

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
from .parent_storage import ParentStorage
from .save_interface import warn_gain_and_scale_ignored
from .storage import Storage
from .utility.file_handling import replace_with_staged
from .utility.samples import require_one_dimensional

if typing.TYPE_CHECKING:
    from . import RsWaveform

Job = typing.TypeVar("Job")
Failure = typing.Tuple[int, Exception]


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


WriteItem = typing.Union[WaveformItem, "RsWaveform", ParentStorage]
"""A :class:`WaveformItem` or a waveform instance (RsWaveform or ParentStorage)."""

WriteItems = typing.Union[
    typing.Iterable[typing.Tuple[typing.Union[str, Path], WriteItem]],
    typing.Mapping[typing.Union[str, Path], WriteItem],
]
"""Pairs of ``(path, item)``, or a mapping from path to item."""


def write_many(
    items: WriteItems,
    *,
    workers: int = 1,
    target_format: typing.Optional[str] = None,
    scale: typing.Optional[float] = None,
    gain: typing.Optional[float] = None,
    rounding: str = "half_away",
) -> typing.List[Path]:
    """Write waveforms to files, one file per target, in any format.

    Each item is either a :class:`WaveformItem` (one segment with its meta data)
    or a waveform instance: an :class:`RsWaveform` (also ``Iqw`` and ``IqTar``) or a
    :class:`ParentStorage`. An instance is saved as it is, with all of its segments,
    channels and meta data; a ``DATE`` tag it holds is kept. A
    :class:`WaveformItem` without a ``date`` gets the start time of the call, so all
    such files of one call share one DATE tag.

    Args:
        items: Iterable of ``(path, item)`` pairs, or a mapping from path to item.
        workers: Number of threads, at least 1. Threads can overlap the writes;
            measure before relying on a speed-up.
        target_format: ``wv``, ``iqw``, ``iqtar`` or ``npz`` for every item. If
            omitted, each file's format comes from its suffix.
        scale: Per format: the deprecated full scale for wv, the full-scale voltage
            (``ScalingFactor``, positive and finite) for iq.tar. iqw and npz store
            neither and ignore it with a warning.
        gain: Factor in (0, 1] for wv (see :meth:`wv.Save.save`). iqw, iq.tar and npz
            store no gain and ignore it with a warning.
        rounding: Tie handling of wv samples. Other formats ignore it with a
            warning.

    Returns:
        The written paths in input order.

    Raises:
        TypeError: An unknown keyword argument is given.
        ValueError: ``workers`` is below 1, ``target_format`` or a suffix is unknown,
            a pair is not ``(path, item)``, an item is neither a ``WaveformItem``
            nor a waveform instance (or has unknown or missing keys), two items name
            the same path, ``gain`` (wv) is outside (0, 1] or given with ``scale``,
            ``scale`` for an iq.tar target is not positive and finite, or an iqw
            target gets a waveform with more than one segment. These cases are
            checked before the first file is written, so nothing is written in them.
            Errors found while writing a file are reported as ``WriteManyError``.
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
    parents = [_parent_of(item, batch_date) for _, item in pairs]
    _check_iqw_segments(targets, names, parents)

    def one(index: int) -> Path:
        _save_target(names[index], targets[index], parents[index], options)
        return targets[index]

    values, failures = _run_many(range(len(pairs)), one, workers)
    if failures:
        errors = [(index, targets[index], error) for index, error in failures]
        raise WriteManyError(errors, len(pairs))
    return typing.cast(typing.List[Path], values)


def read_many(
    paths: typing.Iterable[typing.Union[str, Path]],
    *,
    workers: int = 1,
    target_format: typing.Optional[str] = None,
    **load_options: typing.Any,
) -> typing.List[ParentStorage]:
    """Load waveform files of any format, one loader per file.

    Args:
        paths: Files to load. The format of each comes from its suffix, or from
            ``target_format``.
        workers: Number of threads, at least 1.
        target_format: ``wv``, ``iqw``, ``iqtar`` or ``npz`` for every file. If
            omitted, each file's format comes from its suffix.
        **load_options: Keyword options forwarded to every loader, for example
            ``dtype=np.complex128``. Loaders take different options, so pass only
            options that all files of the call accept.

    Returns:
        One :class:`ParentStorage` per file, in input order, as the single-file
        loaders return it.

    Raises:
        ValueError: ``workers`` is below 1 or ``target_format`` or a suffix is
            unknown. Nothing is read in these cases.
        ReadManyError: One or more files could not be read. Every file is still
            processed. ``errors`` lists ``(index, path, exception)`` for each failure,
            and ``results`` holds the loaded objects with ``None`` at each failed
            index.
    """
    _check_workers(workers)
    listed = [Path(path) for path in paths]
    names = _format_names(listed, target_format)

    def one(index: int) -> ParentStorage:
        loader = _registry()[names[index]][0]()
        return loader.load(str(listed[index]), **load_options)

    values, failures = _run_many(range(len(listed)), one, workers)
    if failures:
        errors = [(index, listed[index], error) for index, error in failures]
        raise ReadManyError(errors, len(listed), values)
    return typing.cast(typing.List[ParentStorage], values)


@dataclasses.dataclass(frozen=True)
class _WriteOptions:
    """Save options checked once per call, before any file is written."""

    code: float  # wv factor from resolve_wv_scale; unused by other formats
    scale: float  # full scale or ScalingFactor for iqw and iq.tar
    gain: typing.Optional[float]
    rounding: str


def _write_options(
    names: typing.List[str],
    scale: typing.Optional[float],
    gain: typing.Optional[float],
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
    return _WriteOptions(code, full_scale, gain, rounding)


def _save_target(
    name: str, target: Path, parent: ParentStorage, options: _WriteOptions
) -> None:
    """Write one file through a staged copy, then move it into place.

    See :func:`~RsWaveform.utility.file_handling.replace_with_staged`.
    """
    replace_with_staged(
        target, lambda staged: _save_staged(name, staged, parent, options)
    )


def _save_staged(
    name: str, staged: Path, parent: ParentStorage, options: _WriteOptions
) -> None:
    """Call the saver of one format with the options it accepts."""
    saver = _registry()[name][1]()
    if name == "wv":
        _save_wv(saver, staged, parent, options)
    elif name == "npz":  # numpy appends .npz to bare paths, so pass a stream
        with open(staged, "wb") as stream:
            saver.save(stream, parent)
    else:  # iqw and iqtar take the full scale and warn about an ignored gain
        saver.save(str(staged), parent, options.scale, gain=options.gain)


def _pairs_of(items: typing.Any) -> typing.List[typing.Tuple[typing.Any, typing.Any]]:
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


def _check_duplicates(targets: typing.List[Path]) -> None:
    """Reject two items that name the same file, before any file is written."""
    seen: typing.Set[str] = set()
    for target in targets:
        key = os.path.normcase(os.path.abspath(target))
        if key in seen:
            raise ValueError(f"duplicate target path {target}")
        seen.add(key)


def _check_iqw_segments(
    targets: typing.List[Path],
    names: typing.List[str],
    parents: typing.List[ParentStorage],
) -> None:
    """Reject a multi-segment waveform for an iqw target before any file is written."""
    for target, name, parent in zip(targets, names, parents):
        if name != "iqw":
            continue
        try:
            check_single_segment(parent)
        except ValueError as error:
            raise ValueError(f"{target}: {error}") from error


def _parent_of(item: typing.Any, batch_date: datetime) -> ParentStorage:
    """Return the ParentStorage that the saver of an item takes.

    Raises:
        ValueError: If the item is neither a WaveformItem nor a waveform instance, or
            if its keys or values are malformed.
    """
    from . import RsWaveform  # lazy: the package imports this module first

    if isinstance(item, ParentStorage):
        parent = item
    elif isinstance(item, RsWaveform):
        parent = item.parent_storage
    elif isinstance(item, Mapping):
        return _parent_of_item(item, batch_date)
    else:
        raise ValueError(
            "item must be a WaveformItem dict, an RsWaveform or a ParentStorage, "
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


def _format_names(
    targets: typing.List[Path], target_format: typing.Optional[str]
) -> typing.List[str]:
    """Return the format name of each target; raise before any file is touched."""
    from .conversion import detect_format  # lazy: see _registry

    registry = _registry()
    names = []
    for target in targets:
        name = detect_format(target) if target_format is None else target_format
        if name not in registry:
            raise ValueError(f"unknown format {name!r}")
        names.append(name)
    return names


def _registry() -> typing.Dict[str, typing.Tuple[typing.Any, typing.Any]]:
    """Return the format registry of :func:`RsWaveform.convert`.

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
) -> typing.Tuple[typing.List[typing.Any], typing.List[Failure]]:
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
    failures: typing.List[Failure] = [
        (index, error) for index, (_, error) in enumerate(outcomes) if error is not None
    ]
    return values, failures


def _attempt(
    run: typing.Callable[[Job], typing.Any], job: Job
) -> typing.Tuple[typing.Any, typing.Optional[Exception]]:
    """Run one job and return its value, or the error it raised."""
    try:
        return run(job), None
    except Exception as error:  # collected and raised once by the caller
        return None, error
