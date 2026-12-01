"""Bulk read and write of waveform files on one shared worker core.

The format of each file comes from its suffix, as in :func:`RsWaveform.convert`,
or from the ``target_format`` argument. The savers come from the same registry.
"""

from __future__ import annotations

import dataclasses
import os
import tempfile
import typing
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np

from .errors import ReadManyError, WriteManyError
from .formats.int16_iq import resolve_wv_scale
from .parent_storage import ParentStorage
from .save_interface import warn_gain_and_scale_ignored
from .storage import Storage

Job = typing.TypeVar("Job")
Failure = typing.Tuple[int, Exception]
Item = typing.Union[
    typing.Tuple[typing.Union[str, Path], np.ndarray],
    typing.Tuple[typing.Union[str, Path], np.ndarray, typing.Mapping[str, typing.Any]],
]


def write_many(
    items: typing.Iterable[Item],
    *,
    workers: int = 1,
    target_format: typing.Optional[str] = None,
    scale: typing.Optional[float] = None,
    rounding: str = "half_away",
    gain: typing.Optional[float] = None,
    **common_meta: typing.Any,
) -> typing.List[Path]:
    """Write ``(path, samples[, meta])`` items, one file each, in any format.

    Args:
        items: Iterable of ``(path, samples)`` or ``(path, samples, meta)``; the
            optional meta mapping overrides ``common_meta`` for that file.
        workers: Number of threads, at least 1. Threads can overlap the writes;
            measure before relying on a speed-up.
        target_format: ``wv``, ``iqw``, ``iqtar`` or ``npz`` for every item. If
            omitted, each file's format comes from its suffix.
        scale: Per format: the deprecated full scale for wv, the full-scale voltage
            (``ScalingFactor``) for iq.tar. iqw and npz store neither and ignore it
            with a warning.
        rounding: Tie handling of wv samples. Other formats ignore it with a
            warning.
        gain: Factor in (0, 1] for wv (see :meth:`wv.Save.save`). iqw, iq.tar and npz
            store no gain and ignore it with a warning.
        **common_meta: Metadata applied to every file, for example ``clock=1e6``.
            All files of one call share the DATE tag taken at the start of the call;
            pass ``date=`` to fix it for reproducible output.

    Returns:
        The written paths in input order.

    Raises:
        ValueError: ``workers`` is below 1, ``target_format`` or a suffix is unknown, an
            item
            is not a 2- or 3-tuple, two items name the same path, or ``gain`` (wv) is
            outside (0, 1] or given with ``scale``. Nothing is written in these cases.
        WriteManyError: One or more items could not be written. Every item is still
            processed and the successful files stay written. A failed target gets no
            partial file and keeps the content it had before, if any. ``errors``
            lists ``(index, target, exception)`` for each failure.
    """
    _check_workers(workers)
    listed = list(items)
    _check_items(listed)
    targets = [Path(item[0]) for item in listed]
    names = _format_names(targets, target_format)
    options = _write_options(names, scale, gain, rounding)
    batch_date = datetime.now()

    def one(index: int) -> Path:
        item = listed[index]
        extra: typing.Mapping[str, typing.Any] = item[2] if len(item) == 3 else {}
        meta = {"date": batch_date, **common_meta, **extra}
        _save_target(names[index], targets[index], _parent_of(item[1], meta), options)
        return targets[index]

    values, failures = _run_many(range(len(listed)), one, workers)
    if failures:
        errors = [(index, targets[index], error) for index, error in failures]
        raise WriteManyError(errors, len(listed))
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
    """Write one file through a temporary directory, then move it into place.

    The temporary directory sits next to the target, on the same file system, so
    ``os.replace`` stays atomic. It keeps the target's file name, because some savers
    derive names inside the file from it. The directory is removed on success and on
    failure, so the target keeps its old content or does not exist.
    """
    with tempfile.TemporaryDirectory(
        dir=target.parent, prefix=".rswaveform-", ignore_cleanup_errors=True
    ) as stage:
        staged = Path(stage) / target.name
        _save_staged(name, staged, parent, options)
        os.replace(staged, target)


def _save_staged(
    name: str, staged: Path, parent: ParentStorage, options: _WriteOptions
) -> None:
    """Call the saver of one format with the options it accepts."""
    saver = _registry()[name][1]()
    if name == "wv":
        saver._write(str(staged), parent, options.code, options.rounding)
    elif name == "npz":  # numpy appends .npz to bare paths, so pass a stream
        with open(staged, "wb") as stream:
            saver.save(stream, parent)
    else:  # iqw and iqtar take the full scale and warn about an ignored gain
        saver.save(str(staged), parent, options.scale, gain=options.gain)


def _parent_of(
    samples: typing.Any, meta: typing.Mapping[str, typing.Any]
) -> ParentStorage:
    """Wrap samples and their meta in the single-storage form the savers take."""
    parent = ParentStorage()
    storage = Storage()
    storage.data = np.asarray(samples)
    storage.meta.update(meta)
    parent.storages = [storage]
    return parent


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


def _check_items(listed: typing.List[typing.Any]) -> None:
    """Reject malformed items and duplicate targets before any file is written."""
    targets: typing.Set[str] = set()
    for item in listed:
        if len(item) not in (2, 3):
            raise ValueError(
                "item must be a (path, samples) or (path, samples, meta) tuple, "
                f"got {len(item)} elements"
            )
        target = os.path.normcase(os.path.abspath(os.fspath(item[0])))
        if target in targets:
            raise ValueError(f"duplicate target path {item[0]}")
        targets.add(target)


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
