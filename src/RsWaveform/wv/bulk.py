"""Write many wv files efficiently (issue #37)."""

from __future__ import annotations

import os
import typing
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np

from ..errors import WriteManyError
from ..formats.int16_iq import resolve_wv_scale
from ..parent_storage import ParentStorage
from ..storage import Storage
from .save import Save

Item = typing.Union[
    typing.Tuple[typing.Union[str, Path], np.ndarray],
    typing.Tuple[typing.Union[str, Path], np.ndarray, typing.Mapping[str, typing.Any]],
]
Outcome = typing.Tuple[typing.Optional[Path], typing.Optional[Exception]]


def write_many(
    items: typing.Iterable[Item],
    *,
    workers: int = 1,
    scale: float | None = None,
    rounding: str = "half_away",
    gain: float | None = None,
    **common_meta: typing.Any,
) -> typing.List[Path]:
    """Write ``(path, samples[, meta])`` items as single-segment wv files.

    Args:
        items: Iterable of ``(path, complex_samples)`` or with a third meta mapping
            that overrides ``common_meta`` for that file.
        workers: Number of threads, at least 1. Threads can overlap the writes;
            measure before relying on a speed-up.
        scale: Deprecated code of full scale, see :meth:`Save.save`.
        rounding: Tie handling, see :meth:`Save.save`.
        gain: Factor in (0, 1] applied to the samples, see :meth:`Save.save`.
            ``None`` (the default) means 1.0.
        **common_meta: Metadata applied to every file, for example ``clock=1e6``.
            All files of one call share the DATE tag taken at the start of the
            call; pass ``date=`` to fix it for reproducible output.

    Returns:
        The written paths in input order.

    Raises:
        ValueError: ``workers`` is below 1, ``gain`` is outside (0, 1], ``scale`` and
            ``gain`` are both given, an item is not a 2- or 3-tuple, or two
            items name the same path. Nothing is written in these cases.
        WriteManyError: One or more items could not be written. Every item is
            still processed and the successful files stay written. A failed target
            gets no partial file and keeps the content it had before, if any.
            ``errors`` lists ``(index, target, exception)`` for each failure.
    """
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    code = resolve_wv_scale(scale, gain)
    listed = list(items)
    _check_items(listed)
    saver = Save()
    batch_date = datetime.now()

    def one(item: Item) -> Path:
        path, data = item[0], item[1]
        extra: typing.Mapping[str, typing.Any] = {}
        if len(item) == 3:
            extra = item[2]  # type: ignore[misc]
        meta = {"date": batch_date, **common_meta, **extra}
        parent = ParentStorage()
        storage = Storage()
        storage.data = np.asarray(data)
        storage.meta.update(meta)
        parent.storages = [storage]
        target = Path(path)
        temp = target.with_name(target.name + ".part")
        try:
            saver._write(str(temp), parent, code, rounding)
            os.replace(temp, target)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
        return target

    if workers == 1:
        outcomes = [_attempt(one, item) for item in listed]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outcomes = list(pool.map(partial(_attempt, one), listed))
    errors = [
        (index, Path(item[0]), error)
        for index, (item, (_, error)) in enumerate(zip(listed, outcomes))
        if error is not None
    ]
    if errors:
        raise WriteManyError(errors, len(listed))
    return [typing.cast(Path, written) for written, _ in outcomes]


def _attempt(write: typing.Callable[[Item], Path], item: Item) -> Outcome:
    """Write one item and return its path, or the error it raised."""
    try:
        return write(item), None
    except Exception as error:  # collected and raised once by write_many
        return None, error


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
