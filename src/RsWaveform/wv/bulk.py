"""Write many wv files efficiently (issue #37)."""

from __future__ import annotations

import typing
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..formats.int16_iq import FULL_SCALE
from ..parent_storage import ParentStorage
from ..storage import Storage
from .save import Save

Item = typing.Union[
    typing.Tuple[typing.Union[str, Path], np.ndarray],
    typing.Tuple[typing.Union[str, Path], np.ndarray, typing.Mapping[str, typing.Any]],
]


def write_many(
    items: typing.Iterable[Item],
    *,
    workers: int = 1,
    scale: float = FULL_SCALE,
    rounding: str = "half_away",
    **common_meta: typing.Any,
) -> typing.List[Path]:
    """Write ``(path, samples[, meta])`` items as single-segment wv files.

    Args:
        items: Iterable of ``(path, complex_samples)`` or with a third meta mapping
            that overrides ``common_meta`` for that file.
        workers: Number of threads. Quantizing and writing release the GIL, so
            several workers speed up hundreds of files.
        scale: Code of full scale, see :meth:`Save.save`.
        rounding: Tie handling, see :meth:`Save.save`.
        **common_meta: Metadata applied to every file, for example ``clock=1e6``.

    Returns:
        The written paths in input order. The first error is raised after all
        submitted files are processed.
    """
    saver = Save()

    def one(item: Item) -> Path:
        path, data = item[0], item[1]
        extra: typing.Mapping[str, typing.Any] = {}
        if len(item) == 3:
            extra = item[2]  # type: ignore[misc]
        meta = {**common_meta, **extra}
        parent = ParentStorage()
        storage = Storage()
        storage.data = np.asarray(data)
        storage.meta.update(meta)
        parent.storages = [storage]
        saver.save(str(path), parent, scale, rounding=rounding)
        return Path(path)

    listed = list(items)
    if workers <= 1:
        return [one(item) for item in listed]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, listed))
