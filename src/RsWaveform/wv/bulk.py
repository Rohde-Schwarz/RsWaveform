"""``write_many`` for wv files, kept for code written before the global function.

The global :func:`RsWaveform.write_many` writes every registered format; this alias
forces ``target_format="wv"``.
"""

from __future__ import annotations

import typing
from pathlib import Path

from ..bulk import Item
from ..bulk import write_many as _write_many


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

    Every path gets the wv format, whatever its suffix. Arguments and errors are those
    of :func:`RsWaveform.write_many`; ``gain`` and ``rounding`` apply to the wv files.

    Raises:
        TypeError: ``target_format`` is given; the format of this function is always
            wv, so pass ``target_format=`` to :func:`RsWaveform.write_many` instead.
    """
    if "target_format" in common_meta:
        raise TypeError(
            "wv write_many always writes wv; use RsWaveform.write_many("
            "target_format=...)"
        )
    return _write_many(
        items,
        workers=workers,
        target_format="wv",
        scale=scale,
        rounding=rounding,
        gain=gain,
        **common_meta,
    )
