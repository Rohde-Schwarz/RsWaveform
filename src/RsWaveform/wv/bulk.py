"""``write_many`` for wv files, kept for code written before the global function.

The global :func:`RsWaveform.write_many` writes every registered format; this alias
forces ``target_format="wv"``.
"""

from __future__ import annotations

import typing
from pathlib import Path

from ..bulk import WriteItems
from ..bulk import write_many as _write_many


def write_many(
    items: WriteItems,
    *,
    workers: int = 1,
    scale: float | None = None,
    rounding: str = "half_away",
    gain: float | None = None,
) -> typing.List[Path]:
    """Write ``(path, item)`` pairs as single-segment or multi-segment wv files.

    Every path gets the wv format, whatever its suffix. Items and arguments are those
    of :func:`RsWaveform.write_many`; ``gain`` and ``rounding`` apply to the wv files.
    A keyword that the global function takes for another format, such as
    ``target_format``, is an unknown keyword here and raises ``TypeError``.
    """
    return _write_many(
        items,
        workers=workers,
        target_format="wv",
        scale=scale,
        rounding=rounding,
        gain=gain,
    )
