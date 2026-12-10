"""``write_many`` for wv files, kept for code written before the global function.

The global :func:`RsWaveform.write_many` writes every registered format; this alias
forces ``target_format="wv"``.
"""

from __future__ import annotations

from pathlib import Path

from ..bulk import WriteItems
from ..bulk import write_many as _write_many
from ._validate import transparent


@transparent
def write_many(
    items: WriteItems,
    *,
    workers: int = 1,
    scale: float | None = None,
    rounding: str = "half_away",
    gain: float | None = None,
) -> list[Path]:
    """Write ``(path, item)`` pairs as single-segment or multi-segment wv files.

    Every path gets the wv format, whatever its suffix. Items and arguments are those
    of :func:`RsWaveform.write_many`; ``gain`` and ``rounding`` apply to the wv files.
    A keyword that the global function takes for another format, such as
    ``target_format``, is an unknown keyword here and raises ``TypeError``.

    A save that clips samples emits one ``ClippingWarning`` for the call, at the
    caller of this function; see :func:`RsWaveform.write_many`.
    """
    return _write_many(
        items,
        workers=workers,
        target_format="wv",
        scale=scale,
        rounding=rounding,
        gain=gain,
    )
