"""Map the legacy ``Meta`` class to the typed metadata and back.

Both functions are pure: they return new objects and leave their input unchanged.
Values are shared, not copied, so mutable values such as ``marker`` and
``unknown_tags`` are the same objects on both sides.

Each mapping raises ``ValueError`` instead of overwriting a key that already exists.
A ``level_offs`` entry and the ``rms`` and ``peak`` keys may both be present. An
explicit ``rms`` or ``peak`` wins, and the entry fills only a level that is None. Two
different values raise ``ValueError``. ``meta_to_legacy`` accepts ``WvsMeta`` values
too: their ``mwv_*`` keys pass through unchanged.
"""

from typing import Any, Literal, cast, overload

from ..meta import Meta
from .meta_types import IqTarMeta, IqwMeta, NpzMeta, WaveformMeta, WvMeta, WvsMeta


@overload
def meta_from_legacy(meta: Meta, fmt: Literal["wv"]) -> WvMeta: ...


@overload
def meta_from_legacy(meta: Meta, fmt: Literal["wvs"]) -> WvsMeta: ...


@overload
def meta_from_legacy(meta: Meta, fmt: Literal["iqtar"]) -> IqTarMeta: ...


@overload
def meta_from_legacy(meta: Meta, fmt: Literal["iqw"]) -> IqwMeta: ...


@overload
def meta_from_legacy(meta: Meta, fmt: Literal["npz"]) -> NpzMeta: ...


def meta_from_legacy(meta: Meta, fmt: str) -> WaveformMeta:
    """Return the typed metadata of a legacy ``Meta`` for the format ``fmt``.

    ``fmt`` is ``wv`` for one wv segment and ``wvs`` for a multi-segment wv file.
    Every key is kept except the renamed and folded ones:

    - ``iqtar``: ``scalingfactor`` becomes ``full_scale_volts``.
    - ``wv`` and ``wvs``: a ``level_offs`` entry is folded into ``rms`` and ``peak``.
    - ``iqw`` and ``npz``: no renames.

    Raises:
        ValueError: If ``fmt`` is not one of the five format names, if a rename
            target already exists, or if ``rms`` or ``peak`` conflicts with
            ``level_offs``.
    """
    typed: dict[str, Any] = dict(meta.items())
    if fmt == "iqtar":
        _rename(typed, "scalingfactor", "full_scale_volts")
    elif fmt in ("wv", "wvs"):
        _fold_level_offs(typed)
    elif fmt in ("iqw", "npz"):
        pass  # no renames for these formats
    else:
        raise ValueError(f"unknown format {fmt!r}")
    return cast(WaveformMeta, typed)


def meta_to_legacy(meta: WaveformMeta) -> Meta:
    """Return a legacy ``Meta`` holding the keys of ``meta`` and no default keys.

    Unlike ``meta_from_legacy``, this applies the renames regardless of the format
    of ``meta``: ``full_scale_volts`` becomes ``scalingfactor``, and a ``level_offs``
    entry is folded into ``rms`` and ``peak`` by the same rule.

    Raises:
        ValueError: If a rename target already exists, or if ``rms`` or ``peak``
            conflicts with ``level_offs``.
    """
    items: dict[str, Any] = dict(meta)
    _rename(items, "full_scale_volts", "scalingfactor")
    _fold_level_offs(items)
    legacy = Meta(no_defaults=True)
    legacy.update(items)
    return legacy


def _rename(items: dict[str, Any], old: str, new: str) -> None:
    if old in items:
        _ensure_free(items, new)
        items[new] = items.pop(old)


def _fold_level_offs(items: dict[str, Any]) -> None:
    """Replace a ``level_offs`` entry with ``rms`` and ``peak`` values, in place."""
    if "level_offs" not in items:
        return
    entry = items.pop("level_offs")
    level_rms, level_peak = entry if entry is not None else (None, None)
    items["rms"] = _choose_level("rms", items.get("rms"), level_rms)
    items["peak"] = _choose_level("peak", items.get("peak"), level_peak)


def _choose_level(name: str, explicit: Any, from_entry: Any) -> Any:
    """Return the explicit level, or the entry's level when the explicit one is None."""
    if explicit is None:
        return from_entry
    if from_entry is None or from_entry == explicit:
        return explicit
    raise ValueError(
        f"conflicting {name}: {name!r} is {explicit!r} but 'level_offs' gives "
        f"{from_entry!r}"
    )


def _ensure_free(items: dict[str, Any], key: str) -> None:
    if key in items:
        raise ValueError(f"cannot map to {key!r}: the key already exists")
