"""Map the legacy ``Meta`` class to the typed metadata and back.

Both functions are pure: they return new objects and leave their input unchanged.
Values are shared, not copied, so mutable values such as ``marker`` and
``unknown_tags`` are the same objects on both sides.

Each mapping raises ``ValueError`` instead of overwriting a key that already exists.
Two spellings of one value may both be present: a ``level_offs`` entry with the
``rms`` and ``peak`` keys, and ``marker_mode_<n>`` keys with the ``marker_mode``
dict. The typed form wins, and the other spelling fills only a value that is None.
Two different values raise ``ValueError``. ``meta_to_legacy`` accepts ``WvsMeta``
values too: their ``mwv_*`` keys pass through unchanged.
"""

from typing import Any, Literal, cast, overload

from ..meta import Meta
from .meta_types import IqTarMeta, IqwMeta, NpzMeta, WaveformMeta, WvMeta, WvsMeta

_MARKER_MODE_NUMBERS = range(1, 5)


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
    - ``wv`` and ``wvs``: a ``level_offs`` entry is folded into ``rms`` and ``peak``,
      and ``marker_mode_1`` to ``marker_mode_4`` into the ``marker_mode`` dict.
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
        _fold_marker_modes(typed)
    elif fmt in ("iqw", "npz"):
        pass  # no renames for these formats
    else:
        raise ValueError(f"unknown format {fmt!r}")
    return cast(WaveformMeta, typed)


def meta_to_legacy(meta: WaveformMeta) -> Meta:
    """Return a legacy ``Meta`` holding the keys of ``meta`` and no default keys.

    Unlike ``meta_from_legacy``, this applies the renames regardless of the format
    of ``meta``: ``full_scale_volts`` becomes ``scalingfactor``, a ``level_offs``
    entry is folded into ``rms`` and ``peak``, and the ``marker_mode`` dict becomes
    ``marker_mode_<n>`` keys.

    Raises:
        ValueError: If a rename target already exists, or if a level or marker mode
            conflicts with its other spelling.
    """
    items: dict[str, Any] = dict(meta)
    _rename(items, "full_scale_volts", "scalingfactor")
    _fold_level_offs(items)
    _unfold_marker_modes(items)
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
    items["rms"] = _choose("rms", items.get("rms"), "'rms'", level_rms, "'level_offs'")
    items["peak"] = _choose(
        "peak", items.get("peak"), "'peak'", level_peak, "'level_offs'"
    )


def _fold_marker_modes(items: dict[str, Any]) -> None:
    """Replace the ``marker_mode_<n>`` keys with one ``marker_mode`` dict, in place."""
    modes = {}
    for number in _MARKER_MODE_NUMBERS:
        key = f"marker_mode_{number}"
        if key in items:
            modes[number] = items.pop(key)
    if modes:
        _ensure_free(items, "marker_mode")
        items["marker_mode"] = modes


def _unfold_marker_modes(items: dict[str, Any]) -> None:
    """Replace the ``marker_mode`` dict with ``marker_mode_<n>`` keys, in place."""
    if "marker_mode" not in items:
        return
    modes = items.pop("marker_mode") or {}
    for number, mode in modes.items():
        key = f"marker_mode_{number}"
        items[key] = _choose(
            key, mode, f"'marker_mode'[{number}]", items.get(key), f"{key!r}"
        )


def _choose(
    name: str, explicit: Any, explicit_from: str, alias: Any, alias_from: str
) -> Any:
    """Return the explicit value, or the alias when the explicit one is None.

    Raises:
        ValueError: If both values are set and differ. The message names both.
    """
    if explicit is None:
        return alias
    if alias is None or alias == explicit:
        return explicit
    raise ValueError(
        f"conflicting {name}: {explicit_from} is {explicit!r} but {alias_from} gives "
        f"{alias!r}"
    )


def _ensure_free(items: dict[str, Any], key: str) -> None:
    if key in items:
        raise ValueError(f"cannot map to {key!r}: the key already exists")
