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

import math
from typing import Any, Literal, cast, overload

import numpy as np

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


_LEVEL_OFFS_KEYS = ("level_offs", "level offs")


def _fold_level_offs(items: dict[str, Any]) -> None:
    """Replace the level entries with ``rms`` and ``peak`` values, in place.

    The saver reads both spellings of the key, ``level_offs`` and ``level offs``.
    """
    entries = [(key, items.pop(key)) for key in _LEVEL_OFFS_KEYS if key in items]
    if not entries:
        return
    parsed = [(repr(key), _parse_level_offs(entry)) for key, entry in entries]
    entry_rms = [(label, levels[0]) for label, levels in parsed]
    entry_peak = [(label, levels[1]) for label, levels in parsed]
    items["rms"] = _choose("rms", [("'rms'", items.get("rms")), *entry_rms])
    items["peak"] = _choose("peak", [("'peak'", items.get("peak")), *entry_peak])


def _parse_level_offs(entry: Any) -> tuple[float | None, float | None]:
    """Return ``(rms, peak)`` from a ``level_offs`` entry.

    The entry is a ``str`` or ``bytes`` with two comma-separated numbers, or a tuple,
    list or one-dimensional ndarray of two values. ``None`` gives ``(None, None)``, and
    a ``None`` member stays ``None``. Other members are converted with ``float``.

    Raises:
        ValueError: If the entry has another form, does not hold exactly two values,
            or has a member that is not a number.
    """
    if entry is None:
        return None, None
    parts = _level_parts(entry)
    if parts is None or len(parts) != 2:
        raise _level_error(entry)
    return _level_number(parts[0], entry), _level_number(parts[1], entry)


def _level_parts(entry: Any) -> list[Any] | None:
    """Return the members of a level entry, or None for a form that is not accepted."""
    if isinstance(entry, bytes):
        entry = entry.decode(errors="replace")
    if isinstance(entry, str):
        return entry.split(",")
    if isinstance(entry, np.ndarray):
        return entry.tolist() if entry.ndim == 1 else None
    if isinstance(entry, (tuple, list)):
        return list(entry)
    return None


def _level_number(value: Any, entry: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        raise _level_error(entry) from None


def _level_error(entry: Any) -> ValueError:
    return ValueError(f"level_offs needs two values (rms, peak), got {entry!r}")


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
            key, [(f"'marker_mode'[{number}]", mode), (repr(key), items.get(key))]
        )


def _choose(name: str, sources: list[tuple[str, Any]]) -> Any:
    """Return the first value that is not None, in the order of ``sources``.

    Each source is a ``(label, value)`` pair. The labels name the sources in the
    error message.

    Raises:
        ValueError: If another source has a value that differs from the chosen one.
            The message names both sources.
    """
    chosen_label, chosen = None, None
    for label, value in sources:
        if value is None:
            continue
        if chosen_label is None:
            chosen_label, chosen = label, value
        elif not _same(chosen, value):
            raise ValueError(
                f"conflicting {name}: {chosen_label} is {chosen!r} but {label} gives "
                f"{value!r}"
            )
    return chosen


def _same(first: Any, second: Any) -> bool:
    """Return whether two values count as the same value in a conflict check.

    Two values that both convert with ``float`` are compared as floats, so ``"0.5"``
    and ``0.5`` are the same, and two NaNs are the same. Other values are compared
    with ``==``.
    """
    try:
        first_number, second_number = float(first), float(second)
    except (TypeError, ValueError, OverflowError):
        return bool(first == second)
    if math.isnan(first_number) and math.isnan(second_number):
        return True
    return first_number == second_number


def _ensure_free(items: dict[str, Any], key: str) -> None:
    if key in items:
        raise ValueError(f"cannot map to {key!r}: the key already exists")
