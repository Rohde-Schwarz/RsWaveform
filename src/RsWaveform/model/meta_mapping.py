"""Map the legacy ``Meta`` class to the typed metadata and back.

Both functions are pure: they return new objects and leave their input unchanged.
Values are shared, not copied, so mutable values such as ``marker`` and
``unknown_tags`` are the same objects on both sides.

A rename raises ``ValueError`` instead of overwriting a key that already exists under
its new name. Several spellings of one value may be present at once: the ``rms`` and
``peak`` keys with a level entry, and the ``marker_mode`` dict with the
``marker_mode_<n>`` keys. The level entry follows the legacy saver: ``level_offs`` is
read when its key is present, even if its value is None, and ``level offs`` is read
only when the ``level_offs`` key is absent. A ``level offs`` key next to a
``level_offs`` key is dropped without being read. Each value is taken from the first
source that is not None, in this order: the typed key or dict entry, then the level
entry. A ``marker_mode_<n>`` key is merged after the dict entry for its number. Two
values that are not the same raise ``ValueError`` that names both sources.

Two ``rms`` or ``peak`` values are the same when both convert with ``float`` and are
equal (two NaNs are the same), so ``"0.5"`` and ``0.5`` do not conflict. Marker modes
are compared with ``==`` only, so ``"1.0"`` and ``"1"`` conflict. The marker modes are
numbered 1 to 4; a ``marker_mode`` dict key must be
an int, or an int-like string such as ``"1"``, from 1 to 4. A ``level_offs`` or
``level offs`` entry is a two-value tuple, list, one-dimensional ndarray, or a string
or bytes with two comma-separated numbers.

``meta_to_legacy`` accepts ``WvsMeta`` values too: their ``mwv_*`` keys pass through
unchanged.
"""

import math
from collections.abc import Callable
from typing import Any, Literal, cast, overload

import numpy as np

from ..legacy.meta import Meta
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
            target already exists, if a level entry is malformed, or if two values
            of ``rms``, ``peak`` or a marker mode conflict.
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
        ValueError: If a rename target already exists, if a level entry is malformed,
            if a ``marker_mode`` key is not 1 to 4, or if two values of ``rms``,
            ``peak`` or a marker mode conflict.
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
    """Replace the level entry with ``rms`` and ``peak`` values, in place.

    The entry is ``level_offs`` if that key is present, even with a None value, and
    ``level offs`` otherwise. The saver ignores ``level offs`` when ``level_offs`` is
    present, so that key is dropped without being read.
    """
    if "level_offs" in items:
        key = "level_offs"
    elif "level offs" in items:
        key = "level offs"
    else:
        return
    entry = items.pop(key)
    items.pop("level offs", None)
    rms, peak = _parse_level_offs(entry, key)
    items["rms"] = _choose(
        "rms", [("'rms'", items.get("rms")), (repr(key), rms)], _same_level
    )
    items["peak"] = _choose(
        "peak", [("'peak'", items.get("peak")), (repr(key), peak)], _same_level
    )


def _parse_level_offs(entry: Any, key: str) -> tuple[float | None, float | None]:
    """Return ``(rms, peak)`` from a level entry stored under ``key``.

    The entry is a ``str`` or ``bytes`` with two comma-separated numbers, or a tuple,
    list or one-dimensional ndarray of two values. ``None`` gives ``(None, None)``, and
    a ``None`` member stays ``None``. Only the entry is converted, with ``float``.

    Raises:
        ValueError: If the entry has another form, does not hold exactly two values,
            or has a member that is not a number. The message names ``key``.
    """
    if entry is None:
        return None, None
    parts = _level_parts(entry)
    if parts is None or len(parts) != 2:
        raise _level_error(key, entry)
    try:
        return _level_number(parts[0]), _level_number(parts[1])
    except (TypeError, ValueError, OverflowError):
        raise _level_error(key, entry) from None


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


def _level_number(value: Any) -> float | None:
    return None if value is None else float(value)


def _level_error(key: str, entry: Any) -> ValueError:
    return ValueError(f"{key} needs two values (rms, peak), got {entry!r}")


def _fold_marker_modes(items: dict[str, Any]) -> None:
    """Merge the ``marker_mode_<n>`` keys into the ``marker_mode`` dict, in place.

    An existing ``marker_mode`` dict comes first in the merge, so its value wins over
    a ``marker_mode_<n>`` key that is not None.
    """
    legacy_present = any(
        f"marker_mode_{number}" in items for number in _MARKER_MODE_NUMBERS
    )
    if not legacy_present and not items.get("marker_mode"):
        return
    typed = items.pop("marker_mode", None) or {}
    sources = _marker_mode_sources(typed)
    for number in _MARKER_MODE_NUMBERS:
        key = f"marker_mode_{number}"
        if key in items:
            sources.setdefault(number, []).append((repr(key), items.pop(key)))
    items["marker_mode"] = {
        number: _choose(f"marker_mode_{number}", found, _same_mode)
        for number, found in sorted(sources.items())
    }


def _unfold_marker_modes(items: dict[str, Any]) -> None:
    """Replace the ``marker_mode`` dict with ``marker_mode_<n>`` keys, in place.

    The ``marker_mode_<n>`` key that a dict entry maps to is an alias of that entry.
    """
    if "marker_mode" not in items:
        return
    modes = items.pop("marker_mode") or {}
    for number, found in sorted(_marker_mode_sources(modes).items()):
        key = f"marker_mode_{number}"
        items[key] = _choose(key, [*found, (repr(key), items.get(key))], _same_mode)


def _marker_mode_sources(modes: dict[Any, Any]) -> dict[int, list[tuple[str, Any]]]:
    """Group the entries of a ``marker_mode`` dict by marker number."""
    sources: dict[int, list[tuple[str, Any]]] = {}
    for key, mode in modes.items():
        sources.setdefault(_marker_number(key), []).append(
            (f"'marker_mode'[{key!r}]", mode)
        )
    return sources


def _marker_number(key: Any) -> int:
    """Return the marker number of a ``marker_mode`` dict key: 1 to 4.

    The key is an int, or an int-like string such as ``"1"``.

    Raises:
        ValueError: If the key is not one of those forms or is outside 1 to 4.
    """
    number = _int_or_none(key)
    if number is None or number not in _MARKER_MODE_NUMBERS:
        raise ValueError(
            f"marker_mode key {key!r} must be an int or int-like string from 1 to 4"
        )
    return number


def _int_or_none(key: Any) -> int | None:
    if isinstance(key, str):
        try:
            return int(key)
        except ValueError:
            return None
    if isinstance(key, int) and not isinstance(key, bool):
        return key
    return None


def _choose(
    name: str, sources: list[tuple[str, Any]], same: Callable[[Any, Any], bool]
) -> Any:
    """Return the first value that is not None, in the order of ``sources``.

    Each source is a ``(label, value)`` pair. The labels name the sources in the
    error message. ``same`` decides whether two values count as the same value.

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
        elif not same(chosen, value):
            raise ValueError(
                f"conflicting {name}: {chosen_label} is {chosen!r} but {label} gives "
                f"{value!r}"
            )
    return chosen


def _same_level(first: Any, second: Any) -> bool:
    """Return whether two ``rms`` or ``peak`` values count as the same level.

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


def _same_mode(first: Any, second: Any) -> bool:
    """Return whether two marker modes are the same. Modes compare with ``==`` only."""
    return bool(first == second)


def _ensure_free(items: dict[str, Any], key: str) -> None:
    if key in items:
        raise ValueError(f"cannot map to {key!r}: the key already exists")
