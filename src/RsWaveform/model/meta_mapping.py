"""Map the legacy ``Meta`` class to the typed metadata and back.

Both functions are pure: they return new objects and leave their input unchanged.
Values are shared, not copied, so mutable values such as ``marker`` and
``unknown_tags`` are the same objects on both sides.

Each mapping raises ``ValueError`` instead of overwriting a key that already exists.
``meta_to_legacy`` accepts ``WvsMeta`` values too: their ``mwv_*`` keys pass through
unchanged.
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
    Every key is kept except the renamed ones. The renames depend on the format:
    for ``iqtar``, ``scalingfactor`` becomes ``full_scale_volts``; for ``wv`` and
    ``wvs``, ``rms`` and ``peak`` become ``level_offs``, but only when both are
    present. ``iqw`` and ``npz`` have no renames.

    Raises:
        ValueError: If ``fmt`` is not one of the five format names.
    """
    typed: dict[str, Any] = dict(meta.items())
    if fmt == "iqtar":
        _rename(typed, "scalingfactor", "full_scale_volts")
    elif fmt in ("wv", "wvs"):
        _pack_level_offs(typed)
    elif fmt in ("iqw", "npz"):
        pass  # no renames for these formats
    else:
        raise ValueError(f"unknown format {fmt!r}")
    return cast(WaveformMeta, typed)


def meta_to_legacy(meta: WaveformMeta) -> Meta:
    """Return a legacy ``Meta`` holding the keys of ``meta`` and no default keys.

    Unlike ``meta_from_legacy``, this applies the renames regardless of the format
    of ``meta``: ``full_scale_volts`` becomes ``scalingfactor``, and ``level_offs``
    becomes ``rms`` and ``peak``.
    """
    items: dict[str, Any] = dict(meta)
    _rename(items, "full_scale_volts", "scalingfactor")
    _unpack_level_offs(items)
    legacy = Meta(no_defaults=True)
    legacy.update(items)
    return legacy


def _rename(items: dict[str, Any], old: str, new: str) -> None:
    if old in items:
        _ensure_free(items, new)
        items[new] = items.pop(old)


def _pack_level_offs(items: dict[str, Any]) -> None:
    if "rms" in items and "peak" in items:
        _ensure_free(items, "level_offs")
        items["level_offs"] = (items.pop("rms"), items.pop("peak"))


def _unpack_level_offs(items: dict[str, Any]) -> None:
    if "level_offs" in items:
        _ensure_free(items, "rms")
        _ensure_free(items, "peak")
        items["rms"], items["peak"] = items.pop("level_offs")


def _ensure_free(items: dict[str, Any], key: str) -> None:
    if key in items:
        raise ValueError(f"cannot map to {key!r}: the key already exists")
