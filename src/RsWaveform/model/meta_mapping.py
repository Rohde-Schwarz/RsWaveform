"""Map the legacy ``Meta`` class to the typed metadata and back.

Both functions are pure: they return new objects and leave their input unchanged.
Values are shared, not copied.
"""

from typing import Any, Literal, cast, overload

from ..meta import Meta
from .meta_types import IqTarMeta, IqwMeta, NpzMeta, WaveformMeta, WvMeta


@overload
def meta_from_legacy(meta: Meta, fmt: Literal["wv"]) -> WvMeta: ...


@overload
def meta_from_legacy(meta: Meta, fmt: Literal["iqtar"]) -> IqTarMeta: ...


@overload
def meta_from_legacy(meta: Meta, fmt: Literal["iqw"]) -> IqwMeta: ...


@overload
def meta_from_legacy(meta: Meta, fmt: Literal["npz"]) -> NpzMeta: ...


def meta_from_legacy(meta: Meta, fmt: str) -> WaveformMeta:
    """Return the typed metadata of a legacy ``Meta`` for the format ``fmt``.

    Every key is kept except the renamed ones: for ``iqtar``, ``scalingfactor`` becomes
    ``full_scale_volts``; for ``wv``, ``rms`` and ``peak`` become ``level_offs``.
    """
    typed: dict[str, Any] = dict(meta.items())
    if fmt == "iqtar":
        _rename(typed, "scalingfactor", "full_scale_volts")
    elif fmt == "wv":
        _pack_level_offs(typed)
    return cast(WaveformMeta, typed)


def meta_to_legacy(meta: WaveformMeta) -> Meta:
    """Return a legacy ``Meta`` holding the keys of ``meta`` and no default keys."""
    items: dict[str, Any] = dict(meta)
    _rename(items, "full_scale_volts", "scalingfactor")
    _unpack_level_offs(items)
    legacy = Meta(no_defaults=True)
    legacy.update(items)
    return legacy


def _rename(items: dict[str, Any], old: str, new: str) -> None:
    if old in items:
        items[new] = items.pop(old)


def _pack_level_offs(items: dict[str, Any]) -> None:
    if "rms" in items or "peak" in items:
        items["level_offs"] = (items.pop("rms", None), items.pop("peak", None))


def _unpack_level_offs(items: dict[str, Any]) -> None:
    if "level_offs" in items:
        items["rms"], items["peak"] = items.pop("level_offs")
