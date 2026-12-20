"""Convert between waveform file formats (issue #16)."""

from __future__ import annotations

import sys
import typing
from pathlib import Path

from . import iqtar, iqw, npz, wv
from .formats.int16_iq import reject_wv_scale
from .legacy.parent_storage import ParentStorage
from .utility.file_handling import StagedFile
from .utility.save_notices import deferred_notices
from .utility.stacklevel import logical_stacklevel, transparent

_FORMATS = {
    "wv": (wv.Load, wv.Save),
    "iqw": (iqw.Load, iqw.Save),
    "iqtar": (iqtar.Load, iqtar.Save),
    "npz": (npz.Load, npz.Save),
}
_SUFFIXES = {".iq.tar": "iqtar", ".wv": "wv", ".iqw": "iqw", ".npz": "npz"}


def _registered_names() -> frozenset[str]:
    """Return the names of the formats of the registry, without importing it.

    The root package keeps the typed model out of its eager import, and the registry
    imports it. A format can be registered only after the registry module is imported,
    so a process that has not imported it has no registered format, and the module is
    not imported here. This keeps a conversion between built-in formats free of the
    typed model.
    """
    registry = sys.modules.get(f"{__package__}._registry")
    return frozenset(registry.adapter_names()) if registry else frozenset()


def _format_key(name: typing.Any, registered: frozenset[str]) -> typing.Any:
    """Return ``name`` as the key of the built-in table or of the registry.

    A built-in or registered name is matched in lowercase, as ``load`` and ``save``
    match it. Any other name is returned unchanged, so the caller reports it as given.
    """
    lowered = name.lower() if isinstance(name, str) else name
    if lowered in _FORMATS or lowered in registered:
        return lowered
    return name


def detect_format(path: str | Path) -> str:
    """Return the format name of ``path`` (wv, iqw, iqtar or npz) by suffix."""
    name = str(path).lower()
    for suffix, fmt in _SUFFIXES.items():
        if name.endswith(suffix):
            return fmt
    raise ValueError(f"cannot infer the waveform format of {str(path)!r}")


def convert(
    source: str | Path,
    target: str | Path,
    *,
    source_format: str | None = None,
    target_format: str | None = None,
    load_options: typing.Mapping[str, typing.Any] | None = None,
    save_options: typing.Mapping[str, typing.Any] | None = None,
    **meta: typing.Any,
) -> None:
    """Convert a waveform file to another format.

    Sample values are carried over unchanged (full scale +-1.0 for wv). iqw files
    store no clock: converting one to wv or iq.tar needs ``clock=...``, otherwise
    ``ValueError`` is raised and no target file is written.

    Args:
        source: Input file.
        target: Output file.
        source_format: ``wv``, ``iqw``, ``iqtar`` or ``npz``, or a name registered
            with ``RsWaveform.registry.register_format``; inferred from the suffix if
            omitted. Names are matched in lowercase, so ``"WV"`` is ``"wv"``. A
            registered format has no suffix, so pass its name here.
        target_format: Like ``source_format`` for the output.
        load_options: Keyword options for the loader (for example ``strict``).
        save_options: Keyword options for the saver (for example ``gain`` for wv;
            ``scale`` is the iq.tar full-scale voltage; a wv target takes no ``scale``).
        **meta: Metadata to set on all channels, overriding file contents.

    Warns:
        ClippingWarning: A wv target got samples beyond full scale, which were
            clipped.
        ClockNotStoredWarning: An iqw target got a clock other than 1 GHz, which iqw
            cannot store. Both warnings point at the caller of ``convert`` and change
            no byte of the target. They are emitted before the target is replaced, so
            with the filter ``error`` the call raises and the target keeps its old
            content, or does not exist. When the call is interrupted
            (``KeyboardInterrupt`` or any other exception), the staging directory is
            removed before the exception leaves the call.
    """
    registered = _registered_names()
    src_name = _format_key(source_format or detect_format(source), registered)
    dst_name = _format_key(target_format or detect_format(target), registered)
    for name in (src_name, dst_name):
        if name not in _FORMATS and name not in registered:
            raise ValueError(f"unknown format {name!r}")
    # Refuse a wv scale before the source is read, so that no work is done for it.
    options = dict(save_options or {})
    scale = options.pop("scale", None)
    if dst_name == "wv":
        reject_wv_scale(scale)
    if src_name in registered or dst_name in registered:
        _convert_with_registry(
            source, target, src_name, dst_name, load_options, save_options, meta
        )
        return
    scale_option = {} if scale is None else {"scale": scale}
    loader = _FORMATS[src_name][0]()
    saver = _FORMATS[dst_name][1]()
    storage: ParentStorage = loader.load(str(source), **dict(load_options or {}))
    for item in storage.storages:
        item.meta.update(meta)

    def write(staged: Path) -> None:
        if dst_name == "npz":
            # numpy appends ".npz" to bare paths; open the file to keep the exact name
            with open(staged, "wb") as stream:
                saver.save(stream, storage, **scale_option, **options)
        else:
            saver.save(str(staged), storage, **scale_option, **options)

    _write_and_commit(target, write)


@transparent
def _write_and_commit(target: str | Path, write: typing.Callable[[Path], None]) -> None:
    """Stage ``write`` for ``target``, then commit it and emit the notices of the save.

    The saver only noted what it clipped or dropped; the warnings point at the caller
    of ``convert`` (or of its shortcut). They come before the target is touched, so a
    filter that turns a warning into an error leaves it unchanged.
    """
    with deferred_notices() as notices:
        staged = StagedFile(Path(target), write)
    try:
        notices.emit(logical_stacklevel(3, skip=1))
        staged.commit()
    finally:
        staged.discard()


@transparent
def _convert_with_registry(
    source: str | Path,
    target: str | Path,
    src_name: str,
    dst_name: str,
    load_options: typing.Mapping[str, typing.Any] | None,
    save_options: typing.Mapping[str, typing.Any] | None,
    meta: typing.Mapping[str, typing.Any],
) -> None:
    """Convert through the typed API, for a format that the registry holds.

    The source is read by its adapter and the target is encoded by its adapter, as
    ``save`` does, but the notices of the encoder are held here and emitted with the
    frame count of :func:`convert`, so they point at the caller of ``convert``.

    The ``clock`` of ``meta`` is the field ``clock`` of every part, as the typed model
    keeps the sample rate there and not in the metadata; the other keys update the
    metadata of every part.
    """
    from . import _io  # lazy: the typed API imports the format adapters
    from .model.waveform import _check_clock  # lazy: the same reason

    keys = dict(meta)
    sets_clock = "clock" in keys
    clock = keys.pop("clock", None)
    if sets_clock:
        _check_clock(clock)
    waveform = _io.load(source, format=src_name, **dict(load_options or {}))
    for part in waveform.parts:
        part.meta.update(keys)
        if sets_clock:
            part.clock = clock
    options = dict(save_options or {})

    def write(staged: Path) -> None:
        _io.encode_staged(waveform, staged, dst_name, **options)

    _write_and_commit(target, write)


def _shortcut(source_format: str, target_format: str) -> typing.Callable[..., None]:
    @transparent
    def convert_files(
        source: str | Path,
        target: str | Path,
        **meta: typing.Any,
    ) -> None:
        convert(
            source,
            target,
            source_format=source_format,
            target_format=target_format,
            **meta,
        )

    convert_files.__name__ = f"{source_format}2{target_format}"
    convert_files.__doc__ = (
        f"Convert a {source_format} file to {target_format}; see :func:`convert`."
    )
    return convert_files


iqw2iqtar = _shortcut("iqw", "iqtar")
iqw2wv = _shortcut("iqw", "wv")
iqtar2iqw = _shortcut("iqtar", "iqw")
iqtar2wv = _shortcut("iqtar", "wv")
wv2iqw = _shortcut("wv", "iqw")
wv2iqtar = _shortcut("wv", "iqtar")

__all__ = [
    "convert",
    "detect_format",
    "iqtar2iqw",
    "iqtar2wv",
    "iqw2iqtar",
    "iqw2wv",
    "wv2iqtar",
    "wv2iqw",
]
