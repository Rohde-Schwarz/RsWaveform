"""Convert between waveform file formats (issue #16)."""

from __future__ import annotations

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
        source_format: ``wv``, ``iqw``, ``iqtar`` or ``npz``; inferred from the
            suffix if omitted.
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
    src_name = source_format or detect_format(source)
    dst_name = target_format or detect_format(target)
    for name in (src_name, dst_name):
        if name not in _FORMATS:
            raise ValueError(f"unknown format {name!r}")
    # Refuse a wv scale before the source is read, so that no work is done for it.
    options = dict(save_options or {})
    scale = options.pop("scale", None)
    if dst_name == "wv":
        reject_wv_scale(scale)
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

    with deferred_notices() as notices:
        staged = StagedFile(Path(target), write)
    # The saver only noted what it clipped or dropped; the warnings point at the
    # caller of ``convert`` (or of its shortcut). They come before the target is
    # touched, so a filter that turns a warning into an error leaves it unchanged.
    try:
        notices.emit(logical_stacklevel(3, skip=1))
        staged.commit()
    finally:
        staged.discard()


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
