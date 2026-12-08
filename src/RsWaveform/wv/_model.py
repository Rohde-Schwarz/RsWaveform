"""The wv adapter of the typed model.

``decode`` reads a wv file into a ``Waveform`` (one segment) or a
``MultiSegmentWaveform``. ``encode`` writes either of them. ``read_meta`` reads the
metadata alone. ``ADAPTER`` bundles the three for the format registry.

The adapter runs the stock ``Load`` and ``Save`` classes of this package, so a file
decodes to the same samples and encodes to the same bytes as with the legacy classes,
for every option. The classes stay untouched. They are the one place that parses and
writes the file, which includes the payload codec lookup through ``get_codec``: the
adapter never looks a codec up itself and never caches one.

The hooks ``extract_iq`` and ``prepare_data`` replace the payload decode and encode,
as an override of ``Load._extract_iq`` or ``Save._prepare_data`` does in a subclass.
The adapter puts a hook on a throw-away subclass, so the contract of the legacy hooks
holds unchanged:

- ``extract_iq(tags)`` is called with the tag dictionary, and with ``dtype=`` only when
  the dtype is not ``complex64``. A hook that replaces the stock one skips the codec,
  so it must decrypt an encrypted payload itself.
- ``prepare_data(data, scale)`` is called with a legacy ``Storage`` that holds the
  samples and the metadata, and with ``rounding=`` only when it is not
  ``"half_away"``. A hook that does not take ``rounding`` or ``**kwargs`` makes a
  call with another rounding mode raise ``TypeError``. A hook that replaces the stock
  one skips the codec, so it must encrypt the payload itself.

The module is private. The public API does not use it yet.
"""

from __future__ import annotations

import sys
import typing
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .._legacy_view import legacy_view
from .._registry import FormatAdapter
from .._window import checked_window
from ..errors import WvParseError
from ..legacy.storage import Storage
from ..model._equality import _same_value
from ..model.meta_mapping import meta_from_legacy
from ..model.meta_types import WvMeta
from ..model.multi import MultiSegmentWaveform
from ..model.waveform import Waveform, _check_clock
from .load import Load
from .save import Save

__all__ = ["ADAPTER", "decode", "encode", "read_meta"]

# The keys that belong to one segment. Every other key of a multi-segment file is read
# from a tag of the whole file and lives on the container.
_SEGMENT_KEYS = frozenset({"clock", "comment", "rms", "peak"})


def decode(
    source: str | typing.IO | Path,
    *,
    dtype: type | str | np.dtype = np.complex64,
    strict: bool = False,
    offset: int | None = None,
    count: int | None = None,
    extract_iq: Callable[..., np.ndarray] | None = None,
) -> Waveform | MultiSegmentWaveform:
    """Read a wv file into the model.

    A file with one segment gives a ``Waveform``. A file with several segments gives a
    ``MultiSegmentWaveform``. The samples are the ones ``wv.Load`` returns. The
    metadata is the legacy metadata under the typed keys, with these differences:

    - The clock is ``Waveform.clock`` and is not in ``meta``. A file without a CLOCK
      tag gives the ``DefaultClock`` of the legacy defaults.
    - ``marker_mode_1`` to ``marker_mode_4`` are the ``marker_mode`` dict.
    - In a multi-segment file the keys of the whole file (``type``, ``copyright``,
      ``date``, ``samples`` and so on) are in the ``meta`` of the collection. A segment
      holds only ``clock``, ``comment``, ``rms`` and ``peak``; ``split()`` merges the
      file keys back into each part.

    Args:
        source: A path or a binary stream.
        dtype: ``complex64`` (default) or ``complex128``.
        strict: Raise ``WvParseError`` on a deviation from the file specification
            instead of a ``WvSpecWarning``.
        offset: Number of samples to skip. ``None`` means 0.
        count: Number of samples to read. ``None`` means all samples after ``offset``.
            Both are integers that are not negative; a ``bool`` or a float is
            rejected (``Load.load_in_chunks`` accepted ``True`` and a float offset).
            With a ``count`` the window is clamped to the file as in
            ``Load.load_in_chunks``: a ``count`` larger than the file gives the whole
            file, and a window that reaches past the end moves back to the last
            ``count`` samples. With an ``offset`` alone an offset past the end gives
            no samples. A window works for a file with one segment that is not
            encrypted, with the dtype ``complex64``.
        extract_iq: A replacement for ``Load._extract_iq``; see the module docstring.
            ``None`` uses the stock decoder and the payload codec.

    Returns:
        The decoded ``Waveform`` or ``MultiSegmentWaveform``.

    Raises:
        WvParseError: If the file is damaged, or if its clock is not a finite number
            above zero. ``strict`` adds the specification deviations.
        TypeError: If ``offset`` or ``count`` is not an integer or None.
        ValueError: If ``offset`` or ``count`` is negative, or if a window is asked
            for with another dtype or for a multi-segment file.
        EncryptionNotSupportedError: If a window is asked for in an encrypted file.
        CodecNotFoundError: If the payload is encrypted and no codec serves it.
    """
    offset, count = checked_window(offset, count)
    loader = _hooked(Load, "_extract_iq", extract_iq)()
    if offset == 0 and count is None:
        parent = loader.load(source, strict=strict, dtype=dtype)
    elif np.dtype(dtype) != np.dtype(np.complex64):
        raise ValueError("a window of samples is decoded as complex64 only")
    elif count is None:
        # The chunk reader needs a count and moves a window that reaches past the end
        # back into the file. "To the end" therefore reads the file and cuts it here.
        parent = loader.load_in_chunks(source, sys.maxsize, 0, strict=strict)
        storage = parent.storages[0]
        storage.data = storage.data[offset:]
    else:
        parent = loader.load_in_chunks(source, count, offset, strict=strict)
    fmt = "wv" if len(parent.storages) == 1 else "wvs"
    metas = [_typed_meta(storage, fmt) for storage in parent.storages]
    clocks = [meta.pop("clock") for meta in metas]
    for index, clock in enumerate(clocks):
        _require_valid_clock(clock, index if fmt == "wvs" else None)
    if fmt == "wv":
        return Waveform(parent.storages[0].data, clocks[0], metas[0])  # ty: ignore[invalid-argument-type]
    file_meta, part_metas = _file_and_part_meta(metas)
    parts = [
        Waveform(storage.data, clock, part_meta)  # ty: ignore[invalid-argument-type]
        for storage, clock, part_meta in zip(
            parent.storages, clocks, part_metas, strict=True
        )
    ]
    return MultiSegmentWaveform(parts, file_meta)  # ty: ignore[invalid-argument-type]


def encode(
    target: str | typing.IO | Path,
    waveform: Waveform | MultiSegmentWaveform,
    *,
    scale: float | None = None,
    gain: float | None = None,
    rounding: str = "half_away",
    prepare_data: Callable[..., typing.Any] | None = None,
) -> None:
    """Write a ``Waveform`` or a ``MultiSegmentWaveform`` as a wv file.

    The bytes are the ones ``wv.Save`` writes for the same samples and metadata. A
    ``MultiSegmentWaveform`` with one part is written as a file with one segment, as
    ``wv.Save`` does for one storage. The file metadata of a collection applies to
    every segment, and a key the segment holds wins. The typed keys ``rms``, ``peak``
    and ``marker_mode`` are written as their legacy spelling does. The model is not
    changed, also not by a hook.

    A clock that is the ``DefaultClock`` of the legacy defaults is written as 1 GHz
    with a ``UserWarning``, as ``wv.Save`` does.

    Args:
        target: A path or a binary stream. A failing save leaves no partial file.
        waveform: What to write.
        scale: Deprecated code of full scale, as in ``Save.save``; it emits a
            ``DeprecationWarning`` and cannot be combined with ``gain``.
        gain: Factor in (0, 1] that the samples are multiplied by before they map to
            codes at the fixed full scale of 32767. ``None`` means 1.0.
        rounding: ``half_away`` (default), ``half_up`` or ``half_even``.
        prepare_data: A replacement for ``Save._prepare_data``; see the module
            docstring. ``None`` uses the stock encoder and the payload codec.

    Raises:
        TypeError: If ``waveform`` is not a ``Waveform`` or ``MultiSegmentWaveform``
            (the message names the accepted types), or if ``rounding`` is not
            ``half_away`` and the hook accepts no ``rounding``.
        ValueError: If ``gain`` is outside (0, 1], if ``scale`` and ``gain`` are both
            given, if ``rounding`` is unknown, if the samples are not finite, or if
            the metadata does not map to the legacy keys.
        CodecNotFoundError: If the metadata asks for encryption and no codec serves
            the tag.
    """
    ADAPTER.check_accepts(waveform)
    saver = _hooked(Save, "_prepare_data", prepare_data)()
    saver.save(target, legacy_view(waveform), scale, rounding=rounding, gain=gain)  # ty: ignore[invalid-argument-type]


def read_meta(source: str | typing.IO | Path) -> WvMeta:
    """Read the metadata of a wv file without decoding the samples.

    The result is the metadata of the first segment as ``Load.load_meta`` reads it,
    under the typed keys of ``decode``. Unlike the metadata of a decoded ``Waveform``
    it holds the ``clock``, because no waveform carries it.

    Args:
        source: A path or a binary stream.

    Raises:
        WvParseError: If the file is damaged.
    """
    parent = Load().load_meta(source)
    return typing.cast(WvMeta, _typed_meta(parent.storages[0], "wv"))


def _hooked(base: type, name: str, hook: Callable[..., typing.Any] | None) -> type:
    """Return ``base``, or a subclass of it that has ``hook`` as its hook ``name``.

    The hook is stored as a staticmethod, the form of the legacy hooks, so the base
    class sees an override and skips the codec. A hook that is the stock function
    itself is no override.
    """
    if hook is None:
        return base
    return type(f"_Hooked{base.__name__}", (base,), {name: staticmethod(hook)})


def _typed_meta(
    storage: Storage, fmt: typing.Literal["wv", "wvs"]
) -> dict[str, typing.Any]:
    """Return a new typed metadata dict of a legacy storage."""
    return dict(meta_from_legacy(storage.meta, fmt))  # ty: ignore[no-matching-overload]


def _require_valid_clock(clock: typing.Any, segment: int | None) -> None:
    """Raise ``WvParseError`` if a clock read from the file is not a valid clock."""
    try:
        _check_clock(clock)
    except ValueError as exc:
        where = "" if segment is None else f"segment {segment}: "
        raise WvParseError(f"{where}invalid CLOCK in the file: {exc}") from exc


def _file_and_part_meta(
    metas: list[dict[str, typing.Any]],
) -> tuple[dict[str, typing.Any], list[dict[str, typing.Any]]]:
    """Split the metadata of the segments into the file keys and the part keys.

    A key moves to the file metadata when it is not a segment key (``clock``,
    ``comment``, ``rms`` or ``peak``) and every segment holds an equal value for it.
    Everything else stays on its part, so merging the file keys back into a part gives
    the metadata the segment had.
    """
    first = metas[0]
    file_meta = {
        key: value
        for key, value in first.items()
        if key not in _SEGMENT_KEYS
        and all(key in other and _same_value(value, other[key]) for other in metas[1:])
    }
    parts = [
        {key: value for key, value in meta.items() if key not in file_meta}
        for meta in metas
    ]
    return file_meta, parts


ADAPTER = FormatAdapter(
    name="wv",
    accepted_types=(Waveform, MultiSegmentWaveform),
    decode=decode,
    encode=encode,
    read_meta=read_meta,
)
