"""Load and save waveform files as typed model objects.

``RsWaveform.load`` reads a file and returns what it holds: a ``Waveform`` for one
segment or channel, a ``MultiSegmentWaveform`` for a wv file with several segments, a
``MultiChannelWaveform`` for an iq.tar file with several channels. ``RsWaveform.save``
writes any of them. The classmethod ``load`` and the method ``save`` of the model
classes call these functions.

The functions do not decode or encode anything. They find the format, check that the
format can hold the requested type, and call the format adapter, so the samples and
the bytes are those of the adapter. The adapter modules are imported on first use,
because they import the legacy classes, which import the format packages.

The module is named ``io`` like the standard library module, which the root package
keeps under that name for old code: ``RsWaveform.io`` is the standard library module.
Use ``RsWaveform.load`` and ``RsWaveform.save``, or ``from RsWaveform.io import ...``.
"""

from __future__ import annotations

import importlib
import io
import os
from pathlib import Path
from typing import Any, TypeVar, overload

from ._registry import FormatAdapter, adapter_names, get_adapter
from ._types import PathOrStream
from .conversion import detect_format
from .errors import RsWaveformError
from .model.multi import MultiChannelWaveform, MultiSegmentWaveform
from .model.protocol import WaveformLike
from .model.waveform import Waveform
from .utility.file_handling import replace_with_staged

__all__ = ["load", "save"]

_MODEL_TYPES = (Waveform, MultiSegmentWaveform, MultiChannelWaveform)
Model = TypeVar("Model", bound=Waveform | MultiSegmentWaveform | MultiChannelWaveform)

# The formats that ship with the package, in the order the error message lists them.
# Their adapter modules are ``RsWaveform.<name>._model``.
_BUILTIN_FORMATS = ("wv", "iqw", "iqtar", "npz")
# numpy appends ".npz" to a path without that suffix, so a path is written through a
# stream to keep its exact name.
_STREAM_WRITE_FORMATS = frozenset({"npz"})


@overload
def load(
    source: PathOrStream,
    *,
    as_type: None = None,
    format: str | None = None,
    offset: int | None = None,
    count: int | None = None,
    **options: Any,
) -> WaveformLike: ...


@overload
def load(
    source: PathOrStream,
    *,
    as_type: type[Model],
    format: str | None = None,
    offset: int | None = None,
    count: int | None = None,
    **options: Any,
) -> Model: ...


def load(
    source: PathOrStream,
    *,
    as_type: type[Waveform | MultiSegmentWaveform | MultiChannelWaveform] | None = None,
    format: str | None = None,
    offset: int | None = None,
    count: int | None = None,
    **options: Any,
) -> Any:
    """Load a waveform file.

    Without ``as_type`` the result is what the file holds. A wv file with one segment
    and an iq.tar file with one channel give a ``Waveform``. A wv file with several
    segments gives a ``MultiSegmentWaveform``, and an iq.tar file with several channels
    gives a ``MultiChannelWaveform``. An iqw file always gives a ``Waveform``. An npz
    file holds no sign of segments or channels: one entry gives a ``Waveform`` and
    several entries give a ``MultiSegmentWaveform``; ask for ``MultiChannelWaveform``
    with ``as_type`` if the entries are channels.

    With ``as_type`` the result has that type, or the call raises. The classmethods
    ``Waveform.load``, ``MultiSegmentWaveform.load`` and ``MultiChannelWaveform.load``
    call this function with their own class.

    - A file with one part loads as a collection too: the part becomes its only
      segment or channel, and the metadata of the part moves to the collection.
    - A file with several parts does not load as a ``Waveform``: it raises
      ``RsWaveformError`` with a hint to the collection to use.
    - A format can hold only some types: wv holds ``Waveform`` and
      ``MultiSegmentWaveform``, iq.tar holds ``Waveform`` and ``MultiChannelWaveform``,
      iqw holds ``Waveform`` and npz holds all three. Any other type raises
      ``TypeError`` before the file is read.
    - npz entries load as channels only if they have the same length and clock.

    Streams: ``source`` can be a binary file-like object (an ``io.BytesIO``, a file
    opened with ``"rb"``) for wv, iqw, iq.tar and npz. It is read from its current
    position, so rewind it first if you have just written to it. It is not closed. A
    stream has no file name and no suffix, so ``format`` is required; without it the
    call raises ``ValueError``. wv and iqw read a stream that cannot seek (a pipe or a
    socket, where ``seekable()`` is false). iq.tar and npz need to seek and raise
    ``io.UnsupportedOperation`` on such a stream; read the data into an
    ``io.BytesIO`` first.

    Other limits of the formats that have nothing to do with streams: an iqw file
    stores no clock, so the clock of a loaded iqw waveform is the default 1 GHz unless
    you pass ``clock``. A wv file stores int16 samples, so a save and load round trip
    through wv is not sample-exact (see ``save``).

    Args:
        source: A path (``str`` or ``os.PathLike``) or a binary stream. A stream is
            read from its current position and is not closed.
        as_type: ``Waveform``, ``MultiSegmentWaveform``, ``MultiChannelWaveform`` or a
            subclass of one of them. The result is an instance of exactly that class.
            ``None`` returns what the file holds.
        format: ``"wv"``, ``"iqw"``, ``"iqtar"`` or ``"npz"``. ``None`` takes the
            format from the suffix of a path, ignoring case (``.wv``, ``.iqw``,
            ``.iq.tar``, ``.npz``). A stream has no suffix and needs a format.
        offset: The number of samples to skip. ``None`` means 0.
        count: The number of samples to read after ``offset``. ``None`` means all.
            ``offset`` and ``count`` are integers that are not negative; a ``bool``
            is not accepted.
        **options: Options of the format, passed on to its adapter: ``dtype``
            (wv, iqw, iqtar, npz), ``strict`` (wv, iqtar), ``legacy_block_layout``
            (iqtar), ``clock`` (iqw: the file holds none), ``allow_pickle`` (npz).
            An option that the format does not know raises ``TypeError``.

    Returns:
        The loaded object. With ``as_type`` it is an instance of that class.

    Raises:
        TypeError: If ``source`` is not a path or a binary stream (a text stream is
            not accepted), if ``format`` is not a string, if ``as_type`` is not a
            model type, if the format cannot hold ``as_type``, or if an option is
            not known to the format or has the wrong type.
        ValueError: If the format cannot be told from the suffix and ``format`` is
            not given, if the format is unknown, or if the file or an option is
            invalid for the format (see the format adapter).
        RsWaveformError: If ``as_type`` is a ``Waveform`` type and the file holds
            several parts.
        FileNotFoundError: If a path does not exist.
        io.UnsupportedOperation: If an iq.tar or npz ``source`` is a stream that cannot
            seek.

    Example:
        Read an iq.tar file from a pipe or a socket, which cannot seek, through memory:

        >>> import io
        >>> from RsWaveform import Waveform
        >>> data = pipe.read()  # doctest: +SKIP
        >>> waveform = Waveform.load(io.BytesIO(data), format="iqtar")  # doctest: +SKIP
    """
    wanted = _checked_type(as_type)
    location = _checked_location(source, "source", "read")
    adapter = _adapter(_format_name(location, format))
    if wanted is not None:
        _check_holds_type(adapter, wanted)
    if offset is not None:
        options["offset"] = offset
    if count is not None:
        options["count"] = count
    decoded = adapter.decode(location, **options)
    return decoded if wanted is None else _as_type(decoded, wanted)


def save(
    waveform: Waveform | MultiSegmentWaveform | MultiChannelWaveform,
    target: PathOrStream,
    *,
    format: str | None = None,
    **options: Any,
) -> None:
    """Save a waveform to a file.

    A path is written atomically: the data goes to a staged file next to the target,
    which replaces the target when the save has succeeded, so a failing save leaves no
    file and an existing file keeps its content. A stream is written in place, at its
    current position, and is not closed; a failing save can leave a partial write in
    it. The method ``save`` of the model classes calls this function.

    Streams: ``target`` can be a binary file-like object (an ``io.BytesIO``, a file
    opened with ``"wb"``) for wv, iqw, iq.tar and npz. A stream has no file name and
    no suffix, so ``format`` is required; without it the call raises ``ValueError``.
    A save to a stream writes the same bytes as a save to a path, with one exception:
    an iq.tar archive names its members after the file name (``name.xml``), and a
    stream has none, so the members are called ``data.xml`` and
    ``data.complex.1ch.float32`` instead. The content is the same. After the save the
    position of the stream is at the end of what was written.

    Other limits of the formats that have nothing to do with streams: a wv file stores
    int16 samples, so a save and load round trip is not sample-exact. The error of a
    sample is at most about 3e-5 of full scale (1/32767), and each of the real and
    imaginary parts is clipped to the range -1 to 1. ``gain`` (0 < ``gain`` <= 1)
    multiplies the samples before they are stored, so the loaded samples are about
    ``gain`` times the originals; ``scale`` is deprecated for wv. An iqw file stores
    no clock, so a loaded iqw waveform has the default clock of 1 GHz unless ``load``
    is given ``clock``.

    A format can hold only some types: wv holds ``Waveform`` and
    ``MultiSegmentWaveform``, iq.tar holds ``Waveform`` and ``MultiChannelWaveform``,
    iqw holds ``Waveform`` and npz holds all three. Any other type raises
    ``TypeError`` and writes nothing.

    Args:
        waveform: The object to write.
        target: A path (``str`` or ``os.PathLike``) or a binary stream. An existing
            file is replaced.
        format: ``"wv"``, ``"iqw"``, ``"iqtar"`` or ``"npz"``. ``None`` takes the
            format from the suffix of a path, ignoring case (``.wv``, ``.iqw``,
            ``.iq.tar``, ``.npz``). A stream has no suffix and needs a format.
        **options: Options of the format, passed on to its adapter: ``gain`` and
            ``rounding`` (wv), ``legacy_block_layout`` (iqtar), ``dtype`` (npz).
            ``scale`` is deprecated for wv and means the volts of the full scale for
            iq.tar; iqw and npz ignore ``gain`` and ``scale`` with a warning. An
            option that the format does not know raises ``TypeError``.

    Raises:
        TypeError: If ``waveform`` is not a model object, if ``target`` is not a path
            or a binary stream (a text stream is not accepted), if ``format`` is not
            a string, if the format cannot hold the type of ``waveform``, or if an
            option is not known to the format or has the wrong type.
        ValueError: If the format cannot be told from the suffix and ``format`` is
            not given, if the format is unknown, or if the waveform or an option is
            invalid for the format (see the format adapter).
        FileNotFoundError: If the directory of a path does not exist.

    Example:
        Save to memory and read it back:

        >>> import io
        >>> import numpy as np
        >>> from RsWaveform import Waveform
        >>> waveform = Waveform(np.zeros(8, dtype=np.complex64), 1e6)
        >>> buffer = io.BytesIO()
        >>> waveform.save(buffer, format="wv")
        >>> _ = buffer.seek(0)
        >>> loaded = Waveform.load(buffer, format="wv")
    """
    if not isinstance(waveform, _MODEL_TYPES):
        raise TypeError(
            "waveform must be a Waveform, MultiSegmentWaveform or "
            f"MultiChannelWaveform, got {type(waveform).__name__}"
        )
    location = _checked_location(target, "target", "write")
    adapter = _adapter(_format_name(location, format))
    adapter.check_accepts(waveform)
    if not isinstance(location, str):
        adapter.encode(location, waveform, **options)
        return
    _replace_file(Path(location), adapter, waveform, options)


def _replace_file(
    path: Path, adapter: FormatAdapter, waveform: object, options: dict[str, Any]
) -> None:
    """Write ``waveform`` to a staged file and move it to ``path``."""

    def write(staged: Path) -> None:
        if adapter.name in _STREAM_WRITE_FORMATS:
            with open(staged, "wb") as stream:
                adapter.encode(stream, waveform, **options)
        else:
            adapter.encode(str(staged), waveform, **options)

    replace_with_staged(path, write)


def _checked_type(
    as_type: object,
) -> type[Waveform | MultiSegmentWaveform | MultiChannelWaveform] | None:
    """Return ``as_type`` if it is None or a model type, else raise ``TypeError``."""
    if as_type is None:
        return None
    if isinstance(as_type, type) and issubclass(as_type, _MODEL_TYPES):
        return as_type
    raise TypeError(
        "as_type must be Waveform, MultiSegmentWaveform, MultiChannelWaveform or a "
        f"subclass of one of them, got {as_type!r}"
    )


def _checked_location(value: object, role: str, method: str) -> str | Any:
    """Return a path as ``str`` or a stream as given; raise ``TypeError`` otherwise."""
    if isinstance(value, (str, os.PathLike)):
        path = os.fspath(value)
        if isinstance(path, str):
            return path
    elif isinstance(value, io.TextIOBase):
        raise TypeError(f"{role} must be a binary stream, not a text stream")
    elif callable(getattr(value, method, None)):
        return value
    raise TypeError(
        f"{role} must be a path or a binary stream, got {type(value).__name__}"
    )


def _format_name(location: object, format: object) -> str:
    """Return the format name: the given one, or the one of the suffix of a path."""
    if format is not None:
        if not isinstance(format, str):
            raise TypeError(f"format must be a string, got {type(format).__name__}")
        return format
    if isinstance(location, str):
        try:
            return detect_format(location)
        except ValueError as exc:
            raise ValueError(f"{exc}; pass format= to name it") from None
    raise ValueError("a stream has no suffix; pass format=, for example format='wv'")


def _adapter(name: str) -> FormatAdapter:
    """Return the registered adapter, or the adapter of a format that ships here."""
    try:
        return get_adapter(name)
    except ValueError:
        if name not in _BUILTIN_FORMATS:
            known = ", ".join(dict.fromkeys([*_BUILTIN_FORMATS, *adapter_names()]))
            raise ValueError(
                f"unknown format {name!r}; known formats: {known}"
            ) from None
    module = importlib.import_module(f".{name}._model", __package__)
    return module.ADAPTER


def _check_holds_type(adapter: FormatAdapter, wanted: type) -> None:
    """Raise ``TypeError`` if the format cannot hold ``wanted``."""
    if any(issubclass(wanted, accepted) for accepted in adapter.accepted_types):
        return
    accepted = ", ".join(kind.__name__ for kind in adapter.accepted_types)
    raise TypeError(
        f"{adapter.name} files cannot hold {wanted.__name__}; "
        f"accepted types: {accepted}"
    )


def _as_type(decoded: Any, wanted: type[Any]) -> Any:
    """Return ``decoded`` as an instance of ``wanted``, or raise ``RsWaveformError``."""
    if issubclass(wanted, Waveform):
        return _as_waveform(decoded, wanted)
    if isinstance(decoded, Waveform):
        # The one part becomes the only segment or channel; its metadata is the
        # metadata of the file, as in a file with several parts.
        return wanted.join([Waveform(decoded.iq, decoded.clock, {})], decoded.meta)
    if type(decoded) is wanted:
        return decoded
    return wanted.join(decoded.parts(), decoded.meta)


def _as_waveform(decoded: Any, wanted: type[Waveform]) -> Waveform:
    """Return the single waveform that the file holds as ``wanted``."""
    if not isinstance(decoded, Waveform):
        kind, name = (
            ("channels", "MultiChannelWaveform")
            if isinstance(decoded, MultiChannelWaveform)
            else ("segments", "MultiSegmentWaveform")
        )
        raise RsWaveformError(
            f"the file holds {len(decoded)} {kind}, not one waveform; "
            f"use {name}.load to read all of them"
        )
    if type(decoded) is wanted:
        return decoded
    return wanted(decoded.iq, decoded.clock, decoded.meta)
