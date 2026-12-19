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

This module is private. Use ``RsWaveform.load`` and ``RsWaveform.save``; the
functions report ``RsWaveform`` as their module, so reprs, pickles and the generated
documentation show the public path. The root namespace keeps the standard library
module ``io`` under that name, as in 0.6.0.

``from RsWaveform import *`` binds ``load`` and ``save``. After ``from numpy import *``
they replace ``numpy.load`` and ``numpy.save``; import the names you need instead.
"""

from __future__ import annotations

import errno
import importlib
import inspect
import io
import os
import tarfile
import zipfile
from pathlib import Path
from typing import Any, TypeAlias, TypeVar, overload

from ._registry import FormatAdapter, adapter_names, get_adapter
from ._types import PathOrStream
from ._window import checked_window
from .conversion import detect_format
from .errors import RsWaveformError, WaveformFileError
from .model.multi import MultiChannelWaveform, MultiSegmentWaveform, _merge_meta
from .model.waveform import Waveform
from .utility.file_handling import replace_with_staged
from .utility.stacklevel import transparent

__all__ = ["load", "save"]

_MODEL_TYPES = (Waveform, MultiSegmentWaveform, MultiChannelWaveform)
_AnyModel: TypeAlias = Waveform | MultiSegmentWaveform | MultiChannelWaveform
_Model = TypeVar("_Model", bound=_AnyModel)

# The formats that ship with the package, in the order the error message lists them.
# Their adapter modules are ``RsWaveform.<name>._model``.
_BUILTIN_FORMATS = ("wv", "iqw", "iqtar", "npz")
# numpy appends ".npz" to a path without that suffix, so a path is written through a
# stream to keep its exact name.
_STREAM_WRITE_FORMATS = frozenset({"npz"})
# The start of the name of the staging directory of ``replace_with_staged``.
_STAGING = ".rswaveform-"
# What a decoder raises for content that is not a file of its format. An ``OSError``
# (a missing file, a stream that cannot seek) and an ``RsWaveformError`` are not
# content problems and pass through.
_CONTENT_ERRORS = (tarfile.TarError, zipfile.BadZipFile, EOFError, ValueError)


@overload
def load(
    source: PathOrStream,
    /,
    *,
    as_type: None = None,
    format: str | None = None,
    offset: int | None = None,
    count: int | None = None,
    **options: Any,
) -> _AnyModel: ...


@overload
def load(
    source: PathOrStream,
    /,
    *,
    as_type: type[_Model],
    format: str | None = None,
    offset: int | None = None,
    count: int | None = None,
    **options: Any,
) -> _Model: ...


def load(
    source: PathOrStream,
    /,
    *,
    as_type: type[_AnyModel] | None = None,
    format: str | None = None,
    offset: int | None = None,
    count: int | None = None,
    **options: Any,
) -> Any:
    """Load a waveform file.

    Without ``as_type`` the result is what the file holds, one of the three model
    types (a closed union, so ``match`` and ``isinstance`` narrow it, and ``save``
    accepts it). A wv file with one segment
    and an iq.tar file with one channel give a ``Waveform``. A wv file with several
    segments gives a ``MultiSegmentWaveform``, and an iq.tar file with several channels
    gives a ``MultiChannelWaveform``. An iqw file always gives a ``Waveform``. An npz
    file written by ``save`` from a collection says whether its entries are segments or
    channels, so it loads as that collection, also with one entry, and with its file
    metadata. An npz file without that sign (written before it existed, or by the
    legacy ``Save``) gives a ``Waveform`` for one entry and a ``MultiSegmentWaveform``
    for several; ask for ``MultiChannelWaveform`` with ``as_type`` if the entries are
    channels. An npz file whose sign this version does not know gives a
    ``UserWarning`` and loads like a file without one. A member of that kind that is
    not an array makes the call raise ``WaveformFileError``.

    With ``as_type`` the result has that type, or the call raises. The classmethods
    ``Waveform.load``, ``MultiSegmentWaveform.load`` and ``MultiChannelWaveform.load``
    call this function with their own class.

    - A file with one part loads as a collection too: the part becomes its only
      segment or channel. The format decides where its metadata goes, as for a file
      with several parts: wv keeps ``comment``, ``rms`` and ``peak`` on the part and
      the other keys on the collection, npz keeps all of it on the part (an npz file
      that was saved from a collection keeps the file metadata on the collection),
      and iq.tar keeps all of it on the collection. The sample rate is the field
      ``clock`` of each part, not a ``clock`` key of its ``meta``.
    - A file with several parts does not load as a ``Waveform``: it raises
      ``RsWaveformError`` with a hint to the collection to use. An npz file of a
      collection with one entry loads as a ``Waveform`` with the file metadata merged
      into its metadata, and a key of the entry wins.
    - ``as_type`` wins over the sign of an npz file: ``MultiSegmentWaveform`` reads
      channels as segments, and ``MultiChannelWaveform`` reads segments as channels if
      they have the same length and clock.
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
        format: ``"wv"``, ``"iqw"``, ``"iqtar"`` or ``"npz"``, in any letter case.
            ``None`` takes the format from the suffix of a path, ignoring case
            (``.wv``, ``.iqw``, ``.iq.tar``, ``.npz``). A stream has no suffix and
            needs a format.
        offset: The number of samples to skip. ``None`` means 0.
        count: The number of samples to read after ``offset``. ``None`` means all.
            ``offset`` and ``count`` are integers that are not negative; a ``bool``
            is not accepted.
        **options: Options of the format, passed on to its adapter: ``dtype``
            (wv, iqw, iqtar: ``complex64`` or ``complex128``; npz: a complex or float
            type), ``strict`` (wv, iqtar), ``legacy_block_layout`` (iqtar), ``clock``
            (iqw: the file holds none), ``allow_pickle`` (npz). The values are checked
            before the file is opened. An option that the format does not know, and
            every hook or other internal parameter of an adapter, raises ``TypeError``,
            and the message names the format and lists the options above.

    Returns:
        The loaded object: a ``Waveform``, a ``MultiSegmentWaveform`` or a
        ``MultiChannelWaveform``. With ``as_type`` it is an instance of that class.

    Raises:
        TypeError: If ``source`` is not a path or a binary stream (a text stream is
            not accepted), if ``format`` is not a string, if ``as_type`` is not a
            model type, if the format cannot hold ``as_type``, or if an option is
            not known to the format or has the wrong type.
        ValueError: If the format cannot be told from the suffix and ``format`` is
            not given, if the format is unknown, or if ``offset``, ``count`` or
            ``dtype`` has an invalid value (this is not reported as an unreadable
            file).
        WaveformFileError: (a ``ValueError``) If the decoder of the format fails on
            the content, for example an empty or damaged file or a file of another
            format. The message names the format and the path, and the original
            exception is the ``__cause__``. This includes an iq.tar file that is not
            a readable tar archive. A wv file with a damaged structure raises
            ``WvParseError``, and an iq.tar archive with a damaged XML or a missing
            data member raises ``IqTarParseError``; both name the problem and are
            ``ValueError`` too. An empty iqw file is a valid file with no samples.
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
    _check_options(adapter, "load", options)
    if offset is not None:
        options["offset"] = offset
    if count is not None:
        options["count"] = count
    _check_values(adapter, options)
    if (
        wanted is not None
        and not issubclass(wanted, Waveform)
        and _takes_as_type(adapter)
    ):
        # The adapter splits the metadata of a one-part file as the format does.
        options["as_type"] = wanted
    decoded = _decode(adapter, location, options)
    return decoded if wanted is None else _as_type(decoded, wanted)


@transparent
def save(
    waveform: _AnyModel,
    target: PathOrStream,
    /,
    *,
    format: str | None = None,
    **options: Any,
) -> None:
    """Save a waveform to a file.

    A path is written atomically: the data goes to a staged file next to the target,
    which replaces the target when the save has succeeded, so a failing save leaves no
    file and an existing file keeps its content. A symbolic link is resolved first,
    so the file it points to is replaced and the link stays. The mode, owner and hard
    links of an existing file are not carried over to the new file. A directory as the
    target raises ``IsADirectoryError`` before anything is encoded, and an error of the
    file system names the target, not the staged file. A stream is written in place,
    at its current position, and is not closed; a failing save can leave a partial
    write in it. The method ``save`` of the model classes calls this function.

    Streams: ``target`` can be a binary file-like object (an ``io.BytesIO``, a file
    opened with ``"wb"``) for wv, iqw, iq.tar and npz. A stream has no file name and
    no suffix, so ``format`` is required; without it the call raises ``ValueError``.
    A save to a stream writes the same bytes as a save to a path for wv and iqw. For
    iq.tar the content is the same, but the members of the archive are named after
    the file name (``name.xml``) and a stream has none, so they are called
    ``data.xml`` and ``data.complex.1ch.float32`` instead. An npz file is a zip
    archive, so its bytes differ when the stream is not at position 0 (the offsets
    inside the zip shift) and when the stream cannot seek (the zip then uses data
    descriptors); the arrays it holds are the same, and the output is deterministic.
    After the save the position of the stream is at the end of what was written.
    wv, iqw and npz can be written to a stream that cannot seek; iq.tar needs to seek
    and raises ``io.UnsupportedOperation`` on such a stream, so save it to an
    ``io.BytesIO`` and write ``getvalue()`` to the stream.

    Other limits of the formats that have nothing to do with streams: a wv file stores
    int16 samples, so a save and load round trip is not sample-exact. The error of a
    sample is at most about 3e-5 of full scale (1/32767), and each of the real and
    imaginary parts is clipped to the range -1 to 1. ``gain`` (0 < ``gain`` <= 1)
    multiplies the samples before they are stored, so the loaded samples are about
    ``gain`` times the originals; ``scale`` is deprecated for wv. An iqw file stores
    no clock, so a loaded iqw waveform has the default clock of 1 GHz unless ``load``
    is given ``clock`` (a save with another clock warns, see below).

    For iq.tar, ``Waveform.iq`` holds volts. ``save(w)`` writes
    ``w.meta["full_scale_volts"]`` as the ``ScalingFactor`` and stores the samples
    normalized by it (divided by it), so a loaded iq.tar waveform saves to a file that
    loads with the same ``full_scale_volts`` and the same samples, within the precision
    of the stored samples (float32 for float32 and integer payloads). A
    ``full_scale_volts`` that is 0 or infinite at the precision of the samples (such
    as one above the float32 maximum for ``complex64``), or that makes a finite sample
    overflow, raises ``ValueError``; one that is neither a real number nor a numeric
    text raises ``TypeError``. Finite nonzero samples that the division makes too
    small for the stored type are stored as 0, with a ``ZeroedSamplesWarning``
    before anything is written. A file whose factor and values need ``complex128``
    loads correctly only at ``complex128``: a load at ``complex64`` multiplies at
    float32 precision and can give infinite or NaN samples for it.
    ``save(w, scale=w.meta["full_scale_volts"])`` instead writes the samples unchanged,
    and so applies the factor a second time on the next load: ``scale`` is the factor
    of samples that are stored as they are.

    A format can hold only some types: wv holds ``Waveform`` and
    ``MultiSegmentWaveform``, iq.tar holds ``Waveform`` and ``MultiChannelWaveform``,
    iqw holds ``Waveform`` and npz holds all three. Any other type raises
    ``TypeError`` and writes nothing.

    An npz file of a collection records whether its parts are segments or channels
    and holds the file metadata of the collection, so ``load`` returns the same type
    with the same metadata. Readers of earlier versions ignore both and see the parts
    without the file metadata; the samples and the clocks are the same.

    Args:
        waveform: The object to write.
        target: A path (``str`` or ``os.PathLike``) or a binary stream. An existing
            file is replaced.
        format: ``"wv"``, ``"iqw"``, ``"iqtar"`` or ``"npz"``, in any letter case.
            ``None`` takes the format from the suffix of a path, ignoring case
            (``.wv``, ``.iqw``, ``.iq.tar``, ``.npz``). A stream has no suffix and
            needs a format.
        **options: Options of the format, passed on to its adapter: ``gain`` and
            ``rounding`` (wv), ``legacy_block_layout`` (iqtar), ``dtype`` (npz).
            ``scale`` is deprecated for wv and means the volts of the full scale for
            iq.tar; iqw and npz ignore ``gain`` and ``scale`` with a warning. An
            option that the format does not know, and every hook or other internal
            parameter of an adapter, raises ``TypeError``, and the message names the
            format and lists the options above.

    Warns:
        ClippingWarning: A wv save clipped samples beyond full scale (the real or
            imaginary part, after ``gain``, rounds outside the int16 range). The
            warning names the number of clipped values, the peak in times full scale
            and a remedy; a multi-segment save warns once for all segments. The bytes
            of the file do not change.
        ClockNotStoredWarning: An iqw save got a clock other than 1 GHz, which iqw
            cannot store, so a load gives the default clock back.
        ZeroedSamplesWarning: An iq.tar save without ``scale`` divided finite
            nonzero samples by ``full_scale_volts`` and stored them as 0, because
            they are too small for the stored type. All warnings point at the line
            that calls ``save``, not at a line inside the package. Silence one with
            ``warnings.filterwarnings("ignore", category=ClippingWarning)``, or
            this one with
            ``warnings.filterwarnings("ignore", category=ZeroedSamplesWarning)``;
            with the filter ``error`` the save raises and a path target gets no file.

    Raises:
        TypeError: If ``waveform`` is not a model object, if ``target`` is not a path
            or a binary stream (a text stream is not accepted), if ``format`` is not
            a string, if the format cannot hold the type of ``waveform``, or if an
            option is not known to the format or has the wrong type.
        ValueError: If the format cannot be told from the suffix and ``format`` is
            not given, if the format is unknown, or if the waveform or an option is
            invalid for the format (see the format adapter).
        FileNotFoundError: If the directory of a path does not exist.
        IsADirectoryError: If the path is a directory.
        io.UnsupportedOperation: If the format is iq.tar and ``target`` is a stream
            that cannot seek.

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
    if isinstance(location, str) and Path(os.path.realpath(location)).is_dir():
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), location)
    adapter = _adapter(_format_name(location, format))
    adapter.check_accepts(waveform)
    _check_options(adapter, "save", options)
    if not isinstance(location, str):
        adapter.encode(location, waveform, **options)
        return
    _replace_file(location, adapter, waveform, options)


load.__module__ = save.__module__ = "RsWaveform"


@transparent
def _replace_file(
    location: str, adapter: FormatAdapter, waveform: object, options: dict[str, Any]
) -> None:
    """Write ``waveform`` to a staged file and move it to the file ``location`` names.

    A symbolic link is resolved first, so the file behind it is replaced. A file
    system error that names the staged file is raised again naming ``location``.
    """
    path = Path(os.path.realpath(location))

    @transparent
    def write(staged: Path) -> None:
        _encode_path(adapter, staged, waveform, options)

    try:
        replace_with_staged(path, write)
    except OSError as exc:
        if exc.errno is None or not _names_staged_file(exc):
            raise
        raise type(exc)(exc.errno, exc.strerror, location) from None


@transparent
def _encode_path(
    adapter: FormatAdapter, path: Path, waveform: object, options: dict[str, Any]
) -> None:
    """Encode ``waveform`` to the file ``path``, a path that is written in place."""
    if adapter.name in _STREAM_WRITE_FORMATS:
        with open(path, "wb") as stream:
            adapter.encode(stream, waveform, **options)
    else:
        adapter.encode(str(path), waveform, **options)


@transparent
def encode_staged(
    waveform: _AnyModel, staged: Path, format: str, **options: Any
) -> None:
    """Encode ``waveform`` to ``staged``, a path in a staging directory of the caller.

    This is the encoding half of :func:`save` for a caller that stages and moves the
    files itself, such as ``write_many``: it checks the type and the options as
    ``save`` does, then writes to ``staged`` in place. It makes no staging directory
    of its own and never touches another path. A warning of the encoder goes to the
    notices scope the caller has opened, or is emitted if there is none.

    Args:
        waveform: The object to write.
        staged: The path to write; its directory exists.
        format: The format name, in any letter case.
        **options: The options of ``save`` for the format.

    Raises:
        TypeError: If ``waveform`` is not a model object, the format cannot hold its
            type, or an option is unknown to the format.
        ValueError: If the format is unknown or the waveform or an option is invalid.
    """
    if not isinstance(waveform, _MODEL_TYPES):
        raise TypeError(
            "waveform must be a Waveform, MultiSegmentWaveform or "
            f"MultiChannelWaveform, got {type(waveform).__name__}"
        )
    adapter = _adapter(_format_name(str(staged), format))
    adapter.check_accepts(waveform)
    _check_options(adapter, "save", options)
    _encode_path(adapter, staged, waveform, options)


def _names_staged_file(exc: OSError) -> bool:
    """Return True if the error names a file in a staging directory."""
    names = (exc.filename, exc.filename2)
    return any(
        name is not None and Path(os.fsdecode(name)).parent.name.startswith(_STAGING)
        for name in names
    )


def _checked_type(
    as_type: object,
) -> type[_AnyModel] | None:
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
    """Return the adapter of ``name``, given in any letter case.

    A registered adapter wins over the adapter of a format that ships with the
    package. The public ``register_format`` refuses a built-in name; a private
    adapter registered under one, such as ``"wv"`` in ``RsWaveform._registry``,
    replaces the built-in format for ``load`` and ``save``. A registered name is
    tried as given before it is lower-cased.
    """
    for candidate in dict.fromkeys([name, name.lower()]):
        try:
            return get_adapter(candidate)
        except ValueError:
            if candidate in _BUILTIN_FORMATS:
                module = importlib.import_module(f".{candidate}._model", __package__)
                return module.ADAPTER
    known = ", ".join(dict.fromkeys([*_BUILTIN_FORMATS, *adapter_names()]))
    raise ValueError(f"unknown format {name!r}; known formats: {known}") from None


def _decode(adapter: FormatAdapter, location: Any, options: dict[str, Any]) -> Any:
    """Decode ``location``; a content failure raises ``WaveformFileError``."""
    try:
        return adapter.decode(location, **options)
    except (RsWaveformError, OSError):
        raise
    except _CONTENT_ERRORS as exc:
        where = f"file {location!r}" if isinstance(location, str) else "a stream"
        raise WaveformFileError(
            f"cannot read {where} as {adapter.name}: {exc}"
        ) from exc


def _check_options(adapter: FormatAdapter, verb: str, options: dict[str, Any]) -> None:
    """Raise ``TypeError`` naming the format if ``options`` has an unknown name.

    The accepted names are the parameters of the adapter function after the file (and
    the waveform, for ``save``). An adapter function with ``**kwargs`` accepts all.
    """
    function = adapter.decode if verb == "load" else adapter.encode
    parameters = _parameters(function)
    if parameters is None:
        return
    if any(parameter.kind is parameter.VAR_KEYWORD for parameter in parameters):
        return
    named = [
        parameter.name
        for parameter in parameters[1 if verb == "load" else 2 :]
        if parameter.kind in (parameter.KEYWORD_ONLY, parameter.POSITIONAL_OR_KEYWORD)
        and not _is_internal(adapter, parameter.name)
    ]
    unknown = [name for name in options if name not in named]
    if not unknown:
        return
    hidden = {"as_type", "offset", "count"} if verb == "load" else set()
    listed = ", ".join(name for name in named if name not in hidden) or "none"
    raise TypeError(
        f"{adapter.name} {verb} does not take {', '.join(map(repr, unknown))}; "
        f"options: {listed}"
    )


def _is_internal(adapter: FormatAdapter, name: str) -> bool:
    """Return True for a hook or another internal parameter of the adapter.

    The legacy classes pass these to the adapter functions directly. The public
    ``load`` and ``save`` neither accept nor list them.
    """
    return name.startswith("_") or name in adapter.internal_options


def _check_values(adapter: FormatAdapter, options: dict[str, Any]) -> None:
    """Raise ``ValueError`` or ``TypeError`` for a bad option value, before decoding.

    The errors are not wrapped: a bad ``offset`` or ``dtype`` is the fault of the
    call, not of the file.
    """
    checked_window(options.get("offset"), options.get("count"))
    if adapter.check_load is not None:
        adapter.check_load(**options)


def _parameters(function: Any) -> list[inspect.Parameter] | None:
    """Return the parameters of ``function``, or None if they cannot be inspected."""
    try:
        return list(inspect.signature(function).parameters.values())
    except (TypeError, ValueError):
        return None


def _takes_as_type(adapter: FormatAdapter) -> bool:
    """Return True if ``adapter.decode`` names an ``as_type`` parameter itself.

    A ``**kwargs`` catch-all does not count: such a decoder gets no ``as_type`` and
    the generic conversion applies.
    """
    parameters = _parameters(adapter.decode)
    return parameters is not None and any(
        parameter.name == "as_type"
        and parameter.kind in (parameter.KEYWORD_ONLY, parameter.POSITIONAL_OR_KEYWORD)
        for parameter in parameters[1:]
    )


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
        # Generic rule for an adapter that has no ``as_type`` of its own: the one
        # part becomes the only segment or channel, and its metadata is the
        # metadata of the file.
        return wanted.join([Waveform(decoded.iq, decoded.clock, {})], decoded.meta)
    if type(decoded) is wanted:
        return decoded
    return wanted.join(decoded.parts, decoded.meta)


def _as_waveform(decoded: Any, wanted: type[Waveform]) -> Waveform:
    """Return the single waveform that the file holds as ``wanted``."""
    if not isinstance(decoded, Waveform) and len(decoded) == 1:
        # A collection of one part (an npz file with a layout): the part, with the
        # file metadata merged in as ``split()`` does, except for a ``clock`` key:
        # the clock is the field of the waveform and never a key of its metadata.
        part = decoded.parts[0]
        shared = {key: value for key, value in decoded.meta.items() if key != "clock"}
        decoded = Waveform(part.iq, part.clock, _merge_meta(shared, part.meta))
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
