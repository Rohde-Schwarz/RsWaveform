"""Register a file format for ``load``, ``save`` and ``convert``.

A format is a decoder, an encoder, a metadata reader and the model types that the
format can hold. Register it once, for example at import time, with
:func:`register_format`. Then its name is the ``format`` of ``RsWaveform.load`` and
``RsWaveform.save``, and the ``source_format`` or ``target_format`` of
``RsWaveform.convert``.

Registration is process-wide and cannot be undone through this module. A format is
used by its name only: a suffix does not select a registered format.
"""

from collections.abc import Callable
from typing import Any

from . import _registry
from ._io import _BUILTIN_FORMATS
from .model.multi import MultiChannelWaveform, MultiSegmentWaveform
from .model.waveform import Waveform

__all__ = ["register_format"]

_ModelObject = Waveform | MultiSegmentWaveform | MultiChannelWaveform


def register_format(
    name: str,
    *,
    accepted_types: tuple[type[_ModelObject], ...],
    decode: Callable[..., _ModelObject],
    encode: Callable[..., None],
    read_meta: Callable[..., Any],
    replace: bool = False,
) -> None:
    """Register a file format under ``name``.

    The functions receive the path of a file as ``str``. A binary stream reaches them
    as given, as ``load`` and ``save`` receive it, so a format that reads only paths
    should refuse a stream with ``TypeError``.

    ``decode(source, **options)`` reads a file and returns a ``Waveform``, a
    ``MultiSegmentWaveform`` or a ``MultiChannelWaveform``. ``load`` passes the options
    it was given as keyword arguments. Before it opens the file, ``load`` refuses an
    option that ``decode`` does not declare with ``TypeError``, unless ``decode``
    takes ``**kwargs``.

    ``encode(target, waveform, **options)`` writes a model object and returns
    ``None``. ``save`` checks the type of the object against ``accepted_types`` and
    the options against ``encode`` before it writes anything, and writes a path
    atomically.

    ``read_meta(source, **options)`` returns the metadata of a file without decoding
    its samples. ``load``, ``save`` and ``convert`` do not call it.

    Args:
        name: The format name, such as ``"samples"``. It is not blank and has no
            leading or trailing whitespace, and it is compared with case. It must
            not be a built-in format name (``"wv"``, ``"iqw"``, ``"iqtar"`` or
            ``"npz"``) unless ``replace`` is true.
        accepted_types: A tuple of the model types that the format can hold:
            ``Waveform``, ``MultiSegmentWaveform``, ``MultiChannelWaveform`` or
            subclasses of them. It is not empty.
        decode: The function that reads a file of the format.
        encode: The function that writes a model object to a file of the format.
        read_meta: The function that reads the metadata of a file of the format.
        replace: Replace the format that has the same name. Replacing a built-in name
            changes ``load``, ``save`` and ``convert`` for that name in the whole
            process.

    Raises:
        TypeError: If ``name`` is not a string, ``accepted_types`` is not a tuple of
            model types, or ``decode``, ``encode`` or ``read_meta`` is not callable.
        ValueError: If ``name`` is blank or has leading or trailing whitespace, if
            ``accepted_types`` is empty, if the name is already registered and
            ``replace`` is false, or if it is a built-in name and ``replace`` is false.
    """
    if name in _BUILTIN_FORMATS and not replace:
        raise ValueError(
            f"format {name!r} is built in; pass replace=True to replace it"
        )
    _registry.register_adapter(
        _registry.FormatAdapter(
            name=name,
            accepted_types=accepted_types,
            decode=decode,
            encode=encode,
            read_meta=read_meta,
        ),
        replace=replace,
    )
