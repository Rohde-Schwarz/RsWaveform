"""Register a file format for ``load``, ``save`` and ``convert``.

A format is a decoder, an encoder and the model types that the format can hold.
Register it once, for example at import time, with :func:`register_format`. Then its
name is the ``format`` of ``RsWaveform.load`` and ``RsWaveform.save``, and the
``source_format`` or ``target_format`` of ``RsWaveform.convert``. These functions
match the name in lowercase, so ``format="Samples"`` selects the format registered as
``"samples"``.

Registration is process-wide and cannot be undone through this module. A format is
used by its name only: a suffix does not select a registered format. The built-in
formats (``"wv"``, ``"iqw"``, ``"iqtar"`` and ``"npz"``) cannot be registered or
replaced.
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
    /,
    *,
    accepted_types: tuple[type[_ModelObject], ...],
    decode: Callable[..., _ModelObject],
    encode: Callable[..., None],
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

    A registered name is matched in lowercase: ``load``, ``save`` and ``convert``
    select the format registered as ``"samples"`` for ``"samples"`` and for
    ``"Samples"``. A registered format has no suffix.

    Args:
        name: The format name, such as ``"samples"``; it is positional-only. It is
            lowercase, is not blank and has no leading or trailing whitespace. It
            must not be the name of a built-in format (``"wv"``, ``"iqw"``,
            ``"iqtar"`` or ``"npz"``).
        accepted_types: A tuple of the model types that the format can hold:
            ``Waveform``, ``MultiSegmentWaveform``, ``MultiChannelWaveform`` or
            subclasses of them. It is not empty.
        decode: The function that reads a file of the format.
        encode: The function that writes a model object to a file of the format.
        replace: Replace a format that was registered under the same name before.
            It does not make a built-in name available, and does nothing for a name
            that is not registered.

    Raises:
        TypeError: If ``name`` is not a string, ``accepted_types`` is not a tuple of
            model types, or ``decode`` or ``encode`` is not callable.
        ValueError: If ``name`` is blank, has an uppercase letter or has leading or
            trailing whitespace, if ``accepted_types`` is empty, if ``name`` is the
            name of a built-in format (also with ``replace=True``), or if the name is
            already registered and ``replace`` is false.
    """
    _check_name(name)
    _registry.register_adapter(
        _registry.FormatAdapter(
            name=name,
            accepted_types=accepted_types,
            decode=decode,
            encode=encode,
            read_meta=_no_read_meta,
        ),
        replace=replace,
    )


def _no_read_meta(source: object, **options: Any) -> Any:
    """Stand in for the metadata reader that the private adapter requires.

    Nothing calls it: ``load``, ``save`` and ``convert`` do not read the metadata alone.
    """
    raise NotImplementedError("a registered format has no metadata reader")


def _check_name(name: object) -> None:
    """Refuse a built-in name, or a name that is not lowercase or is padded.

    A name that is not a string, and a blank one, are left to the adapter, which
    raises the error for them.
    """
    if not isinstance(name, str) or not name.strip():
        return
    if name.strip().lower() in _BUILTIN_FORMATS:
        raise ValueError(
            f"{name!r} is a built-in format and cannot be registered or replaced; "
            "choose another name"
        )
    if name != name.strip() or name != name.lower():
        raise ValueError(
            f"format name {name!r} must be lowercase and have no leading or "
            f"trailing whitespace; use {name.strip().lower()!r}"
        )
