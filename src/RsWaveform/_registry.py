"""Private registry of format adapters.

A ``FormatAdapter`` bundles the operations of one file format on the typed model:
``decode`` builds a model object from a file, ``encode`` writes one, and
``read_meta`` reads the metadata alone. It also names the model types that the format
can hold. The registry maps a format name to its adapter.

This module is private. ``RsWaveform.load`` and ``RsWaveform.save`` look an adapter up
here first, and use the adapter of a format that ships with the package if the name is
not registered, so registering an adapter named like a built-in format (``"wv"``)
replaces the built-in one for ``load`` and ``save``. The package registers none of its
own adapters. It is separate from
``conversion._FORMATS``, which maps a name to the legacy ``Load`` and ``Save``
classes, and from ``codecs``, which holds payload codecs. Looking up a name that is
not registered raises ``ValueError`` with the message of the ``_FORMATS`` lookup in
``convert()``.
"""

import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from .model.multi import MultiChannelWaveform, MultiSegmentWaveform
from .model.waveform import Waveform

# The types of the model that an adapter may accept (or subclasses of them).
_MODEL_TYPES: tuple[type, ...] = (Waveform, MultiSegmentWaveform, MultiChannelWaveform)


@dataclass(frozen=True)
class FormatAdapter:
    """The operations of one file format on the typed model.

    The adapter only holds the functions. It does not wrap them, so a call goes
    straight to the function the adapter was built with.

    Attributes:
        name: The format name, a string such as ``"wv"`` that is not blank and has
            no leading or trailing whitespace. It is the key in the registry and is
            compared as given, with case.
        accepted_types: The model types the format can hold: ``Waveform``,
            ``MultiSegmentWaveform``, ``MultiChannelWaveform`` or subclasses of them.
            Typed code passes a tuple. At run time any iterable of types is accepted
            and stored as a tuple without duplicates, in the given order.
        decode: ``decode(source, **options)`` reads a file and returns the model
            object it contains.
        encode: ``encode(target, waveform, **options)`` writes a model object and
            returns ``None``.
        read_meta: ``read_meta(source, **options)`` returns the metadata of a file
            without decoding the samples.
        internal_options: Names of keyword parameters of ``decode`` or ``encode``
            that are hooks or other internals of the adapter. ``RsWaveform.load`` and
            ``RsWaveform.save`` refuse them and do not list them. A name that starts
            with an underscore is always internal. The legacy classes call the
            functions directly and may pass any of them.
        check_load: ``check_load(**options)`` checks the values of the load options
            before the file is opened and raises ``ValueError`` or ``TypeError`` for a
            bad one, so that a bad argument is not reported as an unreadable file. It
            gets the options that ``decode`` gets, except ``as_type``, and ignores
            the ones it does not know. ``None`` means no check.

    Raises:
        TypeError: If ``name`` is not a string, if ``accepted_types`` is not an
            iterable of model types, or if an operation is not callable.
        ValueError: If ``name`` is blank or has leading or trailing whitespace, or if
            ``accepted_types`` is empty.
    """

    name: str
    accepted_types: tuple[type, ...]
    decode: Callable[..., Any]
    encode: Callable[..., None]
    read_meta: Callable[..., Any]
    internal_options: frozenset[str] = frozenset()
    check_load: Callable[..., None] | None = None

    def __post_init__(self) -> None:
        """Check the fields; store ``accepted_types`` as a tuple."""
        if not isinstance(self.name, str):
            raise TypeError(f"name must be a string, got {type(self.name).__name__}")
        if not self.name or self.name != self.name.strip():
            raise ValueError(
                "name must not be blank or have leading or trailing whitespace, "
                f"got {self.name!r}"
            )
        object.__setattr__(self, "accepted_types", _checked_types(self.accepted_types))
        for field_name in ("decode", "encode", "read_meta"):
            if not callable(getattr(self, field_name)):
                raise TypeError(f"{field_name} must be callable")
        if self.check_load is not None and not callable(self.check_load):
            raise TypeError("check_load must be callable or None")
        if isinstance(self.internal_options, str):
            raise TypeError("internal_options must be a collection of names, not a str")
        object.__setattr__(self, "internal_options", frozenset(self.internal_options))

    def check_accepts(self, waveform: object) -> None:
        """Raise ``TypeError`` if the format cannot hold ``waveform``.

        Args:
            waveform: The object to be written.

        Raises:
            TypeError: If ``waveform`` is not an instance of an accepted type. The
                message names the format, the given type and the accepted types.
        """
        if isinstance(waveform, self.accepted_types):
            return
        accepted = ", ".join(kind.__name__ for kind in self.accepted_types)
        raise TypeError(
            f"{self.name} files cannot hold {type(waveform).__name__}; "
            f"accepted types: {accepted}"
        )


def _checked_types(accepted_types: Iterable[type]) -> tuple[type, ...]:
    """Return ``accepted_types`` as a tuple of model types without duplicates."""
    try:
        entries = tuple(accepted_types)
    except TypeError:
        raise TypeError(
            "accepted_types must be an iterable of model types, "
            f"got {type(accepted_types).__name__}"
        ) from None
    for entry in entries:
        if not (isinstance(entry, type) and issubclass(entry, _MODEL_TYPES)):
            raise TypeError(
                f"accepted_types must hold model types, got {entry!r}; expected "
                "Waveform, MultiSegmentWaveform, MultiChannelWaveform or a subclass"
            )
    if not entries:
        raise ValueError("accepted_types must not be empty")
    return tuple(dict.fromkeys(entries))


_ADAPTERS: dict[str, FormatAdapter] = {}
_LOCK = threading.Lock()


def _unknown_format(name: str) -> ValueError:
    """Return the error for an unregistered name, worded as in ``convert()``."""
    return ValueError(f"unknown format {name!r}")


def register_adapter(adapter: FormatAdapter, *, replace: bool = False) -> None:
    """Register ``adapter`` under its name.

    Args:
        adapter: The adapter to add.
        replace: Replace an adapter that has the same name. A replaced adapter keeps
            its place in the order of ``adapter_names()``.

    Raises:
        TypeError: If ``adapter`` is not a ``FormatAdapter``.
        ValueError: If the name is taken and ``replace`` is false.
    """
    if not isinstance(adapter, FormatAdapter):
        raise TypeError(
            f"adapter must be a FormatAdapter, got {type(adapter).__name__}"
        )
    with _LOCK:
        if adapter.name in _ADAPTERS and not replace:
            raise ValueError(
                f"format {adapter.name!r} is already registered; "
                "pass replace=True to replace it"
            )
        _ADAPTERS[adapter.name] = adapter


def unregister_adapter(name: str) -> None:
    """Remove the adapter registered as ``name``.

    Args:
        name: The format name the adapter was registered under.

    Raises:
        ValueError: If no adapter is registered under ``name``.
    """
    with _LOCK:
        if name not in _ADAPTERS:
            raise _unknown_format(name)
        del _ADAPTERS[name]


def get_adapter(name: str) -> FormatAdapter:
    """Return the adapter registered as ``name``.

    Args:
        name: The format name to look up, compared as given, with case.

    Returns:
        The registered adapter.

    Raises:
        ValueError: If no adapter is registered under ``name``; the message is
            ``unknown format 'name'``, the same as the lookup in ``convert()``.
    """
    try:
        return _ADAPTERS[name]
    except KeyError:
        raise _unknown_format(name) from None


def adapter_names() -> tuple[str, ...]:
    """Return the registered format names in registration order."""
    with _LOCK:
        return tuple(_ADAPTERS)
