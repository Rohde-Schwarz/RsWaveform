"""Payload codec registry.

A payload codec transforms the stored bytes of a binary wv tag to raw
little-endian int16 IQ bytes (decode) and back (encode). Plain files use the
built-in :class:`IdentityCodec`; other codecs register through the
``rswaveform.codecs`` entry-point group or :func:`register_codec`.

An entry point named after its tag (for example ``WWAVEFORM = pkg:Codec``) is
loaded alone when that tag is needed. Other entry points are imported only when
no such entry point serves the tag.
"""

from __future__ import annotations

import threading
import typing
import warnings
from dataclasses import dataclass

from ..errors import CodecError, CodecNotFoundError

ENTRY_POINT_GROUP = "rswaveform.codecs"
API_VERSION = 1


@dataclass(frozen=True)
class RawPayload:
    """Bytes of a binary tag together with its tag name."""

    tag: str
    data: typing.Union[bytes, memoryview]


@typing.runtime_checkable
class PayloadCodec(typing.Protocol):
    """Protocol for payload codecs (``api_version`` 1).

    One instance serves all threads (for example in ``write_many``), so
    ``decode`` and ``encode`` must be thread-safe. Entry-point plugins are
    imported while the registry lock is held, so keep their import light.
    """

    tags: typing.Tuple[str, ...]
    api_version: int

    def decode(self, payload: bytes, tags: typing.Mapping[str, typing.Any]) -> bytes:
        """Return raw int16 IQ bytes for a stored payload."""

    def encode(self, payload: bytes, meta: typing.Mapping[str, typing.Any]) -> bytes:
        """Return the stored payload for raw int16 IQ bytes."""


class IdentityCodec:
    """Codec of the plain ``WAVEFORM`` tag: stored bytes are the samples."""

    tags = ("WAVEFORM",)
    api_version = API_VERSION

    def decode(self, payload: bytes, tags: typing.Mapping[str, typing.Any]) -> bytes:
        """Return the stored bytes unchanged."""
        return payload

    def encode(self, payload: bytes, meta: typing.Mapping[str, typing.Any]) -> bytes:
        """Return the samples unchanged."""
        return payload


_LOCK = threading.RLock()
_REGISTERED: typing.Dict[str, PayloadCodec] = {}
_DISCOVERED: typing.Optional[typing.Dict[str, PayloadCodec]] = None
_LOAD_FAILURES: typing.Tuple[str, ...] = ()  # from the last discovery
_BUILTIN: typing.Dict[str, typing.Any] = {"WAVEFORM": IdentityCodec()}


def _entry_points() -> typing.Iterable[typing.Any]:
    from importlib import metadata

    eps = metadata.entry_points()
    if hasattr(eps, "select"):
        return eps.select(group=ENTRY_POINT_GROUP)
    legacy = typing.cast(typing.Any, eps)  # Python < 3.10 returns a dict
    return legacy.get(ENTRY_POINT_GROUP, [])  # pylint: disable=no-member


def _validate(codec: typing.Any) -> PayloadCodec:
    if isinstance(codec, type):
        codec = codec()
    tags = getattr(codec, "tags", None)
    if (
        not isinstance(tags, (tuple, list))
        or not tags
        or not all(isinstance(tag, str) for tag in tags)
    ):
        raise CodecError("codec.tags must be a non-empty tuple of strings")
    if getattr(codec, "api_version", None) != API_VERSION:
        raise CodecError(
            f"unsupported codec api_version {getattr(codec, 'api_version', None)!r}"
        )
    if not callable(getattr(codec, "decode", None)) or not callable(
        getattr(codec, "encode", None)
    ):
        raise CodecError("codec must provide decode() and encode()")
    return codec


def _discover() -> typing.Dict[str, PayloadCodec]:
    global _DISCOVERED, _LOAD_FAILURES
    if _DISCOVERED is not None:
        return _DISCOVERED
    found: typing.Dict[str, PayloadCodec] = {}
    owners: typing.Dict[str, str] = {}
    failures: typing.List[str] = []
    for entry in _entry_points():
        try:
            codec = _validate(entry.load())
        except (
            Exception
        ) as exc:  # noqa: BLE001 - a broken plugin must not break loading
            warnings.warn(
                f"ignoring codec entry point {entry.name!r}: {exc}", RuntimeWarning
            )
            failures.append(f"{entry.name!r} ({exc})")
            continue
        for tag in codec.tags:
            key = tag.upper()
            if key in found:
                warnings.warn(
                    f"codec tag {key!r} is claimed by entry points "
                    f"{owners[key]!r} and {entry.name!r}; keeping {owners[key]!r}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            found[key] = codec
            owners[key] = entry.name
    _DISCOVERED = found
    _LOAD_FAILURES = tuple(failures)
    return found


def register_codec(codec: typing.Any, *, replace: bool = False) -> PayloadCodec:
    """Register a codec instance (or class) for each of its tags."""
    valid = _validate(codec)
    with _LOCK:
        tags = [tag.upper() for tag in valid.tags]
        taken = {*_BUILTIN, *_REGISTERED, *_discover()}
        clash = [t for t in tags if t in taken and not replace]
        if clash:
            raise CodecError(f"codec already registered for {', '.join(clash)}")
        for tag in tags:
            _REGISTERED[tag] = valid
    return valid


def unregister_codec(tag: str) -> None:
    """Remove the explicitly registered codec of ``tag`` (no-op if absent)."""
    with _LOCK:
        _REGISTERED.pop(tag.upper(), None)


def clear_codec_cache() -> None:
    """Forget discovered entry points; they are looked up again on next use."""
    global _DISCOVERED
    with _LOCK:
        _DISCOVERED = None


def _load_named(key: str) -> typing.Optional[PayloadCodec]:
    """Load only the entry point named ``key`` and return it if it serves ``key``."""
    for entry in _entry_points():
        if entry.name.upper() != key:
            continue
        try:
            codec = _validate(entry.load())
        except Exception:  # noqa: BLE001 - the full discovery reports the failure
            return None
        if key in (tag.upper() for tag in codec.tags):
            return codec
    return None


def _find_plugin(key: str) -> typing.Optional[PayloadCodec]:
    if _DISCOVERED is None:
        named = _load_named(key)
        if named is not None:
            return named
    return _discover().get(key)


def get_codec(tag: str) -> PayloadCodec:
    """Return the codec for ``tag`` or raise :class:`CodecNotFoundError`."""
    key = tag.upper()
    with _LOCK:
        if key in _REGISTERED:
            return _REGISTERED[key]
        if key in _BUILTIN:
            return _BUILTIN[key]
        found = _find_plugin(key)
    if found is None:
        message = (
            f"no payload codec is installed for tag {key!r}; install a package "
            f"that provides the {ENTRY_POINT_GROUP!r} entry point for it"
        )
        if _LOAD_FAILURES:
            failed = ", ".join(_LOAD_FAILURES)
            message += f"; these entry points failed to load: {failed}"
        raise CodecNotFoundError(message)
    return found


def available_tags() -> typing.List[str]:
    """Return the tags that currently have a codec, sorted."""
    with _LOCK:
        return sorted({*_BUILTIN, *_REGISTERED, *_discover()})


__all__ = [
    "API_VERSION",
    "ENTRY_POINT_GROUP",
    "CodecError",
    "CodecNotFoundError",
    "IdentityCodec",
    "PayloadCodec",
    "RawPayload",
    "available_tags",
    "clear_codec_cache",
    "get_codec",
    "register_codec",
    "unregister_codec",
]
