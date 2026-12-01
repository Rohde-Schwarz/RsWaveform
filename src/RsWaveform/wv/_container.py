"""Tokenizer for the tag based R&S wv container.

A wv file is a sequence of ``{NAME:value}`` text tags and ``{NAME-n:#payload}``
binary tags. ``n`` counts the ``#`` plus the payload bytes; one ``}`` follows the
payload. The parser never scans payload bytes, so it runs in O(number of tags).
"""

from __future__ import annotations

import re
import typing

from ..errors import WvParseError

_OPEN = re.compile(rb"\{([^{}:\x00-\x1f\x80-\xff]{1,64}?)(?:-(\d{1,18}))?:")
_BLANKS = re.compile(rb" *")
_NON_SKIP = re.compile(rb"[^ \t\r\n\x00]")
_WAVEFORM_NAMES = ("WAVEFORM", "WWAVEFORM")


class Truncated(WvParseError):
    """The buffer ends inside a tag; more bytes may complete it."""


class Tag(typing.NamedTuple):
    """One container tag.

    ``value`` holds the text of text tags (without the leading blank). For binary
    tags ``start``/``end`` delimit the payload inside the parsed buffer.
    """

    name: str
    value: typing.Optional[bytes]
    start: int
    end: int
    binary: bool


def _decode_name(raw: bytes) -> str:
    return raw.decode("ascii").strip().upper()


def _skip_blanks(buf: typing.Any, pos: int) -> int:
    """Return the offset of the first byte after the blanks starting at ``pos``."""
    match = _BLANKS.match(buf, pos)
    return match.end() if match else pos


def iter_tags(
    buf: typing.Any,
    stop_at_waveform: bool = False,
    unparsed: typing.Optional[typing.List[int]] = None,
) -> typing.Iterator[Tag]:
    """Yield the tags of ``buf`` in file order.

    Args:
        buf: bytes-like object that supports ``find`` and slicing (bytes, mmap).
        stop_at_waveform: Stop after yielding the waveform tag without checking
            its closing brace; used to read headers from incomplete data.
        unparsed: If given, offsets of stray bytes between tags are appended.

    Raises:
        Truncated: The buffer ends inside a tag.
        WvParseError: A tag is malformed.
    """
    pos = 0
    size = len(buf)
    while pos < size:
        brace = buf.find(b"{", pos)
        if brace < 0:
            if unparsed is not None and _NON_SKIP.search(buf, pos):
                unparsed.append(pos)
            return
        if unparsed is not None and _NON_SKIP.search(buf, pos, brace):
            unparsed.append(pos)
        match = _OPEN.match(buf, brace)
        if match is None:
            if size - brace < 64 and b":" not in buf[brace:]:
                raise Truncated(f"tag at offset {brace} is incomplete")
            raise WvParseError(f"malformed tag header at offset {brace}")
        name = _decode_name(match.group(1))
        count = match.group(2)
        after = match.end()
        if count is None:
            close = buf.find(b"}", after)
            if close < 0:
                raise Truncated(f"tag {name} has no closing brace")
            yield Tag(name, bytes(buf[after:close]).lstrip(b" "), after, close, False)
            pos = close + 1
            continue
        hash_pos = _skip_blanks(buf, after)
        if hash_pos >= size:
            raise Truncated(f"tag {name} ends before its payload")
        if buf[hash_pos : hash_pos + 1] != b"#":
            raise WvParseError(f"binary tag {name} has no '#' marker")
        length = int(count) - 1
        start = hash_pos + 1
        end = start + length
        if length < 0:
            raise WvParseError(f"binary tag {name} has an invalid byte count")
        is_waveform = name in _WAVEFORM_NAMES
        if stop_at_waveform and is_waveform:
            yield Tag(name, None, start, end, True)
            return
        if end >= size:
            raise Truncated(f"binary tag {name} announces {length} bytes, file ends")
        if buf[end : end + 1] != b"}":
            raise WvParseError(
                f"Could not extract {name} data. Malformed {name} section because "
                f"there is no '}}' after {count.decode()} binary samples."
            )
        yield Tag(name, None, start, end, True)
        pos = end + 1


def parse(buf: typing.Any) -> typing.List[Tag]:
    """Return all tags of a complete wv buffer."""
    return list(iter_tags(buf))
