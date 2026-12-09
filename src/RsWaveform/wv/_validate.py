"""Validation reporting: warn by default, raise in strict mode.

Warnings that the legacy ``Load`` and ``Save`` raise point at the code that called the
class, or at the method of a subclass that called a helper. The classes now reach the
shared code through a few more frames than they once did, so a fixed ``stacklevel``
would point into the library. ``transparent`` marks those pass-through functions, and
``logical_stacklevel`` skips them when it counts the frames, so every warning keeps the
``stacklevel`` it had when the code was inside the classes.

Maintenance: the count is only right if every library frame between a legacy entry
point and the code that warns is either a frame the classes always had or is marked
``transparent``. A new pass-through function that is not marked moves each warning one
frame into the library. ``tests/test_wv_warning_location.py`` pins the file of every
warning and the list of the marked functions, so such a change fails there. The frames
of the caller are never skipped: a wrapper that the caller adds counts as the caller.
"""

from __future__ import annotations

import sys
import typing
import warnings
from types import CodeType

from ..errors import WvParseError, WvSpecWarning

_F = typing.TypeVar("_F", bound=typing.Callable[..., typing.Any])

# The code objects of the pass-through functions that the frame count ignores.
_TRANSPARENT: set[CodeType] = set()


def transparent(function: _F) -> _F:
    """Mark ``function`` as a pass-through that ``logical_stacklevel`` skips.

    Use it for a function that does the work of the method that calls it, such as
    ``read_parent`` for ``Load.load``. The function is returned unchanged.
    """
    _TRANSPARENT.add(typing.cast(typing.Any, function).__code__)
    return function


def logical_stacklevel(level: int, skip: int = 0) -> int:
    """Return the ``stacklevel`` for ``level`` counted without transparent frames.

    ``level`` is what the value would be if the transparent functions were part of
    the function that calls them. The count starts at the caller of this function,
    the one that issues the warning (or that calls a function that does, see
    ``skip``). Without a transparent frame on the stack the result is ``level``.

    Args:
        level: The ``stacklevel`` of ``warnings.warn`` for the old code.
        skip: Frames between the call that warns and the caller of this function; 1
            when the caller hands the level to a function that warns.
    """
    try:
        frame = sys._getframe(1)  # noqa: SLF001 - the caller of this function
    except (AttributeError, ValueError):
        return level
    physical = logical = skip
    while frame is not None:
        physical += 1
        if frame.f_code not in _TRANSPARENT:
            logical += 1
            if logical == level:
                return physical
        frame = frame.f_back
    return level


def report(message: str, strict: bool, stacklevel: int = 3) -> None:
    """Warn about a spec deviation or raise ``WvParseError`` if ``strict``."""
    if strict:
        raise WvParseError(message)
    warnings.warn(  # noqa: B028 - the level is counted by ``logical_stacklevel``
        message, WvSpecWarning, stacklevel=logical_stacklevel(stacklevel)
    )
