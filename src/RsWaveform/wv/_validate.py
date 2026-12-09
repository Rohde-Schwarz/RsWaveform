"""Validation reporting: warn by default, raise in strict mode.

Warnings that the legacy ``Load`` and ``Save`` raise point at the code that called the
class. The classes reach the shared code through a few more frames than they once did,
so a fixed ``stacklevel`` would point into the library. ``entry_point`` marks the public
functions, and ``above_entry`` counts the frames up to the nearest marked one.
"""

from __future__ import annotations

import sys
import typing
import warnings
from types import CodeType

from ..errors import WvParseError, WvSpecWarning

_F = typing.TypeVar("_F", bound=typing.Callable[..., typing.Any])

# The code objects of the functions that a caller of the library enters by.
_ENTRY_CODES: set[CodeType] = set()


def entry_point(function: _F) -> _F:
    """Mark ``function`` as a place that a warning is attributed to or above.

    The function is returned unchanged.
    """
    _ENTRY_CODES.add(function.__code__)
    return function


def above_entry(above: int, fallback: int, skip: int = 0) -> int:
    """Return the ``stacklevel`` that points ``above`` frames over an entry point.

    The count starts at the caller of this function, the one that issues the warning
    (or calls a function that does, see ``skip``). The nearest marked function on the
    stack is the entry point; ``above=0`` points at it and ``above=1`` at its caller.

    Args:
        above: Frames above the entry point.
        fallback: The ``stacklevel`` to use if no entry point is on the stack, for
            example when a helper runs on its own.
        skip: Frames between the call that warns and the caller of this function; 1
            when the caller hands the level to a function that warns.
    """
    try:
        frame = sys._getframe(1)  # noqa: SLF001 - the caller of this function
    except (AttributeError, ValueError):
        return fallback
    level = 1
    while frame is not None:
        if frame.f_code in _ENTRY_CODES:
            return level + above + skip
        frame = frame.f_back
        level += 1
    return fallback


def report(message: str, strict: bool, stacklevel: int = 3) -> None:
    """Warn about a spec deviation or raise ``WvParseError`` if ``strict``.

    The warning points at the caller of the entry point that the stack holds. Without
    one, ``stacklevel`` counts the frames as it does for ``warnings.warn``.
    """
    if strict:
        raise WvParseError(message)
    warnings.warn(  # noqa: B028 - the level comes from the stack
        message, WvSpecWarning, stacklevel=above_entry(1, stacklevel)
    )
