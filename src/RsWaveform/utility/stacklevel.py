"""Count the frames of a warning without the pass-through functions of the library.

Warnings of a save or load point at the code that called the public method, or at the
method of a subclass that called a helper. The public methods reach the shared code
through more frames than a fixed ``stacklevel`` can name, so ``transparent`` marks the
pass-through functions and ``logical_stacklevel`` skips them when it counts. A warning
then keeps the ``stacklevel`` it would have if the code were inside the public method.

Maintenance: the count is only right if every library frame between a public entry
point and the code that warns is either a frame that was always there or is marked
``transparent``. A new pass-through function that is not marked moves each warning one
frame into the library. The tests of the warning locations pin the file of every
warning, so such a change fails there. The frames of the caller are never skipped: a
wrapper that the caller adds counts as the caller.
"""

from __future__ import annotations

import sys
import typing
from types import CodeType

_F = typing.TypeVar("_F", bound=typing.Callable[..., typing.Any])

# The code objects of the pass-through functions that the frame count ignores.
_TRANSPARENT: set[CodeType] = set()


def transparent(function: _F) -> _F:
    """Mark ``function`` as a pass-through that ``logical_stacklevel`` skips.

    Use it for a function that does the work of the method that calls it, such as
    ``read_parent`` for ``Load.load``. The function is returned unchanged. A nested
    function can be marked too: all its closures share one code object.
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
