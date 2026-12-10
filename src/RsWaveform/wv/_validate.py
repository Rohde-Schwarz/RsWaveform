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

import warnings

from ..errors import WvParseError, WvSpecWarning
from ..utility.stacklevel import (  # noqa: F401 - re-exported for the wv package
    _TRANSPARENT,
    logical_stacklevel,
    transparent,
)


def report(message: str, strict: bool, stacklevel: int = 3) -> None:
    """Warn about a spec deviation or raise ``WvParseError`` if ``strict``."""
    if strict:
        raise WvParseError(message)
    warnings.warn(  # noqa: B028 - the level is counted by ``logical_stacklevel``
        message, WvSpecWarning, stacklevel=logical_stacklevel(stacklevel)
    )
