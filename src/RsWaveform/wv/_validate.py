"""Validation reporting: warn by default, raise in strict mode."""

from __future__ import annotations

import warnings

from ..errors import WvParseError, WvSpecWarning


def report(message: str, strict: bool, stacklevel: int = 3) -> None:
    """Warn about a spec deviation or raise ``WvParseError`` if ``strict``."""
    if strict:
        raise WvParseError(message)
    warnings.warn(message, WvSpecWarning, stacklevel=stacklevel)
