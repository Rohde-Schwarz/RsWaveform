"""Opt-outs for the tests that read a deprecated name on purpose."""

from __future__ import annotations

import contextlib
import re
import warnings
from collections.abc import Generator

import pytest


def _message(names: tuple[str, ...]) -> str:
    """Return the pattern of the warning for the given names, and no other."""
    alternatives = "|".join(re.escape(name) for name in names)
    return rf"RsWaveform\.({alternatives}) is deprecated and will be removed in 1\.0"


def allow_deprecated_name(*names: str) -> pytest.MarkDecorator:
    """Mark a test or module that reads the deprecated names, for example ``Storage``.

    A name is the part after ``RsWaveform.``: ``"Storage"`` for the root name and
    ``"storage.Storage"`` for the old module path. The warning of any other name stays
    an error.
    """
    return pytest.mark.filterwarnings(f"ignore:{_message(names)}:DeprecationWarning")


@contextlib.contextmanager
def allowing_deprecated_name(*names: str) -> Generator[None]:
    """Allow the warning of the given names in a block, for example an import."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=_message(names), category=DeprecationWarning
        )
        yield
