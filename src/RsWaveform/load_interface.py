"""Alias of `RsWaveform.legacy.load_interface`, kept for the old import path."""

import typing

from ._alias import forward_to
from .legacy import load_interface as _target

if typing.TYPE_CHECKING:
    # Static checkers see the real names; at run time `__getattr__` resolves them.
    from .legacy.load_interface import (
        LoadInterface as LoadInterface,
    )

__getattr__ = forward_to(__name__, _target)
