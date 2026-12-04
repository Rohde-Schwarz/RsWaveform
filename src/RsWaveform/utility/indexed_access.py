"""Alias of `RsWaveform.legacy.indexed_access`, kept for the old import path."""

import typing

from .._alias import forward_to
from ..legacy import indexed_access as _target

if typing.TYPE_CHECKING:
    # Static checkers see the real names; at run time `__getattr__` resolves them.
    from ..legacy.indexed_access import (
        IndexedAccessor as IndexedAccessor,
    )

__getattr__ = forward_to(__name__, _target)
