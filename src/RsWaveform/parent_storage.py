"""Alias of `RsWaveform.legacy.parent_storage`, kept for the old import path."""

import typing

from ._alias import forward_to
from .legacy import parent_storage as _target

if typing.TYPE_CHECKING:
    # Static checkers see the real names; at run time `__getattr__` resolves them.
    from .legacy.parent_storage import (
        ParentStorage as ParentStorage,
    )

__getattr__ = forward_to(__name__, _target)
