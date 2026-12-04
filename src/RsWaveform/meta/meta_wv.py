"""Alias of `RsWaveform.legacy.meta.meta_wv`, kept for the old import path."""

import typing

from .._alias import forward_to
from ..legacy.meta import meta_wv as _target

if typing.TYPE_CHECKING:
    # Static checkers see the real names; at run time `__getattr__` resolves them.
    from ..legacy.meta.meta_wv import (
        MetaWv as MetaWv,
    )

__getattr__ = forward_to(__name__, _target)
