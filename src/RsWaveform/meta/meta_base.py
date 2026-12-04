"""Alias of `RsWaveform.legacy.meta.meta_base`, kept for the old import path."""

import typing

from .._alias import forward_to
from ..legacy.meta import meta_base as _target

if typing.TYPE_CHECKING:
    # Static checkers see the real names; at run time `__getattr__` resolves them.
    from ..legacy.meta.meta_base import (
        META_DATA_DICT as META_DATA_DICT,
    )
    from ..legacy.meta.meta_base import (
        MetaBase as MetaBase,
    )

__getattr__ = forward_to(__name__, _target)
