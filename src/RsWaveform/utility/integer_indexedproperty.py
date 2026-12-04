"""Alias of `RsWaveform.legacy.integer_indexedproperty`, kept for old imports."""

import typing

from .._alias import forward_to
from ..legacy import integer_indexedproperty as _target

if typing.TYPE_CHECKING:
    # Static checkers see the real names; at run time `__getattr__` resolves them.
    from ..legacy.integer_indexedproperty import (
        IntegerIndexedProperty as IntegerIndexedProperty,
    )

__getattr__ = forward_to(__name__, _target)
