"""Alias of `RsWaveform.legacy.integer_indexedproperty`, kept for old imports."""

import typing

from .._alias import forward_to
from ..legacy import integer_indexedproperty as _target

if not typing.TYPE_CHECKING:
    # Static checkers see no name here: the names are removed, so a type checker
    # rejects them. At run time pickle still resolves them, and a read in source code
    # raises with the replacement.
    __getattr__ = forward_to(__name__, _target)
