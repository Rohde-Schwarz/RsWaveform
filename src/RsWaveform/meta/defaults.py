"""Alias of `RsWaveform.legacy.meta.defaults`, kept for the old import path."""

import typing

from .._alias import forward_to
from ..legacy.meta import defaults as _target

if typing.TYPE_CHECKING:
    # Static checkers see the real names; at run time `__getattr__` resolves them.
    from ..legacy.meta.defaults import (
        META_IQTAR_DEFAULTS as META_IQTAR_DEFAULTS,
    )
    from ..legacy.meta.defaults import (
        META_WV_DEFAULTS as META_WV_DEFAULTS,
    )
    from ..legacy.meta.defaults import (
        DefaultClock as DefaultClock,
    )

__getattr__ = forward_to(__name__, _target)
