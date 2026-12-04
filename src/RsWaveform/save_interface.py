"""Alias of `RsWaveform.legacy.save_interface`, kept for the old import path."""

import typing

from ._alias import forward_to
from .legacy import save_interface as _target

if typing.TYPE_CHECKING:
    # Static checkers see the real names; at run time `__getattr__` resolves them.
    from .legacy.save_interface import (
        SaveInterface as SaveInterface,
    )
    from .legacy.save_interface import (
        warn_gain_and_scale_ignored as warn_gain_and_scale_ignored,
    )
    from .legacy.save_interface import (
        warn_gain_ignored as warn_gain_ignored,
    )

__getattr__ = forward_to(__name__, _target)
