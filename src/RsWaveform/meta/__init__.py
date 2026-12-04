"""Alias of `RsWaveform.legacy.meta`, kept for the old import path."""

import typing

from .._alias import forward_to
from ..legacy import meta as _target

if typing.TYPE_CHECKING:
    # Static checkers see the real names; at run time `__getattr__` resolves them.
    from ..legacy.meta import (
        Meta as Meta,
    )
    from ..legacy.meta import (
        MetaIqtar as MetaIqtar,
    )
    from ..legacy.meta import (
        MetaWv as MetaWv,
    )

__getattr__ = forward_to(__name__, _target)

# The old submodules, imported so that `RsWaveform.meta.meta_wv` resolves as before.
from . import defaults, meta_base, meta_iqtar, meta_wv  # noqa: E402, F401, I001
