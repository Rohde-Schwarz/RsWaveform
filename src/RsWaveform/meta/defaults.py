"""Alias of `RsWaveform.legacy.meta.defaults`, kept for old imports."""

import typing

from .._alias import forward_to
from ..legacy.meta import defaults as _target

if typing.TYPE_CHECKING:
    # Static checkers see exactly the public names, so a typo is an error.
    from ..legacy.meta.defaults import (
        DEFAULT_CLOCK_HZ as DEFAULT_CLOCK_HZ,
    )
    from ..legacy.meta.defaults import (
        META_IQTAR_DEFAULTS as META_IQTAR_DEFAULTS,
    )
    from ..legacy.meta.defaults import (
        META_WV_DEFAULTS as META_WV_DEFAULTS,
    )
    from ..legacy.meta.defaults import (
        DefaultClock as DefaultClock,
    )
else:
    # At run time every name of the legacy module resolves, as it did before.
    __getattr__ = forward_to(__name__, _target)
