"""Alias of `RsWaveform.legacy.save_interface`, kept for old imports."""

import typing

from ._alias import forward_to
from .legacy import save_interface as _target

if typing.TYPE_CHECKING:
    # Static checkers see exactly the public names, so a typo is an error.
    from .legacy.save_interface import (
        SaveInterface as SaveInterface,
    )
    from .legacy.save_interface import (
        warn_gain_and_scale_ignored as warn_gain_and_scale_ignored,
    )
    from .legacy.save_interface import (
        warn_gain_ignored as warn_gain_ignored,
    )
else:
    # At run time every name of the legacy module resolves, as it did before.
    __getattr__ = forward_to(__name__, _target)
