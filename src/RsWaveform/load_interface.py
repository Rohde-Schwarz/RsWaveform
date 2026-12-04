"""Alias of `RsWaveform.legacy.load_interface`, kept for old imports."""

import typing

from ._alias import forward_to
from .legacy import load_interface as _target

if typing.TYPE_CHECKING:
    # Static checkers see exactly the public names, so a typo is an error.
    from .legacy.load_interface import (
        LoadInterface as LoadInterface,
    )
else:
    # At run time every name of the legacy module resolves, as it did before.
    __getattr__ = forward_to(__name__, _target)
