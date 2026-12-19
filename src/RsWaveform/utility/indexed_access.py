"""Alias of `RsWaveform.legacy.indexed_access`.

This path was added after 0.6.0 and never released. It stays only because existing
tests import it; use `RsWaveform.legacy.IndexedAccessor`.
"""

import typing

from .._alias import forward_to
from ..legacy import indexed_access as _target

if typing.TYPE_CHECKING:
    # Static checkers see exactly the public names, so a typo is an error.
    from ..legacy.indexed_access import (
        IndexedAccessor as IndexedAccessor,
    )
else:
    # At run time every name of the legacy module resolves, as it did before.
    # This path was never released, so reading it is not a removal.
    __getattr__ = forward_to(__name__, _target, reject=False)
