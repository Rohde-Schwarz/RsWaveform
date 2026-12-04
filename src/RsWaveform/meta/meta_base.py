"""Alias of `RsWaveform.legacy.meta.meta_base`, kept for old imports."""

import typing

from .._alias import forward_to
from ..legacy.meta import meta_base as _target

if typing.TYPE_CHECKING:
    # Static checkers see exactly the public names, so a typo is an error.
    from ..legacy.meta.meta_base import (
        META_DATA_DICT as META_DATA_DICT,
    )
    from ..legacy.meta.meta_base import (
        MetaBase as MetaBase,
    )
else:
    # At run time every name of the legacy module resolves, as it did before.
    __getattr__ = forward_to(__name__, _target)
