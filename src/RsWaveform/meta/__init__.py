"""Alias of ``RsWaveform.legacy.meta``, kept for old imports."""

import typing

from .._alias import forward_to
from ..legacy import meta as _target

if not typing.TYPE_CHECKING:
    # Static checkers see no name here: the names are removed, so a type checker
    # rejects them. At run time pickle still resolves them, and a read in source code
    # raises with the replacement.
    __getattr__ = forward_to(__name__, _target)

# The old submodules, imported so that `RsWaveform.meta.meta_wv` resolves as before.
from . import defaults, meta_base, meta_iqtar, meta_wv  # noqa: E402, F401, I001
