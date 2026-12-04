"""Alias of `RsWaveform.legacy.meta`, kept for the old import path."""

from .._alias import forward_to
from ..legacy import meta as _target

__getattr__ = forward_to(__name__, _target)

# The old submodules, imported so that `RsWaveform.meta.meta_wv` resolves as before.
from . import defaults, meta_base, meta_iqtar, meta_wv  # noqa: E402, F401, I001
