"""Alias of `RsWaveform.legacy.meta.meta_base`, kept for the old import path."""

from .._alias import forward_to
from ..legacy.meta import meta_base as _target

__getattr__ = forward_to(__name__, _target)
