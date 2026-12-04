"""Alias of `RsWaveform.legacy.meta.defaults`, kept for the old import path."""

from .._alias import forward_to
from ..legacy.meta import defaults as _target

__getattr__ = forward_to(__name__, _target)
