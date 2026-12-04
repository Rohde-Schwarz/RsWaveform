"""Alias of `RsWaveform.legacy.indexed_access`, kept for the old import path."""

from .._alias import forward_to
from ..legacy import indexed_access as _target

__getattr__ = forward_to(__name__, _target)
