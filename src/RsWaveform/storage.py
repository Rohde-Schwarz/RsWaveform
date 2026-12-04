"""Alias of `RsWaveform.legacy.storage`, kept for the old import path."""

from ._alias import forward_to
from .legacy import storage as _target

__getattr__ = forward_to(__name__, _target)
