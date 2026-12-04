"""Alias of `RsWaveform.legacy.parent_storage`, kept for the old import path."""

from ._alias import forward_to
from .legacy import parent_storage as _target

__getattr__ = forward_to(__name__, _target)
