"""Alias of `RsWaveform.legacy.load_interface`, kept for the old import path."""

from ._alias import forward_to
from .legacy import load_interface as _target

__getattr__ = forward_to(__name__, _target)
