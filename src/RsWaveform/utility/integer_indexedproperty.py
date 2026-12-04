"""Alias of `RsWaveform.legacy.integer_indexedproperty`, kept for old imports."""

from .._alias import forward_to
from ..legacy import integer_indexedproperty as _target

__getattr__ = forward_to(__name__, _target)
