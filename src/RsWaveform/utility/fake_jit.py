"""Fake numba jit decorator.

Deprecated: RsWaveform no longer uses numba. The module stays importable for
code that still imports ``jit`` from here (for example downstream packages older
than 0.3).
"""

import warnings

warnings.warn(
    "RsWaveform.utility.fake_jit is deprecated and will be removed in 1.0",
    DeprecationWarning,
    stacklevel=2,
)

try:
    from numba import jit as jit
except ImportError:

    def jit(
        signature_or_function=None,
        locals={},  # noqa: B006 - mirrors the numba.jit signature
        cache=False,
        pipeline_class=None,
        boundscheck=None,
        **options,
    ):
        """Fake decorator for numba."""
        if signature_or_function is not None and callable(signature_or_function):
            return signature_or_function
        else:
            return lambda fn: fn
