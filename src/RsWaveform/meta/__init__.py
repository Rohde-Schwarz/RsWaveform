"""Alias of ``RsWaveform.legacy.meta``, kept for old imports."""

import typing

from .._alias import forward_to
from ..legacy import meta as _target

if typing.TYPE_CHECKING:
    # Static checkers see exactly the public names, so a typo is an error.
    from ..legacy.meta import (
        Meta as Meta,
    )
    from ..legacy.meta import (
        MetaIqtar as MetaIqtar,
    )
    from ..legacy.meta import (
        MetaWv as MetaWv,
    )
else:
    # At run time every name of the legacy module resolves, as it did before.
    __getattr__ = forward_to(__name__, _target)

# The old submodules, imported so that `RsWaveform.meta.meta_wv` resolves as before.
from . import defaults, meta_base, meta_iqtar, meta_wv  # noqa: E402, F401, I001
