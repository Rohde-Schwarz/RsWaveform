"""Old import path of ``RsWaveform.legacy.indexed_access``, kept for old imports.

``IntegerIndexedProperty`` is removed in 1.0 and no longer resolves here; use
``RsWaveform.legacy.IndexedAccessor``.
"""

import typing

from .._alias import forward_to
from ..legacy import indexed_access as _target

if not typing.TYPE_CHECKING:
    # At run time every name of the legacy module resolves. The removed name raises
    # with the replacement.
    __getattr__ = forward_to(__name__, _target, removed=("IntegerIndexedProperty",))
else:
    # Static checkers see exactly the public names, so a typo is an error.
    from ..legacy.indexed_access import IndexedAccessor as IndexedAccessor
