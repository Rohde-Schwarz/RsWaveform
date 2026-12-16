"""Old import path of ``RsWaveform.legacy.indexed_access``, kept for old imports.

``IntegerIndexedProperty`` is removed in 1.0 and no longer resolves here; use
``RsWaveform.legacy.IndexedAccessor``.
"""

import typing

from .._alias import forward_to
from ..legacy import indexed_access as _target

if not typing.TYPE_CHECKING:
    # At run time every name of the legacy module resolves. The removed name raises
    # with the replacement. ``forward_to`` drops the module-level helpers, so the
    # defaults and the import below are the only way to reach them.
    def __getattr__(
        name: str, _forward: typing.Any = forward_to(__name__, _target)
    ) -> typing.Any:
        from .._removed_names import raise_removed_name

        if name == "IntegerIndexedProperty":
            raise_removed_name(
                __name__, name, None, "RsWaveform.legacy.indexed_access"
            )
        return _forward(name)
else:
    # Static checkers see exactly the public names, so a typo is an error.
    from ..legacy.indexed_access import IndexedAccessor as IndexedAccessor
