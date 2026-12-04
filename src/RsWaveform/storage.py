"""Alias of `RsWaveform.legacy.storage`, kept for old imports."""

import typing

from ._alias import forward_to
from .legacy import storage as _target

if typing.TYPE_CHECKING:
    # Static checkers see exactly the public names, so a typo is an error.
    from .legacy.storage import (
        Storage as Storage,
    )
    from .legacy.storage import (
        decode_datetime as decode_datetime,
    )
    from .legacy.storage import (
        encode_datetime as encode_datetime,
    )
    from .legacy.storage import (
        msgpack_import as msgpack_import,
    )
else:
    # At run time every name of the legacy module resolves, as it did before.
    __getattr__ = forward_to(__name__, _target)
