"""Alias of `RsWaveform.legacy.storage`, kept for the old import path."""

import typing

from ._alias import forward_to
from .legacy import storage as _target

if typing.TYPE_CHECKING:
    # Static checkers see the real names; at run time `__getattr__` resolves them.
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

__getattr__ = forward_to(__name__, _target)
