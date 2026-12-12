"""Signal Generator Waveform loader and saver implementation."""

from __future__ import annotations

import typing

from .load import Load
from .save import Save
from .writer import WvWriter

if typing.TYPE_CHECKING:
    from .bulk import write_many

__all__ = ["Load", "Save", "WvWriter", "write_many"]


def __dir__() -> list[str]:
    """List the module names."""
    return sorted({*globals(), "write_many"})


def __getattr__(name: str) -> typing.Any:
    """Import ``write_many`` on first read; raise for any other name.

    ``write_many`` lives in ``.bulk``, which imports the global bulk module.
    Importing it here would pull that module in with every import of this
    package, including the root package import, so the name is cached in the
    namespace only when code first reads it.
    """
    if name != "write_many":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from .bulk import write_many

    globals()[name] = write_many
    return write_many
