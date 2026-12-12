"""Signal Generator Waveform loader and saver implementation."""

from __future__ import annotations

import importlib
import typing

from .load import Load
from .save import Save
from .writer import WvWriter

if typing.TYPE_CHECKING:
    from .bulk import write_many

__all__ = ["Load", "Save", "WvWriter", "write_many"]


def __dir__() -> list[str]:
    """List the module names, including the lazy ones, without importing them."""
    private = {"typing", "importlib", "annotations", "__dir__", "__getattr__"}
    return sorted({*(globals().keys() - private), "write_many", "bulk"})


def __getattr__(name: str) -> typing.Any:
    """Import ``write_many`` or the ``bulk`` submodule on first read.

    ``write_many`` lives in ``.bulk``, which imports the global bulk module.
    Importing it here would pull that module in with every import of this
    package, including the root package import, so both names are cached in
    the namespace only when code first reads them. Any other name raises
    ``AttributeError``.
    """
    if name == "write_many":
        from .bulk import write_many

        globals()[name] = write_many
        return write_many
    if name == "bulk":
        bulk = importlib.import_module(".bulk", __package__)
        globals()[name] = bulk
        return bulk
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
