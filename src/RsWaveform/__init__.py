"""Load, manipulate and save R&S waveform files."""

from __future__ import annotations

import typing
import warnings
from importlib.metadata import PackageNotFoundError, version

# The legacy package must come first. It imports the format packages for the default
# loaders, and those import the legacy base classes back.
# isort: split
from . import legacy  # noqa: F401, I001

# isort: split
# The old module paths keep their submodule attributes (``RsWaveform.storage``) by
# importing the alias modules here.
from . import (  # noqa: F401
    iqtar,
    iqw,
    load_interface,
    meta,
    parent_storage,
    save_interface,
    storage,
    wv,
)
from .bulk import WaveformItem, read_many, write_many
from .conversion import convert
from .errors import (
    BulkError,
    CodecError,
    CodecNotFoundError,
    EncryptionNotSupportedError,
    IqTarParseError,
    IqTarSpecWarning,
    ReadManyError,
    RsWaveformError,
    WriteManyError,
    WvParseError,
    WvSpecWarning,
)
from .legacy import (  # noqa: F401
    IndexedAccessor,
    IqTar,
    Iqw,
    LoadInterface,
    Meta,
    ParentStorage,
    RsWaveform,
    SaveInterface,
    Storage,
)
from .utility.dsp import (
    calculate_par,
    calculate_peak,
    calculate_rms,
    convert_to_db,
    normalize,
)
from .wv.writer import WvWriter

__version__ = "unknown"
try:
    __version__ = version(__package__)  # ty: ignore[invalid-argument-type]
except PackageNotFoundError:
    # package is not installed
    pass


def __getattr__(name: str) -> typing.Any:
    """Return the deprecated ``IntegerIndexedProperty`` alias; other names raise.

    The alias is not in ``__all__``. It emits a ``DeprecationWarning`` on each
    access and is removed in 1.0.
    """
    if name == "IntegerIndexedProperty":
        warnings.warn(
            "RsWaveform.IntegerIndexedProperty is deprecated and will be removed in "
            "1.0; use RsWaveform.utility.indexed_access.IndexedAccessor instead",
            DeprecationWarning,
            stacklevel=2,
        )
        from .legacy import IntegerIndexedProperty

        return IntegerIndexedProperty
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "RsWaveform",
    "Iqw",
    "IqTar",
    "load_interface",
    "save_interface",
    "calculate_par",
    "calculate_peak",
    "calculate_rms",
    "normalize",
    "convert_to_db",
    "convert",
    "write_many",
    "read_many",
    "WaveformItem",
    "WvWriter",
    "RsWaveformError",
    "BulkError",
    "WriteManyError",
    "ReadManyError",
    "WvParseError",
    "IqTarParseError",
    "CodecError",
    "EncryptionNotSupportedError",
    "CodecNotFoundError",
    "WvSpecWarning",
    "IqTarSpecWarning",
]
