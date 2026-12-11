"""Load, manipulate and save R&S waveform files."""

from __future__ import annotations

import io  # noqa: F401 - a name of the 0.6.0 root namespace
import typing
import warnings  # noqa: F401 - a name of the 0.6.0 root namespace
from importlib.metadata import PackageNotFoundError, version

import numpy as np  # noqa: F401 - a name of the 0.6.0 root namespace

# The legacy package must come first. It imports the format packages for the default
# loaders, and those import the legacy base classes back.
# isort: split
from . import legacy  # noqa: F401, I001

from ._alias import forward_writes, warn_on_read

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
from ._io import load, save
from .bulk import WaveformItem, read_many, write_many
from .conversion import convert
from .errors import (  # noqa: F401
    BulkError,
    ClippingWarning,
    ClockNotStoredWarning,
    CodecError,
    CodecNotFoundError,
    EncryptionNotSupportedError,
    IqTarParseError,
    IqTarSpecWarning,
    ReadManyError,
    RsWaveformError,
    WaveformFileError,
    WriteManyError,
    WvParseError,
    WvSpecWarning,
)
from .legacy import (  # noqa: F401
    IndexedAccessor,
    IntegerIndexedProperty,
    IqTar,
    Iqw,
    LoadInterface,
    Meta,
    ParentStorage,
    RsWaveform,
    SaveInterface,
    Storage,
)
from .legacy.meta.defaults import META_IQTAR_DEFAULTS, META_WV_DEFAULTS  # noqa: F401
from .legacy.rswaveform import _KNOWN_META_KEYS  # noqa: F401
from .model.multi import MultiChannelWaveform, MultiSegmentWaveform
from .model.protocol import WaveformLike
from .model.waveform import Waveform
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


def __dir__() -> list[str]:
    """List the module names, including the deprecated ``IntegerIndexedProperty``."""
    return sorted({*globals(), "IntegerIndexedProperty"})


def __getattr__(name: str) -> typing.Any:
    """Raise for a name the root does not hold; the names it holds need no hook.

    ``IntegerIndexedProperty`` used to be served here, outside the namespace, so
    the warning fired for the import system's probing ``hasattr`` as well as for
    the import itself. It now lives in the namespace like the other moved root
    names and warns through ``warn_on_read`` below, once per name and process.
    It stays out of ``__all__``.
    """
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
    "load",
    "save",
    "Waveform",
    "MultiSegmentWaveform",
    "MultiChannelWaveform",
    "WaveformLike",
    "WaveformFileError",
    "ClippingWarning",
    "ClockNotStoredWarning",
]

# The legacy classes read these names from their own module now. In 0.6.0 they read
# them from this namespace, so a write here must reach them too.
forward_writes(
    __name__,
    legacy.rswaveform,
    (
        "ParentStorage",
        "LoadInterface",
        "SaveInterface",
        "_KNOWN_META_KEYS",
        "io",
        "warnings",
    ),
)

# Reading a name that moved to ``RsWaveform.legacy`` through the package root warns
# once. The names stay in the namespace, so writes, deletes and patches work as before.
warn_on_read(
    __name__,
    {
        **dict.fromkeys(
            (
                "IndexedAccessor",
                "IntegerIndexedProperty",
                "IqTar",
                "Iqw",
                "LoadInterface",
                "Meta",
                "ParentStorage",
                "RsWaveform",
                "SaveInterface",
                "Storage",
            ),
            legacy.__name__,
        ),
        "META_IQTAR_DEFAULTS": f"{legacy.__name__}.meta.defaults",
        "META_WV_DEFAULTS": f"{legacy.__name__}.meta.defaults",
        "_KNOWN_META_KEYS": f"{legacy.__name__}.rswaveform",
    },
)
