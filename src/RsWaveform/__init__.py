"""Load, manipulate and save R&S waveform files."""

from __future__ import annotations

import importlib as _importlib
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
    ZeroedSamplesWarning,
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
from .utility.dsp import (
    calculate_par,
    calculate_peak,
    calculate_rms,
    convert_to_db,
    normalize,
)
from .wv.writer import WvWriter

if typing.TYPE_CHECKING:
    from . import registry  # noqa: F401 - a submodule, loaded on first read
    from ._io import load, save
    from .bulk import WaveformItem, read_many, write_many
    from .model.multi import MultiChannelWaveform, MultiSegmentWaveform
    from .model.protocol import WaveformLike
    from .model.waveform import Waveform

# The typed-interface names are imported on first read, in ``__getattr__`` below.
# Importing the root package then loads only the legacy classes and the format
# packages, as in 0.6.0; the model, ``load``/``save`` and the bulk functions join
# in when a script first uses one of them.
_LAZY_NAMES = {
    "load": ("._io", "load"),
    "save": ("._io", "save"),
    "read_many": (".bulk", "read_many"),
    "write_many": (".bulk", "write_many"),
    "WaveformItem": (".bulk", "WaveformItem"),
    "Waveform": (".model.waveform", "Waveform"),
    "MultiSegmentWaveform": (".model.multi", "MultiSegmentWaveform"),
    "MultiChannelWaveform": (".model.multi", "MultiChannelWaveform"),
    "WaveformLike": (".model.protocol", "WaveformLike"),
}

# Submodules that an eager root import used to attach as attributes, and the public
# ``registry``. Reading one imports it on first use, as reading a lazy name does, so
# attribute access behaves as it did when the root imported them all.
_LAZY_SUBMODULES = frozenset(
    {"model", "bulk", "registry", "_io", "_registry", "_types", "_window"}
)

__version__ = "unknown"
try:
    __version__ = version(__package__)  # ty: ignore[invalid-argument-type]
except PackageNotFoundError:
    # package is not installed
    pass


def __dir__() -> list[str]:
    """List the module names, including the lazy ones, without importing them."""
    private = {"_importlib", "_LAZY_NAMES", "_LAZY_SUBMODULES"}
    return sorted({*_LAZY_NAMES, *_LAZY_SUBMODULES, *(globals().keys() - private)})


def __getattr__(name: str) -> typing.Any:
    """Import a typed-interface name or submodule on first read.

    The names in ``_LAZY_NAMES`` and ``_LAZY_SUBMODULES`` are cached in the
    namespace once imported, so later reads are plain module reads. Any other
    name raises ``AttributeError``. ``IntegerIndexedProperty`` is not among
    them: it lives in the namespace like the other moved root names and warns
    through ``warn_on_read`` below, once per name and process. It stays out of
    ``__all__``.
    """
    target = _LAZY_NAMES.get(name)
    if target is not None:
        module_name, attribute = target
        value = getattr(_importlib.import_module(module_name, __package__), attribute)
    elif name in _LAZY_SUBMODULES:
        value = _importlib.import_module(f".{name}", __package__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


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
    "ZeroedSamplesWarning",
    "registry",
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
