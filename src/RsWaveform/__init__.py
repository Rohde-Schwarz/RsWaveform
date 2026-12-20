"""Load, manipulate and save R&S waveform files."""

from __future__ import annotations

import importlib as _importlib
import io  # noqa: F401 - a name of the 0.6.0 root namespace
import sys as _sys
import typing
import warnings  # noqa: F401 - a name of the 0.6.0 root namespace
from importlib.metadata import PackageNotFoundError, version

import numpy as np  # noqa: F401 - a name of the 0.6.0 root namespace

# The legacy package must come first. It imports the format packages for the default
# loaders, and those import the legacy base classes back.
# isort: split
from . import legacy  # noqa: F401, I001

from ._alias import reject_on_read
from ._removed_names import raise_removed_name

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
from .utility.dsp import (
    calculate_par,
    calculate_peak,
    calculate_rms,
    convert_to_db,
    normalize,
)
from .wv.writer import WvWriter

if not typing.TYPE_CHECKING:
    # A 0.6.0 pickle names these three at the package root, so they stay bound. A type
    # checker does not see them: reading them is removed.
    from .legacy import IqTar, Iqw, RsWaveform  # noqa: F401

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
    """List the module names, including the lazy ones, without importing them.

    The removed names of 0.6.0 that a pickle needs at the root stay in the namespace
    for unpickling, but they are not listed.
    """
    private = {
        "_importlib",
        "_sys",
        "_LAZY_NAMES",
        "_LAZY_SUBMODULES",
        "_UNBOUND_REMOVED_NAMES",
    }
    removed = set(getattr(type(_sys.modules[__name__]), "_removed_targets", {}))
    return sorted(
        {*_LAZY_NAMES, *_LAZY_SUBMODULES, *(globals().keys() - private - removed)}
    )


if not typing.TYPE_CHECKING:
    # Type checkers must not see this hook: it would make every name of the package
    # readable for them, including the removed ones. They see the names that the
    # imports above and the ``TYPE_CHECKING`` block give.

    def __getattr__(name: str) -> typing.Any:
        """Import a typed-interface name or submodule on first read.

        The names in ``_LAZY_NAMES`` and ``_LAZY_SUBMODULES`` are cached in the
        namespace once imported, so later reads are plain module reads. Any other
        name raises ``AttributeError``. That includes the removed names of 0.6.0 that
        no pickle names at the root (``Storage`` and so on): the error carries the
        hint with the replacement, and ``hasattr`` is false. ``IqTar``, ``Iqw`` and
        ``RsWaveform`` stay in the namespace for unpickling, and reading one as an
        attribute raises through ``reject_on_read`` below. No removed name is in
        ``__all__``.
        """
        target = _LAZY_NAMES.get(name)
        if target is not None:
            module_name, attribute = target
            value = getattr(
                _importlib.import_module(module_name, __package__), attribute
            )
        elif name in _LAZY_SUBMODULES:
            value = _importlib.import_module(f".{name}", __package__)
        else:
            if name in _UNBOUND_REMOVED_NAMES:
                raise_removed_name(
                    __name__,
                    name,
                    getattr(legacy, name, None),
                    _UNBOUND_REMOVED_NAMES[name],
                )
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        globals()[name] = value
        return value


__all__ = [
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

# Names that 1.0 removed from the package root and that no 0.6.0 pickle names there
# (a pickle names ``Storage``, ``ParentStorage`` and ``Meta`` under their own module
# paths). They are not bound: ``__getattr__`` raises for them with the hint, so
# ``hasattr`` is false and ``from RsWaveform import Storage`` raises ``ImportError``.
_UNBOUND_REMOVED_NAMES = {
    **dict.fromkeys(
        (
            "IndexedAccessor",
            "IntegerIndexedProperty",
            "LoadInterface",
            "Meta",
            "ParentStorage",
            "SaveInterface",
            "Storage",
        ),
        legacy.__name__,
    ),
    "META_IQTAR_DEFAULTS": f"{legacy.__name__}.meta.defaults",
    "META_WV_DEFAULTS": f"{legacy.__name__}.meta.defaults",
    "_KNOWN_META_KEYS": f"{legacy.__name__}.rswaveform",
}

# The three classes that a 0.6.0 pickle names at the package root stay bound, so
# unpickling finds them through a function call. Reading one as an attribute raises
# with the hint; ``getattr`` and ``hasattr`` still see it.
reject_on_read(__name__, dict.fromkeys(("IqTar", "Iqw", "RsWaveform"), legacy.__name__))
