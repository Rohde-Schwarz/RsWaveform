"""The legacy classes: ``RsWaveform``, ``Iqw``, ``IqTar``, ``ParentStorage`` and more.

The classes live here and stay available. The old paths (``RsWaveform.Storage``,
``RsWaveform.storage`` and so on) are aliases of these names. In 1.0, reading a removed
name through one of them raises ``AttributeError``. Importing this package is silent.
Library code imports the legacy classes from this package only.
"""

from .indexed_access import IndexedAccessor
from .load_interface import LoadInterface
from .meta import Meta
from .parent_storage import ParentStorage
from .rswaveform import IqTar, Iqw, RsWaveform
from .save_interface import SaveInterface
from .storage import Storage

__all__ = [
    "IndexedAccessor",
    "IqTar",
    "Iqw",
    "LoadInterface",
    "Meta",
    "ParentStorage",
    "RsWaveform",
    "SaveInterface",
    "Storage",
]
