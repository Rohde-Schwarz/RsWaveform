"""The legacy classes: ``RsWaveform``, ``Iqw``, ``IqTar``, ``ParentStorage`` and more.

The classes live here. The old import paths (``RsWaveform.Storage``,
``RsWaveform.storage`` and so on) are silent aliases of these names. Library code
imports the legacy classes from this package only.
"""

from .indexed_access import IndexedAccessor
from .integer_indexedproperty import IntegerIndexedProperty
from .load_interface import LoadInterface
from .meta import Meta
from .parent_storage import ParentStorage
from .rswaveform import IqTar, Iqw, RsWaveform
from .save_interface import SaveInterface
from .storage import Storage

__all__ = [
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
]
