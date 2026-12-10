"""The legacy classes: ``RsWaveform``, ``Iqw``, ``IqTar``, ``ParentStorage`` and more.

The classes live here and stay available. The old import paths
(``RsWaveform.Storage``, ``RsWaveform.storage`` and so on) are deprecated aliases of
these names: reading a name through one of them emits a ``DeprecationWarning`` once, and
they are removed in 1.0. Importing this package is silent. Library code imports the
legacy classes from this package only.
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
