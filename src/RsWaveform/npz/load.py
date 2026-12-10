"""Load implementation for generic waveform.

The class is the legacy front of the npz adapter in ``_model``: the adapter reads the
archive and reports every entry, and this module wraps the entries in the legacy
``ParentStorage``.

The adapter and the model are imported when a method first needs them, because
importing ``RsWaveform`` must not import ``RsWaveform.model`` yet.
"""

from __future__ import annotations

import logging
import typing

import numpy as np
import numpy.typing as npt

from ..legacy.load_interface import LoadInterface
from ..legacy.meta import Meta
from ..legacy.parent_storage import ParentStorage
from ..legacy.storage import Storage

# Both names stay importable from here and from the package, as they were before the
# loader ran on the adapter: ``RsWaveform.npz.meta_json`` and ``npz.load.FORMAT_IDS``.
from . import meta_json  # noqa: F401
from .npz_inteface import NpzInterface, checked_dtype
from .save import FORMAT_IDS  # noqa: F401

if typing.TYPE_CHECKING:
    from pathlib import Path

    from ._model import EntryResult

# The logger of the adapter, so that a handler on it still sees the warnings of a load.
LOGGER = logging.getLogger("RsWaveform.npz.load")


class Load(LoadInterface, NpzInterface):
    """Load class for generic waveform."""

    def load(
        self,
        file: str | typing.IO | Path,
        allow_pickle: bool = False,
        *,
        dtype: npt.DTypeLike | None = None,
    ) -> ParentStorage:
        """Load waveform data from npz file.

        Files written by RsWaveform 0.6 and newer hold plain arrays and JSON meta
        data and need no pickle. Files from older versions store their meta data
        as pickled objects. Unpickling can execute arbitrary code, so it is off by
        default.

        With ``dtype`` unset, the samples keep the precision they were stored with:
        complex64 or float16/float32 pairs load as complex64, float64 pairs and
        complex128 samples as complex128. An explicit ``dtype`` (or else
        :attr:`dtype`) is honored.

        The meta data of a storage is what the file stores for the entry, with no key
        added or renamed. A file that stores no ``clock`` gives a storage without a
        ``clock`` key. An entry that has no usable samples (no ``i`` values, or ``i``
        and ``q`` values of different length) is skipped with a logged warning: its
        storage is a placeholder of 1024 zeros with the default meta data, so the
        index of every later entry stays the same.

        A file that the typed ``RsWaveform.save`` wrote for a collection has the
        members ``layout`` and ``file_meta``. The file metadata is merged into the
        meta data of every storage, with the keys of the entry on top, and without a
        ``clock`` key of the file: this is the meta data that files of earlier versions
        held. A ``layout`` value that is not known is logged as a warning and ignored.

        Args:
            file: The npz file.
            allow_pickle: Allow unpickling object arrays of files written by older
                versions. Only enable it for files you trust.
            dtype: Complex or real float dtype of the samples. ``None`` keeps the
                stored precision unless :attr:`dtype` is set.

        Raises:
            ValueError: If the file is an old file that needs pickle and
                ``allow_pickle`` is False, if it does not match the schema, or if
                ``dtype`` is neither complex nor float.
            TypeError: If the ``i`` or ``q`` values of an entry are not numbers.
        """
        from .. import _legacy_raw
        from . import _model

        target = self.dtype if dtype is None else checked_dtype(dtype)
        results = _model.decode_entries(file, allow_pickle=allow_pickle, dtype=target)
        storages = [_storage_of(result, file) for result in results]
        return _legacy_raw.new_parent_storage(storages, "")

    def load_in_chunks(
        self,
        file: str | typing.IO | Path,
        samples: int,
        offset: int,
        allow_pickle: bool = False,
    ) -> ParentStorage:
        """Load chunk waveform data from file."""
        parent = self.load(file, allow_pickle=allow_pickle)
        for idx, storage in enumerate(parent.storages):
            if offset + samples > len(storage.data):
                raise ValueError(
                    f"Could not load chunks for index {idx} of file {file} because "
                    f"offset {offset} and sample count {samples} is greater than length"
                    f" of available data {len(storage.data)}. "
                )
            storage.data = storage.data[offset : offset + samples]
        return parent

    def load_meta(
        self, file: str | typing.IO | Path, allow_pickle: bool = False
    ) -> ParentStorage:
        """Load meta information only from wv file."""
        parent = self.load(file, allow_pickle=allow_pickle)
        for storage in parent.storages:
            storage.data = np.empty((0, 0))
        return parent


def _storage_of(result: EntryResult, file: typing.Any) -> Storage:
    """Return the storage of one entry, as the legacy loader built it.

    An entry that has samples gives them as the file holds them, with the metadata
    as stored. This holds also for an entry that the model refuses, such as one with
    a clock of 0. An entry without samples gives the placeholder of a new storage,
    except for ``i`` or ``q`` values that are not numbers, which are an error.
    """
    from .. import _legacy_raw
    from . import _model

    if result.stored is not None:
        meta = Meta(no_defaults=True, **result.stored.meta)
        return _legacy_raw.new_storage(result.stored.iq, meta)
    if result.reason is _model.SkipReason.NOT_NUMBERS:
        raise TypeError(
            f"File {file} entry {result.index} cannot be read: {result.error}"
        )
    return Storage()
