"""Wrap and unwrap legacy storages without the model rules.

``legacy_view`` builds a ``ParentStorage`` from a valid model object: it adds the clock
to the metadata of every part and maps the metadata to the legacy key spelling. The
legacy ``iqw`` and ``npz`` loaders and savers must keep the behavior they always had,
and that differs in three points: a loaded storage holds the metadata of the file as
it is, a file that holds no clock gives a storage without a ``clock`` key, and a saver
accepts any array and any metadata value that the file can hold. This module holds the
builders for that case. It is internal.

Loading: ``new_storage`` and ``new_parent_storage`` wrap decoded arrays and metadata
in legacy objects, without a placeholder array and without default metadata keys.

Saving: ``unchecked_waveform`` and ``unchecked_segments`` view legacy storages as model
objects for an adapter's ``encode``. The model checks its invariants only when an
object is constructed, so these builders skip them: the samples may be real, a list or
two-dimensional, and the clock may be any value that the metadata holds. The returned
objects are for the savers only. Do not hand them to code that relies on the
invariants.
"""

from __future__ import annotations

import typing
from collections.abc import Sequence

import numpy as np

from ._legacy_view import _new_parent_storage
from .legacy.meta import Meta
from .legacy.meta.defaults import DefaultClock
from .legacy.parent_storage import ParentStorage
from .legacy.storage import Storage
from .model.multi import MultiSegmentWaveform
from .model.waveform import Waveform

__all__ = [
    "new_parent_storage",
    "new_storage",
    "unchecked_segments",
    "unchecked_waveform",
]

# The clock that a legacy storage without a ``clock`` key stands for.
_DEFAULT_CLOCK_HZ = 1e9


def new_storage(data: np.ndarray, meta: Meta) -> Storage:
    """Return a ``Storage`` that holds ``data`` and ``meta`` themselves.

    ``Storage()`` allocates a placeholder array and default metadata, and both are
    replaced at once, so the object is created without ``__init__``. The array and
    the metadata are not copied.
    """
    storage = Storage.__new__(Storage)
    storage.data = data
    storage.meta = meta
    return storage


def new_parent_storage(storages: list[Storage], filename: str = "") -> ParentStorage:
    """Return a ``ParentStorage`` that holds ``storages`` and nothing else.

    Args:
        storages: The storages, in order. The list is kept as it is.
        filename: The ``filename`` of the result. Its ``timestamp`` is the time of
            this call.
    """
    return _new_parent_storage(storages, filename)


def unchecked_waveform(storage: Storage) -> Waveform:
    """Return a ``Waveform`` that views ``storage``, without the model checks.

    ``iq`` is the array of the storage as it is (not converted, not copied), ``meta``
    is a new dict with the keys of the storage, and ``clock`` is the ``clock`` key of
    the metadata, whatever it holds. A storage without a ``clock`` key gets a
    ``DefaultClock`` of 1 GHz, which the savers read as "nobody set the clock".
    """
    meta = dict(storage.meta.items())
    waveform = Waveform.__new__(Waveform)
    waveform.iq = storage.data
    waveform.clock = (
        meta["clock"] if "clock" in meta else DefaultClock(_DEFAULT_CLOCK_HZ)
    )
    waveform.meta = typing.cast(typing.Any, meta)
    return waveform


class _UncheckedSegments(MultiSegmentWaveform):
    """Segments built without the checks; ``split`` returns the parts as they are."""

    def split(self) -> list[Waveform]:
        """Return the parts themselves; a checked copy would refuse some of them."""
        return list(self.parts_)


def unchecked_segments(storages: Sequence[Storage]) -> MultiSegmentWaveform:
    """Return segments that view ``storages``, one part per storage, unchecked.

    The result may hold no part at all, as a ``ParentStorage`` may hold no storage.
    ``split()`` returns the parts as they are. The file metadata is empty: a legacy
    storage holds the complete metadata of its segment.
    """
    segments = _UncheckedSegments.__new__(_UncheckedSegments)
    segments.parts_ = [unchecked_waveform(storage) for storage in storages]
    segments.meta = {}
    return segments
