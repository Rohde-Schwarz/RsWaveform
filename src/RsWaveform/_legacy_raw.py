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

Saving: ``unchecked_samples``, ``unchecked_waveform`` and ``unchecked_segments`` view
legacy data as model objects for an adapter's ``encode``. The model checks its
invariants only when an object is constructed, so these builders skip them: the
samples may be real, a list or two-dimensional, and the clock may be any value that the
metadata holds. The returned objects are for the savers only. Do not hand them to code
that relies on the invariants.
"""

from __future__ import annotations

import typing
from collections.abc import Sequence

import numpy as np

from ._legacy_view import _new_parent_storage as new_parent_storage
from .legacy.meta import Meta
from .legacy.meta.defaults import DefaultClock
from .legacy.storage import Storage
from .model.multi import MultiSegmentWaveform
from .model.waveform import Waveform

__all__ = [
    "new_parent_storage",
    "new_storage",
    "unchecked_samples",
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


def unchecked_samples(data: np.ndarray) -> Waveform:
    """Return a ``Waveform`` that holds ``data`` and nothing else, unchecked.

    ``iq`` is ``data`` as it is (not converted, not copied). The metadata is empty and
    the clock is a ``DefaultClock`` of 1 GHz. This is for a format that stores no
    metadata, so the storage is never asked for its ``meta``.
    """
    waveform = Waveform.__new__(Waveform)
    waveform.iq = data
    waveform.clock = DefaultClock(_DEFAULT_CLOCK_HZ)
    waveform.meta = typing.cast(typing.Any, {})
    return waveform


def unchecked_waveform(storage: Storage) -> Waveform:
    """Return a ``Waveform`` that views ``storage``, without the model checks.

    ``iq`` is the array of the storage as it is (not converted, not copied), ``meta``
    is a new dict with the keys of the storage, and ``clock`` is the ``clock`` key of
    the metadata, whatever it holds. A storage without a ``clock`` key gets a
    ``DefaultClock`` of 1 GHz, which the savers read as "nobody set the clock".
    """
    waveform = unchecked_samples(storage.data)
    meta = dict(storage.meta.items())
    if "clock" in meta:
        waveform.clock = meta["clock"]
    waveform.meta = typing.cast(typing.Any, meta)
    return waveform


class _UncheckedSegments(MultiSegmentWaveform):
    """Segments built without the checks; ``split`` returns the parts as they are."""

    def split(self) -> list[Waveform]:
        """Return the parts themselves; a checked copy would refuse some of them."""
        return list(self.parts)


def unchecked_segments(storages: Sequence[Storage]) -> MultiSegmentWaveform:
    """Return segments that view ``storages``, one part per storage, unchecked.

    The result may hold no part at all, as a ``ParentStorage`` may hold no storage.
    ``split()`` returns the parts as they are. The file metadata is empty: a legacy
    storage holds the complete metadata of its segment.
    """
    segments = _UncheckedSegments.__new__(_UncheckedSegments)
    parts = tuple(unchecked_waveform(storage) for storage in storages)
    object.__setattr__(segments, "parts", parts)
    segments.meta = {}
    return segments
