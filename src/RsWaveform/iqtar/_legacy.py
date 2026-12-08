"""The glue between the legacy iq.tar ``Load`` and ``Save`` and the adapter.

The legacy classes decode and encode through ``RsWaveform.iqtar._model``. This module
maps in both directions what the adapter does not know about the legacy objects:

- ``storages_of`` wraps a decoded file in a legacy ``ParentStorage`` that has the
  default keys of the legacy ``Meta``;
- ``waveform_of`` maps the storages of a legacy ``ParentStorage`` to a ``Waveform`` or a
  ``MultiChannelWaveform`` under the rules of the legacy saver;
- ``plain_int`` turns the bool of a legacy window argument into an int.

The module is internal. ``load.py`` and ``save.py`` import it when a legacy method
runs, because the model is not part of the import of the root package.
"""

from __future__ import annotations

import typing
from datetime import datetime

import numpy as np

from .._legacy_view import legacy_view
from ..legacy.meta import Meta
from ..legacy.parent_storage import ParentStorage
from ..model.meta_types import IqTarMeta
from ..model.multi import MultiChannelWaveform
from ..model.waveform import Waveform
from ..utility.clock import require_clock

__all__ = ["plain_int", "storages_of", "waveform_of"]

# The metadata keys of the first storage that the saver writes. ``date`` is handled
# apart, and the clock is not a key of the model.
_FILE_KEYS = ("comment", "name", "datatype", "center_frequency")


def storages_of(
    waveform: Waveform | MultiChannelWaveform, file: object
) -> ParentStorage:
    """Return the legacy ``ParentStorage`` view of a decoded file.

    The view shares the samples of the model. The metadata of each storage is a legacy
    ``Meta`` that has its default keys and the keys of the file in the order of the
    file, as ``Meta(**keys)`` of the legacy loader built it. The order matters for
    ``list(meta)``, ``repr``, pickles and the files that a conversion writes. The
    filename is set for a text path only.
    """
    parent = legacy_view(waveform, filename=file if isinstance(file, str) else "")
    # The view moves ``scalingfactor`` to the end; the file has it in its own place.
    file_order = [
        "scalingfactor" if key == "full_scale_volts" else key for key in waveform.meta
    ]
    for storage in parent.storages:
        items = dict(storage.meta.items())
        keys = {key: items.pop(key) for key in file_order if key in items}
        keys.update(items)  # what the view adds, the clock
        storage.meta = Meta(**keys)
    return parent


def plain_int(value: typing.Any) -> typing.Any:
    """Return a bool as the int it stands for; leave every other value alone."""
    return int(value) if isinstance(value, (bool, np.bool_)) else value


def waveform_of(datas: ParentStorage) -> Waveform | MultiChannelWaveform:
    """Return the model object that holds the samples and metadata of ``datas``.

    The legacy saver took the clock and the metadata of the first storage only, and
    it converted the samples while writing. This function applies the same rules, in
    the order in which the saver applied them:

    - the channels must have the same length, whatever their clocks are;
    - samples that are not complex (real arrays, lists) become ``complex128``;
    - a column of samples, an array of shape ``(n, 1)``, is one-dimensional; any
      other array that is not one-dimensional is refused;
    - the clock must be valid (``require_clock``), so its message and the warning for
      the default clock stay as they were;
    - a ``date`` that is not a ``datetime`` is replaced by the time of ``datas``.

    The samples are not copied unless they have to be converted.

    Raises:
        IndexError: If ``datas`` holds no storage.
        ValueError: If the channels differ in length, if samples are not
            one-dimensional, or if the clock of the first storage is not valid.
        TypeError: If the samples have no length.
    """
    storages = datas.storages
    first_meta = storages[0].meta
    arrays = [np.asarray(storage.data) for storage in storages]
    length = len(arrays[0])
    if any(len(array) != length for array in arrays):
        raise ValueError("all channels must have the same number of samples")
    arrays = [_complex_vector(array) for array in arrays]
    clock = require_clock(first_meta.get("clock"))
    meta = {key: first_meta[key] for key in _FILE_KEYS if key in first_meta}
    date = first_meta.get("date")
    meta["date"] = date if isinstance(date, datetime) else datas.timestamp
    if len(arrays) == 1:
        return Waveform(arrays[0], clock, typing.cast(IqTarMeta, meta))
    # Only the first clock is written, so every channel gets it.
    parts = [Waveform(array, clock) for array in arrays]
    return MultiChannelWaveform(parts, typing.cast(IqTarMeta, meta))


def _complex_vector(samples: np.ndarray) -> np.ndarray:
    """Return ``samples`` as a one-dimensional complex array."""
    if not np.issubdtype(samples.dtype, np.complexfloating):
        samples = samples.astype(np.complex128)
    if samples.ndim != 1:
        if samples.ndim > 1 and samples.size == len(samples):
            return samples.reshape(-1)  # a column: the file is the one of a vector
        raise ValueError("samples must be one-dimensional")
    return samples
