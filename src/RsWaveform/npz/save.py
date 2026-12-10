"""Save implementation for generic waveform.

The class is the legacy front of the npz adapter in ``_model``: it views the storages
as segments and lets the adapter write the archive.

The adapter and the model are imported when ``save`` first needs them, because
importing ``RsWaveform`` must not import ``RsWaveform.model`` yet.
"""

from __future__ import annotations

import typing

from ..legacy.parent_storage import ParentStorage
from ..legacy.save_interface import SaveInterface, warn_gain_and_scale_ignored
from .npz_inteface import NpzInterface

if typing.TYPE_CHECKING:
    from pathlib import Path


# Complex samples in one array per storage (``iq_<n>``); the default layout.
FORMAT_ID = "rswaveform-npz-3"
# Split samples in ``i_<n>`` and ``q_<n>``; written when the dtype is a real float.
FORMAT_ID_SPLIT = "rswaveform-npz-2"
FORMAT_IDS = (FORMAT_ID, FORMAT_ID_SPLIT)


class Save(SaveInterface, NpzInterface):
    """Save class for generic waveform."""

    def save(
        self,
        file: str | typing.IO | Path,
        datas: ParentStorage,
        scale: float = 1.0,
        *,
        gain: float | None = None,
    ) -> None:
        """Save waveform data to file.

        The file holds plain arrays and the meta data of each storage as JSON text
        (``meta_<n>``), so it loads without pickle. The samples of each storage are
        one complex array ``iq_<n>``, or ``i_<n>`` and ``q_<n>`` when the dtype is
        a real float (see :attr:`dtype`).

        The meta data of a storage is written as it is, with no key added or
        renamed. A storage without a ``clock`` key gives an entry without one.

        The file has no ``layout`` and no ``file_meta`` member, which only the typed
        ``RsWaveform.save`` writes for a collection, so the file is the same as in
        earlier versions.

        npz stores neither gain nor scale. A ``scale`` or ``gain`` other than 1
        emits a ``UserWarning`` and the samples are written unchanged.
        """
        from .. import _legacy_raw
        from . import _model

        # The warning is raised here, not by the adapter, so that it points at the
        # caller of this method.
        warn_gain_and_scale_ignored("npz", scale, gain)
        segments = _legacy_raw.unchecked_segments(datas.storages)
        _model.encode(file, segments, dtype=self.dtype, _without_layout=True)
