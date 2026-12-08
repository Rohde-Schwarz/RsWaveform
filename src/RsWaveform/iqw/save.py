"""Save implementation for iqw.

The class is the legacy front of the iqw adapter in ``_model``: it checks the legacy
rules, views the storage as a waveform and lets the adapter write the file.

The adapter and the model are imported when ``save`` first needs them, because
importing ``RsWaveform`` must not import ``RsWaveform.model`` yet.
"""

from __future__ import annotations

import typing

import numpy as np

from ..formats.float32_iq import encode_float_iq
from ..legacy.meta import Meta
from ..legacy.parent_storage import ParentStorage
from ..legacy.save_interface import SaveInterface, warn_gain_and_scale_ignored

if typing.TYPE_CHECKING:
    from pathlib import Path


def check_single_segment(datas: ParentStorage) -> None:
    """Raise ValueError unless the waveform has at most one segment.

    iqw stores neither meta data nor segments, so a second segment would be
    appended to the samples and could not be told apart when loading.

    Raises:
        ValueError: The waveform has more than one segment.
    """
    count = datas.number_of_storages()
    if count > 1:
        raise ValueError(
            f"iqw holds one segment, but the waveform has {count}; "
            "save each segment to its own iqw file"
        )


class Save(SaveInterface):
    """Save class for iqw."""

    def save(
        self,
        file: str | typing.IO | Path,
        datas: ParentStorage,
        scale: float = 1.0,
        *,
        gain: float | None = None,
    ) -> None:
        """Save iq samples to iqw file; the samples are written unchanged.

        The ``_prepare_data`` hook of the class turns the samples into the interleaved
        values to write, so a subclass that overrides it controls the encoding.

        Args:
            file: Path or binary stream.
            datas: Storage to write. It must hold exactly one segment.
            scale: Ignored. A value other than 1.0 emits a ``UserWarning``.
            gain: Ignored, because iqw stores no gain. A value other than 1.0
                emits a ``UserWarning``.

        Raises:
            ValueError: ``datas`` has more than one segment. Nothing is written.
        """
        from .. import _legacy_raw
        from . import _model

        check_single_segment(datas)
        # The warning is raised here, not by the adapter, so that it points at the
        # caller of this method.
        warn_gain_and_scale_ignored("iqw", scale, gain)
        if not datas.storages:  # an empty file, as for any other number of samples
            empty = _legacy_raw.new_storage(
                np.empty(0, np.complex64), Meta(no_defaults=True)
            )
            _model.encode(file, _legacy_raw.unchecked_waveform(empty))
            return
        _model.encode(
            file,
            _legacy_raw.unchecked_waveform(datas.storages[0]),
            prepare_data=self._prepare_data_hook(),
        )

    @staticmethod
    def _prepare_data(iq_samples: np.ndarray) -> np.ndarray:
        """Interleave I and Q as float values."""
        return encode_float_iq(np.asarray(iq_samples), "<f8")

    def _prepare_data_hook(self) -> typing.Callable[[np.ndarray], np.ndarray] | None:
        """Return the hook of an overriding subclass, or None for the fast path."""
        if type(self)._prepare_data is Save._prepare_data:
            return None  # the adapter encodes float32 directly, with no float64 copy
        return self._prepare_data
