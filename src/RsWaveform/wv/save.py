"""Save implementation for generic waveform.

``Save`` is a thin wrapper of the wv adapter in ``_model``. The tag writers and the
payload quantizer are in ``_encode``. The class keeps the protected helpers that
subclasses override. The adapter and the writers call them through the ``Save`` object,
so an override takes effect.
"""

from __future__ import annotations

import typing

import numpy as np

from ..formats.int16_iq import FULL_SCALE
from ..legacy.parent_storage import ParentStorage
from ..legacy.save_interface import SaveInterface
from ..legacy.storage import Storage
from . import _encode

if typing.TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType


def _adapter() -> ModuleType:
    """Return the wv adapter module.

    The import is deferred: the adapter loads the typed model, and importing the root
    package must not do that.
    """
    from . import _model

    return _model


class Save(SaveInterface):
    """Save class for generic waveform."""

    def save(
        self,
        file: str | typing.IO | Path,
        datas: ParentStorage,
        scale: float | None = None,
        *,
        rounding: str = "half_away",
        gain: float | None = None,
    ) -> None:
        """Save waveform data to file.

        A value of I or Q whose code, after the gain and the rounding, lies beyond
        the int16 range is clipped to the limit of that range, so the waveform is
        distorted. A code that is the limit itself is not clipped. The save then emits
        one :class:`~RsWaveform.errors.ClippingWarning` (a ``UserWarning``) before
        anything is written. It counts the clipped values (I and Q separately), gives
        the largest magnitude in times full scale and names a gain below 1 as the
        remedy. The warning points at the caller of ``save``, and the bytes are the
        same with or without it. To silence it, use
        ``warnings.filterwarnings("ignore", category=ClippingWarning)``.

        Args:
            file: Path or binary stream.
            datas: Storages to write.
            scale: Deprecated code that represents full scale (1.0). Passing it
                emits a ``DeprecationWarning``; ``32768`` with
                ``rounding="half_even"`` still reproduces the 0.5.x bytes.
                Cannot be combined with ``gain``.
            rounding: ``half_away`` (default), ``half_up`` or ``half_even``.
            gain: Factor in (0, 1] that samples in [-1, 1] are multiplied by
                before they map to codes at the fixed full scale of 32767.
                ``None`` (the default) means 1.0.

        Raises:
            ValueError: If ``gain`` is given and outside (0, 1], or ``scale`` and
                ``gain`` are both given.

        Warns:
            ClippingWarning: If samples were clipped.
        """
        _adapter().save_parent(
            file, datas, scale=scale, gain=gain, rounding=rounding, saver=self
        )

    def _prepare(
        self, storage: Storage, scale: float, rounding: str
    ) -> tuple[typing.Any, bool]:
        """Quantize a storage; honors legacy ``_prepare_data`` overrides.

        Returns the int16 data and whether the payload is encrypted. The flag is
        read after quantizing because legacy subclasses set it inside
        ``_prepare_data``.
        """
        return _encode.prepare(self, storage, scale, rounding)

    def _write(
        self,
        file: str | typing.IO | Path,
        data: ParentStorage,
        scale: float = FULL_SCALE,
        rounding: str = "half_away",
        level_shift_db: float = 0.0,
    ):
        _encode.write_single(self, file, data, scale, rounding, level_shift_db)

    def _write_mwv(
        self,
        file: str | typing.IO | Path,
        datas: ParentStorage,
        scale: float = FULL_SCALE,
        rounding: str = "half_away",
        level_shift_db: float = 0.0,
    ):
        _encode.write_multi(self, file, datas, scale, rounding, level_shift_db)

    @staticmethod
    def _prepare_data(
        data: Storage,
        scale: float = FULL_SCALE,
        rounding: str = "half_away",
    ) -> np.ndarray:
        """Quantize the samples to interleaved little-endian int16."""
        return _encode.stock_prepare_data(data, scale, rounding)

    # -- tag writers, kept as aliases for code that calls them ----------------------

    _write_common_header = staticmethod(_encode._write_common_header)
    _write_type = staticmethod(_encode._write_type)
    _write_copyright = staticmethod(_encode._write_copyright)
    _write_comment = staticmethod(_encode._write_comment)
    _write_date = staticmethod(_encode._write_date)
    _level_offs_from_meta = staticmethod(_encode._level_offs_from_meta)
    _write_level_offset = staticmethod(_encode._write_level_offset)
    _write_clock = staticmethod(_encode._write_clock)
    _write_samples = staticmethod(_encode._write_samples)
    _write_reflevel = staticmethod(_encode._write_reflevel)
    _write_marker = staticmethod(_encode._write_marker)
    _write_control_length = staticmethod(_encode._write_control_length)
    _write_control_list = staticmethod(_encode._write_control_list)
    _write_empty_tag = staticmethod(_encode._write_empty_tag)
    _write_waveform = staticmethod(_encode._write_waveform)
    _write_mwv_segment_count = staticmethod(_encode._write_mwv_segment_count)
    _write_mwv_segment_length = staticmethod(_encode._write_mwv_segment_length)
    _write_mwv_segment_start = staticmethod(_encode._write_mwv_segment_start)
    _write_mwv_clock = staticmethod(_encode._write_mwv_clock)
    _write_mwv_segment_level_offs = staticmethod(_encode._write_mwv_segment_level_offs)
    _write_mwv_clock_mode = staticmethod(_encode._write_mwv_clock_mode)
    _write_mwv_level_mode = staticmethod(_encode._write_mwv_level_mode)
    _write_mwv_segment_comment = staticmethod(_encode._write_mwv_segment_comment)
    _write_mwv_segment_files = staticmethod(_encode._write_mwv_segment_files)
