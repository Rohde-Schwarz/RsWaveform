"""Save implementation for iqw."""

from __future__ import annotations

import typing

import numpy as np

from ..formats.float32_iq import encode_float_iq
from ..parent_storage import ParentStorage
from ..save_interface import SaveInterface, warn_gain_and_scale_ignored
from ..storage import Storage
from ..utility.file_handling import write_file_handle

if typing.TYPE_CHECKING:
    from pathlib import Path

_WRITE_BLOCK = 1 << 26


class Save(SaveInterface):
    """Save class for iqw."""

    def save(
        self,
        file: typing.Union[str, typing.IO, Path],
        datas: ParentStorage,
        scale: float = 1.0,
        *,
        gain: float | None = None,
    ) -> None:
        """Save iq samples to iqw file; the samples are written unchanged.

        Args:
            file: Path or binary stream.
            datas: Storages to write.
            scale: Ignored. A value other than 1.0 emits a ``UserWarning``.
            gain: Ignored, because iqw stores no gain. A value other than 1.0
                emits a ``UserWarning``.
        """
        warn_gain_and_scale_ignored("iqw", scale, gain)
        self._write(file, datas)

    @staticmethod
    def _prepare_data(iq_samples: np.ndarray) -> np.ndarray:
        """Interleave I and Q as float values."""
        return encode_float_iq(np.asarray(iq_samples), "<f8")

    def _write(
        self,
        file: typing.Union[str, typing.IO, Path],
        data: ParentStorage,
    ):
        with write_file_handle(file) as fp:
            for storage in data.storages:
                self._write_data(fp, storage)

    def _write_data(self, file: typing.IO, data: Storage):
        samples = np.asarray(data.data)
        if type(self)._prepare_data is Save._prepare_data:
            encoded = encode_float_iq(samples, "<f4")  # fast path, no float64 copy
        else:  # 0.5.x subclasses override _prepare_data; honor their output
            encoded = np.ascontiguousarray(self._prepare_data(samples), dtype="<f4")
        view = memoryview(typing.cast(typing.Any, encoded)).cast("B")
        for start in range(0, len(view), _WRITE_BLOCK):
            file.write(view[start : start + _WRITE_BLOCK])
