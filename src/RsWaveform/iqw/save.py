"""Save implementation for iqw."""

from __future__ import annotations

import typing

import numpy as np

from ..formats.float32_iq import encode_float_iq
from ..parent_storage import ParentStorage
from ..save_interface import SaveInterface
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
    ) -> None:
        """Save iq samples to iqw file."""
        self._write(file, datas, scale)

    @staticmethod
    def _scale_data(iq_samples: np.ndarray, scale: float = 1.0) -> np.ndarray:
        if scale == 1.0:
            return iq_samples
        return (1 / scale) * iq_samples

    @staticmethod
    def _prepare_data(iq_samples: np.ndarray) -> np.ndarray:
        """Interleave I and Q as float values."""
        return encode_float_iq(np.asarray(iq_samples), "<f8")

    def _write(
        self,
        file: typing.Union[str, typing.IO, Path],
        data: ParentStorage,
        scale: float = 1.0,
    ):
        with write_file_handle(file) as fp:
            for storage in data.storages:
                self._write_data(fp, storage, scale)

    def _write_data(self, file: typing.IO, data: Storage, scale: float = 1.0):
        scaled = self._scale_data(np.asarray(data.data), scale)
        if type(self)._prepare_data is Save._prepare_data:
            encoded = encode_float_iq(scaled, "<f4")  # fast path, no float64 copy
        else:  # 0.5.x subclasses override _prepare_data; honor their output
            encoded = np.ascontiguousarray(self._prepare_data(scaled), dtype="<f4")
        view = memoryview(typing.cast(typing.Any, encoded)).cast("B")
        for start in range(0, len(view), _WRITE_BLOCK):
            file.write(view[start : start + _WRITE_BLOCK])
