"""Load implementation for iqw."""

from __future__ import annotations

import os
import typing

import numpy as np

from ..formats.float32_iq import decode_float_iq
from ..load_interface import LoadInterface
from ..parent_storage import ParentStorage
from ..utility.file_handling import open_buffer, read_file_handle

if typing.TYPE_CHECKING:
    from pathlib import Path

_BYTES_PER_SAMPLE = 8  # two little-endian float32
_SKIP_BLOCK = 1 << 20


def _skip(fp: typing.IO, count: int) -> None:
    """Advance a binary stream by count bytes, seeking when the stream allows it."""
    if fp.seekable():
        fp.seek(count, os.SEEK_CUR)
        return
    while count > 0:
        block = fp.read(min(count, _SKIP_BLOCK))
        if not block:
            return
        count -= len(block)


class Load(LoadInterface):
    """Load class for iqw."""

    def load(
        self,
        file: typing.Union[str, typing.IO, Path],
        *,
        dtype: typing.Union[type, str, np.dtype] = np.complex64,
    ) -> ParentStorage:
        """Load iwq data from file."""
        parent_storage = ParentStorage(no_defaults=True)
        with open_buffer(file) as content:
            iq_data = decode_float_iq(content, dtype=dtype)[0]
        parent_storage.storages[0].data = iq_data
        if isinstance(file, str):
            parent_storage.filename = file
        return parent_storage

    def load_in_chunks(
        self, file: typing.Union[str, typing.IO, Path], samples: int, offset: int
    ) -> ParentStorage:
        """Load chunk iwq data from file."""
        parent_storage = ParentStorage()
        with read_file_handle(file) as fp:
            _skip(fp, offset * _BYTES_PER_SAMPLE)
            content = fp.read(samples * _BYTES_PER_SAMPLE)
        iq_data = self._extract_iq(content)
        parent_storage.storages[0].data = iq_data
        if isinstance(file, str):
            parent_storage.filename = file
        return parent_storage

    def load_meta(self, file: typing.Union[str, typing.IO, Path]) -> ParentStorage:
        """Load meta information only from iqw file."""
        raise Exception("Iqw does not contain meta data!")

    @staticmethod
    def _extract_data(content: bytes):
        return decode_float_iq(content)[0]

    def _extract_iq(self, content: bytes) -> np.ndarray:
        data = self._extract_data(content)
        return data

    @staticmethod
    def _extract_pairs(buf: bytes, start: int = 0) -> bytes:
        """Extract the I (start=0) or Q (start=1) float32 values as bytes."""
        values = np.frombuffer(buf, dtype="<f4")
        return values[start::2].tobytes()
