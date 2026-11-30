"""Save implementation for generic waveform."""

from __future__ import annotations

import typing

import numpy as np

from ..parent_storage import ParentStorage
from ..save_interface import SaveInterface
from . import meta_json
from .npz_inteface import NpzInterface

if typing.TYPE_CHECKING:
    from pathlib import Path


FORMAT_ID = "rswaveform-npz-2"


class Save(SaveInterface, NpzInterface):
    """Save class for generic waveform."""

    def save(
        self,
        file: typing.Union[str, typing.IO, Path],
        datas: ParentStorage,
        scale: float = np.power(2, np.iinfo(np.int16).bits - 1),
    ) -> None:
        """Save waveform data to file.

        The file holds plain arrays (``i_<n>``, ``q_<n>``) and the meta data of each
        storage as JSON text (``meta_<n>``), so it loads without pickle.
        """
        arrays: typing.Dict[str, typing.Any] = {
            "format": np.array(FORMAT_ID),
            "count": np.array(len(datas.storages)),
        }
        for index, storage in enumerate(datas.storages):
            arrays[f"i_{index}"] = np.real(storage.data).astype(self.dtype)
            arrays[f"q_{index}"] = np.imag(storage.data).astype(self.dtype)
            meta = storage.meta._items  # pylint: disable=W0212
            arrays[f"meta_{index}"] = np.array(meta_json.dumps(meta))
        np.savez_compressed(file, **arrays)  # type: ignore
