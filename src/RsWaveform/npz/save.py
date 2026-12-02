"""Save implementation for generic waveform."""

from __future__ import annotations

import typing

import numpy as np

from ..parent_storage import ParentStorage
from ..save_interface import SaveInterface, warn_gain_and_scale_ignored
from . import meta_json
from .npz_inteface import NpzInterface

if typing.TYPE_CHECKING:
    from pathlib import Path


# Complex samples in one array per storage (``iq_<n>``); the default layout.
FORMAT_ID = "rswaveform-npz-3"
# Split samples in ``i_<n>`` and ``q_<n>``; written when the dtype is a real float.
FORMAT_ID_SPLIT = "rswaveform-npz-2"
FORMAT_IDS = (FORMAT_ID, FORMAT_ID_SPLIT)

_STORED_COMPLEX = (np.dtype(np.complex64), np.dtype(np.complex128))


class Save(SaveInterface, NpzInterface):
    """Save class for generic waveform."""

    def save(
        self,
        file: typing.Union[str, typing.IO, Path],
        datas: ParentStorage,
        scale: float = 1.0,
        *,
        gain: typing.Optional[float] = None,
    ) -> None:
        """Save waveform data to file.

        The file holds plain arrays and the meta data of each storage as JSON text
        (``meta_<n>``), so it loads without pickle. The samples of each storage are
        one complex array ``iq_<n>``, or ``i_<n>`` and ``q_<n>`` when the dtype is
        a real float (see :attr:`dtype`).

        npz stores neither gain nor scale. A ``scale`` or ``gain`` other than 1
        emits a ``UserWarning`` and the samples are written unchanged.
        """
        warn_gain_and_scale_ignored("npz", scale, gain)
        split = self.dtype is not None and self.dtype.kind == "f"
        arrays: typing.Dict[str, typing.Any] = {
            "format": np.array(FORMAT_ID_SPLIT if split else FORMAT_ID),
            "count": np.array(len(datas.storages)),
        }
        for index, storage in enumerate(datas.storages):
            samples = np.asarray(storage.data)
            if split:
                arrays[f"i_{index}"] = np.real(samples).astype(self.dtype)
                arrays[f"q_{index}"] = np.imag(samples).astype(self.dtype)
            else:
                arrays[f"iq_{index}"] = _complex_samples(samples, self.dtype)
            meta = storage.meta._items  # pylint: disable=W0212
            arrays[f"meta_{index}"] = np.array(meta_json.dumps(meta))
        np.savez_compressed(file, **arrays)  # type: ignore


def _complex_samples(
    samples: np.ndarray, dtype: typing.Optional[np.dtype]
) -> np.ndarray:
    """Return the samples as one complex array, without rounding them.

    Args:
        samples: The samples of one storage.
        dtype: A complex dtype to cast to, or None to keep the precision: complex64
            and complex128 stay as they are, real input becomes complex64.
    """
    if dtype is not None:
        return samples.astype(dtype)
    if samples.dtype.kind != "c":
        return samples.astype(np.complex64)
    if samples.dtype in _STORED_COMPLEX:
        return samples
    return samples.astype(np.complex128)
