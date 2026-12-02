"""Load implementation for generic waveform."""

from __future__ import annotations

import logging
import re
import typing

import numpy as np
import numpy.typing as npt

from ..load_interface import LoadInterface
from ..meta import Meta
from ..parent_storage import ParentStorage
from ..storage import Storage
from . import meta_json
from .npz_inteface import NpzInterface, checked_dtype
from .save import FORMAT_IDS

if typing.TYPE_CHECKING:
    from pathlib import Path


LOGGER = logging.getLogger(__name__)


class Load(LoadInterface, NpzInterface):
    """Load class for generic waveform."""

    def load(
        self,
        file: typing.Union[str, typing.IO, Path],
        allow_pickle: bool = False,
        *,
        dtype: typing.Optional[npt.DTypeLike] = None,
    ) -> ParentStorage:
        """Load waveform data from npz file.

        Files written by RsWaveform 0.6 and newer hold plain arrays and JSON meta
        data and need no pickle. Files from older versions store their meta data
        as pickled objects. Unpickling can execute arbitrary code, so it is off by
        default.

        With ``dtype`` unset, the samples keep the precision they were stored with:
        complex64 or float16/float32 pairs load as complex64, float64 pairs and
        complex128 samples as complex128. An explicit ``dtype`` (or else
        :attr:`dtype`) is honored.

        Args:
            file: The npz file.
            allow_pickle: Allow unpickling object arrays of files written by older
                versions. Only enable it for files you trust.
            dtype: Complex or real float dtype of the samples. ``None`` keeps the
                stored precision unless :attr:`dtype` is set.

        Raises:
            ValueError: If the file is an old file that needs pickle and
                ``allow_pickle`` is False, if it does not match the schema, or if
                ``dtype`` is neither complex nor float.
        """
        target = self.dtype if dtype is None else checked_dtype(dtype)
        data_objs = self._read_objects(file, allow_pickle)
        if not data_objs:
            raise ValueError(f"File {file} is not compliant to data schema.")
        parent = ParentStorage(number_of_storages=len(data_objs))
        for idx, obj in enumerate(data_objs):
            samples = self._samples(obj, idx, file)
            if samples is None:
                continue
            storage = Storage()
            storage.data = _as_dtype(samples, target)
            storage.meta = Meta(no_defaults=True, **obj.get("meta", {}))
            parent.storages[idx] = storage
        return parent

    @staticmethod
    def _samples(obj: dict, idx: int, file: typing.Any) -> typing.Optional[np.ndarray]:
        """Return the complex samples of one entry, or None if it is skipped."""
        if obj.get("iq") is not None:
            return obj["iq"]
        i_values = obj.get("i")
        q_values = obj.get("q")
        if i_values is None:
            LOGGER.warning(
                (
                    "Skipping index %s of file %s content because no i values are"
                    " in it."
                ),
                idx,
                str(file),
            )
            return None
        if q_values is None:
            q_values = np.zeros_like(i_values)
        if len(i_values) != len(q_values):
            LOGGER.warning(
                (
                    "Skipping index %s of file %s content because i value and"
                    " q value lengths are not identical."
                ),
                idx,
                str(file),
            )
            return None
        return _combine(i_values, q_values)

    def _read_objects(self, file: typing.Any, allow_pickle: bool) -> typing.Any:
        """Read all entries and close the archive, also when a check fails."""
        content = np.load(file=file, allow_pickle=allow_pickle)
        try:
            if "format" in content:
                return self._read_entries(content, file)
            return self._read_legacy_entries(content, file, allow_pickle)
        finally:
            close = getattr(content, "close", None)
            if close is not None:
                close()

    @staticmethod
    def _read_entries(content: typing.Any, file: typing.Any) -> list:
        """Read the pickle-free layouts: ``iq_<n>`` or ``i_<n>``/``q_<n>``, and meta."""
        if str(content["format"]) not in FORMAT_IDS:
            raise ValueError(f"File {file} has an unknown npz format.")
        count = int(content["count"])
        present = {
            match.group(1)
            for name in content.files
            if (match := re.fullmatch(r"(?:iq|i|q|meta)_(\d+)", name))
        }
        if not 0 <= count <= len(present):
            raise ValueError(
                f"File {file} announces {count} entries but holds {len(present)}."
            )
        entries = []
        for index in range(count):
            entry: typing.Dict[str, typing.Any] = {}
            if f"iq_{index}" in content:
                entry["iq"] = _complex_entry(content[f"iq_{index}"], index, file)
            if f"i_{index}" in content:
                entry["i"] = content[f"i_{index}"]
            if f"q_{index}" in content:
                entry["q"] = content[f"q_{index}"]
            if f"meta_{index}" in content:
                entry["meta"] = meta_json.loads(str(content[f"meta_{index}"]))
            entries.append(entry)
        return entries

    @staticmethod
    def _read_legacy_entries(
        content: typing.Any, file: typing.Any, allow_pickle: bool
    ) -> typing.Any:
        """Read the layout of RsWaveform <= 0.5 (a pickled list of dicts)."""
        try:
            return content.get("storages")
        except ValueError as exc:
            if allow_pickle:
                raise
            raise ValueError(
                f"File {file} was written by RsWaveform 0.5 or older and stores "
                "pickled objects. Pass allow_pickle=True "
                '(load_options={"allow_pickle": True} for convert) only if you '
                "trust the file."
            ) from exc

    def load_in_chunks(
        self,
        file: typing.Union[str, typing.IO, Path],
        samples: int,
        offset: int,
        allow_pickle: bool = False,
    ) -> ParentStorage:
        """Load chunk waveform data from file."""
        parent = self.load(file, allow_pickle=allow_pickle)
        for idx, storage in enumerate(parent.storages):
            if offset + samples > len(storage.data):
                raise ValueError(
                    f"Could not load chunks for index {idx} of file {file} because "
                    f"offset {offset} and sample count {samples} is greater than length"
                    f" of available data {len(storage.data)}. "
                )
            storage.data = storage.data[offset : offset + samples]
        return parent

    def load_meta(
        self, file: typing.Union[str, typing.IO, Path], allow_pickle: bool = False
    ) -> ParentStorage:
        """Load meta information only from wv file."""
        parent = self.load(file, allow_pickle=allow_pickle)
        for storage in parent.storages:
            storage.data = np.empty((0, 0))
        return parent


def _complex_entry(values: np.ndarray, index: int, file: typing.Any) -> np.ndarray:
    """Return the ``iq_<n>`` array of an entry, refusing non-complex values."""
    if values.dtype.kind != "c":
        raise ValueError(
            f"File {file} entry {index} holds iq values of dtype {values.dtype}, "
            "not complex values."
        )
    return values


def _combine(i_values: np.ndarray, q_values: np.ndarray) -> np.ndarray:
    """Join split i and q values into complex samples at their stored precision."""
    out_type = np.result_type(i_values.dtype, q_values.dtype, np.complex64)
    out = np.empty(i_values.shape, dtype=out_type)
    out.real = i_values
    out.imag = q_values
    return out


def _as_dtype(samples: np.ndarray, dtype: typing.Optional[np.dtype]) -> np.ndarray:
    """Cast complex samples to the loader dtype; None keeps the stored precision."""
    if dtype is None:
        return samples
    out_type = dtype if dtype.kind == "c" else np.result_type(dtype, np.complex64)
    return samples.astype(out_type)
