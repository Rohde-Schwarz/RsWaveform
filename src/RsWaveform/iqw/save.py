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
from ..legacy.parent_storage import ParentStorage
from ..legacy.save_interface import SaveInterface, warn_gain_and_scale_ignored
from ..legacy.storage import Storage
from ..utility.file_handling import write_file_handle
from ..utility.save_notices import report_iqw_clock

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


def _clock_of(datas: ParentStorage) -> typing.Any:
    """Return the ``clock`` entry of the first storage, or None if there is none.

    iqw saves the samples only, so a storage may have no meta data at all; that is
    a waveform without a clock.
    """
    meta = getattr(datas.storages[0], "meta", None) if datas.storages else None
    getter = getattr(meta, "get", None)
    return getter("clock") if callable(getter) else None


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
        values to write, so a subclass that overrides it controls the encoding. A
        subclass that overrides ``_write`` or ``_write_data`` controls the writing:
        ``save`` calls them as it always did. Without such an override the adapter
        writes the file, and a failing write leaves no file behind.

        iqw stores no clock, and a file that is loaded again has the default clock
        of 1 GHz. A save whose clock is a finite number other than that default emits
        one :class:`~RsWaveform.errors.ClockNotStoredWarning` (a ``UserWarning``)
        before anything is written. It names the clock and points at the caller of
        ``save``. Any value that ``float`` converts to a finite number counts, such as
        a numpy scalar, a ``Fraction`` or a ``Decimal``. A storage without a ``clock``
        key, one with the default clock, the save of a loaded file, a NaN or infinite
        clock (other validation owns it), a ``bool``, a string and any value that
        ``float`` cannot convert are silent. Save to iq.tar or npz to keep the clock,
        or silence the warning with
        ``warnings.filterwarnings("ignore", category=ClockNotStoredWarning)``.

        Args:
            file: Path or binary stream.
            datas: Storage to write. It must hold exactly one segment.
            scale: Ignored. A value other than 1.0 emits a ``UserWarning``.
            gain: Ignored, because iqw stores no gain. A value other than 1.0
                emits a ``UserWarning``.

        Raises:
            ValueError: ``datas`` has more than one segment. Nothing is written.
        """
        check_single_segment(datas)
        # The warning is raised here, not by the adapter, so that it points at the
        # caller of this method.
        warn_gain_and_scale_ignored("iqw", scale, gain)
        from ..wv._validate import logical_stacklevel  # lazy: wv imports this module

        report_iqw_clock(_clock_of(datas), logical_stacklevel(3, skip=1))
        if self._overrides_write():
            self._write(file, datas)
            return
        if not datas.storages:  # an empty file, as for any other number of samples
            self._encode(file, np.empty(0, np.complex64), None)
            return
        self._encode(file, datas.storages[0].data, self._prepare_data_hook())

    def _overrides_write(self) -> bool:
        """Return whether a subclass replaced ``_write`` or ``_write_data``."""
        cls = type(self)
        return cls._write is not Save._write or cls._write_data is not Save._write_data

    @staticmethod
    def _prepare_data(iq_samples: np.ndarray) -> np.ndarray:
        """Interleave I and Q as float values."""
        return encode_float_iq(np.asarray(iq_samples), "<f8")

    def _prepare_data_hook(self) -> typing.Callable[[np.ndarray], np.ndarray] | None:
        """Return the hook of an overriding subclass, or None for the fast path.

        Raises:
            TypeError: The subclass replaced ``_prepare_data`` by something that is
                not callable.
        """
        if type(self)._prepare_data is Save._prepare_data:
            return None  # the adapter encodes float32 directly, with no float64 copy
        hook = self._prepare_data
        if not callable(hook):
            raise TypeError(f"'{type(hook).__name__}' object is not callable")
        return hook

    @staticmethod
    def _encode(
        target: str | typing.IO | Path,
        data: typing.Any,
        hook: typing.Callable[[np.ndarray], np.ndarray] | None,
    ) -> None:
        """Write ``data`` through the adapter; iqw stores no metadata."""
        from .. import _legacy_raw
        from . import _model

        _model.encode(target, _legacy_raw.unchecked_samples(data), prepare_data=hook)

    def _write(self, file: str | typing.IO | Path, data: ParentStorage) -> None:
        """Write the samples of every storage of ``data`` one after the other.

        ``save`` calls this method only for a subclass that overrides it or
        ``_write_data``. The file is opened before the first storage is written.
        """
        with write_file_handle(file) as handle:
            for storage in data.storages:
                self._write_data(handle, storage)

    def _write_data(self, file: typing.IO, data: Storage) -> None:
        """Write the samples of one storage to an open stream.

        ``save`` calls this method (through ``_write``) only for a subclass that
        overrides it or ``_write``.
        """
        self._encode(file, data.data, self._prepare_data_hook())
