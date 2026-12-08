"""Load implementation for iqw.

The class is the legacy front of the iqw adapter in ``_model``: the adapter reads the
file, and this module wraps the samples in the legacy ``ParentStorage``.

The adapter and the model are imported when a method first needs them, because
importing ``RsWaveform`` must not import ``RsWaveform.model`` yet.
"""

from __future__ import annotations

import typing

import numpy as np

from ..formats.float32_iq import decode_float_iq
from ..legacy.load_interface import LoadInterface
from ..legacy.meta import Meta
from ..legacy.parent_storage import ParentStorage

if typing.TYPE_CHECKING:
    from pathlib import Path

# What the adapter gets from a hook whose result it would refuse; see ``_keeping``.
_NO_SAMPLES = np.empty(0, dtype=np.complex64)


class Load(LoadInterface):
    """Load class for iqw."""

    def load(
        self,
        file: str | typing.IO | Path,
        *,
        dtype: type | str | np.dtype = np.complex64,
    ) -> ParentStorage:
        """Load iwq data from file.

        The file holds neither a sample rate nor meta data, so the meta data of the
        result is empty and has no ``clock`` key.

        Args:
            file: Path or binary stream.
            dtype: ``complex64`` or ``complex128``.

        Raises:
            ValueError: ``dtype`` is neither ``complex64`` nor ``complex128``, or the
                file does not hold whole samples.
        """
        from .. import _legacy_raw
        from . import _model

        # np.dtype() keeps None an error: the adapter reads None as the default.
        waveform = _model.decode(file, dtype=np.dtype(dtype))
        storage = _legacy_raw.new_storage(waveform.iq, Meta(no_defaults=True))
        return _legacy_raw.new_parent_storage([storage], _filename_of(file))

    def load_in_chunks(
        self, file: str | typing.IO | Path, samples: int, offset: int
    ) -> ParentStorage:
        """Load chunk iwq data from file.

        The ``_extract_iq`` hook of the class turns the bytes of the window into the
        samples, so a subclass that overrides it controls the decoding. A window past
        the end of the file gives the samples that exist. A ``bool`` counts as the
        integer it is. The storage keeps what the hook returns, also when that is not
        a one-dimensional complex array.

        Args:
            file: Path or binary stream.
            samples: The number of samples to read. A negative number reads to the
                end of the file, as ``read(-1)`` does.
            offset: The number of samples to skip.

        Raises:
            TypeError: ``samples`` or ``offset`` is not an integer (a float and None
                are refused).
            ValueError: ``offset`` is negative, or the window does not hold whole
                samples.
        """
        from .. import _legacy_raw
        from . import _model

        kept: list[typing.Any] = []
        _model.decode(
            file,
            offset=_whole_number("offset", offset),
            count=_count_of(samples),
            extract_iq=_keeping(self._extract_iq, kept),
        )
        storage = _legacy_raw.new_storage(kept[0], Meta())
        return _legacy_raw.new_parent_storage([storage], _filename_of(file))

    def load_meta(self, file: str | typing.IO | Path) -> ParentStorage:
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


def _filename_of(file: str | typing.IO | Path) -> str:
    """Return the ``filename`` of the result: a ``str`` path, else an empty string."""
    return file if isinstance(file, str) else ""


def _whole_number(name: str, value: object) -> int:
    """Return ``value`` as the adapter's window rule needs it for a legacy call.

    The adapter reads None as "from the start" or "to the end", and refuses a ``bool``.
    The legacy method refused None and counted a ``bool`` as 1, so None is refused
    here and a ``bool`` becomes its integer. The rule of the adapter decides about
    everything else.
    """
    if value is None:
        raise TypeError(f"{name} must be an int, not None")
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    return typing.cast("int", value)  # any other type is refused by the adapter


def _count_of(samples: object) -> int | None:
    """Return the count for the adapter: None, which means "to the end", if negative.

    The legacy method passed ``samples`` times the sample size to ``read``, and a
    negative size reads to the end of the file.
    """
    count = _whole_number("samples", samples)
    if isinstance(count, (int, np.integer)) and count < 0:
        return None
    return count


def _keeping(
    hook: typing.Callable[[bytes], typing.Any], kept: list[typing.Any]
) -> typing.Callable[[bytes], typing.Any]:
    """Return a hook for the adapter that also keeps the result of ``hook``.

    The result is appended to ``kept``. The adapter refuses a result that is not a
    one-dimensional complex array, but the legacy loader stored whatever the hook
    returned. For a result that the adapter would refuse, the adapter gets an empty
    array instead, and the caller reads the real result from ``kept``. For any other
    result both are the same object.
    """
    from ..model.waveform import _check_iq

    def extract(content: bytes) -> typing.Any:
        result = hook(content)
        kept.append(result)
        try:
            _check_iq(result)
        except (TypeError, ValueError):
            return _NO_SAMPLES
        return result

    return extract
