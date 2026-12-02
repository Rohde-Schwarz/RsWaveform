"""Load, manipulate and save R&S waveform files."""

from __future__ import annotations

import io
import typing
import warnings
from importlib.metadata import PackageNotFoundError, version

import numpy as np

from . import iqtar, iqw, wv
from .bulk import WaveformItem, read_many, write_many
from .conversion import convert
from .errors import (
    BulkError,
    CodecError,
    CodecNotFoundError,
    EncryptionNotSupportedError,
    IqTarParseError,
    IqTarSpecWarning,
    ReadManyError,
    RsWaveformError,
    WriteManyError,
    WvParseError,
    WvSpecWarning,
)
from .load_interface import LoadInterface
from .meta import Meta
from .meta.defaults import META_IQTAR_DEFAULTS, META_WV_DEFAULTS
from .parent_storage import ParentStorage
from .save_interface import SaveInterface
from .utility.dsp import (
    calculate_par,
    calculate_peak,
    calculate_rms,
    convert_to_db,
    normalize,
)
from .utility.indexed_access import IndexedAccessor
from .wv.writer import WvWriter

if typing.TYPE_CHECKING:
    from pathlib import Path

__version__ = "unknown"
try:
    __version__ = version(__package__)  # ty: ignore[invalid-argument-type]
except PackageNotFoundError:
    # package is not installed
    pass

# Metadata keywords of the constructor. The defaults cover every Meta property.
# The other names are written or read by the loaders and savers.
_KNOWN_META_KEYS = frozenset(
    {
        *META_WV_DEFAULTS,
        *META_IQTAR_DEFAULTS,
        "encryption",
        "encryption_flag",
        "unknown_tags",
        "datafilename",
        "datatype",
        "format",
        "name",
        "numberofchannels",
        "mwv_segment0_comment",
        "mwv_segment_clock",
        "mwv_segment_count",
        "mwv_segment_length",
        "mwv_segment_level_offs",
    }
)


class RsWaveform:
    """RsWaveform class for loading and saving IQ data."""

    def __init__(
        self,
        load: type[LoadInterface] = wv.Load,
        save: type[SaveInterface] = wv.Save,
        file: None | str | typing.IO | Path = None,
        nr_samples: None | int = None,
        samples_offset: None | int = None,
        only_meta_data: bool = False,
        load_options: typing.Mapping[str, typing.Any] | None = None,
        **meta: typing.Any,
    ) -> None:
        """Initialize an R&S Waveform class.

        ``load_options`` (for example ``{"allow_pickle": True}`` for a 0.5.x npz
        file) are forwarded to the loader when ``file`` is given. Additional
        keyword arguments populate the metadata of the first storage, for example
        ``RsWaveform(clock=1e9)``.
        """
        options = dict(load_options or {})
        if not issubclass(load, LoadInterface):
            raise ValueError(f"Loader is not of type {type(LoadInterface)}")
        if not issubclass(save, SaveInterface):
            raise ValueError(f"Saver is not of type {type(SaveInterface)}")
        self.loader = load()
        self.saver = save()
        self._parent_storage = ParentStorage()
        if file:
            if not only_meta_data:
                if nr_samples is None and samples_offset is None:
                    self.load(file, **options)
                elif nr_samples is not None and samples_offset is not None:
                    self.load_in_chunks(file, nr_samples, samples_offset, **options)
                else:
                    raise ValueError(
                        "You need to define both nr_samples and "
                        "samples_offset to load chunks!"
                    )
            else:
                self.load_meta(file, **options)
        if meta:
            unknown = sorted(set(meta) - _KNOWN_META_KEYS)
            if unknown:
                warnings.warn(
                    f"unknown metadata keyword(s) {', '.join(unknown)} are stored "
                    "as given; check the spelling",
                    UserWarning,
                    stacklevel=2,
                )
            self._parent_storage.storages[0].meta.update(meta)

    def load(self, file: str | typing.IO | Path, **options: typing.Any) -> None:
        """Load a waveform file with a set loader class.

        ``options`` (for example ``strict=True`` or ``dtype=np.complex128``) are
        forwarded to the loader.
        """
        self._parent_storage = self.loader.load(file, **options)

    def load_in_chunks(
        self,
        file: str | typing.IO | Path,
        nr_samples: int,
        samples_offset: int,
        **options: typing.Any,
    ) -> None:
        """Load a chunk of a waveform file with a set loader class.

        ``options`` (for example ``strict=True``) are forwarded to the loader.
        """
        self._parent_storage = self.loader.load_in_chunks(
            file, nr_samples, samples_offset, **options
        )

    def load_meta(self, file: str | typing.IO | Path, **options: typing.Any) -> None:
        """Load meta of a waveform file with a set loader class.

        ``options`` are forwarded to the loader.
        """
        self._parent_storage = self.loader.load_meta(file, **options)

    def save(
        self,
        file: str | typing.IO | Path,
        scale: float | None = None,
        **options: typing.Any,
    ) -> None:
        """Save a waveform file with a set saver class.

        Args:
            file: Path or binary stream.
            scale: Deprecated code of full scale for wv; passing it emits a
                ``DeprecationWarning``. If omitted, the saver applies its default
                (full scale 32767 for wv).
            **options: Forwarded to the saver, for example ``gain=0.5`` for wv.
        """
        if scale is None:
            self.saver.save(file, self._parent_storage, **options)
        else:
            self.saver.save(file, self._parent_storage, scale, **options)

    def tobytes(self) -> bytes:
        """Get waveform file content as bytes."""
        with io.BytesIO() as bio:
            self.save(bio)
            data = bio.getvalue()
        return data

    def frombytes(self, binary_data: bytes | io.BytesIO, **options: typing.Any) -> None:
        """Load waveform from bytes file content; ``options`` go to the loader."""
        if isinstance(binary_data, bytes):
            with io.BytesIO(binary_data) as bio:
                self.load(bio, **options)
        else:
            self.load(binary_data, **options)

    @property
    def filename(self) -> str:
        """Get the waveform filename."""
        return self._parent_storage.filename

    @filename.setter
    def filename(self, file_name: str) -> None:
        """Set the waveform filename."""
        self._parent_storage.filename = file_name

    @IndexedAccessor
    def meta(self, index: int) -> Meta:
        """Get the waveform storage metadata."""
        return self._parent_storage.storages[index].meta

    @meta.setter
    def meta_setter(self, index: int, meta: Meta) -> None:
        """Set the waveform storage metadata."""
        self._parent_storage.storages[index].meta = meta

    @meta.length
    def _meta_length(self) -> int:
        """Get the number of storages."""
        return len(self._parent_storage.storages)

    @IndexedAccessor
    def data(self, index: int) -> np.ndarray:
        """Get the waveform IQ data."""
        return self._parent_storage.storages[index].data

    @data.setter
    def data_setter(self, index: int, data: np.ndarray) -> None:
        """Set the waveform storage IQ data."""
        self._parent_storage.storages[index].data = data

    @data.length
    def _data_length(self) -> int:
        """Get the number of storages."""
        return len(self._parent_storage.storages)

    @property
    def parent_storage(self) -> ParentStorage:
        """Get parent storage."""
        return self._parent_storage


class Iqw(RsWaveform):
    """Iqw class for loading and saving IQ data."""

    def __init__(
        self,
        load: type[LoadInterface] = iqw.Load,
        save: type[SaveInterface] = iqw.Save,
        file: None | str | typing.IO | Path = None,
        nr_samples: None | int = None,
        samples_offset: None | int = None,
        load_options: typing.Mapping[str, typing.Any] | None = None,
    ) -> None:
        """Initialize a Iqw class."""
        super().__init__(
            load,
            save,
            file,
            nr_samples,
            samples_offset,
            False,
            load_options=load_options,
        )

    def save(
        self,
        file: str | typing.IO | Path,
        scale: float | None = None,
        **options: typing.Any,
    ) -> None:
        """Save an iqw file with a set saver class; samples are written unchanged.

        ``scale`` defaults to 1.0. iqw stores no gain, so ``scale`` and ``gain``
        other than 1 emit a ``UserWarning`` and are ignored.
        """
        full_scale = 1.0 if scale is None else scale
        self.saver.save(file, self._parent_storage, full_scale, **options)


class IqTar(RsWaveform):
    """Iqtar class for loading and saving IQ data."""

    def __init__(
        self,
        load: type[LoadInterface] = iqtar.Load,
        save: type[SaveInterface] = iqtar.Save,
        file: None | str | Path | typing.IO = None,
        nr_samples: None | int = None,
        samples_offset: None | int = None,
        only_meta_data: bool = False,
        load_options: typing.Mapping[str, typing.Any] | None = None,
    ) -> None:
        """Initialize a IQtar class."""
        super().__init__(
            load,
            save,
            file,
            nr_samples,
            samples_offset,
            only_meta_data,
            load_options=load_options,
        )

    def save(
        self,
        file: str | typing.IO | Path,
        scale: float | None = None,
        **options: typing.Any,
    ) -> None:
        """Save an iq.tar file with a set saver class; samples are written unchanged.

        ``scale`` defaults to 1.0 and is written as the full-scale ``ScalingFactor``
        in volts. ``gain`` is ignored with a ``UserWarning``.
        """
        full_scale = 1.0 if scale is None else scale
        self.saver.save(file, self._parent_storage, full_scale, **options)


def __getattr__(name: str) -> typing.Any:
    """Return the deprecated ``IntegerIndexedProperty`` alias; other names raise.

    The alias is not in ``__all__``. It emits a ``DeprecationWarning`` on each
    access and is removed in 1.0.
    """
    if name == "IntegerIndexedProperty":
        warnings.warn(
            "RsWaveform.IntegerIndexedProperty is deprecated and will be removed in "
            "1.0; use RsWaveform.utility.indexed_access.IndexedAccessor instead",
            DeprecationWarning,
            stacklevel=2,
        )
        from .utility.integer_indexedproperty import IntegerIndexedProperty

        return IntegerIndexedProperty
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "RsWaveform",
    "Iqw",
    "IqTar",
    "load_interface",
    "save_interface",
    "calculate_par",
    "calculate_peak",
    "calculate_rms",
    "normalize",
    "convert_to_db",
    "convert",
    "write_many",
    "read_many",
    "WaveformItem",
    "WvWriter",
    "RsWaveformError",
    "BulkError",
    "WriteManyError",
    "ReadManyError",
    "WvParseError",
    "IqTarParseError",
    "CodecError",
    "EncryptionNotSupportedError",
    "CodecNotFoundError",
    "WvSpecWarning",
    "IqTarSpecWarning",
]
