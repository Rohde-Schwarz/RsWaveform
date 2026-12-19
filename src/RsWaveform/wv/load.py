"""Load implementation for generic waveform.

``Load`` is a thin wrapper of the wv adapter in ``_model``. The parser and the payload
decoder are in ``_decode``. The class keeps the protected helpers that subclasses
override. The adapter and the decoder call them through the ``Load`` object, so an
override takes effect.
"""

from __future__ import annotations

import typing

import numpy as np

from ..legacy.load_interface import LoadInterface
from ..legacy.parent_storage import ParentStorage
from . import _decode

if typing.TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType

    from ._container import Tag


def _adapter() -> ModuleType:
    """Return the wv adapter module.

    The import is deferred: the adapter loads the typed model, and importing the root
    package must not do that.
    """
    from . import _model

    return _model


class Load(LoadInterface):
    """Load class for generic waveform."""

    def __init_subclass__(cls, **kwargs: typing.Any) -> None:
        """Refuse a subclass that overrides the 0.5 chunk hook, which 1.0 removed.

        ``load_in_chunks`` would ignore such an override without a sign, so the class
        is rejected when it is defined, with the replacement.
        """
        super().__init_subclass__(**kwargs)
        if hasattr(cls, "_extract_iq_chunks"):
            raise TypeError(
                f"{cls.__qualname__} overrides _extract_iq_chunks, which was removed "
                "in 1.0; override _extract_iq for a payload hook, or use a codec"
            )

    def load(
        self,
        file: str | typing.IO | Path,
        *,
        strict: bool = False,
        dtype: type | str | np.dtype = np.complex64,
    ) -> ParentStorage:
        """Load waveform data from file.

        Args:
            file: Path or binary stream.
            strict: Raise ``WvParseError`` on spec deviations instead of warning.
            dtype: ``complex64`` (default) or ``complex128``.
        """
        return _adapter().load_parent(file, strict=strict, dtype=dtype, loader=self)

    def load_in_chunks(
        self,
        file: str | typing.IO | Path,
        samples: int,
        offset: int,
        *,
        strict: bool = False,
    ) -> ParentStorage:
        """Load chunk waveform data from file.

        ``samples`` and ``offset`` larger than the file are clamped to its end.
        The header tags read before the waveform are checked as in ``load``.

        A subclass that overrides ``_extract_iq`` decodes the window through it, as in
        ``load``.

        Args:
            file: Path or binary stream.
            samples: Number of samples to read.
            offset: Index of the first sample to read.
            strict: Raise ``WvParseError`` on spec deviations instead of warning.
        """
        return _adapter().load_window_parent(
            file, samples, offset, strict=strict, loader=self
        )

    def load_meta(self, file: str | typing.IO | Path) -> ParentStorage:
        """Load meta information only from wv file."""
        return _adapter().load_meta_parent(file, loader=self)

    def _decode_waveform(self, tags: dict, dtype: typing.Any) -> np.ndarray:
        """Run the payload codec (encrypted tags) and the sample decoder."""
        return _decode.decode_waveform(self, tags, dtype)

    def _decode_chunk(self, raw: bytes, tags: dict, samples: int) -> np.ndarray:
        """Decode a payload window, honoring an overridden ``_extract_iq``."""
        return _decode.decode_chunk(self, raw, tags, samples)

    # -- legacy template hooks (kept for downstream subclasses) -----------------

    @staticmethod
    def _extract_iq(tags: dict, dtype: typing.Any = np.complex64) -> np.ndarray:
        return _decode.stock_extract_iq(tags, dtype)

    # -- parser helpers of 0.5.x and 0.6.x, kept as aliases -------------------------

    _parse = staticmethod(_decode._parse)
    _validate_header = staticmethod(_decode._validate_header)

    @classmethod
    def _read_header(cls, fp: typing.IO) -> tuple[list[Tag], int, int, int, bytes]:
        """Read tags up to the waveform payload (a classmethod, as in 0.5.x)."""
        return _decode._read_header(fp)

    _tags_from = staticmethod(_decode._tags_from)
    _control_list_from = staticmethod(_decode._control_list_from)
    _waveform_from = staticmethod(_decode._waveform_from)
    _split_data_via_tags_meta = staticmethod(_decode._split_data_via_tags_meta)
    _split_data_via_tags_waveform = staticmethod(_decode._split_data_via_tags_waveform)
    _split_data_via_tags_control_list_width4 = staticmethod(
        _decode._split_data_via_tags_control_list_width4
    )
    _extract_waveform = staticmethod(_decode._extract_waveform)
    _extract_binary_tags = staticmethod(_decode._extract_binary_tags)
    _is_waveform_encrypted = staticmethod(_decode._is_waveform_encrypted)
    _extract_meta = staticmethod(_decode._extract_meta)
    _handle_mwv_meta_data = staticmethod(_decode._handle_mwv_meta_data)
    _get_regex_tokens = staticmethod(_decode._get_regex_tokens)
