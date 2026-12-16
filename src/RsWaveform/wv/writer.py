"""Streaming wv writer: append sample chunks without holding the whole waveform."""

from __future__ import annotations

import io
import math
import os
import typing
from pathlib import Path

import numpy as np

from ..errors import EncryptionNotSupportedError
from ..formats.int16_iq import (
    ClipSummary,
    collect_clipping,
    encode_int16_iq,
    gain_level_shift_db,
    resolve_wv_scale,
)
from ..legacy.parent_storage import ParentStorage
from ..legacy.storage import Storage
from ..utility.samples import require_one_dimensional
from ..utility.save_notices import report_clipping
from . import _encode

_RESERVE_EXTRA = 128


class _Sized:
    """Placeholder that only reports a length (for header generation)."""

    def __init__(self, length: int) -> None:
        self._length = length

    def __len__(self) -> int:
        return self._length


class WvWriter:
    """Write a single-segment wv file chunk by chunk.

    The header is rewritten when the writer is closed, so ``file`` must be
    seekable unless ``samples`` is given up front and ``rms``/``peak`` are part of
    ``meta`` (then the header is written once, with the final payload size, and
    exactly ``samples`` samples must be written). Otherwise ``ValueError`` is
    raised at construction.

    A path target is written to ``<path>.part`` and moved to ``path`` only when
    the writer finishes successfully. If the ``with`` block raises or the sample
    count does not match ``samples``, the temporary file is removed and an
    existing file at ``path`` stays untouched. For a stream passed by the caller
    the content is undefined after an error.

    Samples beyond full scale (+-1.0 times the gain) are clipped. The writer warns
    with a :class:`~RsWaveform.errors.ClippingWarning` once, when it finishes, and
    not for each chunk: the message holds the count and the peak of all chunks. The
    warning points at the ``close()`` call or, in a ``with`` block, at the line of
    the ``with`` statement (not at the last line of its body). It
    changes no byte of the file. With the filter ``error`` it stops the writer like
    any other error, so no file is published. Silence it with
    ``warnings.filterwarnings("ignore", category=ClippingWarning)``.

    Example:
        >>> with WvWriter("out.wv", clock=1e6) as writer:  # doctest: +SKIP
        ...     writer.write(chunk_1)
        ...     writer.write(chunk_2)
    """

    def __init__(
        self,
        file: str | Path | typing.IO,
        *,
        samples: int | None = None,
        gain: float | None = None,
        rounding: str = "half_away",
        **meta: typing.Any,
    ) -> None:
        """Open `file` and prepare the header; `clock` is mandatory.

        `gain` follows :meth:`RsWaveform.wv.Save.save`.
        """
        if "scale" in meta:  # removed in 1.0; without this check it would be metadata
            raise TypeError("WvWriter has no scale argument; use gain instead")
        if not meta.get("clock"):
            raise ValueError("Clock is a mandatory parameter!")
        code = resolve_wv_scale(gain)
        unsupported = [
            key
            for key in ("encryption", "encryption_flag", "control_list")
            if meta.get(key) is not None and meta.get(key) is not False
        ]
        if unsupported:
            raise EncryptionNotSupportedError(
                f"WvWriter does not support {', '.join(unsupported)}; "
                "use RsWaveform.save() for encrypted payloads or control lists"
            )
        self._storage = Storage(no_defaults=False)
        self._storage.meta.update(meta)
        self._parent = ParentStorage()
        self._declared = samples
        self._scale = code
        self._level_shift = gain_level_shift_db(gain)
        self._rounding = rounding
        self._owns = not hasattr(file, "write")
        self._target: Path | None = None
        self._temp: Path | None = None
        self._seekable = self._owns or self._can_seek(typing.cast(typing.IO, file))
        if samples is None and not self._seekable:
            raise ValueError("a non-seekable target needs 'samples' up front")
        if samples is not None and not self._seekable and not self._level_known():
            raise ValueError("a non-seekable target needs 'rms' and 'peak' up front")
        self._count = 0
        self._peak = 0.0
        self._power = 0.0
        self._closed = False
        self._clipped = ClipSummary()
        self._reserve = len(self._header(2**40, 2**40)) + _RESERVE_EXTRA
        self._reserve += -self._reserve % 4
        first_header = self._build(samples or 0, (samples or 0) * 4)
        if self._owns:
            self._target = Path(typing.cast(str, file))
            self._temp = self._target.with_name(self._target.name + ".part")
            self._fp: typing.IO = open(self._temp, "wb")
        else:
            self._fp = typing.cast(typing.IO, file)
        self._origin = self._fp.tell() if self._seekable else 0
        # A target that cannot seek keeps this header, so it must already
        # announce the final payload size.
        self._fp.write(first_header)

    @staticmethod
    def _can_seek(fp: typing.IO) -> bool:
        try:
            return bool(fp.seekable())
        except (AttributeError, ValueError):
            return False

    def _level_known(self) -> bool:
        rms, peak = _encode._level_offs_from_meta(self._storage.meta)
        return rms is not None and peak is not None

    def _header(self, samples: int, payload_bytes: int) -> bytes:
        storage = self._storage
        storage.data = _Sized(samples)  # ty: ignore[invalid-assignment]
        with io.BytesIO() as header:
            _encode._write_common_header(
                header, self._parent, storage, level=self._level_known()
            )
            _encode._write_marker(header, storage)
            return header.getvalue()

    def _build(self, samples: int, payload_bytes: int) -> bytes:
        """Return header + EMPTYTAG padding + WAVEFORM opening, ``reserve`` bytes."""
        head = self._header(samples, payload_bytes)
        opening = f"{{WAVEFORM-{payload_bytes + 1}:#".encode()
        free = self._reserve - len(head) - len(opening)
        for pad in range(1, free):
            tag = f"{{EMPTYTAG-{pad + 1}:#".encode()
            if len(tag) + pad + 1 == free:
                return head + tag + b" " * pad + b"}" + opening
        raise ValueError("header does not fit the reserved space")

    def write(self, chunk: np.ndarray) -> None:
        """Append complex samples (full scale +-1.0)."""
        if self._closed:
            raise ValueError("writer is closed")
        samples = np.asarray(chunk)
        require_one_dimensional(samples)
        if samples.size == 0:
            return
        if self._declared is not None and self._count + samples.size > self._declared:
            raise ValueError("more samples written than declared")
        rounding = typing.cast(typing.Any, self._rounding)
        with collect_clipping(self._clipped):
            codes = encode_int16_iq(samples, self._scale, rounding)
        if not self._level_known():
            flat = samples if np.iscomplexobj(samples) else samples + 0j
            magnitude = np.abs(flat.astype(np.complex128))
            self._peak = max(self._peak, float(magnitude.max()))
            self._power += float(np.square(magnitude).sum())
        self._fp.write(memoryview(typing.cast(typing.Any, codes)).cast("B"))
        self._count += samples.size

    def close(self) -> None:
        """Finish the file; rewrites the header and the closing brace.

        A writer whose chunks were clipped warns here, see the class docstring.
        """
        self._finish(stacklevel=4)

    def _finish(self, stacklevel: int) -> None:
        """Close the writer; ``stacklevel`` counts from the warning for clipping."""
        if self._closed:
            return
        self._closed = True
        finished = False
        try:
            if self._declared is not None and self._count != self._declared:
                raise ValueError(
                    f"declared {self._declared} samples but wrote {self._count}"
                )
            report_clipping(self._clipped, stacklevel)
            self._fp.write(b"}")
            if self._seekable:
                meta = self._storage.meta
                if not self._level_known():
                    rms = math.sqrt(self._power / self._count) if self._count else 0.0
                    shift = self._level_shift
                    meta["peak"] = (
                        -(20 * math.log10(self._peak) + shift) if self._peak else 0.0
                    )
                    meta["rms"] = -(20 * math.log10(rms) + shift) if rms else 0.0
                end = self._fp.tell()
                self._fp.seek(self._origin)
                self._fp.write(self._build(self._count, self._count * 4))
                self._fp.seek(end)
            self._fp.flush()
            finished = True
        finally:
            self._release(finished)

    def _release(self, finished: bool) -> None:
        """Close an owned file; publish it at the target path only if finished."""
        if not self._owns:
            return
        self._fp.close()
        if finished:
            os.replace(typing.cast(Path, self._temp), typing.cast(Path, self._target))
        else:
            typing.cast(Path, self._temp).unlink(missing_ok=True)

    def __enter__(self) -> WvWriter:
        """Return the writer for use in a `with` block."""
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Finish the file on success; abort without finishing on error."""
        if exc_type is None:
            self._finish(stacklevel=4)
        elif not self._closed:
            self._closed = True
            self._release(False)


__all__ = ["WvWriter"]
