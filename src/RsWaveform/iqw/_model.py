"""iqw adapter: read and write iqw files on the typed model.

An iqw file is raw interleaved little-endian float32 I and Q values with no header. It
holds no sample rate, no metadata and only one segment. The adapter therefore reads a
file into a ``Waveform`` with an empty metadata dict and a clock that the caller may
give, and it writes only a ``Waveform``.

The module is private. The legacy ``Load`` and ``Save`` classes run on it: they read
and write through ``decode`` and ``encode`` and wrap the result in the legacy storages.
It is not registered in the format registry on import; ``ADAPTER`` is ready to be
registered. The functions give the same values and the same bytes as the legacy
classes always did.
"""

from __future__ import annotations

import os
import sys
import typing
from pathlib import Path

import numpy as np
import numpy.typing as npt

from .._registry import FormatAdapter
from .._window import checked_complex_dtype, checked_window
from ..formats.float32_iq import decode_float_iq, encode_float_iq
from ..legacy.meta.defaults import DEFAULT_CLOCK_HZ, DefaultClock
from ..legacy.save_interface import warn_gain_and_scale_ignored
from ..model.waveform import Waveform
from ..utility.file_handling import open_buffer, read_file_handle, write_file_handle
from ..utility.save_notices import report_iqw_clock
from ..utility.stacklevel import logical_stacklevel

_BYTES_PER_SAMPLE = 8  # two little-endian float32
_SKIP_BLOCK = 1 << 20
_READ_BLOCK = 1 << 26
# The most samples whose bytes a stream position can hold.
_MAX_SAMPLES = sys.maxsize // _BYTES_PER_SAMPLE
_WRITE_BLOCK = 1 << 26

Source = str | Path | typing.IO[bytes]
Target = str | Path | typing.IO[bytes]


def decode(
    source: Source,
    *,
    dtype: npt.DTypeLike | None = None,
    clock: float | np.floating[typing.Any] | np.integer[typing.Any] | None = None,
    offset: int | None = 0,
    count: int | None = None,
    extract_iq: typing.Callable[[bytes], np.ndarray] | None = None,
) -> Waveform:
    """Read an iqw file into a ``Waveform``.

    Args:
        source: A path or a binary stream. A stream is read from its current position.
        dtype: ``complex64`` (the default when None) or ``complex128``. The file always
            holds float32 values; the dtype only sets the precision of the result.
        clock: The sample rate of the result in hertz. The file holds none. If it is
            None, the clock is a ``DefaultClock`` of 1 GHz, so a later save can tell
            that nobody set it. A given value is checked by ``Waveform``.
        offset: The number of samples to skip, or None for 0. The skipped samples are
            not read.
        count: The number of samples to read after ``offset``, or None to read to
            the end of the file. A window that reaches past the end of the file gives
            the samples that exist.
        extract_iq: A hook that turns the bytes of the window into the samples, as the
            legacy ``iqw.Load._extract_iq`` does. The hook gets the bytes of the
            window and replaces the default decoding, so ``dtype`` must be None or
            ``complex64``, the default of the legacy loader. The hook must return a
            one-dimensional complex array, and the result is used as it is, without a
            cast. The legacy ``load_in_chunks`` also stores a real array that the hook
            returns; here that raises ``TypeError``, because a ``Waveform`` holds
            complex samples only.

    Returns:
        A ``Waveform`` with the samples, the clock and an empty metadata dict. The
        samples are a new array that does not depend on the file.

    Raises:
        TypeError: If ``offset`` or ``count`` is not an integer, if ``extract_iq`` is
            not callable, or if the hook does not return a complex numpy array.
        ValueError: If ``offset`` or ``count`` is negative or so large that its bytes
            do not fit a file position (the message names the argument), if the
            window does not hold whole samples, if ``dtype`` is not complex64 or
            complex128, if ``dtype`` is given as anything but ``complex64`` together
            with ``extract_iq``, if the result of the hook is not one-dimensional or
            if ``clock`` is not a finite number above zero.
        FileNotFoundError: If a path does not exist.
    """
    offset, count = checked_window(offset, count)
    _check_fits("offset", offset)
    _check_fits("count", count)
    if extract_iq is not None:
        iq = _decode_with_hook(source, dtype, offset, count, extract_iq)
    elif offset == 0 and count is None:
        with open_buffer(source) as content:
            iq = decode_float_iq(content, dtype=_complex_dtype(dtype))[0]
    else:
        content = _read_window(source, offset, count)
        iq = decode_float_iq(content, dtype=_complex_dtype(dtype))[0]
    return Waveform(iq, DefaultClock(DEFAULT_CLOCK_HZ) if clock is None else clock, {})


def encode(
    target: Target,
    waveform: Waveform,
    *,
    scale: float = 1.0,
    gain: float | None = None,
    prepare_data: typing.Callable[[np.ndarray], np.ndarray] | None = None,
) -> None:
    """Write a ``Waveform`` to an iqw file.

    The file holds the samples as interleaved little-endian float32 values. The clock
    and the metadata are not written. The samples are rounded to float32 and are
    otherwise unchanged.

    A file that is loaded again has the default clock of 1 GHz. A waveform with
    another clock emits one :class:`~RsWaveform.errors.ClockNotStoredWarning` (a
    ``UserWarning``) that names the clock and suggests iq.tar or npz. It points at the
    caller of ``encode``. A waveform with the default clock is silent.

    Args:
        target: A path or a binary stream. A stream is written at its current
            position and stays open.
        waveform: The waveform to write.
        scale: Ignored, because iqw stores no gain. A value other than 1.0 emits a
            ``UserWarning``.
        gain: Ignored for the same reason. A value other than 1.0 emits a
            ``UserWarning``.
        prepare_data: A hook that turns the samples into the interleaved I and Q
            values, as the legacy ``iqw.Save._prepare_data`` does. Its result is
            written as float32. The hook runs before the target is opened, so a
            failing hook leaves no file.

    Raises:
        TypeError: If ``waveform`` is not a ``Waveform`` (or a subclass), or if
            ``prepare_data`` is not callable. Nothing is written.
    """
    ADAPTER.check_accepts(waveform)
    if prepare_data is not None and not callable(prepare_data):
        raise TypeError("prepare_data must be callable")
    warn_gain_and_scale_ignored("iqw", scale, gain)
    report_iqw_clock(waveform.clock, logical_stacklevel(3, skip=1))
    samples = np.asarray(waveform.iq)
    if prepare_data is None:
        encoded = encode_float_iq(samples, "<f4")  # fast path, no float64 copy
    else:
        encoded = np.ascontiguousarray(prepare_data(samples), dtype="<f4")
    view = memoryview(typing.cast(typing.Any, encoded)).cast("B")
    with write_file_handle(target) as handle:
        for start in range(0, len(view), _WRITE_BLOCK):
            handle.write(view[start : start + _WRITE_BLOCK])


def read_meta(source: Source) -> list[dict[str, typing.Any]]:
    """Return the metadata of the parts of an iqw file: one empty dict.

    An iqw file holds no metadata and exactly one segment. The file is opened, so a
    missing path raises ``FileNotFoundError``, but nothing is read.

    Raises:
        FileNotFoundError: If a path does not exist.
    """
    with read_file_handle(source):
        pass
    return [{}]


def _decode_with_hook(
    source: Source,
    dtype: npt.DTypeLike | None,
    offset: int,
    count: int | None,
    extract_iq: typing.Callable[[bytes], np.ndarray],
) -> np.ndarray:
    if not callable(extract_iq):
        raise TypeError("extract_iq must be callable")
    if dtype is not None and np.dtype(dtype) != np.complex64:
        raise ValueError("dtype must be None or complex64 with extract_iq")
    return extract_iq(_read_window(source, offset, count))


def _complex_dtype(dtype: npt.DTypeLike | None) -> type | str | np.dtype:
    """Return ``dtype``, or complex64 if None, in the form the decoder accepts."""
    return typing.cast(
        "type | str | np.dtype", np.complex64 if dtype is None else dtype
    )


def _read_window(source: Source, offset: int, count: int | None) -> bytes:
    """Return the bytes of ``count`` samples after ``offset`` samples (None: all)."""
    with read_file_handle(source) as handle:
        _skip(handle, offset * _BYTES_PER_SAMPLE)
        if count is None:
            return handle.read()
        size = count * _BYTES_PER_SAMPLE
        if handle.seekable():  # ask for no more than the stream holds
            position = handle.tell()
            size = min(size, handle.seek(0, os.SEEK_END) - position)
            handle.seek(position)
        return _read_up_to(handle, size)


def _check_fits(name: str, value: int | None) -> None:
    """Raise ``ValueError`` if ``value`` samples are more bytes than a file can hold."""
    if value is not None and value * _BYTES_PER_SAMPLE > sys.maxsize:
        raise ValueError(
            f"{name} {value} is too large: it is more than {_MAX_SAMPLES} samples"
        )


def _read_up_to(handle: typing.IO[bytes], size: int) -> bytes:
    """Read ``size`` bytes or up to the end of the stream, in blocks."""
    blocks = []
    while size > 0:
        block = handle.read(min(size, _READ_BLOCK))
        if not block:
            break
        blocks.append(block)
        size -= len(block)
    return b"".join(blocks)


def _skip(handle: typing.IO[bytes], count: int) -> None:
    """Advance a binary stream by count bytes, seeking when the stream allows it."""
    if handle.seekable():
        start = handle.tell()
        end = handle.seek(0, os.SEEK_END)  # never seek past the end of the data
        handle.seek(min(start + count, end))
        return
    while count > 0:
        block = handle.read(min(count, _SKIP_BLOCK))
        if not block:
            return
        count -= len(block)


def check_load_options(
    *,
    dtype: npt.DTypeLike | None = None,
    offset: object = None,
    count: object = None,
    **_ignored: typing.Any,
) -> None:
    """Raise for a bad value of the load options, before the file is opened."""
    start, length = checked_window(offset, count)
    checked_complex_dtype(dtype, allow_none=True)
    _check_fits("offset", start)
    _check_fits("count", length)


ADAPTER = FormatAdapter(
    name="iqw",
    accepted_types=(Waveform,),
    decode=decode,
    encode=encode,
    read_meta=read_meta,
    internal_options=frozenset({"extract_iq", "prepare_data"}),
    check_load=check_load_options,
)
