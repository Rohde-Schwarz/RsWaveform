"""Float32 interleaved IQ sample format (iqw files and iq.tar float32)."""

from __future__ import annotations

import typing

import numpy as np

_REAL_FOR = {np.dtype(np.complex64): np.float32, np.dtype(np.complex128): np.float64}


def decode_float_iq(
    buffer: typing.Any,
    wire_dtype: typing.Union[str, np.dtype] = "<f4",
    dtype: typing.Union[type, str, np.dtype] = np.complex64,
    channels: int = 1,
) -> typing.List[np.ndarray]:
    """Decode interleaved I/Q floats; several channels are interleaved by time.

    Returns one complex array per channel.
    """
    if channels < 1:
        raise ValueError("channels must be at least 1")
    out_dtype = np.dtype(dtype)
    if out_dtype not in _REAL_FOR:
        raise ValueError("dtype must be complex64 or complex128")
    raw = np.frombuffer(buffer, dtype=wire_dtype)
    step = 2 * channels
    if raw.size % step:
        raise ValueError("payload size does not match the channel layout")
    shaped = raw.reshape(-1, channels, 2)
    result = []
    for channel in range(channels):
        out = np.empty(shaped.shape[0], dtype=out_dtype)
        real_type = _REAL_FOR[out_dtype]
        view = out.view(real_type).reshape(-1, 2)
        view[...] = shaped[:, channel, :]
        result.append(out)
    return result


def encode_float_iq(
    data: np.ndarray, wire_dtype: typing.Union[str, np.dtype] = "<f4"
) -> np.ndarray:
    """Encode complex samples to interleaved little-endian floats."""
    samples = np.ascontiguousarray(data)
    if not np.iscomplexobj(samples):
        samples = samples + 0j
    real_type = np.float32 if samples.dtype == np.complex64 else np.float64
    flat = samples.astype(samples.dtype, copy=False).view(real_type)
    return flat.astype(wire_dtype)
