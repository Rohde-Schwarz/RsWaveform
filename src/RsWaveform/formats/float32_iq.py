"""Float32 interleaved IQ sample format (iqw files and iq.tar float32)."""

from __future__ import annotations

import typing

import numpy as np


def decode_float_iq(
    buffer: typing.Any,
    wire_dtype: typing.Union[str, np.dtype] = "<f4",
    dtype: typing.Union[type, str, np.dtype] = np.complex64,
    channels: int = 1,
) -> typing.List[np.ndarray]:
    """Decode interleaved I/Q floats; several channels are interleaved by time.

    Returns one complex array per channel.
    """
    raw = np.frombuffer(buffer, dtype=wire_dtype)
    step = 2 * channels
    if raw.size % step:
        raise ValueError("payload size does not match the channel layout")
    shaped = raw.reshape(-1, channels, 2)
    out_dtype = np.dtype(dtype)
    result = []
    for channel in range(channels):
        out = np.empty(shaped.shape[0], dtype=out_dtype)
        real_type = np.float32 if out_dtype == np.complex64 else np.float64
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
