"""Pickle-free JSON encoding of waveform meta data for npz files."""

from __future__ import annotations

import base64
import json
import typing
from datetime import datetime

import numpy as np

_DATETIME = "__datetime__"
_BYTES = "__bytes__"
_TUPLE = "__tuple__"
_NDARRAY = "__ndarray__"


def _encode(value: typing.Any) -> typing.Any:
    if isinstance(value, dict):
        return {str(key): _encode(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return {_TUPLE: [_encode(item) for item in value]}
    if isinstance(value, list):
        return [_encode(item) for item in value]
    if isinstance(value, (bytes, bytearray)):
        return {_BYTES: base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, datetime):
        return {_DATETIME: value.isoformat()}
    if isinstance(value, np.ndarray):
        return {_NDARRAY: value.tolist(), "dtype": value.dtype.str}
    if isinstance(value, np.generic):
        return _encode(value.item())
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"meta value of type {type(value).__name__} is not storable")


def _decode(value: typing.Any) -> typing.Any:
    if isinstance(value, list):
        return [_decode(item) for item in value]
    if isinstance(value, dict):
        if _TUPLE in value:
            return tuple(_decode(item) for item in value[_TUPLE])
        if _BYTES in value:
            return base64.b64decode(value[_BYTES])
        if _DATETIME in value:
            return datetime.fromisoformat(value[_DATETIME])
        if _NDARRAY in value:
            dtype = np.dtype(value["dtype"])
            if dtype.hasobject:
                raise ValueError("object arrays are not allowed in npz meta data")
            return np.array(value[_NDARRAY], dtype=dtype)
        return {key: _decode(item) for key, item in value.items()}
    return value


def dumps(meta: dict) -> str:
    """Encode a meta dictionary as JSON text.

    Raises:
        TypeError: If a value has a type that cannot be stored without pickle.
    """
    return json.dumps(_encode(meta), allow_nan=True)


def loads(text: str) -> dict:
    """Decode JSON text written by :func:`dumps`."""
    decoded = _decode(json.loads(text))
    if not isinstance(decoded, dict):
        raise ValueError("npz meta data must be a JSON object")
    return decoded
