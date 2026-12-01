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
_DICT = "__dict__"
_MARKERS = frozenset({_DATETIME, _BYTES, _TUPLE, _NDARRAY, _DICT})
_NUMERIC_KINDS = "biuf"  # bool, signed and unsigned integer, float
_MAX_ITEMSIZE = 16


def _encode(value: typing.Any) -> typing.Any:
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("meta dictionary keys must be strings")
        encoded = {key: _encode(item) for key, item in value.items()}
        if _MARKERS.intersection(encoded):
            return {_DICT: encoded}
        return encoded
    if isinstance(value, tuple):
        return {_TUPLE: [_encode(item) for item in value]}
    if isinstance(value, list):
        return [_encode(item) for item in value]
    if isinstance(value, (bytes, bytearray)):
        return {_BYTES: base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, datetime):
        return {_DATETIME: value.isoformat()}
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in _NUMERIC_KINDS:
            raise TypeError(f"meta arrays of dtype {value.dtype} are not storable")
        return {_NDARRAY: _encode(value.tolist()), "dtype": value.dtype.str}
    if isinstance(value, np.generic):
        return _encode(value.item())
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"meta value of type {type(value).__name__} is not storable")


def _decode(value: typing.Any) -> typing.Any:
    if isinstance(value, list):
        return [_decode(item) for item in value]
    if isinstance(value, dict):
        if _DICT in value:
            return {key: _decode(item) for key, item in value[_DICT].items()}
        if _TUPLE in value:
            return tuple(_decode(item) for item in value[_TUPLE])
        if _BYTES in value:
            return base64.b64decode(value[_BYTES])
        if _DATETIME in value:
            return datetime.fromisoformat(value[_DATETIME])
        if _NDARRAY in value:
            return np.array(value[_NDARRAY], dtype=_ndarray_dtype(value))
        return {key: _decode(item) for key, item in value.items()}
    return value


def _ndarray_dtype(value: dict) -> np.dtype:
    """Return the dtype of an encoded array, allowing only small numeric types.

    String and void dtypes would let a short JSON text allocate a huge array.
    """
    text = value.get("dtype")
    if not isinstance(text, str):
        raise ValueError("npz meta array has no dtype text")
    try:
        dtype = np.dtype(text)
    except TypeError as exc:
        raise ValueError(f"npz meta array has an unknown dtype {text!r}") from exc
    if dtype.kind not in _NUMERIC_KINDS or dtype.itemsize > _MAX_ITEMSIZE:
        raise ValueError(f"npz meta arrays of dtype {text!r} are not allowed")
    return dtype


def dumps(meta: dict) -> str:
    """Encode a meta dictionary as JSON text.

    Raises:
        TypeError: If a value has a type that cannot be stored without pickle.
    """
    return json.dumps(_encode(meta), allow_nan=True)


def loads(text: str) -> dict:
    """Decode JSON text written by :func:`dumps`.

    Raises:
        ValueError: If the text is not valid meta data, including text that is
            nested too deeply or holds markers with the wrong types.
    """
    try:
        decoded = _decode(json.loads(text))
    except (AttributeError, TypeError, RecursionError) as exc:
        raise ValueError(f"malformed npz meta data: {exc}") from exc
    if not isinstance(decoded, dict):
        raise ValueError("npz meta data must be a JSON object")
    return decoded
