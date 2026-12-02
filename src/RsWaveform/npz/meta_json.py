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
_COMPLEX = "__complex__"  # Python complex, as [real, imag]
_SCALAR = "__scalar__"  # numpy complex or time scalar, as a one-value array
_NPSCALAR = "__npscalar__"  # numpy bool, integer or float scalar, as its value
_MARKERS = frozenset(
    {_DATETIME, _BYTES, _TUPLE, _NDARRAY, _DICT, _COMPLEX, _SCALAR, _NPSCALAR}
)
_NUMERIC_KINDS = "biuf"  # bool, signed and unsigned integer, float
_COMPLEX_KIND = "c"
_TEXT_KINDS = "US"  # unicode and bytes strings
_TIME_KINDS = "Mm"  # datetime64 and timedelta64, stored as int64 ticks
_SCALAR_KINDS = _COMPLEX_KIND + _TIME_KINDS  # numpy scalars that keep their type
_MAX_ITEMSIZE = 16
_MAX_STRING_ITEMSIZE = 4096  # 1024 unicode characters or 4096 bytes per element
_MAX_ARRAY_BYTES = 1 << 24  # decoded size of one text array, 16 MiB


def _storable(dtype: np.dtype) -> bool:
    """Return True for the dtypes that meta arrays may hold.

    Object and void dtypes need pickle or hold no data, so they are refused.
    Text dtypes may be wider than numeric ones, but a short JSON text must not
    allocate a huge array, so their element size is capped.
    """
    kind = dtype.kind
    if kind in _TEXT_KINDS:
        return dtype.itemsize <= _MAX_STRING_ITEMSIZE
    if kind in _NUMERIC_KINDS or kind in _TIME_KINDS or kind == _COMPLEX_KIND:
        return dtype.itemsize <= _MAX_ITEMSIZE
    return False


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
        return _encode_array(value)
    if isinstance(value, np.generic):  # before complex: np.complex128 subclasses it
        if value.dtype.kind in _SCALAR_KINDS:
            return {_SCALAR: _encode_array(np.asarray(value))}
        if value.dtype.kind in _NUMERIC_KINDS:
            return _encode_numeric_scalar(value)
        return _encode(value.item())
    if isinstance(value, complex):
        return {_COMPLEX: [value.real, value.imag]}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"meta value of type {type(value).__name__} is not storable")


def _encode_numeric_scalar(value: np.generic) -> typing.Dict[str, typing.Any]:
    """Encode a numpy bool, integer or float scalar as its value and dtype.

    The value is a JSON bool, integer or float. JSON stores integers exactly, and
    float16 and float32 widen to float64 without loss, so the saved dtype restores
    the scalar exactly. Wider floats, such as longdouble on Linux, are refused.
    """
    dtype = value.dtype
    if dtype.itemsize > 8:
        raise TypeError(f"numpy scalars of dtype {dtype} are not storable")
    if dtype.kind == "b":
        payload: typing.Any = bool(value)
    elif dtype.kind in "iu":
        payload = int(value)
    else:
        payload = float(value)
    return {_NPSCALAR: payload, "dtype": dtype.str}


def _encode_array(value: np.ndarray) -> typing.Dict[str, typing.Any]:
    """Encode an array as its nested values plus the dtype string.

    Text stores the strings, datetime64 and timedelta64 store their int64 ticks
    (NaT is kept), and complex stores the real and imaginary parts separately.
    """
    dtype = value.dtype
    if not _storable(dtype):
        raise TypeError(f"meta arrays of dtype {dtype} are not storable")
    if dtype.kind in _TEXT_KINDS and value.size * dtype.itemsize > _MAX_ARRAY_BYTES:
        raise ValueError("meta text array is too large to store")
    if dtype.kind in _TIME_KINDS:
        payload: typing.Any = value.astype(np.int64).tolist()
    elif dtype.kind == _COMPLEX_KIND:
        payload = {"real": value.real.tolist(), "imag": value.imag.tolist()}
    else:
        payload = _encode(value.tolist())
    return {_NDARRAY: payload, "dtype": dtype.str}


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
        if _COMPLEX in value:
            return _decode_complex(value[_COMPLEX])
        if _NPSCALAR in value:
            return _decode_numeric_scalar(value)
        if _SCALAR in value:
            return _decode_scalar(value[_SCALAR])
        if _NDARRAY in value:
            return _decode_array(value)
        return {key: _decode(item) for key, item in value.items()}
    return value


def _decode_complex(payload: typing.Any) -> complex:
    """Rebuild a Python complex from its ``[real, imag]`` pair."""
    if not isinstance(payload, list) or len(payload) != 2:
        raise ValueError("npz meta complex value needs a [real, imag] pair")
    if not all(_is_real_number(part) for part in payload):
        raise ValueError("npz meta complex value holds a non-number")
    return complex(float(payload[0]), float(payload[1]))


def _is_real_number(value: typing.Any) -> bool:
    """Return True for JSON integers and floats, which bool is not."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _decode_scalar(payload: typing.Any) -> np.generic:
    """Rebuild a complex or time numpy scalar with the dtype it was saved with."""
    if not isinstance(payload, dict) or _NDARRAY not in payload:
        raise ValueError("npz meta scalar needs an encoded value and dtype")
    if _ndarray_dtype(payload).kind not in _SCALAR_KINDS:
        raise ValueError("npz meta scalar must be complex or a time value")
    array = _decode_array(payload)
    if array.shape != ():
        raise ValueError("npz meta scalar must hold exactly one value")
    return typing.cast(np.generic, array[()])


def _decode_numeric_scalar(value: dict) -> np.generic:
    """Rebuild a bool, integer or float numpy scalar with its saved dtype."""
    dtype = _ndarray_dtype(value)
    if dtype.kind not in _NUMERIC_KINDS:
        raise ValueError("npz meta numeric scalar must be bool, integer or float")
    payload = value[_NPSCALAR]
    if not _fits_numeric_kind(payload, dtype.kind):
        raise ValueError(
            f"npz meta scalar of dtype {dtype.str} holds a "
            f"{type(payload).__name__}, which does not match its dtype"
        )
    try:
        return typing.cast(np.generic, dtype.type(payload))
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"npz meta scalar is out of range for {dtype.str}") from exc


def _fits_numeric_kind(payload: typing.Any, kind: str) -> bool:
    """Return True when a JSON value has the Python type of a dtype kind."""
    if kind == "b":
        return isinstance(payload, bool)
    if kind in "iu":
        return isinstance(payload, int) and not isinstance(payload, bool)
    return _is_real_number(payload)


def _decode_array(value: dict) -> np.ndarray:
    """Rebuild an array from its encoded payload and dtype text."""
    dtype = _ndarray_dtype(value)
    payload = value[_NDARRAY]
    if dtype.kind == _COMPLEX_KIND:
        return _complex_array(payload, dtype)
    items = _decode(payload)
    if dtype.kind in _TEXT_KINDS:
        _check_text_items(items, dtype)
        return np.array(items, dtype=dtype)
    if dtype.kind in _TIME_KINDS:
        _check_leaves(items, "i", dtype)
        return _convert(lambda: np.array(items, dtype=np.int64).astype(dtype), dtype)
    _check_leaves(items, dtype.kind, dtype)
    return _convert(lambda: np.array(items, dtype=dtype), dtype)


def _check_leaves(items: typing.Any, kind: str, dtype: np.dtype) -> None:
    """Refuse JSON values of another type than the dtype kind needs.

    numpy converts ``1.9`` to the integer 1 and ``true`` to 1 without a word, so
    the JSON type is checked before the conversion.
    """
    for leaf in _leaves(items):
        if not _fits_numeric_kind(leaf, kind):
            raise ValueError(
                f"npz meta array of dtype {dtype.str} holds a "
                f"{type(leaf).__name__} value"
            )


def _convert(make: typing.Callable[[], np.ndarray], dtype: np.dtype) -> np.ndarray:
    """Build the array; a value out of the range of the dtype is a ValueError."""
    try:
        return make()
    except OverflowError as exc:
        raise ValueError(f"npz meta values are out of range for {dtype.str}") from exc


def _complex_array(payload: typing.Any, dtype: np.dtype) -> np.ndarray:
    if not isinstance(payload, dict) or set(payload) != {"real", "imag"}:
        raise ValueError("npz meta complex array needs 'real' and 'imag' lists")
    _check_leaves(payload["real"], "f", dtype)
    _check_leaves(payload["imag"], "f", dtype)
    real = _convert(lambda: np.array(payload["real"], dtype=np.float64), dtype)
    imag = _convert(lambda: np.array(payload["imag"], dtype=np.float64), dtype)
    if real.shape != imag.shape:
        raise ValueError("npz meta complex array has real and imag of other shapes")
    out = np.empty(real.shape, dtype=np.complex128)
    out.real = real
    out.imag = imag  # assigned, not multiplied, so NaN parts stay in place
    return out.astype(dtype)


def _check_text_items(items: typing.Any, dtype: np.dtype) -> None:
    """Refuse text arrays that are too large or hold values of another type."""
    leaves = _leaves(items)
    if len(leaves) * dtype.itemsize > _MAX_ARRAY_BYTES:
        raise ValueError("npz meta text array is too large")
    expected = str if dtype.kind == "U" else bytes
    if not all(isinstance(leaf, expected) for leaf in leaves):
        raise ValueError(f"npz meta array of dtype {dtype.str} holds other values")


def _leaves(items: typing.Any) -> list:
    """Return the non-list values of a nested list, without recursion."""
    leaves: list = []
    pending = [items]
    while pending:
        item = pending.pop()
        if isinstance(item, list):
            pending.extend(item)
        else:
            leaves.append(item)
    return leaves


def _ndarray_dtype(value: dict) -> np.dtype:
    """Return the dtype of an encoded array, allowing only the storable kinds.

    String and void dtypes would let a short JSON text allocate a huge array, so
    their size is capped; object dtypes are never accepted.
    """
    text = value.get("dtype")
    if not isinstance(text, str):
        raise ValueError("npz meta array has no dtype text")
    try:
        dtype = np.dtype(text)
    except TypeError as exc:
        raise ValueError(f"npz meta array has an unknown dtype {text!r}") from exc
    if not _storable(dtype):
        raise ValueError(f"npz meta arrays of dtype {text!r} are not allowed")
    return dtype


def dumps(meta: dict) -> str:
    """Encode a meta dictionary as JSON text.

    Raises:
        TypeError: If a value has a type that cannot be stored without pickle, such
            as an object array or a non-string dictionary key.
        ValueError: If a text array is too large to store.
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
    except (AttributeError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError(f"malformed npz meta data: {exc}") from exc
    if not isinstance(decoded, dict):
        raise ValueError("npz meta data must be a JSON object")
    return decoded
