"""Tests for the pickle-free JSON encoding of npz meta data."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from RsWaveform.npz import meta_json


@pytest.mark.parametrize(
    "text",
    [
        '{"__ndarray__": ["a"], "dtype": "U1000000"}',
        '{"__ndarray__": [1], "dtype": "V16"}',
        '{"__ndarray__": [1], "dtype": "c16"}',
        '{"__ndarray__": [1], "dtype": "not a dtype"}',
        '{"__ndarray__": [1], "dtype": 7}',
        '{"__ndarray__": [1]}',
        '{"__ndarray__": [{"a": 1}], "dtype": "O"}',
        '{"__datetime__": 5}',
        '{"__bytes__": 5}',
        '{"__tuple__": 5}',
        "[" * 100000 + "]" * 100000,
    ],
)
def test_malformed_meta_raises_value_error(text):
    with pytest.raises(ValueError):
        meta_json.loads('{"a": ' + text + "}")


def test_string_array_allocation_is_capped():
    # 20000 leaves of U1024 would allocate about 80 MB from an 80 kB text
    text = '{"__ndarray__": [' + ",".join(['""'] * 20000) + '], "dtype": "U1024"}'
    with pytest.raises(ValueError, match="too large"):
        meta_json.loads('{"a": ' + text + "}")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("__tuple__", ["a"]),
        ("__bytes__", "aGk="),
        ("__datetime__", "2024-01-02T03:04:05"),
        ("__ndarray__", [1, 2]),
        ("__dict__", "x"),
    ],
)
def test_user_dict_with_marker_key_round_trips(key, value):
    meta = {"outer": {key: value, "other": 1}}
    assert meta_json.loads(meta_json.dumps(meta)) == meta


def test_non_string_dict_keys_are_refused():
    with pytest.raises(TypeError, match="keys must be strings"):
        meta_json.dumps({1: "a"})


@pytest.mark.parametrize(
    "array",
    [
        np.array([{"x": 1}], dtype=object),
        np.zeros(2, dtype="V4"),
    ],
)
def test_object_and_void_arrays_are_refused_when_saving(array):
    with pytest.raises(TypeError):
        meta_json.dumps({"a": array})


@pytest.mark.parametrize(
    "array",
    [
        np.arange(3, dtype=np.int16),
        np.array([1.5, -2.0], dtype=np.float32),
        np.array([True, False]),
    ],
)
def test_numeric_arrays_round_trip_with_their_dtype(array):
    decoded = meta_json.loads(meta_json.dumps({"a": array}))["a"]
    assert decoded.dtype == array.dtype
    np.testing.assert_array_equal(decoded, array)


@pytest.mark.parametrize(
    "array",
    [
        np.array(["ab", "", "ünïcode"]),
        np.array([["a", "bc"], ["def", "g"]]),
        np.array([b"ab", b"\x00\xff"]),
        np.array(["2024-01-02T03:04:05"], dtype="M8[s]"),
        np.array(["2024-01-02", "NaT"], dtype="M8[ns]"),
        np.array([1, -5], dtype="m8[ms]"),
        np.array([1 + 2j, -0.5j], dtype=np.complex64),
        np.array([[1 + 2j], [np.nan - 1j]], dtype=np.complex128),
    ],
)
def test_text_time_and_complex_arrays_round_trip(array):
    decoded = meta_json.loads(meta_json.dumps({"a": array}))["a"]
    assert decoded.dtype == array.dtype
    assert decoded.shape == array.shape
    np.testing.assert_array_equal(decoded, array)


def test_nested_lists_of_special_arrays_round_trip():
    meta = {
        "a": [np.array(["x"]), (np.array([1 + 1j]), b"raw")],
        "b": {"inner": np.array(["2024-01-01"], dtype="M8[D]")},
    }
    decoded = meta_json.loads(meta_json.dumps(meta))
    assert decoded["a"][0].tolist() == ["x"]
    assert decoded["a"][1][0].tolist() == [1 + 1j]
    assert decoded["a"][1][1] == b"raw"
    assert decoded["b"]["inner"].dtype == np.dtype("M8[D]")


PYTHON_COMPLEX = [1 + 2j, complex(-0.0, float("nan")), complex(float("inf"), -0.5)]
NUMPY_COMPLEX = [
    np.complex64(0.1 + 0.2j),
    np.complex64(-0.0 - 1j),
    np.complex128(1 / 3 + 2j),
    np.complex128(complex(float("nan"), 1.0)),
]
DATETIME64 = [
    np.datetime64("2024-01-02T03:04:05", "s"),
    np.datetime64("2024-01-02T03:04:05.123456789", "ns"),
    np.datetime64("2024-05-06", "D"),
    np.datetime64("1969-07-20T20:17", "m"),
    np.datetime64("NaT", "ms"),
]
TIMEDELTA64 = [
    np.timedelta64(-5, "ms"),
    np.timedelta64(10**12, "ns"),
    np.timedelta64(7, "D"),
    np.timedelta64("NaT", "s"),
]


def _round_trip(value):
    return meta_json.loads(meta_json.dumps({"a": value}))["a"]


@pytest.mark.parametrize("value", PYTHON_COMPLEX)
def test_python_complex_round_trips_bit_exact(value):
    decoded = _round_trip(value)
    assert type(decoded) is complex
    assert struct.pack("<dd", decoded.real, decoded.imag) == struct.pack(
        "<dd", value.real, value.imag
    )


@pytest.mark.parametrize("value", NUMPY_COMPLEX)
def test_numpy_complex_scalars_keep_type_and_bits(value):
    decoded = _round_trip(value)
    assert type(decoded) is type(value)
    assert decoded.tobytes() == value.tobytes()


@pytest.mark.parametrize("value", DATETIME64 + TIMEDELTA64)
def test_time_scalars_keep_type_unit_and_ticks(value):
    decoded = _round_trip(value)
    assert type(decoded) is type(value)
    assert decoded.dtype == value.dtype
    assert decoded.tobytes() == value.tobytes()


def test_scalars_inside_containers_keep_their_types():
    meta = {
        "list": [np.complex64(1j), 2 + 0j],
        "tuple": (np.datetime64("2024-01-01", "D"), np.timedelta64(3, "s")),
        "nested": {"inner": np.complex128(0.5 - 0.5j)},
    }
    decoded = meta_json.loads(meta_json.dumps(meta))
    assert type(decoded["list"][0]) is np.complex64
    assert type(decoded["list"][1]) is complex
    assert decoded["tuple"][0].dtype == np.dtype("M8[D]")
    assert decoded["tuple"][1].dtype == np.dtype("m8[s]")
    assert type(decoded["nested"]["inner"]) is np.complex128


@pytest.mark.parametrize(
    "text",
    [
        '{"__complex__": [1]}',
        '{"__complex__": "1+2j"}',
        '{"__complex__": [true, 1.0]}',
        '{"__complex__": ["a", 1.0]}',
        '{"__scalar__": 5}',
        '{"__scalar__": {"__ndarray__": [1, 2], "dtype": "<c8"}}',
        '{"__scalar__": {"__ndarray__": [1.0], "dtype": "<f8"}}',
        '{"__scalar__": {"__ndarray__": [0], "dtype": "O"}}',
        '{"__scalar__": {"__ndarray__": ["x"], "dtype": "U1"}}',
        '{"__scalar__": {"dtype": "<c8"}}',
    ],
)
def test_malformed_scalar_meta_raises_value_error(text):
    with pytest.raises(ValueError):
        meta_json.loads('{"a": ' + text + "}")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("__complex__", [1.0, 2.0]),
        ("__scalar__", {"__ndarray__": [1], "dtype": "<c8"}),
        ("__npscalar__", 1.5),
    ],
)
def test_user_dict_with_scalar_marker_key_round_trips(key, value):
    meta = {"outer": {key: value, "other": 1}}
    assert meta_json.loads(meta_json.dumps(meta)) == meta


NUMERIC_SCALARS = [
    np.True_,
    np.False_,
    np.int8(-128),
    np.int16(32767),
    np.int32(-(2**31)),
    np.int64(2**63 - 1),
    np.uint8(255),
    np.uint16(65535),
    np.uint32(2**32 - 1),
    np.uint64(2**64 - 1),
    np.float16(0.1),
    np.float32(0.1),
    np.float32(-0.0),
    np.float64(1 / 3),
    np.float64(-1e-300),
    np.float64("inf"),
]


@pytest.mark.parametrize("value", NUMERIC_SCALARS)
def test_numpy_numeric_scalars_keep_type_and_value(value):
    decoded = _round_trip(value)
    assert type(decoded) is type(value)
    assert decoded.dtype == value.dtype
    assert decoded.tobytes() == value.tobytes()


def test_numpy_float32_tenth_is_restored_exactly():
    decoded = _round_trip(np.float32(0.1))
    assert type(decoded) is np.float32
    assert decoded == np.float32(0.1)


def test_numpy_int16_max_is_restored_exactly():
    decoded = _round_trip(np.int16(32767))
    assert type(decoded) is np.int16
    assert int(decoded) == 32767


def test_numpy_bool_is_restored_as_numpy_bool():
    decoded = _round_trip(np.bool_(True))
    assert type(decoded) is np.bool_
    assert bool(decoded) is True


def test_numpy_nan_float_stays_nan_with_its_type():
    decoded = _round_trip(np.float32("nan"))
    assert type(decoded) is np.float32
    assert np.isnan(decoded)


def test_python_bool_int_float_stay_python_types():
    meta = {"b": True, "i": 7, "f": 0.1}
    decoded = meta_json.loads(meta_json.dumps(meta))
    assert type(decoded["b"]) is bool
    assert type(decoded["i"]) is int
    assert type(decoded["f"]) is float
    assert decoded == meta


def test_numeric_scalars_inside_containers_keep_their_types():
    meta = {"list": [np.int16(-3), np.float32(0.1)], "nested": {"b": np.bool_(False)}}
    decoded = meta_json.loads(meta_json.dumps(meta))
    assert type(decoded["list"][0]) is np.int16
    assert type(decoded["list"][1]) is np.float32
    assert type(decoded["nested"]["b"]) is np.bool_


@pytest.mark.skipif(
    np.dtype(np.longdouble).itemsize <= 8,
    reason="longdouble is no wider than float64 on this platform",
)
def test_wide_float_scalar_is_refused_when_saving():
    with pytest.raises(TypeError):
        meta_json.dumps({"a": np.longdouble(1)})


@pytest.mark.parametrize(
    "text",
    [
        '{"__npscalar__": 1.0, "dtype": "<i4"}',
        '{"__npscalar__": true, "dtype": "<f4"}',
        '{"__npscalar__": 1, "dtype": "|b1"}',
        '{"__npscalar__": "1", "dtype": "<f4"}',
        '{"__npscalar__": [1], "dtype": "<i4"}',
        '{"__npscalar__": 300, "dtype": "|u1"}',
        '{"__npscalar__": 1, "dtype": "<c8"}',
        '{"__npscalar__": 1, "dtype": "<M8[s]"}',
        '{"__npscalar__": 1, "dtype": "O"}',
        '{"__npscalar__": 1, "dtype": "U1"}',
        '{"__npscalar__": 1, "dtype": "V4"}',
        '{"__npscalar__": 1, "dtype": 7}',
        '{"__npscalar__": 1}',
    ],
)
def test_malformed_numeric_scalar_meta_raises_value_error(text):
    with pytest.raises(ValueError):
        meta_json.loads('{"a": ' + text + "}")


_HUGE = "1" + "0" * 400  # a JSON integer that no float can hold


@pytest.mark.parametrize(
    "text",
    [
        '{"a": {"__ndarray__": [' + _HUGE + '], "dtype": "<f8"}}',
        '{"a": {"__ndarray__": [' + _HUGE + '], "dtype": "<i8"}}',
        '{"a": {"__ndarray__": [300], "dtype": "|u1"}}',
        '{"a": {"__ndarray__": [-1], "dtype": "|u1"}}',
        '{"a": {"__ndarray__": [1.9], "dtype": "<i8"}}',
        '{"a": {"__ndarray__": [[1], [2.5]], "dtype": "<i4"}}',
        '{"a": {"__ndarray__": [true], "dtype": "<i4"}}',
        '{"a": {"__ndarray__": [1], "dtype": "|b1"}}',
        '{"a": {"__ndarray__": [true, 2], "dtype": "<f8"}}',
        '{"a": {"__complex__": [' + _HUGE + ", 0]}}",
        '{"a": {"__ndarray__": {"real": [' + _HUGE + '], "imag": [0]}, '
        '"dtype": "<c16"}}',
        '{"a": {"__ndarray__": {"real": [true], "imag": [0]}, "dtype": "<c16"}}',
    ],
)
def test_malformed_numeric_array_meta_raises_value_error(text):
    with pytest.raises(ValueError):
        meta_json.loads(text)


def test_integer_array_payload_round_trips_exactly():
    values = np.array([0, 7, 255], dtype=np.uint8)
    restored = meta_json.loads(meta_json.dumps({"a": values}))["a"]
    assert restored.dtype == np.uint8
    np.testing.assert_array_equal(restored, values)
