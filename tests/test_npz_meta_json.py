"""Tests for the pickle-free JSON encoding of npz meta data."""

from __future__ import annotations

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
