"""Tests for the pickle-free JSON encoding of npz meta data."""

from __future__ import annotations

import numpy as np
import pytest

from RsWaveform.npz import meta_json


@pytest.mark.parametrize(
    "text",
    [
        '{"__ndarray__": ["a"], "dtype": "U1000"}',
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
