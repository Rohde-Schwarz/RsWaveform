"""Alias and conflict rules of the typed metadata mapping.

The rules follow the API spec of ``RsWaveform.model``: the legacy spellings of a
value are accepted on read in both directions, and conflicting values raise
``ValueError``.
"""

import math
import re

import numpy as np
import pytest

from RsWaveform.meta import Meta
from RsWaveform.model.meta_mapping import meta_from_legacy, meta_to_legacy


def _from_legacy_level(entry):
    return meta_from_legacy(Meta(no_defaults=True, level_offs=entry), "wv")


def _to_legacy_level(entry):
    return meta_to_legacy({"level_offs": entry})


LEVEL_DIRECTIONS = [
    pytest.param(_from_legacy_level, id="from-legacy"),
    pytest.param(_to_legacy_level, id="to-legacy"),
]


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param("0.5,1.0", id="str"),
        pytest.param("0.5, 1.0", id="str-with-space"),
        pytest.param(b"0.5,1.0", id="bytes"),
        pytest.param((0.5, 1.0), id="tuple"),
        pytest.param([0.5, 1.0], id="list"),
        pytest.param(np.array([0.5, 1.0]), id="ndarray"),
        pytest.param(("0.5", "1.0"), id="tuple-of-strings"),
    ],
)
@pytest.mark.parametrize("direction", LEVEL_DIRECTIONS)
def test_level_offs_accepts_each_form_as_two_floats(direction, entry):
    result = direction(entry)
    assert result == {"rms": 0.5, "peak": 1.0}
    assert type(result["rms"]) is float
    assert type(result["peak"]) is float


@pytest.mark.parametrize("direction", LEVEL_DIRECTIONS)
def test_level_offs_none_entry_gives_none_levels(direction):
    assert direction(None) == {"rms": None, "peak": None}


@pytest.mark.parametrize("direction", LEVEL_DIRECTIONS)
def test_level_offs_none_member_stays_none(direction):
    assert direction((None, 1.0)) == {"rms": None, "peak": 1.0}
    assert direction((0.5, None)) == {"rms": 0.5, "peak": None}


@pytest.mark.parametrize("direction", LEVEL_DIRECTIONS)
def test_level_offs_nan_member_is_kept_as_nan(direction):
    result = direction((math.nan, 1.0))
    assert math.isnan(result["rms"])
    assert result["peak"] == 1.0


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param("ab", id="str-not-numeric"),
        pytest.param("0.5", id="str-one-value"),
        pytest.param("0.5,1.0,2.0", id="str-three-values"),
        pytest.param("0.5,", id="str-empty-second-value"),
        pytest.param(b"0.5", id="bytes-one-value"),
        pytest.param(b"0.5,1.0,2.0", id="bytes-three-values"),
        pytest.param((0.5,), id="tuple-one-value"),
        pytest.param((0.5, 1.0, 2.0), id="tuple-three-values"),
        pytest.param([0.5], id="list-one-value"),
        pytest.param([0.5, 1.0, 2.0], id="list-three-values"),
        pytest.param((0.5, "x"), id="tuple-non-numeric"),
        pytest.param(np.array([0.5]), id="ndarray-one-value"),
        pytest.param(np.array([0.5, 1.0, 2.0]), id="ndarray-three-values"),
        pytest.param(np.array([[0.5], [1.0]]), id="ndarray-two-dimensional"),
        pytest.param(np.array(0.5), id="ndarray-zero-dimensional"),
        pytest.param(3, id="int"),
        pytest.param({"rms": 0.5, "peak": 1.0}, id="dict"),
        pytest.param((0.5, [1.0]), id="tuple-with-nested-list"),
        pytest.param((0.5, 10**400), id="member-overflows-float"),
        pytest.param(b"\xff,1.0", id="bytes-not-decodable"),
    ],
)
@pytest.mark.parametrize("direction", LEVEL_DIRECTIONS)
def test_level_offs_rejects_other_forms_and_counts(direction, entry):
    message = f"level_offs needs two values (rms, peak), got {entry!r}"
    with pytest.raises(ValueError, match=re.escape(message)):
        direction(entry)
