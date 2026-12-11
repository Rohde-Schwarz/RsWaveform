"""Alias and conflict rules of the typed metadata mapping.

The rules follow the API spec of ``RsWaveform.model``: the legacy spellings of a
value are accepted on read in both directions, and conflicting values raise
``ValueError``.
"""

import math
import re

import numpy as np
import pytest

from RsWaveform.legacy.meta import Meta
from RsWaveform.model.meta_mapping import meta_from_legacy, meta_to_legacy


def _from_legacy(legacy):
    return meta_from_legacy(Meta(no_defaults=True, **legacy), "wv")


def _to_legacy(typed):
    return meta_to_legacy(typed)


DIRECTIONS = [
    pytest.param(_from_legacy, id="from-legacy"),
    pytest.param(_to_legacy, id="to-legacy"),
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
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_level_offs_accepts_each_form_as_two_floats(direction, entry):
    result = direction({"level_offs": entry})
    assert result == {"rms": 0.5, "peak": 1.0}
    assert type(result["rms"]) is float
    assert type(result["peak"]) is float


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_level_offs_none_entry_gives_none_levels(direction):
    assert direction({"level_offs": None}) == {"rms": None, "peak": None}


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_level_offs_none_member_stays_none(direction):
    assert direction({"level_offs": (None, 1.0)}) == {"rms": None, "peak": 1.0}
    assert direction({"level_offs": (0.5, None)}) == {"rms": 0.5, "peak": None}


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_level_offs_nan_member_is_kept_as_nan(direction):
    result = direction({"level_offs": (math.nan, 1.0)})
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
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_level_offs_rejects_other_forms_and_counts(direction, entry):
    message = f"level_offs needs two values (rms, peak), got {entry!r}"
    with pytest.raises(ValueError, match=re.escape(message)):
        direction({"level_offs": entry})


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("key", ["level offs", "level_offs"])
def test_both_level_offs_spellings_fold_to_rms_and_peak(direction, key):
    assert direction({key: (0.5, 1.0)}) == {"rms": 0.5, "peak": 1.0}


@pytest.mark.parametrize("fmt", ["wv", "wvs"])
def test_level_offs_spelled_with_a_space_folds_for_each_wv_format(fmt):
    legacy = Meta(no_defaults=True, **{"level offs": (0.5, 1.0)})
    assert meta_from_legacy(legacy, fmt) == {"rms": 0.5, "peak": 1.0}


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize(
    ("legacy", "expected"),
    [
        pytest.param(
            {"level_offs": None, "level offs": (0.5, 1.0)},
            {"rms": None, "peak": None},
            id="level-offs-none-ignores-spaced-key",
        ),
        pytest.param(
            {"level offs": (0.5, 1.0)},
            {"rms": 0.5, "peak": 1.0},
            id="spaced-key-only",
        ),
        pytest.param(
            {"level_offs": (0.5, 1.0)},
            {"rms": 0.5, "peak": 1.0},
            id="level-offs-only",
        ),
        pytest.param(
            {"level_offs": (0.5, 1.0), "level offs": (0.7, 2.0)},
            {"rms": 0.5, "peak": 1.0},
            id="both-with-values-level-offs-wins-without-merge",
        ),
        pytest.param(
            {"level_offs": (0.5, 1.0), "level offs": "ab"},
            {"rms": 0.5, "peak": 1.0},
            id="ignored-spaced-key-is-not-parsed",
        ),
        pytest.param(
            {"rms": 0.2, "level_offs": None, "level offs": (0.5, 1.0)},
            {"rms": 0.2, "peak": None},
            id="typed-rms-with-none-level-offs",
        ),
    ],
)
def test_level_offs_precedence_follows_the_saver(direction, legacy, expected):
    assert direction(legacy) == expected


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize(
    ("legacy", "message"),
    [
        pytest.param(
            {"rms": 0.2, "level offs": (0.5, 1.0)},
            "conflicting rms: 'rms' is 0.2 but 'level offs' gives 0.5",
            id="typed-rms-and-level-offs-spelling",
        ),
        pytest.param(
            {"peak": 1.0, "level offs": (0.5, 2.0)},
            "conflicting peak: 'peak' is 1.0 but 'level offs' gives 2.0",
            id="typed-peak-and-level-offs-spelling",
        ),
    ],
)
def test_conflicting_spaced_key_raises_and_names_it(direction, legacy, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        direction(legacy)


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize(
    ("legacy", "expected_rms"),
    [
        pytest.param(
            {"rms": "0.5", "level_offs": (0.5, 1.0)}, "0.5", id="str-vs-float"
        ),
        pytest.param({"rms": 0.5, "level_offs": ("0.5", 1.0)}, 0.5, id="float-vs-str"),
    ],
)
def test_equal_numbers_do_not_conflict_and_the_typed_value_wins(
    direction, legacy, expected_rms
):
    assert direction(legacy) == {"rms": expected_rms, "peak": 1.0}


def test_typed_string_rms_stays_a_string_on_the_way_in():
    result = meta_from_legacy(Meta(no_defaults=True, rms="0.5", peak=1.0), "wv")
    assert result == {"rms": "0.5", "peak": 1.0}
    assert type(result["rms"]) is str


def test_typed_string_rms_stays_a_string_on_the_way_out():
    result = meta_to_legacy({"rms": "0.5", "peak": 1.0})
    assert dict(result.items()) == {"rms": "0.5", "peak": 1.0}
    assert type(result["rms"]) is str


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_nan_equals_nan_in_a_conflict_check(direction):
    result = direction({"rms": math.nan, "level_offs": (math.nan, 1.0)})
    assert math.isnan(result["rms"])
    assert result["peak"] == 1.0


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize(
    ("legacy", "message"),
    [
        pytest.param(
            {"rms": "0.5", "level_offs": (0.7, 1.0)},
            "conflicting rms: 'rms' is '0.5' but 'level_offs' gives 0.7",
            id="string-differs",
        ),
        pytest.param(
            {"rms": math.nan, "level_offs": (0.5, 1.0)},
            "conflicting rms: 'rms' is nan but 'level_offs' gives 0.5",
            id="nan-differs-from-number",
        ),
        pytest.param(
            {"rms": "abc", "level_offs": (0.5, 1.0)},
            "conflicting rms: 'rms' is 'abc' but 'level_offs' gives 0.5",
            id="not-a-number-differs",
        ),
    ],
)
def test_different_levels_still_conflict(direction, legacy, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        direction(legacy)


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize(
    ("legacy", "message"),
    [
        pytest.param(
            {"level offs": "ab"},
            "level offs needs two values (rms, peak), got 'ab'",
            id="spaced-key-only",
        ),
        pytest.param(
            {"level_offs": "ab", "level offs": (0.5, 1.0)},
            "level_offs needs two values (rms, peak), got 'ab'",
            id="level-offs-key-wins-and-is-named",
        ),
    ],
)
def test_bad_level_entry_error_names_the_key_used(direction, legacy, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        direction(legacy)


def _from_legacy_marker_modes(modes, **legacy):
    return meta_from_legacy(Meta(no_defaults=True, marker_mode=modes, **legacy), "wv")


def _to_legacy_marker_modes(modes):
    return meta_to_legacy({"marker_mode": modes})


MARKER_DIRECTIONS = [
    pytest.param(_from_legacy_marker_modes, id="from-legacy"),
    pytest.param(_to_legacy_marker_modes, id="to-legacy"),
]


@pytest.mark.parametrize("direction", MARKER_DIRECTIONS)
@pytest.mark.parametrize(
    "key",
    [
        pytest.param(0, id="zero"),
        pytest.param(5, id="five"),
        pytest.param("x", id="letters"),
        pytest.param("0", id="zero-string"),
        pytest.param("5", id="five-string"),
        pytest.param(1.0, id="float"),
        pytest.param(True, id="bool"),
        pytest.param(None, id="none"),
    ],
)
def test_marker_mode_key_outside_1_to_4_raises_and_names_the_key(direction, key):
    message = f"marker_mode key {key!r} must be an int or int-like string from 1 to 4"
    with pytest.raises(ValueError, match=re.escape(message)):
        direction({key: "TRIGGERED"})


@pytest.mark.parametrize("key", [1, "1", " 2 "], ids=["int", "string", "padded"])
def test_marker_mode_key_as_int_or_int_like_string_maps_to_legacy_key(key):
    expected = {f"marker_mode_{int(key)}": "TRIGGERED"}
    assert dict(_to_legacy_marker_modes({key: "TRIGGERED"}).items()) == expected


@pytest.mark.parametrize("key", [1, "1", " 2 "], ids=["int", "string", "padded"])
def test_marker_mode_legacy_key_folds_to_int_dict_key(key):
    legacy = Meta(no_defaults=True, **{f"marker_mode_{int(key)}": "TRIGGERED"})
    result = meta_from_legacy(legacy, "wv")
    assert result == {"marker_mode": {int(key): "TRIGGERED"}}


def test_marker_mode_int_and_string_keys_for_one_number_must_agree():
    message = (
        "conflicting marker_mode_1: 'marker_mode'[1] is 'TRIGGERED' but "
        "'marker_mode'['1'] gives 'GATED'"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        meta_to_legacy({"marker_mode": {1: "TRIGGERED", "1": "GATED"}})


def test_marker_mode_int_and_string_keys_for_one_number_may_agree():
    result = meta_to_legacy({"marker_mode": {1: "TRIGGERED", "1": "TRIGGERED"}})
    assert dict(result.items()) == {"marker_mode_1": "TRIGGERED"}


@pytest.mark.parametrize(
    ("first", "second"),
    [("1.0", "1"), ("0.5", "0.50"), ("1e0", "1")],
    ids=["one-point-zero", "trailing-zero", "exponent"],
)
def test_numeric_looking_marker_modes_conflict_because_they_compare_as_text(
    first, second
):
    message = (
        f"conflicting marker_mode_1: 'marker_mode'[1] is {first!r} "
        f"but 'marker_mode_1' gives {second!r}"
    )
    legacy = Meta(no_defaults=True, marker_mode={1: first}, marker_mode_1=second)
    with pytest.raises(ValueError, match=re.escape(message)):
        meta_from_legacy(legacy, "wv")
    with pytest.raises(ValueError, match=re.escape(message)):
        meta_to_legacy({"marker_mode": {1: first}, "marker_mode_1": second})


@pytest.mark.parametrize(
    ("legacy", "expected"),
    [
        pytest.param(
            {"marker_mode": {1: "TRIGGERED"}, "marker_mode_1": "TRIGGERED"},
            {"marker_mode": {1: "TRIGGERED"}},
            id="same-value",
        ),
        pytest.param(
            {"marker_mode": {1: None}, "marker_mode_1": "GATED"},
            {"marker_mode": {1: "GATED"}},
            id="dict-entry-none-takes-legacy",
        ),
        pytest.param(
            {"marker_mode": {1: "TRIGGERED"}, "marker_mode_2": "GATED"},
            {"marker_mode": {1: "TRIGGERED", 2: "GATED"}},
            id="different-numbers-both-kept",
        ),
        pytest.param(
            {"marker_mode": {"1": "TRIGGERED"}, "marker_mode_1": "TRIGGERED"},
            {"marker_mode": {1: "TRIGGERED"}},
            id="string-key-and-legacy-agree",
        ),
        pytest.param(
            {"marker_mode": {}, "marker_mode_4": "GATED"},
            {"marker_mode": {4: "GATED"}},
            id="empty-dict-and-legacy-key",
        ),
    ],
)
@pytest.mark.parametrize("fmt", ["wv", "wvs"])
def test_marker_mode_dict_merges_with_legacy_keys_without_error(fmt, legacy, expected):
    result = meta_from_legacy(Meta(no_defaults=True, **legacy), fmt)
    assert result == expected


def test_marker_mode_dict_and_legacy_key_with_different_values_raise_on_the_way_in():
    message = (
        "conflicting marker_mode_1: 'marker_mode'[1] is 'TRIGGERED' but "
        "'marker_mode_1' gives 'GATED'"
    )
    legacy = Meta(no_defaults=True, marker_mode={1: "TRIGGERED"}, marker_mode_1="GATED")
    with pytest.raises(ValueError, match=re.escape(message)):
        meta_from_legacy(legacy, "wv")


def test_marker_mode_dict_with_string_keys_is_normalized_on_the_way_in():
    legacy = Meta(no_defaults=True, marker_mode={"2": "GATED"})
    assert meta_from_legacy(legacy, "wv") == {"marker_mode": {2: "GATED"}}


# The legacy saver computes a level when its rms or peak is None, so the None values
# keep that behavior. The output keys stay, as they were before the fold.
def test_meta_to_legacy_none_level_offs_pins_none_rms_and_peak():
    result = meta_to_legacy({"level_offs": None})
    assert dict(result.items()) == {"rms": None, "peak": None}


def test_meta_to_legacy_none_level_offs_spelling_pins_none_rms_and_peak():
    result = meta_to_legacy({"level offs": None})
    assert dict(result.items()) == {"rms": None, "peak": None}
