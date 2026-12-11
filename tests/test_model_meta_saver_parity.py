"""Parity of the typed level mapping with the legacy saver's own level parsing.

The saver writes the ``LEVEL OFFS`` and ``MWV_SEGMENT_LEVEL_OFFS`` lines from the
``(rms, peak)`` pair that ``Save._level_offs_from_meta`` returns. That method is private
to ``RsWaveform.wv.save``. The test calls it on purpose, because it is the parser the
saver really uses, and compares it with ``meta_from_legacy(..., "wv")``.

The matrix cases must agree on both sides. Where the two sides differ, the divergence is
pinned in its own test that states the current behavior of each side. Neither side is
changed by this test.
"""

import math

import numpy as np
import pytest

from RsWaveform.legacy.meta import Meta
from RsWaveform.model.meta_mapping import meta_from_legacy
from RsWaveform.wv.save import Save

NAN = math.nan


def _saver_levels(legacy):
    # Save._level_offs_from_meta is private, but it is the parser the saver uses.
    return Save._level_offs_from_meta(Meta(no_defaults=True, **legacy))


def _mapping_levels(legacy):
    typed = meta_from_legacy(Meta(no_defaults=True, **legacy), "wv")
    return typed.get("rms"), typed.get("peak")


def _as_float(value):
    return None if value is None else float(value)


def _same_level(first, second):
    if first is None or second is None:
        return first is None and second is None
    if math.isnan(first) or math.isnan(second):
        return math.isnan(first) and math.isnan(second)
    return first == second


def _assert_same_levels(saver, mapping):
    saver_rms, saver_peak = (_as_float(value) for value in saver)
    mapping_rms, mapping_peak = (_as_float(value) for value in mapping)
    assert _same_level(saver_rms, mapping_rms), (saver, mapping)
    assert _same_level(saver_peak, mapping_peak), (saver, mapping)


def _assert_levels(levels, expected):
    rms, peak = (_as_float(value) for value in levels)
    expected_rms, expected_peak = expected
    assert _same_level(rms, expected_rms), (levels, expected)
    assert _same_level(peak, expected_peak), (levels, expected)


@pytest.mark.parametrize(
    ("legacy", "expected"),
    [
        pytest.param({"level_offs": (0.5, 1.0)}, (0.5, 1.0), id="tuple"),
        pytest.param({"level_offs": [0.5, 1.0]}, (0.5, 1.0), id="list"),
        pytest.param({"level_offs": np.array([0.5, 1.0])}, (0.5, 1.0), id="ndarray"),
        pytest.param({"level_offs": "0.5,1.0"}, (0.5, 1.0), id="str"),
        pytest.param({"level_offs": b"0.5,1.0"}, (0.5, 1.0), id="bytes"),
        pytest.param({"level offs": (0.5, 1.0)}, (0.5, 1.0), id="spaced-key-alone"),
        pytest.param(
            {"level_offs": None, "level offs": (0.5, 1.0)},
            (None, None),
            id="level-offs-none-ignores-spaced-key",
        ),
        pytest.param(
            {"level_offs": (0.5, 1.0), "level offs": (0.7, 2.0)},
            (0.5, 1.0),
            id="both-keys-real-level-offs-wins",
        ),
        pytest.param(
            {"level_offs": (NAN, 1.0)}, (NAN, 1.0), id="level-offs-nan-member"
        ),
        pytest.param({"rms": 0.5, "peak": 1.0}, (0.5, 1.0), id="explicit-only"),
        pytest.param(
            {"rms": 0.5, "peak": 1.0, "level_offs": (0.5, 1.0)},
            (0.5, 1.0),
            id="explicit-with-agreeing-alias",
        ),
        pytest.param(
            {"rms": 0.5, "peak": 1.0, "level offs": (0.5, 1.0)},
            (0.5, 1.0),
            id="explicit-with-agreeing-spaced-alias",
        ),
        pytest.param(
            {"rms": "0.5", "peak": 1.0, "level_offs": (0.5, 1.0)},
            (0.5, 1.0),
            id="explicit-str-with-agreeing-alias",
        ),
        pytest.param(
            {"rms": NAN, "peak": 1.0, "level_offs": (NAN, 1.0)},
            (NAN, 1.0),
            id="explicit-nan-with-agreeing-alias",
        ),
        pytest.param(
            {"rms": 0.5, "level_offs": (0.5, 1.0)},
            (0.5, 1.0),
            id="explicit-rms-alias-fills-peak",
        ),
        pytest.param(
            {"peak": None, "level offs": (0.5, 1.0)},
            (0.5, 1.0),
            id="explicit-peak-none-alias-fills-peak",
        ),
        pytest.param(
            {"rms": None, "peak": None, "level_offs": (0.5, 1.0)},
            (0.5, 1.0),
            id="explicit-both-none-alias-fills-both",
        ),
        pytest.param({"rms": 0.5, "peak": None}, (0.5, None), id="rms-real-peak-none"),
        pytest.param({"rms": None, "peak": 1.0}, (None, 1.0), id="rms-none-peak-real"),
        pytest.param({}, (None, None), id="no-level-keys"),
    ],
)
def test_saver_and_mapping_give_the_same_levels(legacy, expected):
    saver = _saver_levels(legacy)
    mapping = _mapping_levels(legacy)
    _assert_same_levels(saver, mapping)
    _assert_levels(saver, expected)
    _assert_levels(mapping, expected)


@pytest.mark.parametrize("explicit", [{}, {"rms": 0.5}])
@pytest.mark.parametrize(
    "entry",
    [
        pytest.param("ab", id="str-not-numeric"),
        pytest.param("0.5", id="str-one-value"),
        pytest.param("0.5,1.0,2.0", id="str-three-values"),
        pytest.param((0.5,), id="tuple-one-value"),
        pytest.param((0.5, 1.0, 2.0), id="tuple-three-values"),
    ],
)
def test_malformed_level_entry_raises_on_both_sides(entry, explicit):
    legacy = {**explicit, "level_offs": entry}
    with pytest.raises(ValueError):
        _saver_levels(legacy)
    with pytest.raises(ValueError):
        _mapping_levels(legacy)


# Divergence: the saver takes an explicit rms or peak over the level entry without
# checking it, and the mapping raises ValueError because the two values differ. The
# mapping rule is in the module docstring of RsWaveform.model.meta_mapping.
@pytest.mark.parametrize(
    ("legacy", "saver_expected"),
    [
        pytest.param(
            {"rms": 0.2, "level_offs": (0.5, 1.0)},
            (0.2, 1.0),
            id="rms-differs",
        ),
        pytest.param(
            {"peak": 2.0, "level offs": (0.5, 1.0)},
            (0.5, 2.0),
            id="peak-differs-spaced-key",
        ),
        pytest.param(
            {"rms": NAN, "level_offs": (0.5, 1.0)},
            (NAN, 1.0),
            id="nan-rms-differs-from-number",
        ),
    ],
)
def test_divergence_explicit_level_conflicting_with_alias(legacy, saver_expected):
    _assert_levels(_saver_levels(legacy), saver_expected)
    with pytest.raises(ValueError, match="conflicting (rms|peak)"):
        _mapping_levels(legacy)


# Divergence: the saver converts every member of a level entry with float, so a None
# member raises TypeError. The mapping keeps a None member as None.
@pytest.mark.parametrize(
    ("entry", "mapping_expected"),
    [
        pytest.param((None, 1.0), (None, 1.0), id="rms-member-none"),
        pytest.param((0.5, None), (0.5, None), id="peak-member-none"),
    ],
)
def test_divergence_none_member_raises_in_saver_and_stays_none_in_mapping(
    entry, mapping_expected
):
    with pytest.raises(TypeError):
        _saver_levels({"level_offs": entry})
    _assert_levels(_mapping_levels({"level_offs": entry}), mapping_expected)


# Divergence in the exception type only: both sides reject a bare int, but the saver
# raises TypeError (it iterates the entry) and the mapping raises ValueError. A 2-D
# ndarray is left out on purpose: the saver's float() of a one-element row is
# NumPy-version dependent (an error on NumPy 2.4, a DeprecationWarning on older NumPy).
@pytest.mark.parametrize("entry", [pytest.param(3, id="int")])
def test_divergence_non_sequence_entry_raises_different_exception_types(entry):
    with pytest.raises(TypeError):
        _saver_levels({"level_offs": entry})
    with pytest.raises(ValueError):
        _mapping_levels({"level_offs": entry})
