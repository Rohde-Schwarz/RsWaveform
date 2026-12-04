"""Spec tests for the ``Waveform`` dataclass, written from the spec only.

Sources: ADR 0001 ("The lean model"), the plan sections "Target model (0.7.0)",
"Decisions (fixed)" and "Decisions (confirmed by user)", the plan addendum, and the
legacy clock contract (``require_clock``, ``DefaultClock``, ``warn_default_clock``).

The file uses the public interface plus the legacy savers and loaders for integration
tests: ``from RsWaveform.model.waveform import Waveform`` with the fields ``iq``,
``clock`` and ``meta``, and ``wv``, ``iqtar`` and ``RsWaveform`` for the round trips.
Error messages are matched on key words only, because the spec fixes the exception
types but not the wording.

Points where the spec is silent or open are marked ``SPEC-AMBIGUOUS`` in a comment.
"""

from __future__ import annotations

import dataclasses
import fractions
import io
import tarfile
import warnings
from datetime import datetime
from typing import Any

import numpy as np
import pytest

from RsWaveform import RsWaveform, iqtar, wv
from RsWaveform.meta.defaults import DefaultClock
from RsWaveform.model.waveform import Waveform
from RsWaveform.parent_storage import ParentStorage
from RsWaveform.storage import Storage
from RsWaveform.utility.clock import require_clock, warn_default_clock

DEFAULT_CLOCK_MESSAGE = "no clock set; writing the default 1 GHz clock"
FIXED_DATE = datetime(2026, 1, 2, 3, 4, 5)


def _iq(n: int = 4, dtype: Any = np.complex128, seed: int = 1234) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    return values.astype(dtype)


def _saveable_iq() -> np.ndarray:
    return np.array([0.1 + 0.2j, -0.3j, 0.25 - 0.5j], dtype=np.complex64)


# --------------------------------------------------------------------------- #
# Construction: fields, defaults, order
# --------------------------------------------------------------------------- #


def test_is_a_dataclass_with_fields_iq_clock_meta_in_that_order():
    assert dataclasses.is_dataclass(Waveform)
    assert [f.name for f in dataclasses.fields(Waveform)] == ["iq", "clock", "meta"]


def test_positional_and_keyword_construction_give_the_same_values():
    iq = _iq()
    meta: Any = {"comment": "x"}
    positional = Waveform(iq, 1e6, meta)
    keyword = Waveform(iq=iq, clock=1e6, meta=meta)
    assert positional.iq is keyword.iq is iq
    assert positional.clock == keyword.clock == 1e6
    assert positional.meta == keyword.meta == {"comment": "x"}


def test_clock_is_required():
    construct: Any = Waveform
    with pytest.raises(TypeError):
        construct(_iq())


def test_iq_is_required():
    construct: Any = Waveform
    with pytest.raises(TypeError):
        construct(clock=1e6)


def test_unknown_field_is_rejected():
    construct: Any = Waveform
    with pytest.raises(TypeError):
        construct(_iq(), 1e6, bogus=1)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_dtypes_are_accepted_and_kept(dtype):
    iq = _iq(dtype=dtype)
    waveform = Waveform(iq, 1e6)
    assert waveform.iq.dtype == np.dtype(dtype)


def test_empty_complex_iq_is_accepted():
    # SPEC-AMBIGUOUS: the spec says "1-D complex" and does not mention a minimum
    # length. The most defensible reading is that a zero-length 1-D array is valid.
    waveform = Waveform(np.zeros(0, dtype=np.complex64), 1e6)
    assert waveform.iq.shape == (0,)


# --------------------------------------------------------------------------- #
# iq: validation and aliasing
# --------------------------------------------------------------------------- #


def test_iq_is_kept_without_copy():
    iq = _iq()
    waveform = Waveform(iq, 1e6)
    assert waveform.iq is iq


def test_mutating_the_source_array_is_visible_through_the_waveform():
    iq = _iq()
    waveform = Waveform(iq, 1e6)
    iq[0] = 5 + 6j
    assert waveform.iq[0] == 5 + 6j


def test_mutating_the_waveform_iq_is_visible_in_the_source_array():
    iq = _iq()
    waveform = Waveform(iq, 1e6)
    waveform.iq[1] = -7 + 8j
    assert iq[1] == -7 + 8j


def test_two_waveforms_over_one_array_share_the_samples():
    iq = _iq()
    first = Waveform(iq, 1e6)
    second = Waveform(iq, 2e6)
    first.iq[2] = 9j
    assert second.iq[2] == 9j
    assert np.shares_memory(first.iq, second.iq)


def test_a_strided_view_is_kept_as_that_view():
    base = _iq(8)
    view = base[::2]
    waveform = Waveform(view, 1e6)
    assert waveform.iq is view
    base[2] = 3 + 3j
    assert waveform.iq[1] == 3 + 3j


def test_a_read_only_array_stays_read_only():
    iq = _iq()
    iq.flags.writeable = False
    waveform = Waveform(iq, 1e6)
    assert waveform.iq is iq
    assert not waveform.iq.flags.writeable


@pytest.mark.parametrize(
    "bad",
    [
        [1 + 1j, 2 + 2j],
        (1 + 1j, 2 + 2j),
        None,
        1 + 1j,
        "abc",
        b"abc",
        {"iq": [1j]},
    ],
    ids=["list", "tuple", "none", "scalar", "str", "bytes", "dict"],
)
def test_iq_that_is_not_an_array_raises_type_error(bad):
    # SPEC-AMBIGUOUS: the message wording is not specified; only "array" is matched.
    iq: Any = bad
    with pytest.raises(TypeError, match="(?i)array"):
        Waveform(iq, 1e6)


@pytest.mark.parametrize(
    "dtype",
    [np.float32, np.float64, np.int16, np.int64, np.uint8, np.bool_, object, str],
)
def test_iq_that_is_not_complex_raises_type_error(dtype):
    bad = np.zeros(4, dtype=dtype)
    with pytest.raises(TypeError, match="(?i)complex"):
        Waveform(bad, 1e6)


@pytest.mark.parametrize(
    "shape",
    [(), (2, 2), (1, 4), (4, 1), (2, 2, 2)],
    ids=["0d", "2d", "row", "column", "3d"],
)
def test_complex_iq_with_wrong_ndim_raises_value_error(shape):
    bad = np.zeros(shape, dtype=np.complex64)
    with pytest.raises(ValueError, match=r"(?i)1-?d|one-dim|ndim|dimension"):
        Waveform(bad, 1e6)


# --------------------------------------------------------------------------- #
# clock: validation and "stored as given"
# --------------------------------------------------------------------------- #


class _FloatSubclass(float):
    """A float subclass that is not the legacy default."""


VALID_CLOCKS = [
    pytest.param(1, id="int-one"),
    pytest.param(1_000_000, id="int"),
    pytest.param(1e6, id="float"),
    pytest.param(5e-324, id="smallest-positive-float"),
    pytest.param(1e308, id="huge-finite-float"),
    pytest.param(np.float32(2e6), id="numpy-float32"),
    pytest.param(np.float64(1e6), id="numpy-float64"),
    pytest.param(np.int64(1000), id="numpy-int64"),
    pytest.param(fractions.Fraction(3, 2), id="fraction"),
    pytest.param(DefaultClock(1e9), id="default-clock"),
    pytest.param(_FloatSubclass(1e6), id="float-subclass"),
]


@pytest.mark.parametrize("clock", VALID_CLOCKS)
def test_valid_clock_is_stored_as_given_with_type_and_identity(clock):
    waveform = Waveform(_iq(), clock)
    assert waveform.clock is clock
    assert type(waveform.clock) is type(clock)


def test_int_clock_does_not_become_a_float():
    waveform = Waveform(_iq(), 1_000_000)
    assert isinstance(waveform.clock, int)
    assert not isinstance(waveform.clock, float)


def test_default_clock_stays_a_default_clock_float_subclass():
    clock = DefaultClock(1e9)
    waveform = Waveform(_iq(), clock)
    assert isinstance(waveform.clock, DefaultClock)
    assert isinstance(waveform.clock, float)
    assert waveform.clock == 1e9


BAD_CLOCKS = [
    pytest.param(float("nan"), id="nan"),
    pytest.param(float("inf"), id="inf"),
    pytest.param(float("-inf"), id="minus-inf"),
    pytest.param(0, id="int-zero"),
    pytest.param(0.0, id="zero"),
    pytest.param(-0.0, id="negative-zero"),
    pytest.param(-1, id="negative-int"),
    pytest.param(-1.0, id="negative"),
    pytest.param(np.float32("nan"), id="numpy-nan"),
    pytest.param(np.float64(-1.0), id="numpy-negative"),
    pytest.param(10**400, id="int-too-large-for-float"),
]

# SPEC-AMBIGUOUS: the brief says "ValueError for ... bad clock" and the legacy
# `require_clock` raises ValueError for a value that is not a real number. The ADR
# only says "validated (a real number, finite and above zero)" without naming the
# exception type for a wrong type. These cases follow the legacy contract
# (ValueError); a TypeError here would contradict it.
NON_NUMBER_CLOCKS = [
    pytest.param("1e6", id="str"),
    pytest.param(b"1e6", id="bytes"),
    pytest.param(None, id="none"),
    pytest.param([1e6], id="list"),
    pytest.param(1 + 2j, id="complex"),
    # The ADR says "a real number"; the legacy `require_clock` rejects booleans.
    pytest.param(True, id="bool-true"),
    pytest.param(False, id="bool-false"),
]


@pytest.mark.parametrize("clock", BAD_CLOCKS + NON_NUMBER_CLOCKS)
def test_bad_clock_raises_value_error(clock):
    bad: Any = clock
    with pytest.raises(ValueError, match="(?i)clock"):
        Waveform(_iq(), bad)


def test_bad_clock_raises_when_meta_is_given():
    # The clock is checked even when meta is given and iq is fine.
    bad: Any = float("nan")
    with pytest.raises(ValueError, match="(?i)clock"):
        Waveform(_iq(), bad, {"comment": "x"})


# --------------------------------------------------------------------------- #
# meta: plain dict, isolation, preserved keys
# --------------------------------------------------------------------------- #


def test_default_meta_is_a_plain_empty_dict():
    waveform = Waveform(_iq(), 1e6)
    assert type(waveform.meta) is dict
    assert waveform.meta == {}


def test_default_meta_is_a_new_dict_per_instance():
    first = Waveform(_iq(), 1e6)
    second = Waveform(_iq(), 1e6)
    assert first.meta is not second.meta


def test_writing_default_meta_of_one_instance_does_not_leak_into_another():
    first = Waveform(_iq(), 1e6)
    second = Waveform(_iq(), 1e6)
    first.meta["comment"] = "only first"
    first.meta["nested"] = {"a": 1}
    assert second.meta == {}
    third = Waveform(_iq(), 1e6)
    assert third.meta == {}


def test_default_meta_does_not_receive_the_clock():
    waveform = Waveform(_iq(), 1e6)
    assert "clock" not in waveform.meta


def test_default_meta_is_not_shared_with_the_class():
    first = Waveform(_iq(), 1e6)
    first.meta["leak"] = True
    assert Waveform(_iq(), 1e6).meta == {}


def test_given_meta_keeps_all_keys_and_values_including_unknown_keys():
    meta: Any = {
        "comment": "a comment",
        "date": FIXED_DATE,
        "marker_mode": {1: "RESTART"},
        "unknown_tags": [("FOO", "1"), ("FOO", "2")],
        "full_scale_volts": 0.5,
        "some_unknown_key": {"deep": [1, 2, 3]},
    }
    waveform = Waveform(_iq(), 1e6, meta)
    assert type(waveform.meta) is dict
    assert set(waveform.meta) == set(meta)
    assert waveform.meta == meta


def test_given_meta_array_values_are_preserved():
    control = np.array([1, 2, 3])
    waveform = Waveform(_iq(), 1e6, {"control_list": control})
    assert np.array_equal(np.asarray(waveform.meta["control_list"]), control)


def test_meta_is_mutable_after_construction():
    waveform = Waveform(_iq(), 1e6)
    waveform.meta["comment"] = "added"
    waveform.meta["extra"] = 1
    del waveform.meta["extra"]
    assert waveform.meta == {"comment": "added"}


def test_meta_can_be_replaced_by_another_dict():
    waveform = Waveform(_iq(), 1e6)
    waveform.meta = {"comment": "new"}
    assert waveform.meta == {"comment": "new"}


# --------------------------------------------------------------------------- #
# Mutable dataclass; validation at construction only
# --------------------------------------------------------------------------- #


def test_fields_are_assignable():
    waveform = Waveform(_iq(), 1e6)
    other = _iq(3, seed=1)
    waveform.iq = other
    waveform.clock = 2e6
    assert waveform.iq is other
    assert waveform.clock == 2e6


def test_assigning_a_bad_clock_after_construction_is_not_validated():
    waveform = Waveform(_iq(), 1e6)
    waveform.clock = -1.0
    assert waveform.clock == -1.0


def test_assigning_a_bad_iq_after_construction_is_not_validated():
    waveform = Waveform(_iq(), 1e6)
    bad: Any = np.zeros(3)
    waveform.iq = bad
    assert waveform.iq is bad


# --------------------------------------------------------------------------- #
# dataclasses.replace: validates again
# --------------------------------------------------------------------------- #


def test_replace_returns_a_new_waveform_with_the_changed_field():
    original = Waveform(_iq(), 1e6, {"comment": "x"})
    changed = dataclasses.replace(original, clock=2e6)
    assert isinstance(changed, Waveform)
    assert changed is not original
    assert changed.clock == 2e6
    assert original.clock == 1e6
    assert changed.meta == {"comment": "x"}


def test_replace_keeps_iq_without_copy():
    original = Waveform(_iq(), 1e6)
    changed = dataclasses.replace(original, clock=2e6)
    assert changed.iq is original.iq


def test_replace_iq_swaps_the_array_without_copy():
    original = Waveform(_iq(), 1e6)
    other = _iq(5, seed=7)
    changed = dataclasses.replace(original, iq=other)
    assert changed.iq is other
    assert original.iq is not other


def test_replace_meta_swaps_the_dict():
    original = Waveform(_iq(), 1e6)
    changed = dataclasses.replace(original, meta={"comment": "n"})
    assert changed.meta == {"comment": "n"}
    assert original.meta == {}


def test_replace_preserves_the_clock_type_and_identity():
    clock = DefaultClock(1e9)
    original = Waveform(_iq(), clock)
    changed = dataclasses.replace(original, iq=_iq(2, seed=3))
    assert changed.clock is clock
    assert isinstance(changed.clock, DefaultClock)


@pytest.mark.parametrize("clock", BAD_CLOCKS + NON_NUMBER_CLOCKS)
def test_replace_with_a_bad_clock_raises_value_error(clock):
    original = Waveform(_iq(), 1e6)
    bad: Any = clock
    with pytest.raises(ValueError, match="(?i)clock"):
        dataclasses.replace(original, clock=bad)


def test_replace_with_a_non_array_iq_raises_type_error():
    original = Waveform(_iq(), 1e6)
    bad: Any = [1j, 2j]
    with pytest.raises(TypeError, match="(?i)array"):
        dataclasses.replace(original, iq=bad)


def test_replace_with_a_real_iq_raises_type_error():
    original = Waveform(_iq(), 1e6)
    with pytest.raises(TypeError, match="(?i)complex"):
        dataclasses.replace(original, iq=np.zeros(3))


def test_replace_with_a_two_dimensional_iq_raises_value_error():
    original = Waveform(_iq(), 1e6)
    with pytest.raises(ValueError, match=r"(?i)1-?d|one-dim|ndim|dimension"):
        dataclasses.replace(original, iq=np.zeros((2, 2), dtype=complex))


def test_replace_validates_a_clock_that_was_corrupted_by_assignment():
    waveform = Waveform(_iq(), 1e6)
    waveform.clock = float("nan")
    with pytest.raises(ValueError, match="(?i)clock"):
        dataclasses.replace(waveform)


def test_replace_validates_an_iq_that_was_corrupted_by_assignment():
    waveform = Waveform(_iq(), 1e6)
    bad: Any = np.zeros(3)
    waveform.iq = bad
    with pytest.raises(TypeError, match="(?i)complex"):
        dataclasses.replace(waveform)


# --------------------------------------------------------------------------- #
# asdict / astuple: standard dataclass behavior
# --------------------------------------------------------------------------- #


def test_asdict_has_the_three_fields_with_their_values():
    iq = _iq()
    waveform = Waveform(iq, 1e6, {"comment": "x"})
    as_dict = dataclasses.asdict(waveform)
    assert list(as_dict) == ["iq", "clock", "meta"]
    assert np.array_equal(as_dict["iq"], iq)
    assert as_dict["clock"] == 1e6
    assert as_dict["meta"] == {"comment": "x"}


def test_asdict_result_can_be_changed_without_touching_the_waveform():
    # Standard `dataclasses.asdict` semantics: containers are copied recursively.
    waveform = Waveform(_iq(), 1e6, {"comment": "x"})
    as_dict = dataclasses.asdict(waveform)
    as_dict["meta"]["added"] = 1
    assert "added" not in waveform.meta


def test_astuple_is_iq_clock_meta_in_field_order():
    iq = _iq()
    waveform = Waveform(iq, 1e6, {"comment": "x"})
    as_tuple = dataclasses.astuple(waveform)
    assert len(as_tuple) == 3
    assert np.array_equal(as_tuple[0], iq)
    assert as_tuple[1] == 1e6
    assert as_tuple[2] == {"comment": "x"}


def test_fields_expose_the_waveform_values_by_name():
    waveform = Waveform(_iq(), 1e6, {"comment": "x"})
    values = {f.name: getattr(waveform, f.name) for f in dataclasses.fields(waveform)}
    assert values["iq"] is waveform.iq
    assert values["clock"] == 1e6
    assert values["meta"] == {"comment": "x"}


# --------------------------------------------------------------------------- #
# Equality: value equality that never raises on arrays
# --------------------------------------------------------------------------- #


def _eq(first: Any, second: Any) -> Any:
    """Compare under warnings-as-errors: equality must neither raise nor warn."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return first == second


def _wf(iq: np.ndarray | None = None, clock: Any = 1e6, meta: Any = None) -> Waveform:
    return Waveform(_iq() if iq is None else iq, clock, {} if meta is None else meta)


def _nan_iq() -> np.ndarray:
    iq = _iq()
    iq[1] = complex(float("nan"), 0.0)
    return iq


EQUALITY_CASES = [
    pytest.param(lambda: (_wf(), _wf()), True, id="same-content"),
    pytest.param(lambda: (_wf(_iq(0)), _wf(_iq(0))), True, id="both-empty"),
    pytest.param(
        lambda: (_wf(_iq(dtype=np.complex64)), _wf(_iq(dtype=np.complex64))),
        True,
        id="same-content-complex64",
    ),
    pytest.param(lambda: (_wf(_iq(seed=1)), _wf(_iq(seed=2))), False, id="iq-values"),
    pytest.param(lambda: (_wf(_iq(1)), _wf(_iq(3))), False, id="iq-len-1-vs-3"),
    pytest.param(lambda: (_wf(_iq(2)), _wf(_iq(3))), False, id="iq-len-2-vs-3"),
    pytest.param(lambda: (_wf(_iq(0)), _wf(_iq(3))), False, id="iq-empty-vs-3"),
    pytest.param(lambda: (_wf(clock=1e6), _wf(clock=2e6)), False, id="clock"),
    pytest.param(
        lambda: (_wf(meta={"a": 1}), _wf(meta={"a": 2})), False, id="meta-value"
    ),
    pytest.param(
        lambda: (_wf(meta={"a": 1}), _wf(meta={"a": 1, "b": 2})),
        False,
        id="meta-extra-key",
    ),
    pytest.param(lambda: (_wf(meta={"a": 1}), _wf()), False, id="meta-vs-empty"),
    pytest.param(
        lambda: (_wf(meta={"a": 1, "b": 2}), _wf(meta={"b": 2, "a": 1})),
        True,
        id="meta-key-order",
    ),
    pytest.param(
        lambda: (
            _wf(meta={"c": np.array([1, 2, 3])}),
            _wf(meta={"c": np.array([1, 2, 3])}),
        ),
        True,
        id="meta-array-equal",
    ),
    pytest.param(
        lambda: (
            _wf(meta={"c": np.array([1, 2, 3])}),
            _wf(meta={"c": np.array([1, 2, 4])}),
        ),
        False,
        id="meta-array-different",
    ),
    pytest.param(
        lambda: (_wf(meta={"c": np.array([1])}), _wf(meta={"c": np.array([1, 2, 3])})),
        False,
        id="meta-array-len-1-vs-3",
    ),
    pytest.param(
        lambda: (
            _wf(meta={"c": np.array([1, 2])}),
            _wf(meta={"c": np.array([1, 2, 3])}),
        ),
        False,
        id="meta-array-len-2-vs-3",
    ),
    pytest.param(
        lambda: (_wf(meta={"c": np.array([1, 1])}), _wf(meta={"c": 1})),
        False,
        id="meta-array-vs-scalar",
    ),
    pytest.param(
        lambda: (_wf(meta={"c": np.array([1, 1])}), _wf(meta={"c": [1, 1]})),
        False,
        id="meta-array-vs-list",
    ),
    # SPEC-AMBIGUOUS: "also nested in meta" is read as arrays at any depth inside
    # dicts, lists and tuples of meta.
    pytest.param(
        lambda: (
            _wf(meta={"outer": {"inner": np.arange(3)}}),
            _wf(meta={"outer": {"inner": np.arange(3)}}),
        ),
        True,
        id="meta-nested-dict-array-equal",
    ),
    pytest.param(
        lambda: (
            _wf(meta={"outer": {"inner": np.arange(3)}}),
            _wf(meta={"outer": {"inner": np.arange(1, 4)}}),
        ),
        False,
        id="meta-nested-dict-array-different",
    ),
    pytest.param(
        lambda: (
            _wf(meta={"items": [np.arange(3), np.arange(2)]}),
            _wf(meta={"items": [np.arange(3), np.arange(2)]}),
        ),
        True,
        id="meta-nested-list-array-equal",
    ),
    pytest.param(
        lambda: (
            _wf(meta={"items": [np.arange(3), np.arange(2)]}),
            _wf(meta={"items": [np.arange(3), np.arange(1, 3)]}),
        ),
        False,
        id="meta-nested-list-array-different",
    ),
    pytest.param(
        lambda: (
            _wf(meta={"pair": ("a", np.arange(3))}),
            _wf(meta={"pair": ("a", np.arange(3))}),
        ),
        True,
        id="meta-nested-tuple-array-equal",
    ),
    pytest.param(
        lambda: (
            _wf(meta={"pair": ("a", np.arange(3))}),
            _wf(meta={"pair": ("a", np.arange(1, 4))}),
        ),
        False,
        id="meta-nested-tuple-array-different",
    ),
    # SPEC-AMBIGUOUS: NaN. The spec requires value equality that never raises and
    # names no NaN rule. A relation that is reflexive for copies is the most
    # defensible reading, so identical NaN positions compare equal.
    pytest.param(lambda: (_wf(_nan_iq()), _wf(_nan_iq())), True, id="nan-same-place"),
    pytest.param(lambda: (_wf(_nan_iq()), _wf(_iq())), False, id="nan-vs-number"),
    pytest.param(
        lambda: (
            _wf(meta={"c": np.array([np.nan, 1.0])}),
            _wf(meta={"c": np.array([np.nan, 1.0])}),
        ),
        True,
        id="meta-nan-array-same-place",
    ),
    # SPEC-AMBIGUOUS: the clock is "stored as given", but equality is by value.
    # `1000000 == 1e6` in Python, so clocks of different type and equal value are
    # read as equal.
    pytest.param(
        lambda: (_wf(clock=1_000_000), _wf(clock=1e6)), True, id="clock-int-vs-float"
    ),
    pytest.param(
        lambda: (_wf(clock=DefaultClock(1e9)), _wf(clock=1e9)),
        True,
        id="clock-default-vs-float",
    ),
]


@pytest.mark.parametrize(("build", "expected"), EQUALITY_CASES)
def test_equality_is_by_value_and_never_raises(build, expected):
    first, second = build()
    result = _eq(first, second)
    assert result is expected


@pytest.mark.parametrize(("build", "expected"), EQUALITY_CASES)
def test_equality_is_symmetric(build, expected):
    first, second = build()
    assert bool(_eq(first, second)) is bool(_eq(second, first)) is expected


@pytest.mark.parametrize(("build", "expected"), EQUALITY_CASES)
def test_inequality_is_the_negation_of_equality(build, expected):
    first, second = build()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = first != second
    assert isinstance(result, (bool, np.bool_))
    assert bool(result) is (not expected)


def test_equality_is_reflexive():
    waveform = _wf(meta={"c": np.arange(3), "n": {"x": [np.arange(2)]}})
    assert _eq(waveform, waveform) is True


def test_equality_is_reflexive_for_a_waveform_with_nan_samples():
    waveform = _wf(_nan_iq())
    assert _eq(waveform, waveform) is True


def test_equality_is_true_for_waveforms_sharing_their_arrays():
    iq = _iq()
    control = np.arange(3)
    first = Waveform(iq, 1e6, {"c": control})
    second = Waveform(iq, 1e6, {"c": control})
    assert _eq(first, second) is True


def test_equality_is_transitive_for_equal_waveforms():
    first, second, third = (_wf(meta={"c": np.arange(3)}) for _ in range(3))
    assert _eq(first, second) is True
    assert _eq(second, third) is True
    assert _eq(first, third) is True


def test_equality_ignores_dtype_width_of_identical_values():
    # SPEC-AMBIGUOUS: the spec does not say whether complex64 and complex128 samples
    # with identical exactly-representable values are equal. Value equality says yes.
    values = np.array([0.5 + 0.25j, -1.0 + 2.0j])
    first = _wf(values.astype(np.complex64))
    second = _wf(values.astype(np.complex128))
    assert bool(_eq(first, second)) is True


@pytest.mark.parametrize("other", [None, "waveform", 42, (1, 2, 3), [1j], {}])
def test_equality_with_an_unrelated_type_is_false_without_raising(other):
    waveform = _wf()
    assert _eq(waveform, other) is False
    assert _eq(other, waveform) is False


def test_equality_works_in_a_list_membership_test_with_array_fields():
    # Used in lists: `waveform in [other_waveform]` must work with array fields.
    waveform = _wf(meta={"c": np.arange(3)})
    candidates = [_wf(meta={"c": np.arange(4)}), _wf(meta={"c": np.arange(3)})]
    assert waveform in candidates
    assert candidates.index(waveform) == 1


def test_equality_does_not_change_the_operands():
    first = _wf(meta={"c": np.arange(3)})
    second = _wf(meta={"c": np.arange(3)})
    iq_before = first.iq.copy()
    _eq(first, second)
    assert np.array_equal(first.iq, iq_before)
    assert np.array_equal(first.meta["c"], np.arange(3))


# --------------------------------------------------------------------------- #
# Unhashable; repr without samples
# --------------------------------------------------------------------------- #


def test_waveform_is_unhashable():
    waveform = _wf()
    with pytest.raises(TypeError, match="(?i)unhashable"):
        hash(waveform)


def test_waveform_cannot_be_a_set_member_or_dict_key():
    waveform = _wf()
    with pytest.raises(TypeError):
        _ = {waveform}
    with pytest.raises(TypeError):
        _ = {waveform: 1}


def test_hash_attribute_marks_the_class_unhashable():
    assert Waveform.__hash__ is None


def test_repr_names_the_class():
    assert "Waveform" in repr(_wf())


def test_repr_does_not_dump_a_large_sample_array():
    waveform = _wf(_iq(200_000))
    text = repr(waveform)
    assert len(text) < 1000


def test_repr_is_shorter_than_the_sample_array_below_numpy_summary_threshold():
    # 300 samples are below numpy's own summarization threshold, so a repr that
    # embedded the array would be several kilobytes long.
    iq = _iq(300)
    text = repr(_wf(iq))
    assert len(text) < len(repr(iq)) // 4
    assert len(text) < 1000


def test_repr_does_not_contain_individual_sample_values():
    iq = np.array([123456.789 + 987654.321j, 1.0 + 0.0j], dtype=np.complex128)
    text = repr(_wf(iq))
    assert "123456.789" not in text
    assert "987654.321" not in text


def test_repr_shows_the_clock():
    # SPEC-AMBIGUOUS: the spec only requires that repr does not dump the samples.
    # A dataclass-style repr shows the clock, and it is cheap and useful.
    assert "1234567.0" in repr(_wf(clock=1234567.0))


def test_repr_does_not_raise_with_array_values_in_meta():
    text = repr(_wf(meta={"c": np.arange(5), "n": {"a": np.arange(2)}}))
    assert "Waveform" in text


def test_repr_of_a_waveform_with_an_invalid_assigned_clock_does_not_raise():
    waveform = _wf()
    waveform.clock = float("nan")
    assert "Waveform" in repr(waveform)


# --------------------------------------------------------------------------- #
# Legacy-style flows: clock text and the default-clock warning
# --------------------------------------------------------------------------- #


def _storage_from(waveform: Waveform) -> Storage:
    storage = Storage()
    storage.data = waveform.iq
    storage.meta["clock"] = waveform.clock
    storage.meta["date"] = FIXED_DATE
    return storage


def _parent_from(waveform: Waveform) -> ParentStorage:
    parent = ParentStorage()
    parent.storages = [_storage_from(waveform)]
    return parent


def _default_clock_warning_count(caught: list) -> int:
    return sum(
        1
        for record in caught
        if issubclass(record.category, UserWarning)
        and str(record.message) == DEFAULT_CLOCK_MESSAGE
    )


def _save_wv(waveform: Waveform) -> tuple[bytes, list]:
    buf = io.BytesIO()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wv.Save().save(buf, _parent_from(waveform))
    return buf.getvalue(), caught


def _tar_member(content: bytes, suffix: str) -> bytes:
    with tarfile.open(fileobj=io.BytesIO(content)) as tar:
        for member in tar.getmembers():
            if member.name.endswith(suffix):
                extracted = tar.extractfile(member)
                assert extracted is not None
                return extracted.read()
    raise AssertionError(f"no member ending with {suffix}")


def test_default_clock_of_a_new_storage_passes_through_waveform_unchanged():
    clock = Storage().meta["clock"]
    waveform = Waveform(_saveable_iq(), clock)
    assert waveform.clock is clock
    assert isinstance(waveform.clock, DefaultClock)


def test_default_clock_still_triggers_the_legacy_warning_after_waveform():
    waveform = Waveform(_saveable_iq(), DefaultClock(1e9))
    with pytest.warns(UserWarning, match="no clock set") as caught:
        warn_default_clock([waveform.clock])
    assert len(caught) == 1


def test_explicit_one_gigahertz_float_does_not_trigger_the_warning():
    waveform = Waveform(_saveable_iq(), 1e9)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_default_clock([waveform.clock])


def test_default_clock_after_replace_still_triggers_the_legacy_warning():
    original = Waveform(_saveable_iq(), DefaultClock(1e9))
    changed = dataclasses.replace(original, meta={"comment": "x"})
    with pytest.warns(UserWarning, match="no clock set"):
        warn_default_clock([changed.clock])


def test_require_clock_returns_the_waveform_clock_unchanged():
    clocks: list[Any] = [1_000_000, 1e6, np.float32(2e6), DefaultClock(1e9)]
    for clock in clocks:
        waveform = Waveform(_saveable_iq(), clock)
        assert require_clock(waveform.clock) is waveform.clock


def test_int_clock_text_is_unchanged_when_formatted():
    waveform = Waveform(_saveable_iq(), 1_000_000)
    assert str(waveform.clock) == "1000000"
    assert f"{{CLOCK:{waveform.clock}}}" == "{CLOCK:1000000}"


def test_default_clock_text_is_the_float_text_when_formatted():
    waveform = Waveform(_saveable_iq(), DefaultClock(1e9))
    assert f"{{CLOCK:{waveform.clock}}}" == "{CLOCK:1000000000.0}"


def test_wv_save_of_a_default_clock_waveform_writes_one_gigahertz_and_warns_once():
    waveform = Waveform(_saveable_iq(), DefaultClock(1e9))
    content, caught = _save_wv(waveform)
    assert b"{CLOCK:1000000000.0}" in content
    assert _default_clock_warning_count(caught) == 1


def test_wv_save_of_an_explicit_clock_waveform_does_not_warn():
    waveform = Waveform(_saveable_iq(), 1e9)
    content, caught = _save_wv(waveform)
    assert b"{CLOCK:1000000000.0}" in content
    assert _default_clock_warning_count(caught) == 0


def test_wv_bytes_are_identical_for_default_and_explicit_one_gigahertz():
    default_content, _ = _save_wv(Waveform(_saveable_iq(), DefaultClock(1e9)))
    explicit_content, _ = _save_wv(Waveform(_saveable_iq(), 1e9))
    assert default_content == explicit_content


def test_wv_save_keeps_the_text_of_an_int_clock():
    waveform = Waveform(_saveable_iq(), 1_000_000)
    content, caught = _save_wv(waveform)
    assert b"{CLOCK:1000000}" in content
    assert b"{CLOCK:1000000.0}" not in content
    assert _default_clock_warning_count(caught) == 0


def test_iqtar_save_keeps_the_text_of_an_int_clock():
    waveform = Waveform(_saveable_iq(), 1_000_000)
    buf = io.BytesIO()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        iqtar.Save().save(buf, _parent_from(waveform))
    xml = _tar_member(buf.getvalue(), ".xml")
    assert b'<Clock unit="Hz">1000000</Clock>' in xml
    assert _default_clock_warning_count(caught) == 0


def test_iqtar_save_of_a_default_clock_waveform_warns_once():
    waveform = Waveform(_saveable_iq(), DefaultClock(1e9))
    buf = io.BytesIO()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        iqtar.Save().save(buf, _parent_from(waveform))
    xml = _tar_member(buf.getvalue(), ".xml")
    assert b'<Clock unit="Hz">1000000000.0</Clock>' in xml
    assert _default_clock_warning_count(caught) == 1


def test_numpy_float32_clock_is_accepted_by_the_legacy_wv_saver():
    clock: Any = np.float32(2e6)
    waveform = Waveform(_saveable_iq(), clock)
    content, caught = _save_wv(waveform)
    assert b"{CLOCK:" in content
    assert _default_clock_warning_count(caught) == 0


def test_loaded_wv_data_and_clock_round_trip_through_waveform(tmp_path):
    path = tmp_path / "round.wv"
    source = Waveform(_saveable_iq(), 2_500_000.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wv.Save().save(str(path), _parent_from(source))
    loaded = RsWaveform(load=wv.Load, file=str(path))
    iq = loaded.data[0]
    rebuilt = Waveform(iq, loaded.meta[0]["clock"])
    assert rebuilt.iq is iq
    assert rebuilt.clock == 2_500_000.0
    assert rebuilt.iq.shape == source.iq.shape
    assert not isinstance(rebuilt.clock, DefaultClock)


def test_meta_of_a_loaded_wv_file_is_kept_key_for_key(tmp_path):
    path = tmp_path / "meta.wv"
    source = Waveform(_saveable_iq(), 2_500_000.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wv.Save().save(str(path), _parent_from(source))
    loaded = RsWaveform(load=wv.Load, file=str(path))
    legacy_meta = dict(loaded.meta[0])
    given_meta: Any = dict(legacy_meta)
    waveform = Waveform(loaded.data[0], loaded.meta[0]["clock"], given_meta)
    assert set(waveform.meta) == set(legacy_meta)
    assert waveform.meta["comment"] == legacy_meta["comment"]
    assert waveform.meta["copyright"] == legacy_meta["copyright"]
