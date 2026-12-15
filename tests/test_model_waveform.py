"""Behavior of the ``Waveform`` dataclass, written from ADR 0001.

The spec: ``iq`` is a 1-D complex array that is kept without a copy, ``clock`` is a
finite number above zero, and ``meta`` is a plain dict with a fresh default per
instance. The dataclass is mutable. Equality compares values and does not raise on
arrays.
"""

import copy
import dataclasses
import math
import pickle
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from RsWaveform.legacy.meta.defaults import DefaultClock
from RsWaveform.model.meta_types import WaveformMeta
from RsWaveform.model.waveform import Waveform


def _samples(count: int = 4, dtype=np.complex64) -> np.ndarray:
    return np.arange(count, dtype=dtype)


# Construction


def test_keeps_iq_clock_and_meta_as_given():
    samples = _samples()
    meta: WaveformMeta = {"comment": "burst"}

    waveform = Waveform(samples, 1e9, meta)

    assert waveform.iq is samples
    assert waveform.clock == 1e9
    assert waveform.meta is meta


def test_meta_defaults_to_an_empty_dict():
    waveform = Waveform(_samples(), 1e9)

    assert waveform.meta == {}
    assert isinstance(waveform.meta, dict)


def test_default_meta_is_not_shared_between_instances():
    first = Waveform(_samples(), 1e9)
    second = Waveform(_samples(), 1e9)

    first.meta["comment"] = "only first"

    assert first.meta is not second.meta
    assert "comment" not in second.meta


def test_fields_are_iq_clock_and_meta_in_this_order():
    names = [field.name for field in dataclasses.fields(Waveform)]

    assert names == ["iq", "clock", "meta"]


def test_is_a_dataclass_that_is_not_frozen():
    assert dataclasses.is_dataclass(Waveform)
    assert Waveform.__dataclass_params__.frozen is False


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_accepts_complex_dtypes(dtype):
    waveform = Waveform(_samples(dtype=dtype), 1e9)

    assert waveform.iq.dtype == dtype


def test_accepts_an_empty_one_dimensional_array():
    waveform = Waveform(np.zeros(0, dtype=np.complex64), 1e9)

    assert waveform.iq.shape == (0,)


@pytest.mark.parametrize("clock", [1, 1e9, np.float32(2.5e9), 1e-3])
def test_accepts_positive_finite_real_clocks(clock):
    waveform = Waveform(_samples(), clock)

    assert waveform.clock is clock


def test_default_clock_is_stored_as_the_same_object():
    clock = DefaultClock(1e9)

    waveform = Waveform(_samples(), clock)

    assert waveform.clock is clock
    assert type(waveform.clock) is DefaultClock


def test_plain_int_clock_is_stored_unchanged():
    clock = 1_000_000_000

    waveform = Waveform(_samples(), clock)

    assert waveform.clock is clock
    assert type(waveform.clock) is int


def test_numpy_float32_clock_keeps_its_type():
    clock = np.float32(2.5e9)

    # np.float32 has __float__, so it matches the SupportsFloat annotation.
    waveform = Waveform(_samples(), clock)

    assert waveform.clock is clock
    assert type(waveform.clock) is np.float32


def test_clock_too_large_for_a_float_raises_value_error():
    with pytest.raises(ValueError, match="clock must be finite and greater than 0"):
        Waveform(_samples(), 10**400)


# Zero copy


def test_iq_is_the_same_object_as_the_input():
    samples = _samples()

    waveform = Waveform(samples, 1e9)

    assert waveform.iq is samples


def test_iq_shares_memory_with_the_caller():
    samples = _samples()
    waveform = Waveform(samples, 1e9)

    samples[0] = 5 + 2j

    assert waveform.iq[0] == 5 + 2j
    assert np.shares_memory(waveform.iq, samples)


# Validation of iq


@pytest.mark.parametrize("iq", [[1 + 0j, 2 + 0j], (1 + 0j, 2 + 0j)])
def test_rejects_iq_that_is_not_a_numpy_array(iq):
    with pytest.raises(TypeError, match="iq must be a numpy.ndarray"):
        Waveform(iq, 1e9)


def test_rejects_a_masked_array_because_the_mask_would_be_lost():
    samples = np.ma.masked_array(_samples(), mask=[0, 1, 0, 0])

    with pytest.raises(TypeError, match="masked array"):
        Waveform(samples, 1e9)


def test_plain_array_construction_does_not_import_numpy_ma():
    """Checking a plain array must not pull in the masked-array submodule.

    ``np.ma`` is a lazy numpy submodule; touching it imports masked-array
    support and slows down the first load of every file.
    """
    code = (
        "import sys\n"
        "import numpy as np\n"
        "from RsWaveform.model.waveform import Waveform\n"
        "Waveform(np.zeros(4, dtype=np.complex64), 1e9)\n"
        "assert 'numpy.ma' not in sys.modules, 'numpy.ma imported'\n"
    )

    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603 - fixed code, test interpreter


def test_accepts_a_memmap_and_keeps_it_as_is(tmp_path):
    path = tmp_path / "samples.dat"
    samples = np.memmap(path, dtype=np.complex64, mode="w+", shape=(4,))

    waveform = Waveform(samples, 1e9)

    assert waveform.iq is samples
    assert isinstance(waveform.iq, np.memmap)


@pytest.mark.parametrize("shape", [(2, 2), (1, 4)])
def test_rejects_iq_that_is_not_one_dimensional(shape):
    with pytest.raises(ValueError, match="iq must be 1-D"):
        Waveform(np.zeros(shape, dtype=np.complex64), 1e9)


def test_rejects_zero_dimensional_iq():
    with pytest.raises(ValueError, match="iq must be 1-D"):
        Waveform(np.array(1 + 0j), 1e9)


@pytest.mark.parametrize(
    "dtype", [np.float32, np.float64, np.int16, np.uint8, np.bool_, object]
)
def test_rejects_iq_that_is_not_complex(dtype):
    with pytest.raises(TypeError, match="iq must have a complex dtype"):
        Waveform(np.zeros(4, dtype=dtype), 1e9)


def test_rejected_iq_is_not_converted_or_copied():
    real_samples = np.zeros(4, dtype=np.float64)

    with pytest.raises(TypeError):
        Waveform(real_samples, 1e9)

    assert real_samples.dtype == np.float64


# Validation of clock


@pytest.mark.parametrize("clock", [0, 0.0, -1e9, -0.5])
def test_rejects_clock_that_is_not_greater_than_zero(clock):
    with pytest.raises(ValueError, match="clock must be finite and greater than 0"):
        Waveform(_samples(), clock)


@pytest.mark.parametrize("clock", [math.nan, math.inf, -math.inf])
def test_rejects_non_finite_clock(clock):
    with pytest.raises(ValueError, match="clock must be finite and greater than 0"):
        Waveform(_samples(), clock)


@pytest.mark.parametrize("clock", ["1e9", b"1e9", None, [1e9], 1 + 2j, True, False])
def test_rejects_clock_that_is_not_a_real_number_with_value_error(clock):
    with pytest.raises(ValueError, match="clock must be a finite number above zero"):
        Waveform(_samples(), clock)


# Validation of meta


@pytest.mark.parametrize("meta", [None, [("comment", "x")], "comment"])
def test_rejects_meta_that_is_not_a_dict(meta):
    with pytest.raises(TypeError, match="meta must be a dict"):
        Waveform(_samples(), 1e9, meta)


# Equality


def test_equal_values_compare_equal_even_with_different_arrays():
    first = Waveform(_samples(), 1e9, {"comment": "x"})
    second = Waveform(_samples(), 1e9, {"comment": "x"})

    assert first is not second
    assert first == second
    assert not first != second


def test_different_samples_compare_unequal():
    first = Waveform(_samples(), 1e9)
    second = Waveform(_samples() + 1, 1e9)

    assert first != second


def test_different_sample_counts_compare_unequal_without_raising():
    first = Waveform(_samples(3), 1e9)
    second = Waveform(_samples(4), 1e9)

    assert first != second


def test_different_clocks_compare_unequal():
    assert Waveform(_samples(), 1e9) != Waveform(_samples(), 2e9)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        pytest.param(1_000_000, 1e6, id="int-equals-float"),
        pytest.param(DefaultClock(1e6), 1e6, id="default-clock-equals-float"),
        pytest.param(DefaultClock(1e6), 1_000_000, id="default-clock-equals-int"),
        pytest.param(np.int64(1_000_000), 1_000_000, id="numpy-int-equals-int"),
        pytest.param(
            np.float32(0.5), np.float64(0.5), id="float32-exact-equals-float64"
        ),
        pytest.param(10**17 + 1, 1e17, id="ints-rounding-to-one-float64-are-equal"),
    ],
)
def test_clocks_with_one_float64_value_make_waveforms_equal(left, right):
    assert Waveform(_samples(), left) == Waveform(_samples(), right)
    assert Waveform(_samples(), right) == Waveform(_samples(), left)


def test_float32_clock_is_unequal_when_its_float64_value_differs():
    """``np.float32(1e6 + 0.1)`` stores 1000000.125, not the float64 value 1000000.1."""
    stored = np.float32(1e6 + 0.1)

    assert Waveform(_samples(), stored) != Waveform(_samples(), 1e6 + 0.1)
    assert Waveform(_samples(), 1e6 + 0.1) != Waveform(_samples(), stored)


def test_different_meta_compares_unequal():
    first = Waveform(_samples(), 1e9, {"comment": "a"})
    second = Waveform(_samples(), 1e9, {"comment": "b"})

    assert first != second


def test_meta_with_different_keys_compares_unequal():
    first = Waveform(_samples(), 1e9, {"comment": "a"})
    second = Waveform(_samples(), 1e9, {"comment": "a", "copyright": "x"})

    assert first != second


def test_equal_meta_arrays_compare_equal_without_raising():
    first = Waveform(_samples(), 1e9, {"control_list": np.array([1, 2])})
    second = Waveform(_samples(), 1e9, {"control_list": np.array([1, 2])})

    assert first == second


def test_different_meta_arrays_compare_unequal_without_raising():
    first = Waveform(_samples(), 1e9, {"control_list": np.array([1, 2])})
    second = Waveform(_samples(), 1e9, {"control_list": np.array([1, 3])})

    assert first != second


def test_meta_array_compared_with_none_is_unequal_without_raising():
    first = Waveform(_samples(), 1e9, {"control_list": np.array([1, 2])})
    second = Waveform(_samples(), 1e9, {"control_list": None})

    assert first != second
    assert second != first


def test_waveform_with_nan_samples_equals_itself():
    samples = np.array([np.nan + 0j, 1 + 0j], dtype=np.complex64)
    first = Waveform(samples, 1e9)
    second = Waveform(samples.copy(), 1e9)

    assert first == second


def test_cyclic_meta_equals_itself_without_recursing():
    cyclic: Any = {}
    cyclic["self"] = cyclic
    waveform = Waveform(_samples(), 1e9, cyclic)

    assert waveform == waveform


def test_distinct_cyclic_meta_raises_recursion_error():
    first: Any = {}
    first["self"] = first
    second: Any = {}
    second["self"] = second
    first_waveform = Waveform(_samples(), 1e9, first)
    second_waveform = Waveform(_samples(), 1e9, second)

    with pytest.raises(RecursionError):
        assert first_waveform == second_waveform


def test_comparison_with_another_type_is_unequal():
    waveform = Waveform(_samples(), 1e9)

    assert waveform != 1e9
    assert waveform != "waveform"
    assert not (waveform == None)  # noqa: E711


def test_equal_arrays_nested_in_a_list_compare_equal_without_raising():
    first = Waveform(_samples(), 1e9, {"x": [np.zeros(2)]})
    second = Waveform(_samples(), 1e9, {"x": [np.zeros(2)]})

    assert first == second


def test_different_arrays_nested_in_a_dict_and_tuple_compare_unequal():
    first = Waveform(_samples(), 1e9, {"x": {"y": (np.arange(2),)}})
    other_shape = Waveform(_samples(), 1e9, {"x": {"y": (np.arange(3),)}})
    other_values = Waveform(_samples(), 1e9, {"x": {"y": (np.array([0, 5]),)}})

    assert first != other_shape
    assert first != other_values


def test_list_and_tuple_with_equal_items_compare_unequal():
    first = Waveform(_samples(), 1e9, {"x": [1, 2]})
    second = Waveform(_samples(), 1e9, {"x": (1, 2)})

    assert first != second


def test_array_and_list_with_equal_values_compare_unequal_without_raising():
    first = Waveform(_samples(), 1e9, {"x": np.zeros(2)})
    second = Waveform(_samples(), 1e9, {"x": [0.0, 0.0]})

    assert first != second
    assert second != first


def test_nested_dict_with_different_keys_compares_unequal():
    first = Waveform(_samples(), 1e9, {"x": {"y": 1}})
    second = Waveform(_samples(), 1e9, {"x": {"z": 1}})

    assert first != second


def test_nan_in_nested_meta_floats_compares_equal():
    first = Waveform(_samples(), 1e9, {"x": [float("nan")]})
    second = Waveform(_samples(), 1e9, {"x": [np.float32("nan")]})

    assert first == second


def test_nan_in_meta_arrays_compares_equal_at_any_depth():
    first = Waveform(_samples(), 1e9, {"x": np.array([1.0, np.nan])})
    second = Waveform(_samples(), 1e9, {"x": np.array([1.0, np.nan])})
    nested = Waveform(_samples(), 1e9, {"x": [np.array([np.nan])]})
    nested_again = Waveform(_samples(), 1e9, {"x": [np.array([np.nan])]})

    assert first == second
    assert nested == nested_again


def test_mixed_types_in_meta_compare_by_value():
    def build(text: str, array: np.ndarray) -> Waveform:
        meta: WaveformMeta = {"x": [1, text, None, array, {"y": (2.5,)}]}
        return Waveform(_samples(), 1e9, meta)

    assert build("a", np.arange(2)) == build("a", np.arange(2))
    assert build("a", np.arange(2)) != build("b", np.arange(2))
    assert build("a", np.arange(2)) != build("a", np.arange(3))


def test_string_arrays_in_meta_compare_without_error():
    first = Waveform(_samples(), 1e9, {"names": np.array(["a", "b"])})
    second = Waveform(_samples(), 1e9, {"names": np.array(["a", "b"])})
    other = Waveform(_samples(), 1e9, {"names": np.array(["a", "c"])})

    assert first == second
    assert first != other


def test_object_arrays_in_meta_compare_element_by_element():
    def build(first_item: np.ndarray) -> Waveform:
        items = np.empty(2, dtype=object)
        items[0] = first_item
        items[1] = float("nan")
        return Waveform(_samples(), 1e9, {"items": items})

    assert build(np.zeros(2)) == build(np.zeros(2))
    assert build(np.zeros(2)) != build(np.ones(2))


def test_complex64_and_complex128_with_equal_values_compare_equal():
    narrow = Waveform(np.array([1 + 2j, 3 + 4j], dtype=np.complex64), 1e9)
    wide = Waveform(np.array([1 + 2j, 3 + 4j], dtype=np.complex128), 1e9)

    assert narrow == wide
    assert narrow.iq.dtype != wide.iq.dtype


def test_non_contiguous_view_is_kept_without_a_copy():
    base = _samples(8)
    view = base[::2]

    waveform = Waveform(view, 1e9)
    base[2] = 9 + 9j

    assert waveform.iq is view
    assert not waveform.iq.flags.c_contiguous
    assert np.shares_memory(waveform.iq, base)
    assert waveform.iq[1] == 9 + 9j


def test_read_only_array_stays_the_same_object_and_read_only():
    samples = _samples()
    samples.flags.writeable = False

    waveform = Waveform(samples, 1e9)

    assert waveform.iq is samples
    assert not waveform.iq.flags.writeable


def test_big_endian_complex_is_accepted_and_keeps_its_byte_order():
    samples = np.arange(4, dtype=">c16")

    waveform = Waveform(samples, 1e9)

    assert waveform.iq is samples
    assert waveform.iq.dtype == np.dtype(">c16")
    assert waveform.iq.dtype.byteorder == ">"


def test_replace_with_a_zero_clock_raises_value_error():
    waveform = Waveform(_samples(), 1e9)

    with pytest.raises(ValueError, match="clock must be finite and greater than 0"):
        dataclasses.replace(waveform, clock=0)


def test_pickle_round_trip_compares_equal():
    waveform = Waveform(_samples(), 1e9, {"x": [np.arange(2)], "comment": "burst"})

    # The payload is produced in this test; it is never read from outside.
    restored = pickle.loads(pickle.dumps(waveform))  # noqa: S301

    assert restored == waveform
    assert restored is not waveform


def test_deepcopy_compares_equal_and_copies_the_samples():
    waveform = Waveform(_samples(), 1e9, {"control_list": np.array([1, 2])})

    duplicate = copy.deepcopy(waveform)

    assert duplicate == waveform
    assert duplicate.iq is not waveform.iq


def test_is_not_hashable_because_it_is_mutable():
    with pytest.raises(TypeError):
        hash(Waveform(_samples(), 1e9))


# Repr


def test_repr_does_not_dump_the_samples():
    waveform = Waveform(np.zeros(1_000_000, dtype=np.complex64), 1e9)

    text = repr(waveform)

    assert len(text) < 300
    assert "1000000" in text
    assert "complex64" in text


def test_repr_names_the_class_and_shows_clock_and_meta():
    waveform = Waveform(_samples(), 1e9, {"comment": "burst"})

    text = repr(waveform)

    assert text.startswith("Waveform(")
    assert "clock=1000000000.0" in text
    assert "'comment': 'burst'" in text


# Mutability


def test_fields_can_be_reassigned():
    waveform = Waveform(_samples(), 1e9)
    new_samples = _samples(8)

    waveform.iq = new_samples
    waveform.clock = 2e9
    waveform.meta = {"comment": "replaced"}

    assert waveform.iq is new_samples
    assert waveform.clock == 2e9
    assert waveform.meta == {"comment": "replaced"}


def test_meta_can_be_changed_in_place():
    waveform = Waveform(_samples(), 1e9)

    waveform.meta["comment"] = "changed"

    assert waveform.meta == {"comment": "changed"}


def test_reassigned_fields_are_not_revalidated():
    # Validation runs in __post_init__ only; ADR 0001 names no setter checks.
    waveform = Waveform(_samples(), 1e9)

    waveform.clock = -1.0

    assert waveform.clock == -1.0
