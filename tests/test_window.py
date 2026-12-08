"""The shared rule for the ``offset`` and ``count`` options of the format adapters."""

from __future__ import annotations

import numpy as np
import pytest

from RsWaveform._window import checked_window


def test_none_for_both_means_from_the_start_to_the_end():
    assert checked_window(None, None) == (0, None)
    assert checked_window() == (0, None)


def test_none_for_the_offset_and_a_count():
    assert checked_window(None, 5) == (0, 5)


def test_an_offset_and_none_for_the_count():
    assert checked_window(7, None) == (7, None)


def test_each_value_is_independent_of_the_other():
    assert checked_window(0, 0) == (0, 0)
    assert checked_window(3, 4) == (3, 4)


@pytest.mark.parametrize(
    "value", [np.int32(3), np.uint8(3), np.int64(3), np.intp(3)], ids=repr
)
def test_numpy_integers_become_builtin_ints(value):
    offset, count = checked_window(value, value)
    assert (offset, count) == (3, 3)
    assert type(offset) is int and type(count) is int


# The explicit check for ``np.bool_`` matters only on older numpy versions (2.2 and
# below), which accept a numpy bool as an index with a deprecation warning. Numpy 2.4
# rejects it by itself, so a mutant that removes the check survives on numpy 2.4 only.
@pytest.mark.parametrize("value", [True, False, np.bool_(True)], ids=repr)
@pytest.mark.parametrize("position", [0, 1])
def test_a_bool_is_a_type_error(value, position):
    arguments = [None, None]
    arguments[position] = value
    with pytest.raises(TypeError):
        checked_window(*arguments)


@pytest.mark.parametrize("value", [1.0, 1.5, "1", b"1", [1], (1,), object()], ids=repr)
@pytest.mark.parametrize("position", [0, 1])
def test_a_value_that_is_not_an_integer_is_a_type_error(value, position):
    arguments = [None, None]
    arguments[position] = value
    name = ("offset", "count")[position]
    with pytest.raises(TypeError, match=name):
        checked_window(*arguments)


@pytest.mark.parametrize("value", [-1, -100, np.int64(-1)], ids=repr)
@pytest.mark.parametrize("position", [0, 1])
def test_a_negative_value_is_a_value_error_that_names_the_option(value, position):
    arguments = [None, None]
    arguments[position] = value
    name = ("offset", "count")[position]
    with pytest.raises(ValueError, match=rf"{name} must not be negative"):
        checked_window(*arguments)


def test_the_offset_is_checked_before_the_count():
    with pytest.raises(TypeError, match="offset"):
        checked_window(1.5, -1)
