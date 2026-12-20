import warnings

import pytest

import RsWaveform
from RsWaveform.legacy import IntegerIndexedProperty


def _indexed_property(function) -> IntegerIndexedProperty:
    """Build the property of the test classes without the warning of its class."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="IntegerIndexedProperty is deprecated",
            category=DeprecationWarning,
        )
        return IntegerIndexedProperty(function)


class DummyClass:
    def __init__(self, populate: int = 1):
        self._list = list(range(populate))

    @_indexed_property
    def content(self, index: int = 0) -> int:
        return self._list[index]

    @content.setter
    def content_setter(self, index: int, value: int) -> None:
        self._list[index] = value


def test_alias_emits_deprecation_warning():
    with pytest.warns(DeprecationWarning, match="IntegerIndexedProperty"):
        IntegerIndexedProperty(lambda self, index: index)


def test_package_root_attribute_raises_with_the_hint():
    with pytest.raises(AttributeError, match=r"RsWaveform\.legacy\.IndexedAccessor"):
        _ = RsWaveform.IntegerIndexedProperty  # ty: ignore[missing-attribute]


def test_package_root_from_import_raises_import_error_with_the_hint():
    with pytest.raises(ImportError, match=r"use RsWaveform\.legacy\.IndexedAccessor"):
        from RsWaveform import (  # noqa: F401
            IntegerIndexedProperty,  # ty: ignore[missing-module-member]
        )


def test_package_root_alias_is_not_in_all():
    assert "IntegerIndexedProperty" not in RsWaveform.__all__


def test_package_root_unknown_attribute_still_raises():
    with pytest.raises(AttributeError):
        _ = RsWaveform.does_not_exist  # ty: ignore[missing-attribute]


def test_moduserindex_valid_integer():
    prop = DummyClass()
    prop.content[0] = 42
    assert prop.content[0] == 42


def test_out_of_range_index():
    prop = DummyClass()

    with pytest.raises(IndexError):
        prop.content[1]


def test_invalid_non_integer():
    prop = DummyClass()

    with pytest.raises(ValueError, match="Just integer as keys allowed."):
        prop.content[1.5]  # ty: ignore[invalid-argument-type]

    with pytest.raises(ValueError, match="Just integer as keys allowed."):
        prop.content[1.5] = 5  # ty: ignore[invalid-assignment]


class Unsized:
    """Third-party style class: setter, no length."""

    def __init__(self):
        self._list = [1, 2, 3]

    @_indexed_property
    def content(self, index: int) -> int:
        return self._list[index]

    @content.setter
    def content_setter(self, index: int, value: int) -> None:
        self._list[index] = value


def test_third_party_class_without_length_reads_writes_and_has_no_len():
    unsized = Unsized()
    unsized.content[1] = 20
    assert unsized.content[1] == 20
    with pytest.raises(TypeError):
        len(unsized.content)
    with pytest.raises(ValueError, match="Just integer"):
        unsized.content["1"]  # ty: ignore[invalid-argument-type]
    with pytest.raises(IndexError):
        unsized.content[10]
