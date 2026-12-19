"""``IntegerIndexedProperty`` is removed in 1.0; ``IndexedAccessor`` replaces it."""

from __future__ import annotations

import importlib.util

import pytest

import RsWaveform
from RsWaveform import legacy


def test_integer_indexed_property_is_removed_and_indexed_accessor_remains():
    assert not hasattr(legacy, "IntegerIndexedProperty")
    assert legacy.IndexedAccessor is not None
    with pytest.raises(AttributeError):
        _ = RsWaveform.IntegerIndexedProperty  # ty: ignore[missing-attribute]
    assert "IntegerIndexedProperty" not in dir(RsWaveform)


def test_the_legacy_module_and_its_export_are_gone():
    # The frozen legacy package drops the name, as 0.7 announced for 1.0.
    assert importlib.util.find_spec("RsWaveform.legacy.integer_indexedproperty") is None
    assert "IntegerIndexedProperty" not in legacy.__all__
