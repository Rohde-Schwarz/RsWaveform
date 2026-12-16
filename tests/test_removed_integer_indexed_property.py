"""``IntegerIndexedProperty`` is removed in 1.0; ``IndexedAccessor`` replaces it."""

from __future__ import annotations

import pytest

import RsWaveform
from RsWaveform import legacy


def test_integer_indexed_property_is_removed_and_indexed_accessor_remains():
    assert not hasattr(legacy, "IntegerIndexedProperty")
    assert legacy.IndexedAccessor is not None
    with pytest.raises(AttributeError):
        _ = RsWaveform.IntegerIndexedProperty
    assert "IntegerIndexedProperty" not in dir(RsWaveform)
