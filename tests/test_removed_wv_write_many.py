"""``wv.write_many`` is removed in 1.0; ``RsWaveform.write_many`` replaces it."""

from __future__ import annotations

import pytest

import RsWaveform
from RsWaveform import wv


def test_the_wv_write_many_alias_is_removed_and_the_global_function_remains():
    assert callable(RsWaveform.write_many)
    assert "write_many" not in dir(wv)
    with pytest.raises(AttributeError):
        _ = wv.write_many
    with pytest.raises(ImportError):
        from RsWaveform.wv import write_many  # noqa: F401
