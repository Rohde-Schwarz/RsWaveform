"""write_many refuses an invalid iq.tar scale before any file is written."""

from __future__ import annotations

import numpy as np
import pytest

from RsWaveform import WaveformItem, bulk
from RsWaveform.errors import WriteManyError


def _item() -> WaveformItem:
    return WaveformItem(data=np.arange(4, dtype=np.complex64) / 4, meta={"clock": 1e6})


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf")])
def test_iqtar_scale_must_be_positive_and_finite_before_writing(tmp_path, scale):
    good = tmp_path / "good.iq.tar"
    bad = tmp_path / "bad.iq.tar"
    with pytest.raises(ValueError, match="scale"):
        bulk.write_many([(good, _item()), (bad, _item())], scale=scale)
    assert not good.exists()
    assert not bad.exists()


def test_iqtar_scale_error_is_not_a_write_many_error(tmp_path):
    with pytest.raises(ValueError) as info:
        bulk.write_many([(tmp_path / "a.iq.tar", _item())], scale=0.0)
    assert not isinstance(info.value, WriteManyError)


def test_positive_iqtar_scale_still_writes(tmp_path):
    path = tmp_path / "a.iq.tar"
    assert bulk.write_many([(path, _item())], scale=2.5) == [path]
    assert path.exists()
