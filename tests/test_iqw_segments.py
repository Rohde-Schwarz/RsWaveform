"""iqw holds one segment: saving a multi-segment waveform raises before any write."""

from __future__ import annotations

import numpy as np
import pytest

from RsWaveform.iqw.save import Save
from RsWaveform.legacy import Iqw
from RsWaveform.legacy.meta.defaults import DEFAULT_CLOCK_HZ
from RsWaveform.legacy.parent_storage import ParentStorage
from RsWaveform.legacy.storage import Storage


def _iq(seed: int = 1, count: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.uniform(-0.8, 0.8, count) + 1j * rng.uniform(-0.8, 0.8, count)
    return values.astype(np.complex64)


def _segment(seed: int) -> Storage:
    storage = Storage()
    storage.data = _iq(seed)
    storage.meta.update({"clock": DEFAULT_CLOCK_HZ})
    return storage


def _parent(*segments: Storage) -> ParentStorage:
    parent = ParentStorage()
    parent.storages = list(segments)
    return parent


def test_saving_two_segments_raises_value_error_and_writes_nothing(tmp_path):
    path = tmp_path / "two.iqw"
    with pytest.raises(ValueError, match="one segment"):
        Save().save(str(path), _parent(_segment(1), _segment(2)))
    assert not path.exists()


def test_iqw_instance_with_two_segments_raises_value_error(tmp_path):
    iqw = Iqw()
    iqw.parent_storage.storages = [_segment(1), _segment(2)]
    path = tmp_path / "instance.iqw"
    with pytest.raises(ValueError, match="one segment"):
        iqw.save(str(path))
    assert not path.exists()


def test_single_segment_still_saves_and_loads(tmp_path):
    path = tmp_path / "one.iqw"
    Save().save(str(path), _parent(_segment(3)))
    loaded = Iqw(file=str(path))
    assert loaded.parent_storage.number_of_storages() == 1
    np.testing.assert_allclose(loaded.data[0], _iq(3), atol=1e-6)
