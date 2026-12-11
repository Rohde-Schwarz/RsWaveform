"""Sample arrays must be one-dimensional; other shapes are refused before writing."""

from __future__ import annotations

import io

import numpy as np
import pytest

from RsWaveform import WaveformItem
from RsWaveform.bulk import write_many
from RsWaveform.legacy import RsWaveform
from RsWaveform.legacy.parent_storage import ParentStorage
from RsWaveform.legacy.storage import Storage
from RsWaveform.wv.save import Save
from RsWaveform.wv.writer import WvWriter


def _two_dimensional() -> np.ndarray:
    return np.ones((2, 4), dtype=np.complex64)


def _parent(samples: np.ndarray) -> ParentStorage:
    storage = Storage()
    storage.data = samples
    storage.meta.update({"clock": 1e6})
    parent = ParentStorage()
    parent.storages = [storage]
    return parent


def test_wv_save_refuses_two_dimensional_samples_before_writing():
    buf = io.BytesIO()
    with pytest.raises(ValueError, match="one-dimensional"):
        Save().save(buf, _parent(_two_dimensional()))
    assert buf.getvalue() == b""


def test_wv_save_refuses_two_dimensional_samples_in_a_multi_segment_file():
    buf = io.BytesIO()
    parent = ParentStorage()
    good, bad = Storage(), Storage()
    good.data = np.ones(4, dtype=np.complex64)
    bad.data = _two_dimensional()
    good.meta.update({"clock": 1e6})
    bad.meta.update({"clock": 1e6})
    parent.storages = [good, bad]
    with pytest.raises(ValueError, match="one-dimensional"):
        Save().save(buf, parent)
    assert buf.getvalue() == b""


def test_wv_writer_refuses_two_dimensional_chunks(tmp_path):
    path = tmp_path / "chunk.wv"
    with pytest.raises(ValueError, match="one-dimensional"):
        with WvWriter(str(path), clock=1e6) as writer:
            writer.write(_two_dimensional())
    assert not path.exists()


def test_write_many_refuses_two_dimensional_item_data(tmp_path):
    item: WaveformItem = {"data": _two_dimensional(), "meta": {"clock": 1e6}}
    with pytest.raises(ValueError, match="one-dimensional"):
        write_many([(tmp_path / "bad.wv", item)])
    assert not (tmp_path / "bad.wv").exists()


def test_wv_save_accepts_empty_one_dimensional_samples():
    buf = io.BytesIO()
    Save().save(buf, _parent(np.zeros(0, dtype=np.complex64)))
    assert b"{SAMPLES:0}" in buf.getvalue()


def test_waveform_instance_with_two_dimensional_data_is_refused(tmp_path):
    instance = RsWaveform()
    instance.data[0] = _two_dimensional()
    instance.meta[0]["clock"] = 1e6
    with pytest.raises(ValueError, match="one-dimensional"):
        instance.save(str(tmp_path / "instance.wv"))


def test_write_many_refuses_two_dimensional_instance_before_writing(tmp_path):
    instance = RsWaveform()
    instance.data[0] = _two_dimensional()
    instance.meta[0]["clock"] = 1e6
    with pytest.raises(ValueError, match="one-dimensional"):
        write_many([(tmp_path / "instance.npz", instance)])
    assert not (tmp_path / "instance.npz").exists()
