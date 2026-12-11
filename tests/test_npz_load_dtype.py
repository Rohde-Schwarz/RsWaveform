"""The npz loader accepts ``dtype`` like the wv and iq.tar loaders do."""

from __future__ import annotations

import numpy as np

import RsWaveform
from RsWaveform import bulk, npz, wv
from RsWaveform.legacy.parent_storage import ParentStorage
from RsWaveform.legacy.storage import Storage


def _parent() -> ParentStorage:
    storage = Storage()
    storage.data = np.arange(4, dtype=np.complex64) / 4
    storage.meta.update({"clock": 1e6})
    parent = ParentStorage()
    parent.storages = [storage]
    return parent


def test_npz_load_casts_to_the_requested_dtype(tmp_path):
    path = tmp_path / "wave.npz"
    npz.Save().save(str(path), _parent())
    loaded = npz.Load().load(str(path), dtype=np.complex128)
    assert loaded.storages[0].data.dtype == np.complex128


def test_read_many_with_dtype_reads_npz_and_wv_alike(tmp_path):
    npz_path = tmp_path / "wave.npz"
    wv_path = tmp_path / "wave.wv"
    npz.Save().save(str(npz_path), _parent())
    wv.Save().save(str(wv_path), _parent())
    results = bulk.read_many([npz_path, wv_path], dtype=np.complex128)
    assert [parent.storages[0].data.dtype for parent in results] == [
        np.complex128,
        np.complex128,
    ]
    assert isinstance(results[0], RsWaveform.legacy.ParentStorage)
