"""iq.tar chunk loading refuses negative counts and offsets, as wv does."""

from __future__ import annotations

import io

import numpy as np
import pytest

from RsWaveform import iqtar, wv
from RsWaveform.legacy.parent_storage import ParentStorage
from RsWaveform.legacy.storage import Storage


def _iqtar_bytes() -> bytes:
    storage = Storage()
    storage.data = np.arange(8, dtype=np.complex64) / 8
    storage.meta.update({"clock": 1e6})
    parent = ParentStorage()
    parent.storages = [storage]
    buf = io.BytesIO()
    iqtar.Save().save(buf, parent)
    return buf.getvalue()


@pytest.mark.parametrize("samples,offset", [(-1, 0), (2, -1), (-3, -3)])
def test_iqtar_load_in_chunks_refuses_negative_arguments(samples, offset):
    with pytest.raises(ValueError, match="negative"):
        iqtar.Load().load_in_chunks(io.BytesIO(_iqtar_bytes()), samples, offset)


def test_iqtar_and_wv_refuse_the_same_negative_arguments():
    wv_file = io.BytesIO()
    storage = Storage()
    storage.data = np.arange(8, dtype=np.complex64) / 8
    storage.meta.update({"clock": 1e6})
    parent = ParentStorage()
    parent.storages = [storage]
    wv.Save().save(wv_file, parent)
    for loader, content in (
        (iqtar.Load(), _iqtar_bytes()),
        (wv.Load(), wv_file.getvalue()),
    ):
        with pytest.raises(ValueError):
            loader.load_in_chunks(io.BytesIO(content), -1, 0)


def test_iqtar_load_in_chunks_reads_a_valid_window():
    parent = iqtar.Load().load_in_chunks(io.BytesIO(_iqtar_bytes()), 2, 3)
    np.testing.assert_allclose(parent.storages[0].data, np.arange(3, 5) / 8)
