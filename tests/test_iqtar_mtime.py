"""The archive mtime is never negative, so dates before 1970 can be saved."""

from __future__ import annotations

import io
import tarfile
from datetime import datetime

import numpy as np
import pytest

from RsWaveform import iqtar
from RsWaveform.legacy.parent_storage import ParentStorage
from RsWaveform.legacy.storage import Storage


def _save(date: datetime) -> bytes:
    storage = Storage()
    storage.data = np.zeros(2, dtype=np.complex64)
    storage.meta.update({"clock": 1e6, "date": date})
    parent = ParentStorage()
    parent.storages = [storage]
    buf = io.BytesIO()
    iqtar.Save().save(buf, parent)
    return buf.getvalue()


def _member_mtimes(content: bytes) -> list:
    with tarfile.open(fileobj=io.BytesIO(content)) as tar:
        return [member.mtime for member in tar.getmembers()]


@pytest.mark.parametrize("date", [datetime(1960, 6, 1, 12), datetime(1900, 1, 1)])
def test_dates_before_1970_are_saved_with_a_zero_mtime(date):
    content = _save(date)
    assert _member_mtimes(content) == [0, 0]


def test_date_after_1970_keeps_its_timestamp():
    date = datetime(2026, 1, 2, 3, 4, 5)
    assert _member_mtimes(_save(date)) == [int(date.timestamp())] * 2
