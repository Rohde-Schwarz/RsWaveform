"""Saving without a chosen clock writes the 1 GHz default and warns once per save."""

from __future__ import annotations

import io
import tarfile
import warnings
from datetime import datetime

import numpy as np
import pytest

from RsWaveform import WaveformItem, bulk, iqtar, wv
from RsWaveform.errors import WriteManyError
from RsWaveform.legacy import RsWaveform
from RsWaveform.legacy.parent_storage import ParentStorage
from RsWaveform.legacy.storage import Storage

DEFAULT_CLOCK_MESSAGE = "no clock set; writing the default 1 GHz clock"
FIXED_DATE = datetime(2026, 1, 2, 3, 4, 5)


def _samples() -> np.ndarray:
    return np.array([0.1 + 0.2j, -0.3j], dtype=np.complex64)


def _segment(clock=None) -> Storage:
    """One segment; without ``clock`` it keeps the meta default of a new Storage."""
    storage = Storage()
    storage.data = _samples()
    storage.meta["date"] = FIXED_DATE
    if clock is not None:
        storage.meta["clock"] = clock
    return storage


def _parent(*segments: Storage) -> ParentStorage:
    parent = ParentStorage()
    parent.storages = list(segments)
    return parent


def _instance() -> RsWaveform:
    instance = RsWaveform()
    instance.data[0] = _samples()
    return instance


def _default_clock_warnings(caught: list) -> int:
    return sum(
        1
        for record in caught
        if issubclass(record.category, UserWarning)
        and str(record.message) == DEFAULT_CLOCK_MESSAGE
    )


def _record(save_call) -> list:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        save_call()
    return caught


def _tar_member(content: bytes, suffix: str) -> bytes:
    with tarfile.open(fileobj=io.BytesIO(content)) as tar:
        for member in tar.getmembers():
            if member.name.endswith(suffix):
                extracted = tar.extractfile(member)
                assert extracted is not None
                return extracted.read()
    raise AssertionError(f"no member ending with {suffix}")


def test_wv_save_writes_the_one_gigahertz_default_and_warns_once():
    buf = io.BytesIO()
    caught = _record(lambda: wv.Save().save(buf, _parent(_segment())))
    assert b"{CLOCK:1000000000.0}" in buf.getvalue()
    assert _default_clock_warnings(caught) == 1


def test_instance_without_a_clock_saves_with_the_default_and_one_warning():
    buf = io.BytesIO()
    caught = _record(lambda: _instance().save(buf))
    assert b"{CLOCK:1000000000.0}" in buf.getvalue()
    assert _default_clock_warnings(caught) == 1


def test_wv_multi_segment_save_warns_once_for_all_default_segments():
    buf = io.BytesIO()
    parent = _parent(_segment(), _segment())
    caught = _record(lambda: wv.Save().save(buf, parent))
    assert b"{MWV_SEGMENT_CLOCK:1000000000.0,1000000000.0}" in buf.getvalue()
    assert _default_clock_warnings(caught) == 1


def test_wv_mixed_segments_warn_once_when_one_clock_is_the_default():
    buf = io.BytesIO()
    parent = _parent(_segment(clock=1e6), _segment())
    caught = _record(lambda: wv.Save().save(buf, parent))
    assert b"{MWV_SEGMENT_CLOCK:1000000.0,1000000000.0}" in buf.getvalue()
    assert _default_clock_warnings(caught) == 1


def test_wv_explicit_invalid_clock_still_raises_next_to_a_default_segment():
    buf = io.BytesIO()
    parent = _parent(_segment(), _segment(clock="1e6}x"))
    with pytest.raises(ValueError, match="Clock"):
        wv.Save().save(buf, parent)
    assert buf.getvalue() == b""


def test_iqtar_save_writes_the_default_and_warns_once():
    buf = io.BytesIO()
    caught = _record(lambda: iqtar.Save().save(buf, _parent(_segment())))
    xml = _tar_member(buf.getvalue(), ".xml")
    assert b'<Clock unit="Hz">1000000000.0</Clock>' in xml
    assert _default_clock_warnings(caught) == 1


def test_explicit_clock_saves_without_any_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wv.Save().save(io.BytesIO(), _parent(_segment(clock=1e6)))
        iqtar.Save().save(io.BytesIO(), _parent(_segment(clock=1e6)))
        instance = _instance()
        instance.meta[0]["clock"] = 1e9
        instance.save(io.BytesIO())


def test_loaded_file_clock_is_explicit_and_saves_without_a_warning(tmp_path):
    path = tmp_path / "default.wv"
    _record(lambda: _instance().save(str(path)))
    loaded = RsWaveform(load=wv.Load, file=str(path))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded.save(str(tmp_path / "again.wv"))
    assert loaded.meta[0]["clock"] == 1e9


def test_write_many_items_without_a_clock_write_the_default_per_file(tmp_path):
    wv_path = tmp_path / "a.wv"
    iq_path = tmp_path / "b.iq.tar"
    item: WaveformItem = {"data": _samples(), "meta": {}}
    caught = _record(lambda: bulk.write_many([(wv_path, item), (iq_path, item)]))
    assert wv_path.exists() and iq_path.exists()
    assert b"{CLOCK:1000000000.0}" in wv_path.read_bytes()
    assert _default_clock_warnings(caught) == 2


def test_write_many_instances_without_a_clock_warn_for_wv_and_iqtar(tmp_path):
    items: list = [
        (tmp_path / "a.wv", _instance()),
        (tmp_path / "b.iq.tar", _instance()),
    ]
    caught = _record(lambda: bulk.write_many(items))
    assert _default_clock_warnings(caught) == 2


def test_write_many_explicit_invalid_clock_is_collected_and_not_written(tmp_path):
    path = tmp_path / "bad.wv"
    item: WaveformItem = {"data": _samples(), "meta": {"clock": "1e6}x"}}
    with pytest.raises(WriteManyError):
        bulk.write_many([(path, item)])
    assert not path.exists()
