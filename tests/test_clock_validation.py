"""The clock is a mandatory finite number above zero for wv and iq.tar saves."""

from __future__ import annotations

import io

import numpy as np
import pytest

from RsWaveform import RsWaveform, iqtar, wv
from RsWaveform.parent_storage import ParentStorage
from RsWaveform.storage import Storage

_DEFAULT = object()


def _samples() -> np.ndarray:
    return np.array([0.1 + 0.2j, -0.3j], dtype=np.complex64)


def _parent(clock=_DEFAULT) -> ParentStorage:
    """One segment; without ``clock`` it keeps the meta default of a new Storage."""
    storage = Storage()
    storage.data = _samples()
    if clock is not _DEFAULT:
        storage.meta["clock"] = clock
    parent = ParentStorage()
    parent.storages = [storage]
    return parent


def _parent_without_clock_key() -> ParentStorage:
    parent = _parent()
    del parent.storages[0].meta["clock"]
    return parent


@pytest.mark.parametrize(
    "clock",
    [
        "1e6",
        "1e6}x",
        "1e6\nX",
        float("nan"),
        float("inf"),
        float("-inf"),
        0,
        0.0,
        -1.0,
        True,
        None,
    ],
)
def test_wv_save_rejects_clock_that_is_not_a_finite_positive_number(clock):
    with pytest.raises(ValueError, match="[Cc]lock"):
        wv.Save().save(io.BytesIO(), _parent(clock))


def test_wv_save_accepts_numpy_and_integer_clocks():
    for clock in (np.float32(2e6), np.float64(1e6), 1000000):
        buf = io.BytesIO()
        wv.Save().save(buf, _parent(clock))
        assert b"{CLOCK:" in buf.getvalue()


def test_wv_save_refuses_the_default_clock_without_writing():
    buf = io.BytesIO()
    with pytest.raises(ValueError, match="Clock"):
        wv.Save().save(buf, _parent())
    assert buf.getvalue() == b""


def test_wv_save_refuses_a_missing_clock_key_without_writing():
    buf = io.BytesIO()
    with pytest.raises(ValueError, match="Clock"):
        wv.Save().save(buf, _parent_without_clock_key())
    assert buf.getvalue() == b""


def test_wv_multi_segment_save_refuses_a_segment_without_clock():
    parent = ParentStorage()
    good, missing = Storage(), Storage()
    good.data = _samples()
    missing.data = _samples()
    good.meta["clock"] = 1e6
    del missing.meta["clock"]
    parent.storages = [good, missing]
    buf = io.BytesIO()
    with pytest.raises(ValueError, match="Clock"):
        wv.Save().save(buf, parent)
    assert buf.getvalue() == b""


def test_new_objects_still_carry_the_one_gigahertz_default_for_reading():
    assert RsWaveform().meta[0].clock == 1e9


def test_instance_with_only_the_default_clock_is_refused_by_the_wv_saver():
    instance = RsWaveform()
    instance.data[0] = _samples()
    with pytest.raises(ValueError, match="Clock"):
        instance.save(io.BytesIO())


def test_instance_with_an_explicit_one_gigahertz_clock_is_saved():
    instance = RsWaveform()
    instance.data[0] = _samples()
    instance.meta[0]["clock"] = 1e9
    buf = io.BytesIO()
    instance.save(buf)
    assert b"{CLOCK:1000000000.0}" in buf.getvalue()


def test_iqtar_save_refuses_the_default_clock_without_writing():
    buf = io.BytesIO()
    with pytest.raises(ValueError, match="Clock"):
        iqtar.Save().save(buf, _parent())
    assert buf.getvalue() == b""


def test_iqtar_save_refuses_a_missing_clock_key_without_writing():
    buf = io.BytesIO()
    with pytest.raises(ValueError, match="Clock"):
        iqtar.Save().save(buf, _parent_without_clock_key())
    assert buf.getvalue() == b""


@pytest.mark.parametrize("clock", ["1e6}x", float("nan"), 0.0, -2.0])
def test_iqtar_save_rejects_clock_that_is_not_a_finite_positive_number(clock):
    with pytest.raises(ValueError, match="[Cc]lock"):
        iqtar.Save().save(io.BytesIO(), _parent(clock))
