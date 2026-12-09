"""The builders that wrap and unwrap legacy storages without the model rules."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from RsWaveform import _legacy_raw
from RsWaveform._legacy_raw import (
    new_parent_storage,
    new_storage,
    unchecked_samples,
    unchecked_segments,
    unchecked_waveform,
)
from RsWaveform.legacy import Meta, ParentStorage, Storage
from RsWaveform.legacy.meta.defaults import DefaultClock
from RsWaveform.model.multi import MultiSegmentWaveform
from RsWaveform.model.waveform import Waveform
from RsWaveform.npz import _model as npz_model


def _storage(data, **meta) -> Storage:
    return new_storage(data, Meta(no_defaults=True, **meta))


def test_the_module_exports_only_the_builders():
    assert _legacy_raw.__all__ == [
        "new_parent_storage",
        "new_storage",
        "unchecked_samples",
        "unchecked_segments",
        "unchecked_waveform",
    ]


# --- new_storage ----------------------------------------------------------------------


def test_new_storage_holds_the_given_array_and_meta_themselves():
    data = np.arange(3, dtype=np.complex64)
    meta = Meta(no_defaults=True, clock=1e6)
    storage = new_storage(data, meta)
    assert isinstance(storage, Storage)
    assert storage.data is data
    assert storage.meta is meta


def test_new_storage_has_the_attributes_of_a_new_legacy_storage():
    storage = new_storage(np.zeros(2, dtype=np.complex64), Meta())
    assert sorted(vars(storage)) == sorted(vars(Storage()))
    assert storage.samples == 2


# --- new_parent_storage ---------------------------------------------------------------


def test_new_parent_storage_holds_the_given_list_and_filename():
    storages = [_storage(np.zeros(1, dtype=np.complex64))]
    parent = new_parent_storage(storages, "a.npz")
    assert isinstance(parent, ParentStorage)
    assert parent.storages is storages
    assert parent.filename == "a.npz"
    assert parent.number_of_storages() == 1


def test_new_parent_storage_has_the_attributes_of_a_new_legacy_parent_storage():
    assert sorted(vars(new_parent_storage([], ""))) == sorted(vars(ParentStorage()))


def test_new_parent_storage_takes_the_timestamp_of_the_call():
    before = datetime.now()
    parent = new_parent_storage([], "")
    assert before <= parent.timestamp <= datetime.now()


# --- unchecked_samples ----------------------------------------------------------------


def test_unchecked_samples_holds_the_data_itself_and_nothing_else():
    data = np.arange(4, dtype=np.float64)
    waveform = unchecked_samples(data)
    assert isinstance(waveform, Waveform)
    assert waveform.iq is data  # not converted, although a Waveform needs complex
    assert waveform.meta == {}
    assert waveform.clock == 1e9
    assert isinstance(waveform.clock, DefaultClock)


def test_unchecked_samples_accepts_a_list_and_a_two_dimensional_array():
    listed = unchecked_samples([1, 2])  # ty: ignore[invalid-argument-type]
    assert listed.iq == [1, 2]
    assert unchecked_samples(np.zeros((2, 2))).iq.shape == (2, 2)


# --- unchecked_waveform ---------------------------------------------------------------


def test_unchecked_waveform_is_a_waveform_that_holds_the_array_itself():
    data = np.arange(4, dtype=np.complex64)
    waveform = unchecked_waveform(_storage(data, clock=2e6, comment="x"))
    assert isinstance(waveform, Waveform)
    assert waveform.iq is data
    assert waveform.clock == 2e6
    assert waveform.meta == {"clock": 2e6, "comment": "x"}


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(np.arange(4.0), id="real"),
        pytest.param([1 + 1j, 2 + 2j], id="list"),
        pytest.param(np.ones((2, 3), dtype=np.complex64), id="two-dimensional"),
    ],
)
def test_unchecked_waveform_keeps_data_that_the_model_would_refuse(data):
    with pytest.raises((TypeError, ValueError)):
        Waveform(data, 1e6)
    assert unchecked_waveform(_storage(data, clock=1e6)).iq is data


@pytest.mark.parametrize("clock", [None, 0, -5.0, "fast", True, float("nan")])
def test_unchecked_waveform_keeps_a_clock_that_the_model_would_refuse(clock):
    with pytest.raises(ValueError):
        Waveform(np.zeros(1, dtype=np.complex64), clock)
    waveform = unchecked_waveform(
        _storage(np.zeros(1, dtype=np.complex64), clock=clock)
    )
    assert waveform.clock is clock
    assert waveform.meta["clock"] is clock


def test_unchecked_waveform_without_a_clock_key_has_the_default_clock_and_no_key():
    waveform = unchecked_waveform(_storage(np.zeros(1, dtype=np.complex64)))
    assert isinstance(waveform.clock, DefaultClock)
    assert waveform.clock == 1e9
    assert "clock" not in waveform.meta


def test_unchecked_waveform_meta_is_a_copy_with_the_same_values():
    marker = {"1": [[0, 1]]}
    storage = _storage(np.zeros(1, dtype=np.complex64), marker=marker)
    waveform = unchecked_waveform(storage)
    waveform.meta["extra"] = 1
    assert "extra" not in storage.meta
    assert waveform.meta["marker"] is marker


def test_unchecked_waveform_does_not_rename_a_key():
    meta = {"level_offs": "1,2", "scalingfactor": 3.0, "marker_mode_1": 1}
    waveform = unchecked_waveform(_storage(np.zeros(1, dtype=np.complex64), **meta))
    assert waveform.meta == meta


# --- unchecked_segments ---------------------------------------------------------------


def test_unchecked_segments_has_one_part_per_storage_in_order():
    first = _storage(np.zeros(1, dtype=np.complex64), clock=1e6)
    second = _storage(np.zeros(2, dtype=np.complex64), clock=2e6)
    segments = unchecked_segments([first, second])
    assert isinstance(segments, MultiSegmentWaveform)
    assert [part.clock for part in segments.parts] == [1e6, 2e6]
    assert segments.meta == {}


def test_unchecked_segments_split_returns_the_parts_themselves():
    segments = unchecked_segments(
        [_storage(np.zeros(1, dtype=np.complex64), clock=None)]
    )
    assert segments.split() == list(segments.parts)
    assert segments.split()[0] is segments.parts[0]


def test_unchecked_segments_may_hold_no_part():
    assert unchecked_segments([]).split() == []


def test_unchecked_segments_are_accepted_by_the_npz_adapter():
    npz_model.ADAPTER.check_accepts(unchecked_segments([]))
