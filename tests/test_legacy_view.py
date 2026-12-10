"""Behavior of the legacy view builder.

The contract: ``legacy_view`` wraps model parts in the legacy ``ParentStorage`` and
``Storage`` objects without copying samples. Each part becomes one ``Storage`` whose
``data`` is the part's array and whose ``meta`` is a new legacy ``Meta`` built through
the typed-meta mapping. The file metadata of a collection is merged into every part, as
``split()`` does, with the part's own keys winning, and the clock of the part is always
the clock of the storage.
"""

import gc
import re
import tracemalloc
from datetime import datetime
from typing import Any

import numpy as np
import pytest

from RsWaveform import _legacy_view
from RsWaveform._legacy_view import legacy_view
from RsWaveform.legacy import Meta, ParentStorage, Storage
from RsWaveform.legacy.meta.defaults import DefaultClock
from RsWaveform.model.multi import MultiChannelWaveform, MultiSegmentWaveform
from RsWaveform.model.waveform import Waveform


def _iq(count: int = 4, offset: int = 0) -> np.ndarray:
    return (np.arange(count, dtype=np.complex64) + offset).astype(np.complex64)


def _part(count: int = 4, clock: Any = 1e6, offset: int = 0, meta=None) -> Waveform:
    return Waveform(_iq(count, offset), clock, {} if meta is None else meta)


# --------------------------------------------------------------------------- #
# One waveform
# --------------------------------------------------------------------------- #


def test_waveform_gives_a_parent_storage_with_one_storage():
    view = legacy_view(_part())

    assert type(view) is ParentStorage
    assert view.number_of_storages() == 1
    assert type(view.storages[0]) is Storage


def test_waveform_samples_are_the_same_array_without_a_copy():
    waveform = _part()

    storage = legacy_view(waveform).storages[0]

    assert storage.data is waveform.iq
    assert np.shares_memory(storage.data, waveform.iq)
    assert storage.samples == 4


def test_a_change_of_the_samples_is_visible_on_both_sides():
    waveform = _part()
    storage = legacy_view(waveform).storages[0]

    storage.data[0] = 42 + 1j
    waveform.iq[1] = 7 - 1j

    assert waveform.iq[0] == 42 + 1j
    assert storage.data[1] == 7 - 1j


def test_a_slice_of_a_larger_array_keeps_sharing_its_memory():
    base = _iq(16)
    waveform = Waveform(base[4:12], 1e6)

    storage = legacy_view(waveform).storages[0]

    assert np.shares_memory(storage.data, base)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128, np.clongdouble])
def test_the_dtype_of_the_samples_is_kept(dtype):
    waveform = Waveform(np.ones(3, dtype=dtype), 1e6)

    storage = legacy_view(waveform).storages[0]

    assert storage.data.dtype == dtype
    assert np.shares_memory(storage.data, waveform.iq)


def test_empty_samples_give_an_empty_storage():
    waveform = Waveform(np.zeros(0, dtype=np.complex64), 1e6)

    storage = legacy_view(waveform).storages[0]

    assert storage.samples == 0
    assert storage.data is waveform.iq


def test_a_waveform_subclass_is_accepted():
    class Tagged(Waveform):
        pass

    waveform = Tagged(_iq(), 1e6)

    assert legacy_view(waveform).storages[0].data is waveform.iq


# --------------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------------- #


def test_meta_is_a_legacy_meta_with_the_clock_and_no_default_keys():
    meta = legacy_view(_part(clock=2.5e6)).storages[0].meta

    assert type(meta) is Meta
    assert dict(meta.items()) == {"clock": 2.5e6}


def test_the_clock_object_is_kept_so_the_default_clock_still_warns_the_savers():
    clock = DefaultClock(1e9)

    meta = legacy_view(_part(clock=clock)).storages[0].meta

    assert meta["clock"] is clock


def test_the_clock_of_the_part_wins_over_a_clock_key_in_its_meta():
    waveform = _part(clock=3e6, meta={"clock": 1e3, "comment": "kept"})

    meta = legacy_view(waveform).storages[0].meta

    assert meta["clock"] == 3e6
    assert meta["comment"] == "kept"


def test_keys_pass_through_and_values_are_shared_not_copied():
    marker = {"marker 1": [[0, 1]]}
    unknown = {"tag": [1, 2]}
    waveform = _part(meta={"comment": "c", "marker": marker, "unknown_tags": unknown})

    meta = legacy_view(waveform).storages[0].meta

    assert meta["comment"] == "c"
    assert meta["marker"] is marker
    assert meta["unknown_tags"] is unknown


def test_the_meta_is_a_new_object_and_the_model_meta_is_left_unchanged():
    model_meta: dict[str, Any] = {"comment": "c"}
    waveform = _part(meta=model_meta)

    meta = legacy_view(waveform).storages[0].meta
    meta["comment"] = "changed in the view"
    meta["extra"] = 1

    assert model_meta == {"comment": "c"}
    assert waveform.meta is model_meta


def test_wv_keys_are_mapped_to_the_legacy_spelling():
    waveform = _part(
        meta={"rms": 0.5, "peak": 1.0, "marker_mode": {1: "RESTART", "2": "PULSE"}}
    )

    meta = legacy_view(waveform).storages[0].meta

    assert meta["rms"] == 0.5
    assert meta["peak"] == 1.0
    assert meta["marker_mode_1"] == "RESTART"
    assert meta["marker_mode_2"] == "PULSE"
    assert "marker_mode" not in meta


def test_full_scale_volts_is_mapped_to_scalingfactor():
    meta = legacy_view(_part(meta={"full_scale_volts": 0.25})).storages[0].meta

    assert meta["scalingfactor"] == 0.25
    assert "full_scale_volts" not in meta


def test_a_conflict_in_the_meta_mapping_raises_value_error():
    waveform = _part(meta={"rms": 0.5, "level_offs": (0.6, 1.0)})

    with pytest.raises(ValueError, match="rms"):
        legacy_view(waveform)


# --------------------------------------------------------------------------- #
# Collections
# --------------------------------------------------------------------------- #


def test_segments_give_one_storage_each_in_order_with_their_own_clock_and_length():
    first = _part(count=3, clock=1e6, offset=0)
    second = _part(count=5, clock=2e6, offset=10)
    multi = MultiSegmentWaveform([first, second])

    view = legacy_view(multi)

    assert view.number_of_storages() == 2
    assert [storage.samples for storage in view.storages] == [3, 5]
    assert [storage.meta["clock"] for storage in view.storages] == [1e6, 2e6]
    assert view.storages[0].data is first.iq
    assert view.storages[1].data is second.iq


def test_channels_give_one_storage_each_in_order_sharing_their_memory():
    channels = [_part(offset=0), _part(offset=100), _part(offset=200)]
    multi = MultiChannelWaveform(channels)

    view = legacy_view(multi)

    assert view.number_of_storages() == 3
    for storage, channel in zip(view.storages, channels, strict=True):
        assert np.shares_memory(storage.data, channel.iq)
        assert storage.meta["clock"] == 1e6


def test_file_meta_is_merged_into_every_storage_and_the_part_keys_win():
    multi = MultiChannelWaveform(
        [
            _part(meta={"comment": "channel 0"}),
            _part(meta={"center_frequency": 2e9}),
        ],
        {"comment": "file", "center_frequency": 1e9, "full_scale_volts": 0.5},
    )

    first, second = (storage.meta for storage in legacy_view(multi).storages)

    assert first["comment"] == "channel 0"
    assert first["center_frequency"] == 1e9
    assert second["comment"] == "file"
    assert second["center_frequency"] == 2e9
    assert first["scalingfactor"] == second["scalingfactor"] == 0.5


def test_each_storage_gets_its_own_meta_object():
    multi = MultiSegmentWaveform([_part(), _part()], {"comment": "file"})

    first, second = (storage.meta for storage in legacy_view(multi).storages)
    first["comment"] = "changed"

    assert first is not second
    assert second["comment"] == "file"
    assert multi.meta == {"comment": "file"}


def test_the_collection_and_its_parts_are_left_unchanged():
    parts = [_part(meta={"comment": "a"}), _part(meta={"comment": "b"})]
    multi = MultiSegmentWaveform(parts, {"copyright": "file"})

    legacy_view(multi)

    assert multi.parts == tuple(parts)
    assert all(a is b for a, b in zip(multi.parts, parts, strict=True))
    assert multi.meta == {"copyright": "file"}
    assert [part.meta for part in parts] == [{"comment": "a"}, {"comment": "b"}]


# --------------------------------------------------------------------------- #
# Parent storage and arguments
# --------------------------------------------------------------------------- #


def test_the_file_name_defaults_to_empty_and_can_be_set():
    assert legacy_view(_part()).filename == ""
    assert legacy_view(_part(), filename="a.wv").filename == "a.wv"


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(None, id="none"),
        pytest.param(_iq(), id="array"),
        pytest.param([_part()], id="list-of-waveforms"),
        pytest.param({"iq": _iq(), "clock": 1e6}, id="dict"),
    ],
)
def test_other_types_raise_type_error_naming_the_type(source):
    with pytest.raises(TypeError, match=re.escape(type(source).__name__)):
        legacy_view(source)


# --------------------------------------------------------------------------- #
# Placement
# --------------------------------------------------------------------------- #


def test_the_module_exports_only_the_builder():
    assert _legacy_view.__all__ == ["legacy_view"]


# --------------------------------------------------------------------------- #
# Spelling: the part wins even when the two sides spell a key differently
# --------------------------------------------------------------------------- #


def _segments(file_meta, part_meta):
    return MultiSegmentWaveform([_part(meta=part_meta)], file_meta)


@pytest.mark.parametrize(
    ("file_meta", "part_meta"),
    [
        pytest.param(
            {"full_scale_volts": 0.5},
            {"scalingfactor": 0.2},
            id="file-typed-part-legacy",
        ),
        pytest.param(
            {"scalingfactor": 0.5},
            {"full_scale_volts": 0.2},
            id="file-legacy-part-typed",
        ),
    ],
)
def test_the_part_wins_when_the_scale_is_spelled_differently(file_meta, part_meta):
    meta = legacy_view(_segments(file_meta, part_meta)).storages[0].meta

    assert meta["scalingfactor"] == 0.2
    assert "full_scale_volts" not in meta


@pytest.mark.parametrize(
    ("file_meta", "part_meta"),
    [
        pytest.param(
            {"marker_mode": {1: "FILE"}}, {"marker_mode_1": "PART"}, id="part-legacy"
        ),
        pytest.param(
            {"marker_mode_1": "FILE"}, {"marker_mode": {1: "PART"}}, id="file-legacy"
        ),
        pytest.param(
            {"marker_mode": {"1": "FILE"}},
            {"marker_mode": {1: "PART"}},
            id="both-typed-different-key-types",
        ),
    ],
)
def test_the_part_wins_when_a_marker_mode_is_spelled_differently(file_meta, part_meta):
    meta = legacy_view(_segments(file_meta, part_meta)).storages[0].meta

    assert meta["marker_mode_1"] == "PART"
    assert "marker_mode" not in meta


def test_marker_modes_of_the_file_and_the_part_merge_per_marker_number():
    file_meta = {"marker_mode": {1: "FILE", 2: "FILE"}}
    part_meta = {"marker_mode": {1: "PART"}}

    meta = legacy_view(_segments(file_meta, part_meta)).storages[0].meta

    assert meta["marker_mode_1"] == "PART"
    assert meta["marker_mode_2"] == "FILE"


@pytest.mark.parametrize(
    ("file_meta", "part_meta", "expected"),
    [
        pytest.param(
            {"rms": 0.5}, {"level_offs": (0.6, 1.0)}, (0.6, 1.0), id="part-level-offs"
        ),
        pytest.param(
            {"level_offs": (0.5, 0.9)}, {"rms": 0.6}, (0.6, 0.9), id="file-level-offs"
        ),
        pytest.param(
            {"rms": 0.5, "peak": 0.9},
            {"level_offs": (0.6, 1.0)},
            (0.6, 1.0),
            id="file-rms-and-peak",
        ),
    ],
)
def test_the_part_wins_when_the_level_is_spelled_differently(
    file_meta, part_meta, expected
):
    meta = legacy_view(_segments(file_meta, part_meta)).storages[0].meta

    assert (meta["rms"], meta["peak"]) == expected
    assert "level_offs" not in meta


def test_a_conflict_inside_the_file_meta_raises_value_error():
    multi = _segments({"rms": 0.5, "level_offs": (0.6, 1.0)}, {})

    with pytest.raises(ValueError, match="rms"):
        legacy_view(multi)


# --------------------------------------------------------------------------- #
# Sharing of file metadata values and no placeholder allocations
# --------------------------------------------------------------------------- #


def test_file_meta_values_are_shared_with_the_model_not_copied():
    file_tags = {"tag": [1, 2]}
    file_marker = {"marker 1": [[0, 1]]}
    multi = MultiChannelWaveform(
        [_part(), _part()], {"unknown_tags": file_tags, "marker": file_marker}
    )

    first, second = (storage.meta for storage in legacy_view(multi).storages)

    assert first["unknown_tags"] is file_tags
    assert second["unknown_tags"] is file_tags
    assert first["marker"] is file_marker
    assert second["marker"] is file_marker


def test_the_storages_have_the_same_attributes_as_new_legacy_objects():
    view = legacy_view(_part())
    parent_vars, storage_vars = vars(view), vars(view.storages[0])
    new_parent_vars, new_storage_vars = vars(ParentStorage()), vars(Storage())

    assert parent_vars.keys() == new_parent_vars.keys()
    assert storage_vars.keys() == new_storage_vars.keys()
    for key, value in new_parent_vars.items():
        assert type(parent_vars[key]) is type(value)
    for key, value in new_storage_vars.items():
        assert type(storage_vars[key]) is type(value)
    # the defaults of a new legacy object that the view must keep
    assert view.filename == ParentStorage().filename == ""
    assert view.number_of_storages() == 1
    assert view.timestamp <= datetime.now()


# --------------------------------------------------------------------------- #
# Memory: the view allocates no copy of the samples and no placeholder arrays
# --------------------------------------------------------------------------- #


def _peak_bytes(build) -> int:
    """Return the peak of newly traced memory while ``build()`` runs.

    Only the difference to the traced memory before the call counts, so the helper
    also works when ``tracemalloc`` is already running, for example with
    ``python -X tracemalloc``. It stops ``tracemalloc`` only if it started it.
    """
    build()  # warm up lazy imports and caches
    gc.collect()
    started_here = not tracemalloc.is_tracing()
    if started_here:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        result = build()
        peak = tracemalloc.get_traced_memory()[1] - before
        del result
    finally:
        if started_here:
            tracemalloc.stop()
    return peak


def test_a_view_over_a_large_part_allocates_no_copy_of_the_samples():
    waveform = Waveform(np.ones(4_000_000, dtype=np.complex64), 1e6)  # 32 MB

    peak = _peak_bytes(lambda: legacy_view(waveform))

    assert peak < 1_000_000


def test_a_view_over_a_small_part_stays_below_one_default_placeholder_array():
    # A new legacy Storage holds 1024 complex128 samples (16 KiB) that a view must
    # not allocate, not even for a moment. The objects of the view itself need a
    # few KiB, so the limit sits between the two.
    waveform = Waveform(_iq(8), 1e6, {"comment": "c", "marker_mode": {1: "A"}})

    peak = _peak_bytes(lambda: legacy_view(waveform))

    assert peak < 16 * 1024
