"""Spec-derived behavior tests of ``legacy_view``, written without the implementation.

Sources: the public docstring of ``legacy_view``, the PR description, the legacy
``Storage``/``ParentStorage``/``Meta`` classes and the model types. Only public
behavior is asserted: no private attributes, no ``__new__`` construction, no spies.
"""

import copy
import subprocess
import sys
from datetime import datetime
from typing import Any

import numpy as np
import pytest

from RsWaveform._legacy_view import legacy_view
from RsWaveform.legacy import Meta, ParentStorage, Storage
from RsWaveform.legacy.meta.defaults import DefaultClock
from RsWaveform.model.meta_mapping import meta_to_legacy
from RsWaveform.model.multi import MultiChannelWaveform, MultiSegmentWaveform
from RsWaveform.model.waveform import Waveform


def _iq(n=4, offset=0):
    return (np.arange(n) + offset).astype(np.complex64)


def _wf(meta=None, clock=1e6, n=4, offset=0):
    return Waveform(_iq(n, offset), clock, {} if meta is None else meta)


def _meta_of(file_meta, part_meta):
    return (
        legacy_view(MultiSegmentWaveform([_wf(part_meta)], file_meta)).storages[0].meta
    )


# ---- zero copy ------------------------------------------------------------------


def test_every_part_of_every_collection_shares_memory_with_the_model():
    for cls in (MultiSegmentWaveform, MultiChannelWaveform):
        parts = [_wf(offset=i) for i in range(3)]
        view = legacy_view(cls(parts))
        for storage, part in zip(view.storages, parts, strict=True):
            assert np.shares_memory(storage.data, part.iq)
            part.iq[0] = 99 + 9j
            assert storage.data[0] == 99 + 9j


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: _iq(20)[::2], id="strided"),
        pytest.param(lambda: np.asfortranarray(_iq(6)), id="fortran-1d"),
        pytest.param(lambda: np.arange(8).astype(np.complex128)[::-1], id="reversed"),
    ],
)
def test_non_contiguous_arrays_are_not_copied(make):
    iq = make()
    storage = legacy_view(Waveform(iq, 1e6)).storages[0]
    assert np.shares_memory(storage.data, iq)
    assert storage.data.strides == iq.strides
    assert storage.data.dtype == iq.dtype


def test_a_read_only_array_stays_read_only_and_is_not_made_writable_by_a_copy():
    iq = _iq()
    iq.flags.writeable = False
    storage = legacy_view(Waveform(iq, 1e6)).storages[0]
    assert np.shares_memory(storage.data, iq)
    assert not storage.data.flags.writeable


def test_the_same_array_in_two_parts_is_shared_by_both_storages():
    iq = _iq()
    view = legacy_view(MultiSegmentWaveform([Waveform(iq, 1e6), Waveform(iq, 2e6)]))
    view.storages[0].data[0] = 5
    assert view.storages[1].data[0] == 5
    assert iq[0] == 5


def test_the_data_is_not_modified_by_building_the_view():
    iq = _iq(5)
    before = iq.copy()
    legacy_view(Waveform(iq, 1e6, {"rms": 0.1}))
    assert iq.dtype == before.dtype and np.array_equal(iq, before)


# ---- ParentStorage ----------------------------------------------------------------


def test_storages_is_a_list_and_samples_matches_the_part_length():
    view = legacy_view(MultiSegmentWaveform([_wf(n=3), _wf(n=7)]))
    assert isinstance(view.storages, list)
    assert [s.samples for s in view.storages] == [3, 7]
    assert all(isinstance(s, Storage) for s in view.storages)


def test_filename_is_keyword_only():
    with pytest.raises(TypeError):
        legacy_view(_wf(), "a.wv")  # type: ignore[misc]  # ty: ignore[too-many-positional-arguments]


def test_filename_in_the_file_meta_does_not_set_the_parent_filename():
    multi = MultiSegmentWaveform([_wf()], {"filename": "x.wv"})
    view = legacy_view(multi)
    assert view.filename == ""
    assert view.storages[0].meta["filename"] == "x.wv"


def test_the_timestamp_is_the_time_of_the_call():
    before = datetime.now()
    view = legacy_view(_wf())
    after = datetime.now()
    assert before <= view.timestamp <= after


def test_the_view_behaves_like_a_legacy_parent_storage():
    view = legacy_view(_wf(), filename="a.wv")
    extra = Storage()
    view.add_storage(extra)
    assert view.number_of_storages() == 2
    assert view.storages[1] is extra
    view.filename = "b.wv"
    assert view.filename == "b.wv"
    view.storages = [extra]
    assert view.number_of_storages() == 1


def test_two_calls_give_independent_views_over_the_same_samples():
    waveform = _wf(meta={"comment": "c"})
    first, second = legacy_view(waveform), legacy_view(waveform)
    assert first is not second
    assert first.storages[0] is not second.storages[0]
    assert first.storages[0].meta is not second.storages[0].meta
    first.storages[0].meta["comment"] = "changed"
    assert second.storages[0].meta["comment"] == "c"
    assert first.storages[0].data is second.storages[0].data


def test_the_view_storage_serializes_like_a_new_legacy_storage():
    pytest.importorskip("msgpack")
    pytest.importorskip("msgpack_numpy")
    storage = legacy_view(_wf(meta={"comment": "c"})).storages[0]
    try:
        reference = Storage(no_defaults=True).serialize()
    except Exception:  # pragma: no cover - legacy storage itself cannot serialize
        pytest.skip("legacy Storage does not serialize in this environment")
    assert reference
    restored = Storage(storage.serialize())
    assert np.array_equal(restored.data, storage.data)
    assert restored.samples == storage.samples


# ---- Meta contents ----------------------------------------------------------------


def test_an_empty_part_meta_gives_only_the_clock_not_any_default_key():
    meta = legacy_view(_wf(clock=5e5)).storages[0].meta
    assert type(meta) is Meta
    assert set(meta.keys()) == {"clock"}
    assert meta.clock == 5e5


def test_meta_properties_of_the_legacy_class_read_the_mapped_values():
    meta = (
        legacy_view(_wf(meta={"rms": -1.5, "peak": 0.5, "comment": "c"}))
        .storages[0]
        .meta
    )
    assert (meta.rms, meta.peak, meta.comment) == (-1.5, 0.5, "c")


@pytest.mark.parametrize(
    "clock", [10, np.float32(2e6), np.float64(3e6), DefaultClock(1e9)]
)
def test_the_clock_object_and_its_type_are_kept(clock):
    meta = legacy_view(_wf(clock=clock)).storages[0].meta
    assert meta["clock"] is clock


def test_the_part_clock_wins_over_a_clock_in_the_file_meta():
    multi = MultiSegmentWaveform([_wf(clock=2e6)], {"clock": 1e3})
    assert legacy_view(multi).storages[0].meta["clock"] == 2e6


def test_the_part_clock_wins_in_a_channel_collection_with_a_file_clock():
    multi = MultiChannelWaveform([_wf(clock=2e6), _wf(clock=2e6)], {"clock": 9.0})
    assert [s.meta["clock"] for s in legacy_view(multi).storages] == [2e6, 2e6]


def test_unknown_keys_and_array_values_pass_through_by_identity():
    control = np.arange(3)
    stamp = datetime(2020, 1, 2)
    meta = _meta_of(
        {"vendor_key": [1]}, {"control_list": control, "date": stamp, "other": object}
    )
    assert meta["vendor_key"] == [1]
    assert meta["control_list"] is control
    assert meta["date"] is stamp
    assert meta["other"] is object


def test_a_stale_samples_key_is_not_recomputed():
    assert legacy_view(_wf(meta={"samples": 123})).storages[0].meta["samples"] == 123


def test_an_iqtar_style_file_meta_maps_to_the_legacy_keys():
    multi = MultiChannelWaveform(
        [_wf(), _wf()], {"full_scale_volts": 0.75, "center_frequency": 1e9, "name": "n"}
    )
    for storage in legacy_view(multi).storages:
        assert storage.meta["scalingfactor"] == 0.75
        assert storage.meta["center_frequency"] == 1e9
        assert "full_scale_volts" not in storage.meta


def test_the_level_entry_forms_map_to_rms_and_peak():
    for entry in [(0.5, 1.0), [0.5, 1.0], np.array([0.5, 1.0]), "0.5,1.0", b"0.5,1.0"]:
        meta = legacy_view(_wf(meta={"level_offs": entry})).storages[0].meta
        assert (meta["rms"], meta["peak"]) == (0.5, 1.0)
        assert "level_offs" not in meta


def test_the_level_offs_alias_with_a_space_maps_to_rms_and_peak():
    meta = legacy_view(_wf(meta={"level offs": (0.5, 1.0)})).storages[0].meta
    assert (meta["rms"], meta["peak"]) == (0.5, 1.0)


def test_all_four_marker_modes_are_unfolded():
    modes = {1: "A", 2: "B", 3: "C", 4: "D"}
    meta = legacy_view(_wf(meta={"marker_mode": modes})).storages[0].meta
    assert [meta[f"marker_mode_{n}"] for n in (1, 2, 3, 4)] == list("ABCD")


def test_the_view_meta_equals_the_mapping_of_the_split_part():
    file_meta: Any = {
        "comment": "file",
        "full_scale_volts": 0.5,
        "marker_mode": {1: "F"},
    }
    part_meta: Any = {"comment": "part", "rms": 0.1, "peak": 0.2}
    multi = MultiSegmentWaveform([_wf(part_meta)], file_meta)
    split_meta = multi.split()[0].meta
    # No spelling collision here, so the view equals the mapped split result.
    expected = dict(meta_to_legacy(split_meta).items())
    expected["clock"] = 1e6
    assert dict(legacy_view(multi).storages[0].meta.items()) == expected


# ---- precedence -------------------------------------------------------------------


def test_a_part_key_with_value_none_still_wins_over_the_file_value():
    meta = _meta_of({"rms": 0.5, "peak": 0.9}, {"rms": None})
    assert meta["rms"] is None
    assert meta["peak"] == 0.9


def test_the_part_comment_wins_even_if_empty():
    assert _meta_of({"comment": "file"}, {"comment": ""})["comment"] == ""


def test_the_file_values_fill_the_keys_the_part_does_not_have():
    meta = _meta_of({"comment": "file", "copyright": "c"}, {"comment": "part"})
    assert meta["comment"] == "part"
    assert meta["copyright"] == "c"


def test_marker_mode_numbers_merge_across_the_two_spellings():
    meta = _meta_of(
        {"marker_mode": {1: "F1", 2: "F2"}},
        {"marker_mode_2": "P2", "marker_mode_3": "P3"},
    )
    assert [meta.get(f"marker_mode_{n}") for n in (1, 2, 3)] == ["F1", "P2", "P3"]


def test_a_part_with_an_empty_marker_mode_dict_keeps_the_file_modes():
    meta = _meta_of({"marker_mode": {1: "F1"}}, {"marker_mode": {}})
    assert meta["marker_mode_1"] == "F1"


def test_the_part_level_none_entry_does_not_invent_values_for_the_file():
    meta = _meta_of({"rms": 0.5, "peak": 0.9}, {"level_offs": None})
    assert (meta["rms"], meta["peak"]) == (None, None)


def test_a_clock_in_both_metas_never_changes_the_storage_clock():
    clock = DefaultClock(1e9)
    multi = MultiSegmentWaveform(
        [_wf(clock=clock, meta={"clock": 7.0})], {"clock": 8.0}
    )
    assert legacy_view(multi).storages[0].meta["clock"] is clock


# ---- model objects untouched --------------------------------------------------------


def test_building_the_view_does_not_rewrite_the_model_meta_in_place():
    part_meta: Any = {
        "level_offs": (0.5, 1.0),
        "marker_mode": {1: "A"},
        "full_scale_volts": 2.0,
    }
    file_meta: Any = {
        "level offs": "0.1,0.2",
        "marker_mode_2": "B",
        "scalingfactor": 3.0,
    }
    part_before, file_before = copy.deepcopy(part_meta), copy.deepcopy(file_meta)
    multi = MultiSegmentWaveform([Waveform(_iq(), 1e6, part_meta)], file_meta)

    legacy_view(multi)

    assert part_meta == part_before
    assert file_meta == file_before
    assert multi.parts_[0].meta is part_meta
    assert multi.meta is file_meta
    assert len(multi.parts_) == 1


def test_editing_keys_of_the_view_meta_never_reaches_the_model():
    part_meta: Any = {"comment": "c"}
    file_meta: Any = {"copyright": "f"}
    multi = MultiChannelWaveform([Waveform(_iq(), 1e6, part_meta), _wf()], file_meta)
    meta = legacy_view(multi).storages[0].meta

    meta["comment"] = "x"
    meta["new"] = 1
    del meta["copyright"]
    meta.update(clock=1.0)

    assert part_meta == {"comment": "c"}
    assert file_meta == {"copyright": "f"}
    assert multi.parts_[0].clock == 1e6


def test_a_mutable_value_is_shared_so_an_in_place_edit_reaches_the_model():
    marker = {"marker 1": [[0, 1]]}
    waveform = _wf(meta={"marker": marker})
    legacy_view(waveform).storages[0].meta["marker"]["marker 2"] = [[2, 3]]
    assert "marker 2" in waveform.meta["marker"]


# ---- errors -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "meta",
    [
        pytest.param({"scalingfactor": 1.0, "full_scale_volts": 2.0}, id="scale-alias"),
        pytest.param({"rms": 0.1, "level_offs": (0.2, 0.3)}, id="rms-conflict"),
        pytest.param(
            {"marker_mode": {1: "A"}, "marker_mode_1": "B"}, id="marker-conflict"
        ),
        pytest.param({"marker_mode": {5: "A"}}, id="marker-out-of-range"),
        pytest.param({"level_offs": (1.0,)}, id="level-wrong-length"),
        pytest.param({"level_offs": "abc,def"}, id="level-not-numbers"),
    ],
)
def test_an_invalid_part_meta_raises_value_error(meta):
    with pytest.raises(ValueError):
        legacy_view(_wf(meta=meta))


def test_an_invalid_meta_of_a_later_part_also_raises_value_error():
    multi = MultiSegmentWaveform([_wf(), _wf({"marker_mode": {9: "A"}})])
    with pytest.raises(ValueError):
        legacy_view(multi)


def test_an_invalid_file_meta_raises_value_error_even_if_every_part_overrides_it():
    multi = MultiSegmentWaveform(
        [_wf({"rms": 1.0, "peak": 1.0})], {"level_offs": (1.0,)}
    )
    with pytest.raises(ValueError):
        legacy_view(multi)


def test_a_failed_call_leaves_the_model_untouched():
    part_meta: Any = {"marker_mode": {1: "A"}, "marker_mode_1": "B"}
    waveform = Waveform(_iq(), 1e6, part_meta)
    with pytest.raises(ValueError):
        legacy_view(waveform)
    assert part_meta == {"marker_mode": {1: "A"}, "marker_mode_1": "B"}


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(ParentStorage(), id="parent-storage"),
        pytest.param(Storage(), id="storage"),
        pytest.param((_wf(),), id="tuple"),
        pytest.param("a.wv", id="str"),
        pytest.param(1, id="int"),
    ],
)
def test_foreign_sources_raise_type_error_and_name_their_type(source):
    with pytest.raises(TypeError, match=type(source).__name__):
        legacy_view(source)  # type: ignore[arg-type]


def test_collection_subclasses_are_accepted():
    class Segs(MultiSegmentWaveform):
        pass

    class Chans(MultiChannelWaveform):
        pass

    assert legacy_view(Segs([_wf()])).number_of_storages() == 1
    assert legacy_view(Chans([_wf(), _wf()])).number_of_storages() == 2


# ---- legacy classes untouched ---------------------------------------------------


def test_legacy_storage_defaults_are_unchanged_after_building_views():
    legacy_view(_wf(meta={"rms": 1.0}))
    storage = Storage()
    assert storage.data.shape == (1024,)
    assert storage.data.dtype == np.complex128
    assert storage.meta["clock"] == 1e9
    assert type(storage.meta["clock"]) is DefaultClock
    assert Storage(no_defaults=True).meta.keys() == Meta(no_defaults=True).keys()
    parent = ParentStorage(2)
    assert parent.number_of_storages() == 2 and parent.filename == ""
    with pytest.raises(ValueError):
        ParentStorage(0)


def test_the_module_does_not_import_the_view_on_package_import():
    code = "import sys, RsWaveform; print('RsWaveform._legacy_view' in sys.modules)"
    out = subprocess.run(  # noqa: S603 - fixed arguments, test interpreter
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"
