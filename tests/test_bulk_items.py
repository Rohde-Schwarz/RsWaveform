"""write_many items: WaveformItem dicts, waveform instances, pairs and mappings."""

from __future__ import annotations

import contextlib
from datetime import datetime

import numpy as np
import pytest

import RsWaveform
from RsWaveform import WaveformItem, bulk, npz, wv
from RsWaveform.errors import ClockNotStoredWarning, WriteManyError
from RsWaveform.legacy.parent_storage import ParentStorage
from RsWaveform.legacy.storage import Storage

FIXED_DATE = datetime(2026, 1, 2, 3, 4, 5)


def losing_the_clock():
    """Expect the warning of a save to iqw with the clock of the items."""
    return pytest.warns(ClockNotStoredWarning, match="iqw stores no clock")


def _iq(seed: int = 3, count: int = 64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.uniform(-0.8, 0.8, count) + 1j * rng.uniform(-0.8, 0.8, count)
    return values.astype(np.complex64)


def _item(samples=None, **meta) -> WaveformItem:
    data = _iq() if samples is None else samples
    return {"data": data, "meta": {"clock": 1e6, **meta}}


def _segment(samples: np.ndarray, **meta) -> Storage:
    storage = Storage()
    storage.data = samples
    storage.meta.update({"clock": 1e6, **meta})
    return storage


def _parent(*segments: Storage) -> ParentStorage:
    parent = ParentStorage()
    parent.storages = list(segments)
    return parent


def test_waveform_item_is_exported_with_data_required_and_meta_optional():
    assert "WaveformItem" in RsWaveform.__all__
    assert RsWaveform.WaveformItem is bulk.WaveformItem
    assert bulk.WaveformItem.__required_keys__ == frozenset({"data"})
    assert bulk.WaveformItem.__optional_keys__ == frozenset({"meta"})


def test_pairs_of_path_and_item_write_each_target_in_input_order(tmp_path):
    names = ["p0.wv", "p1.npz", "p2.iqw"]
    items = [(tmp_path / name, _item(_iq(i))) for i, name in enumerate(names)]
    with losing_the_clock():
        written = RsWaveform.write_many(items, workers=3)
    assert [path.name for path in written] == names
    assert all(path.exists() for path in written)


def test_mapping_of_path_to_item_writes_each_key(tmp_path):
    mapping = {tmp_path / "m0.wv": _item(_iq(0)), tmp_path / "m1.npz": _item(_iq(1))}
    written = RsWaveform.write_many(mapping)
    assert written == [tmp_path / "m0.wv", tmp_path / "m1.npz"]
    loaded = npz.Load().load(str(tmp_path / "m1.npz")).storages[0].data
    np.testing.assert_array_equal(loaded, _iq(1))


def test_waveform_item_is_saved_as_one_segment_with_its_meta(tmp_path):
    path = tmp_path / "a.npz"
    RsWaveform.write_many([(path, _item(_iq(), clock=2e6, comment="hello"))])
    loaded = npz.Load().load(str(path))
    assert loaded.number_of_storages() == 1
    assert loaded.storages[0].meta["clock"] == 2e6
    assert loaded.storages[0].meta["comment"] == "hello"


def test_waveform_item_without_meta_gets_the_call_date(tmp_path):
    path = tmp_path / "d.npz"
    RsWaveform.write_many([(path, {"data": _iq()})], workers=1)
    loaded = npz.Load().load(str(path)).storages[0].meta
    assert isinstance(loaded["date"], datetime)


def test_waveform_item_date_overrides_the_call_date(tmp_path):
    path = tmp_path / "d.wv"
    RsWaveform.write_many([(path, _item(date=FIXED_DATE))])
    assert wv.Load().load(str(path)).storages[0].meta["date"] == FIXED_DATE


def test_waveform_instance_is_saved_as_is_with_its_own_meta(tmp_path):
    instance = RsWaveform.legacy.RsWaveform()
    instance.data[0] = _iq()
    instance.meta[0]["clock"] = 2e6
    instance.meta[0]["date"] = FIXED_DATE
    path = tmp_path / "instance.wv"
    RsWaveform.write_many([(path, instance)])
    loaded = wv.Load().load(str(path)).storages[0]
    assert loaded.meta["clock"] == 2e6
    assert loaded.meta["date"] == FIXED_DATE
    np.testing.assert_allclose(loaded.data, _iq(), atol=2**-15)


def test_waveform_instance_is_not_modified_by_the_write(tmp_path):
    instance = RsWaveform.legacy.RsWaveform()
    instance.data[0] = _iq()
    instance.meta[0]["clock"] = 1e6
    before = dict(instance.meta[0].items())
    RsWaveform.write_many([(tmp_path / "keep.npz", instance)])
    assert dict(instance.meta[0].items()) == before


def test_parent_storage_is_accepted_as_an_item(tmp_path):
    parent = _parent(_segment(_iq(), comment="parent"))
    RsWaveform.write_many([(tmp_path / "p.npz", parent)])
    loaded = npz.Load().load(str(tmp_path / "p.npz"))
    assert loaded.storages[0].meta["comment"] == "parent"


@pytest.mark.parametrize("name", ["seg.wv", "seg.npz", "seg.iq.tar"])
def test_multi_segment_instance_keeps_its_segments(tmp_path, name):
    first, second = _iq(1, 32), _iq(2, 32)
    parent = _parent(_segment(first), _segment(second))
    [path] = RsWaveform.write_many([(tmp_path / name, parent)])
    loaded = RsWaveform.read_many([path])[0]
    assert loaded.number_of_storages() == 2
    tolerance = 0 if name.endswith(".npz") else 2**-15
    np.testing.assert_allclose(loaded.storages[0].data, first, atol=tolerance)
    np.testing.assert_allclose(loaded.storages[1].data, second, atol=tolerance)


def test_instances_and_items_mix_in_one_call(tmp_path):
    instance = RsWaveform.legacy.RsWaveform()
    instance.data[0] = _iq(4)
    instance.meta[0]["clock"] = 1e6
    items: list = [
        (tmp_path / "mix0.wv", instance),
        (tmp_path / "mix1.npz", _item(_iq(5))),
        (tmp_path / "mix2.iqw", _parent(_segment(_iq(6)))),
    ]
    with losing_the_clock():
        written = RsWaveform.write_many(items, workers=2)
    assert [path.name for path in written] == ["mix0.wv", "mix1.npz", "mix2.iqw"]
    np.testing.assert_array_equal(
        npz.Load().load(str(tmp_path / "mix1.npz")).storages[0].data, _iq(5)
    )


@pytest.mark.parametrize("suffixes", [[".wv"], [".npz", ".iq.tar"]])
def test_read_many_output_writes_back_in_any_format(tmp_path, suffixes):
    originals = [_iq(i) for i in range(len(suffixes))]
    sources = [tmp_path / f"src{i}{suffix}" for i, suffix in enumerate(suffixes)]
    RsWaveform.write_many(
        [(path, _item(originals[i])) for i, path in enumerate(sources)]
    )
    parents = RsWaveform.read_many(sources)
    targets = [tmp_path / f"out{i}.npz" for i in range(len(sources))]
    RsWaveform.write_many(zip(targets, parents, strict=True))
    for index, target in enumerate(targets):
        loaded = npz.Load().load(str(target)).storages[0].data
        np.testing.assert_allclose(loaded, originals[index], atol=2**-15)


@pytest.mark.parametrize("source", [".wv", ".npz", ".iq.tar"])
@pytest.mark.parametrize("target", [".wv", ".npz", ".iq.tar", ".iqw"])
def test_round_trip_across_formats_keeps_the_samples(tmp_path, source, target):
    original = _iq(7, 48)
    [src] = RsWaveform.write_many([(tmp_path / f"s{source}", _item(original))])
    [parent] = RsWaveform.read_many([src])
    lost = losing_the_clock() if target == ".iqw" else contextlib.nullcontext()
    with lost:
        [out] = RsWaveform.write_many([(tmp_path / f"t{target}", parent)])
    [back] = RsWaveform.read_many([out])
    # only wv quantizes the samples; npz, iq.tar and iqw keep complex64 exactly
    lossy = ".wv" in (source, target)
    tolerance = 2**-15 if lossy else 0
    np.testing.assert_allclose(back.storages[0].data, original, atol=tolerance)


def test_round_trip_of_a_multi_segment_file_keeps_its_segments(tmp_path):
    parent = _parent(_segment(_iq(8, 16)), _segment(_iq(9, 16)))
    [src] = RsWaveform.write_many([(tmp_path / "multi.npz", parent)])
    [loaded] = RsWaveform.read_many([src])
    [wv_out] = RsWaveform.write_many([(tmp_path / "multi.wv", loaded)])
    [back] = RsWaveform.read_many([wv_out])
    assert back.number_of_storages() == 2


@pytest.mark.parametrize("bad", [(("p.wv",)), ("p.wv", _iq(), {"clock": 1e6})])
def test_old_tuple_forms_are_rejected_before_writing(tmp_path, bad):
    items = [(tmp_path / "ok.wv", _item())]
    bad_pair = (tmp_path / bad[0],) + tuple(bad[1:])
    items.append(bad_pair)
    with pytest.raises(ValueError, match="pair"):
        RsWaveform.write_many(items)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("keyword", ["clock", "format", "date", "comment"])
def test_common_meta_keywords_are_gone(tmp_path, keyword):
    with pytest.raises(TypeError, match=keyword):
        RsWaveform.write_many(
            [(tmp_path / "a.npz", _item())],
            **{keyword: "x"},  # ty: ignore[invalid-argument-type]
        )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        ("samples", "item"),
        (None, "item"),
        (_iq(), "WaveformItem"),
        ({"meta": {"clock": 1e6}}, "data"),
        ({"data": _iq(), "metadata": {"clock": 1e6}}, "metadata"),
        ({"data": [1.0, 2.0]}, "numpy"),
        ({"data": _iq(), "meta": ["clock"]}, "meta"),
    ],
)
def test_invalid_item_is_rejected_before_any_write(tmp_path, bad, match):
    items = [(tmp_path / "ok.npz", _item()), (tmp_path / "bad.npz", bad)]
    with pytest.raises(ValueError, match=match):
        RsWaveform.write_many(items)
    assert list(tmp_path.iterdir()) == []


def test_empty_parent_storage_is_rejected_before_any_write(tmp_path):
    with pytest.raises(ValueError, match="segment"):
        RsWaveform.write_many([(tmp_path / "e.npz", _parent())])
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("target", [3, None])
def test_target_must_be_a_path(tmp_path, target):
    with pytest.raises(ValueError, match="target"):
        RsWaveform.write_many([(target, _item())])
    assert list(tmp_path.iterdir()) == []


def test_duplicate_targets_are_detected_for_items_and_instances(tmp_path):
    instance = RsWaveform.legacy.RsWaveform()
    instance.meta[0]["clock"] = 1e6
    items: list = [
        (tmp_path / "same.npz", instance),
        (str(tmp_path / "same.npz"), _item()),
    ]
    with pytest.raises(ValueError, match="duplicate"):
        RsWaveform.write_many(items)
    assert not (tmp_path / "same.npz").exists()


def test_write_error_of_an_instance_is_collected(tmp_path):
    bad = RsWaveform.legacy.RsWaveform()
    bad.data[0] = _iq()
    bad.meta[0]["clock"] = 0.0  # the wv saver refuses a clock of zero
    items: list = [(tmp_path / "ok.npz", _item()), (tmp_path / "x.wv", bad)]
    with pytest.raises(WriteManyError) as info:
        RsWaveform.write_many(items)
    [(index, target, _)] = info.value.errors
    assert (index, target) == (1, tmp_path / "x.wv")
    assert (tmp_path / "ok.npz").exists() and not (tmp_path / "x.wv").exists()


def test_mapping_of_invalid_item_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="item"):
        RsWaveform.write_many({tmp_path / "m.npz": 42})
    assert list(tmp_path.iterdir()) == []


def test_multi_segment_iqw_instance_is_rejected_before_any_write(tmp_path):
    items: list = [
        (tmp_path / "ok.npz", _item()),
        (tmp_path / "multi.iqw", _parent(_segment(_iq(1)), _segment(_iq(2)))),
    ]
    with pytest.raises(ValueError, match="one segment"):
        RsWaveform.write_many(items)
    assert list(tmp_path.iterdir()) == []


def test_wv_alias_accepts_waveform_items(tmp_path):
    from RsWaveform.wv import write_many as wv_write_many

    path = tmp_path / "alias.dat"
    wv_write_many({path: _item()})
    assert wv.Load().load(str(path)).storages[0].meta["clock"] == 1e6
