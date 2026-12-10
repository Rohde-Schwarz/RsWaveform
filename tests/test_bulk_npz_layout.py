"""write_many and read_many of npz files that hold collections.

A model object goes through the typed ``save``, so a ``MultiSegmentWaveform`` or a
``MultiChannelWaveform`` written to npz has the members ``layout`` and ``file_meta``
and comes back as the same type. A legacy item is written by the legacy saver as plain
entries and its file has neither member. The typed ``save`` and the legacy writers are
the references: a bulk call must write the bytes they write.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import RsWaveform
from RsWaveform import WaveformItem
from RsWaveform.errors import ReadManyError
from RsWaveform.legacy import ParentStorage
from RsWaveform.model.multi import MultiChannelWaveform, MultiSegmentWaveform
from RsWaveform.model.waveform import Waveform
from RsWaveform.npz import Save as NpzSave

FIXED_DATE = datetime(2026, 3, 4, 5, 6, 7)
FILE_META: Any = {"comment": "shared by the file", "center_frequency": 2.4e9}
MEMBERS = ("layout", "file_meta")


def _file_meta() -> Any:
    return dict(FILE_META)


def _samples(count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.uniform(-0.5, 0.5, count) + 1j * rng.uniform(-0.5, 0.5, count)
    return values.astype(np.complex64)


def _part(count: int, seed: int, clock: float) -> Waveform:
    return Waveform(_samples(count, seed), clock, {"date": FIXED_DATE, "tag": seed})


def _segments() -> MultiSegmentWaveform:
    parts = [_part(8 + index, index, 1e6 * (index + 1)) for index in range(3)]
    return MultiSegmentWaveform(parts, _file_meta())


def _channels() -> MultiChannelWaveform:
    parts = [_part(8, index, 2e6) for index in range(3)]
    return MultiChannelWaveform(parts, _file_meta())


def _item() -> WaveformItem:
    return {"data": _samples(16, 9), "meta": {"clock": 1e6, "date": FIXED_DATE}}


def _members(path: Path) -> set[str]:
    with np.load(path, allow_pickle=False) as archive:
        return set(archive.files)


def _arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def _saved(waveform: Any, path: Path) -> Path:
    RsWaveform.save(waveform, path)
    return path


def _same(left: Any, right: Any) -> bool:
    return type(left) is type(right) and left == right


class TestACollectionKeepsItsTypeThroughBulkCalls:
    @pytest.mark.parametrize("make", [_segments, _channels])
    def test_auto_returns_the_same_type_with_equal_content(self, tmp_path, make):
        original = make()

        paths = RsWaveform.write_many([(tmp_path / "c.npz", original)])
        (loaded,) = RsWaveform.read_many(paths, as_type="auto")

        assert type(loaded) is type(original)
        assert loaded == original
        assert loaded.meta == FILE_META
        for got, want in zip(loaded.parts, original.parts, strict=True):
            assert np.array_equal(got.iq, want.iq)
            assert float(got.clock) == float(want.clock)
            assert got.meta == want.meta

    @pytest.mark.parametrize("make", [_segments, _channels])
    def test_none_means_the_same_as_auto(self, tmp_path, make):
        paths = RsWaveform.write_many([(tmp_path / "c.npz", make())])

        assert _same(
            RsWaveform.read_many(paths, as_type=None)[0],
            RsWaveform.read_many(paths, as_type="auto")[0],
        )

    def test_a_collection_of_one_part_keeps_its_type(self, tmp_path):
        original = MultiChannelWaveform([_part(8, 1, 3e6)], _file_meta())

        paths = RsWaveform.write_many([(tmp_path / "one.npz", original)])
        (loaded,) = RsWaveform.read_many(paths, as_type="auto")

        assert _same(loaded, original)

    @pytest.mark.parametrize(
        ("make", "layout"), [(_segments, "segments"), (_channels, "channels")]
    )
    def test_the_file_holds_the_layout_and_the_file_meta_members(
        self, tmp_path, make, layout
    ):
        (path,) = RsWaveform.write_many([(tmp_path / "c.npz", make())])

        assert set(MEMBERS) <= _members(path)
        assert str(_arrays(path)["layout"]) == layout

    def test_the_legacy_read_of_the_file_sees_every_part(self, tmp_path):
        original = _channels()
        paths = RsWaveform.write_many([(tmp_path / "c.npz", original)])

        (storage,) = RsWaveform.read_many(paths)

        assert isinstance(storage, ParentStorage)
        assert len(storage.storages) == len(original.parts)
        for stored, part in zip(storage.storages, original.parts, strict=True):
            assert np.array_equal(stored.data, part.iq)
            assert float(stored.meta["clock"]) == float(part.clock)


class TestTheBytesAreThoseOfASingleSave:
    @pytest.mark.parametrize("make", [_segments, _channels, lambda: _part(8, 2, 5e5)])
    def test_the_file_equals_the_file_of_save(self, tmp_path, make):
        waveform = make()
        (bulk,) = RsWaveform.write_many([(tmp_path / "bulk.npz", waveform)])
        single = _saved(waveform, tmp_path / "single.npz")

        assert bulk.read_bytes() == single.read_bytes()

    @pytest.mark.parametrize("make", [_segments, _channels])
    def test_every_member_equals_the_member_of_save(self, tmp_path, make):
        waveform = make()
        (bulk,) = RsWaveform.write_many([(tmp_path / "bulk.npz", waveform)])
        single = _saved(waveform, tmp_path / "single.npz")

        bulk_arrays, single_arrays = _arrays(bulk), _arrays(single)

        assert bulk_arrays.keys() == single_arrays.keys()
        for name, values in single_arrays.items():
            assert bulk_arrays[name].dtype == values.dtype
            assert bulk_arrays[name].tobytes() == values.tobytes()

    def test_workers_do_not_change_the_bytes(self, tmp_path):
        items = [(tmp_path / f"{index}.npz", _segments()) for index in range(4)]

        serial = RsWaveform.write_many(items, workers=1)
        expected = [path.read_bytes() for path in serial]
        threaded = RsWaveform.write_many(items, workers=4)

        assert [path.read_bytes() for path in threaded] == expected

    def test_a_waveform_is_written_as_plain_entries(self, tmp_path):
        waveform = _part(8, 4, 1e6)
        (path,) = RsWaveform.write_many([(tmp_path / "w.npz", waveform)])

        assert not set(MEMBERS) & _members(path)


class TestAMixedCallWritesFilesWithAndWithoutTheMembers:
    def _mixed(self, folder: Path) -> list[Path]:
        legacy_storage = RsWaveform.read_many(
            [_saved(_segments(), folder / "src.npz")]
        )[0]
        pairs: list[tuple[Path, Any]] = [
            (folder / "item.npz", _item()),
            (folder / "segments.npz", _segments()),
            (folder / "storage.npz", legacy_storage),
            (folder / "channels.npz", _channels()),
            (folder / "waveform.npz", _part(8, 3, 1e6)),
        ]
        return RsWaveform.write_many(pairs, workers=3)

    def test_legacy_items_have_no_layout_and_collections_have_it(self, tmp_path):
        item, segments, storage, channels, waveform = self._mixed(tmp_path)

        assert not set(MEMBERS) & _members(item)
        assert not set(MEMBERS) & _members(storage)
        assert not set(MEMBERS) & _members(waveform)
        assert set(MEMBERS) <= _members(segments)
        assert set(MEMBERS) <= _members(channels)

    def test_the_files_read_back_as_the_types_they_hold(self, tmp_path):
        paths = self._mixed(tmp_path)

        loaded = RsWaveform.read_many(paths, as_type="auto")

        assert [type(value) for value in loaded] == [
            Waveform,
            MultiSegmentWaveform,
            MultiSegmentWaveform,
            MultiChannelWaveform,
            Waveform,
        ]
        assert loaded[1] == _segments()
        assert loaded[3] == _channels()

    def test_a_legacy_item_file_is_what_the_legacy_saver_writes(self, tmp_path):
        paths = self._mixed(tmp_path)
        (storage,) = RsWaveform.read_many([tmp_path / "item.npz"])
        direct = tmp_path / "direct.npz"
        with open(direct, "wb") as stream:
            NpzSave().save(stream, storage)

        assert paths[0].read_bytes() == direct.read_bytes()

    def test_a_legacy_collection_stays_plain_where_save_adds_the_members(
        self, tmp_path
    ):
        """The same content, two kinds of item: only the model object gets them."""
        source = _saved(_channels(), tmp_path / "src.npz")
        (storage,) = RsWaveform.read_many([source])
        (model,) = RsWaveform.read_many([source], as_type="auto")

        plain, typed = RsWaveform.write_many(
            [(tmp_path / "plain.npz", storage), (tmp_path / "typed.npz", model)]
        )

        assert not set(MEMBERS) & _members(plain)
        assert set(MEMBERS) <= _members(typed)
        assert _arrays(plain)["count"] == _arrays(typed)["count"]


class TestAnExplicitTypeStillWinsAndIsChecked:
    def test_a_channels_file_loads_as_segments_on_request(self, tmp_path):
        original = _channels()
        paths = RsWaveform.write_many([(tmp_path / "c.npz", original)])

        (loaded,) = RsWaveform.read_many(paths, as_type=MultiSegmentWaveform)

        assert type(loaded) is MultiSegmentWaveform
        assert loaded.meta == original.meta
        assert [part.iq.tolist() for part in loaded.parts] == [
            part.iq.tolist() for part in original.parts
        ]

    def test_a_segments_file_of_equal_parts_loads_as_channels_on_request(
        self, tmp_path
    ):
        parts = [_part(8, index, 2e6) for index in range(2)]
        paths = RsWaveform.write_many(
            [(tmp_path / "s.npz", MultiSegmentWaveform(parts, _file_meta()))]
        )

        (loaded,) = RsWaveform.read_many(paths, as_type=MultiChannelWaveform)

        assert type(loaded) is MultiChannelWaveform
        assert loaded.meta == FILE_META

    @pytest.mark.parametrize("name", ["lengths", "clocks"])
    def test_channels_of_unequal_parts_fail_and_the_other_files_load(
        self, tmp_path, name
    ):
        if name == "lengths":
            parts = [_part(8, 0, 1e6), _part(9, 1, 1e6)]
        else:
            parts = [_part(8, 0, 1e6), _part(8, 1, 2e6)]
        (bad,) = RsWaveform.write_many(
            [(tmp_path / "bad.npz", MultiSegmentWaveform(parts))]
        )
        (good,) = RsWaveform.write_many([(tmp_path / "good.npz", _channels())])

        with pytest.raises(ReadManyError) as excinfo:
            RsWaveform.read_many([bad, good], as_type=MultiChannelWaveform)

        assert [index for index, _, _ in excinfo.value.errors] == [0]
        assert isinstance(excinfo.value.errors[0][2], ValueError)
        assert excinfo.value.results[0] is None
        assert type(excinfo.value.results[1]) is MultiChannelWaveform

    def test_a_waveform_type_for_a_collection_of_several_parts_fails(self, tmp_path):
        paths = RsWaveform.write_many([(tmp_path / "s.npz", _segments())])

        with pytest.raises(ReadManyError) as excinfo:
            RsWaveform.read_many(paths, as_type=Waveform)

        assert len(excinfo.value.errors) == 1

    def test_a_waveform_type_for_a_collection_of_one_part_merges_the_file_meta(
        self, tmp_path
    ):
        original = MultiSegmentWaveform([_part(8, 1, 3e6)], _file_meta())
        paths = RsWaveform.write_many([(tmp_path / "one.npz", original)])

        (loaded,) = RsWaveform.read_many(paths, as_type=Waveform)

        assert type(loaded) is Waveform
        assert loaded.meta["comment"] == FILE_META["comment"]
        assert float(loaded.clock) == 3e6


class TestLegacyItemsAreUnchanged:
    def test_a_legacy_item_gives_the_bytes_of_the_legacy_saver(self, tmp_path):
        (path,) = RsWaveform.write_many([(tmp_path / "item.npz", _item())])
        (storage,) = RsWaveform.read_many([path])
        direct = tmp_path / "direct.npz"
        with open(direct, "wb") as stream:
            NpzSave().save(stream, storage)

        assert path.read_bytes() == direct.read_bytes()
        assert not set(MEMBERS) & _members(path)

    def test_the_legacy_read_of_a_legacy_file_is_unchanged(self, tmp_path):
        (path,) = RsWaveform.write_many([(tmp_path / "item.npz", _item())])

        (storage,) = RsWaveform.read_many([path])

        assert type(storage) is ParentStorage
        assert np.array_equal(storage.storages[0].data, _item()["data"])
        assert float(storage.storages[0].meta["clock"]) == 1e6
