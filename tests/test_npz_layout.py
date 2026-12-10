"""The npz file says what a collection is: its ``layout`` and its ``file_meta``.

An npz file holds one entry per part. A collection is saved with two more optional
members: ``layout`` (``segments`` or ``channels``) and ``file_meta`` (the metadata of
the whole file). A file without them loads as before. The legacy ``Save`` writes
neither, and readers that do not know them ignore them.
"""

from __future__ import annotations

import io
import json
import warnings
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import RsWaveform
from RsWaveform.legacy import ParentStorage, Storage
from RsWaveform.legacy.meta import Meta
from RsWaveform.legacy.meta.defaults import DefaultClock
from RsWaveform.model.multi import MultiChannelWaveform, MultiSegmentWaveform
from RsWaveform.model.waveform import Waveform
from RsWaveform.npz import Load as LegacyLoad
from RsWaveform.npz import Save as LegacySave
from RsWaveform.npz import _model as npz_model
from RsWaveform.npz import meta_json

FIXED_DATE = datetime(2026, 3, 4, 5, 6, 7)
FILE_META: Any = {"copyright": "r&s", "comment": "whole file", "run": 7}


def _samples(count: int = 8, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.uniform(-0.5, 0.5, count) + 1j * rng.uniform(-0.5, 0.5, count)
    return values.astype(np.complex64)


def _channels(file_meta: Any = None) -> MultiChannelWaveform:
    return MultiChannelWaveform.join(
        [
            Waveform(_samples(8, 1), 1e6, {"name": "left", "date": FIXED_DATE}),
            Waveform(_samples(8, 2), 1e6, {"name": "right"}),
        ],
        FILE_META if file_meta is None else file_meta,
    )


def _segments(file_meta: Any = None) -> MultiSegmentWaveform:
    return MultiSegmentWaveform.join(
        [
            Waveform(_samples(8, 1), 1e6, {"name": "first", "date": FIXED_DATE}),
            Waveform(_samples(5, 2), 2e6, {"name": "second"}),
        ],
        FILE_META if file_meta is None else file_meta,
    )


def _save(waveform: Any, tmp_path: Path, name: str = "x.npz") -> Path:
    path = tmp_path / name
    RsWaveform.save(waveform, path)
    return path


def _member_names(source: Path | bytes) -> list[str]:
    handle = io.BytesIO(source) if isinstance(source, bytes) else source
    with zipfile.ZipFile(handle) as archive:
        return [info.filename.removesuffix(".npy") for info in archive.infolist()]


def _members(source: Path | bytes) -> dict[str, np.ndarray]:
    handle = io.BytesIO(source) if isinstance(source, bytes) else source
    with np.load(handle) as content:
        return {name: content[name] for name in content.files}


def _hand_made(path: Path, entries: list[Waveform], **extra: Any) -> Path:
    """Write a file member by member, the way a writer without ``layout`` did."""
    arrays: dict[str, Any] = {
        "format": np.array("rswaveform-npz-3"),
        "count": np.array(len(entries)),
    }
    for index, part in enumerate(entries):
        arrays[f"iq_{index}"] = part.iq
        meta = {**part.meta, "clock": part.clock}
        arrays[f"meta_{index}"] = np.array(meta_json.dumps(meta))
    arrays.update(extra)
    np.savez_compressed(path, **arrays)
    return path


def _legacy_parent(*entries: tuple[np.ndarray, dict[str, Any]]) -> ParentStorage:
    parent = ParentStorage()
    storages = []
    for iq, meta in entries:
        storage = Storage()
        storage.data = iq
        storage.meta = Meta(no_defaults=True, **meta)
        storages.append(storage)
    parent.storages = storages
    return parent


class TestWriter:
    def test_a_waveform_is_written_as_plain_entries(self, tmp_path):
        path = _save(Waveform(_samples(), 1e6, {"name": "a"}), tmp_path)

        assert _member_names(path) == ["format", "count", "iq_0", "meta_0"]

    @pytest.mark.parametrize(
        ("waveform", "layout"),
        [(_segments(), "segments"), (_channels(), "channels")],
        ids=["segments", "channels"],
    )
    def test_a_collection_is_written_with_its_layout(self, tmp_path, waveform, layout):
        members = _members(_save(waveform, tmp_path))

        assert str(members["layout"]) == layout
        assert members["layout"].shape == ()
        assert members["layout"].dtype.kind == "U"

    @pytest.mark.parametrize("make", [_segments, _channels], ids=["seg", "chan"])
    def test_the_file_metadata_is_one_member_and_not_repeated_in_the_entries(
        self, tmp_path, make
    ):
        members = _members(_save(make(), tmp_path))

        assert meta_json.loads(str(members["file_meta"])) == FILE_META
        for index in range(2):
            stored = meta_json.loads(str(members[f"meta_{index}"]))
            assert not set(FILE_META) & set(stored)
            assert {"name", "clock"} <= set(stored)

    def test_the_file_metadata_uses_the_encoding_of_the_entry_metadata(self, tmp_path):
        rich = {
            "when": FIXED_DATE,
            "pair": (1, 2),
            "raw": b"\x00\x01",
            "z": 1 + 2j,
            "array": np.arange(3, dtype=np.int16),
        }
        members = _members(_save(_segments(rich), tmp_path))

        assert str(members["file_meta"]) == meta_json.dumps(rich)
        assert isinstance(json.loads(str(members["file_meta"])), dict)

    def test_a_collection_without_file_metadata_writes_an_empty_member(self, tmp_path):
        members = _members(_save(_channels({}), tmp_path))

        assert meta_json.loads(str(members["file_meta"])) == {}
        assert str(members["layout"]) == "channels"

    def test_a_collection_with_one_part_is_written_with_its_layout(self, tmp_path):
        one = MultiChannelWaveform.join([Waveform(_samples(), 1e6)], {"k": 1})

        members = _members(_save(one, tmp_path))

        assert str(members["layout"]) == "channels"
        assert int(members["count"]) == 1

    def test_a_subclass_is_written_as_its_base_layout(self, tmp_path):
        class Channels(MultiChannelWaveform):
            pass

        class Segments(MultiSegmentWaveform):
            pass

        part = Waveform(_samples(), 1e6)

        assert str(_members(_save(Channels.join([part]), tmp_path))["layout"]) == (
            "channels"
        )
        assert str(
            _members(_save(Segments.join([part]), tmp_path, "s.npz"))["layout"]
        ) == ("segments")

    def test_the_members_follow_the_other_header_members(self, tmp_path):
        names = _member_names(_save(_channels(), tmp_path))

        assert names[:4] == ["format", "count", "layout", "file_meta"]
        assert names[4:] == ["iq_0", "meta_0", "iq_1", "meta_1"]

    def test_the_split_layout_of_a_real_dtype_also_gets_the_members(self, tmp_path):
        path = tmp_path / "split.npz"
        RsWaveform.save(_channels(), path, dtype=np.float32)

        members = _members(path)

        assert str(members["format"]) == "rswaveform-npz-2"
        assert str(members["layout"]) == "channels"
        assert {"i_0", "q_0", "i_1", "q_1"} <= set(members)
        loaded = RsWaveform.load(path)
        assert type(loaded) is MultiChannelWaveform
        assert loaded.meta == FILE_META

    def test_the_suppressing_flag_gives_the_files_of_earlier_versions(self):
        buffer = io.BytesIO()
        npz_model.encode(buffer, _segments(), _without_layout=True)

        names = _member_names(buffer.getvalue())

        assert "layout" not in names
        assert "file_meta" not in names
        members = _members(buffer.getvalue())
        for index in range(2):
            stored = meta_json.loads(str(members[f"meta_{index}"]))
            assert set(FILE_META) <= set(stored)

    def test_the_flag_does_not_change_a_waveform(self):
        waveform = Waveform(_samples(), 1e6, {"a": 1})
        plain, flagged = io.BytesIO(), io.BytesIO()
        npz_model.encode(plain, waveform)
        npz_model.encode(flagged, waveform, _without_layout=True)

        assert plain.getvalue() == flagged.getvalue()

    def test_the_public_save_does_not_take_the_flag(self, tmp_path):
        with pytest.raises(TypeError, match="_without_layout"):
            RsWaveform.save(_segments(), tmp_path / "x.npz", _without_layout=True)
        assert not (tmp_path / "x.npz").exists()

    def test_a_file_metadata_value_that_cannot_be_stored_writes_nothing(self, tmp_path):
        bad = _segments({"x": object()})
        path = tmp_path / "bad.npz"

        with pytest.raises(TypeError):
            RsWaveform.save(bad, path)
        assert not path.exists()

    def test_saving_does_not_change_the_collection(self, tmp_path):
        collection = _segments()
        before = (dict(collection.meta), [dict(part.meta) for part in collection])

        _save(collection, tmp_path)

        assert (dict(collection.meta), [dict(part.meta) for part in collection]) == (
            before
        )


class TestLegacyWriterIsUnchanged:
    def test_the_legacy_saver_writes_no_new_member(self, tmp_path):
        parent = _legacy_parent(
            (_samples(8, 1), {"clock": 1e6, "comment": "a"}),
            (_samples(5, 2), {"clock": 2e6}),
        )
        path = tmp_path / "legacy.npz"
        LegacySave().save(path, parent)

        assert _member_names(path) == [
            "format",
            "count",
            "iq_0",
            "meta_0",
            "iq_1",
            "meta_1",
        ]

    def test_the_legacy_saver_matches_the_members_of_an_earlier_writer(self, tmp_path):
        first, second = _samples(8, 1), _samples(5, 2)
        parent = _legacy_parent(
            (first, {"comment": "a", "clock": 1e6}), (second, {"clock": 2e6})
        )
        legacy = tmp_path / "legacy.npz"
        LegacySave().save(legacy, parent)
        expected = _hand_made(
            tmp_path / "expected.npz",
            [
                Waveform(first, 1e6, {"comment": "a"}),
                Waveform(second, 2e6),
            ],
        )

        assert _members(legacy).keys() == _members(expected).keys()
        for name, value in _members(legacy).items():
            np.testing.assert_array_equal(value, _members(expected)[name])

    def test_the_legacy_saver_of_a_view_of_a_collection_writes_the_merged_meta(
        self, tmp_path
    ):
        parent = _legacy_parent(
            (_samples(8, 1), {"clock": 1e6, **FILE_META, "name": "left"}),
            (_samples(8, 2), {"clock": 1e6, **FILE_META, "name": "right"}),
        )
        path = tmp_path / "legacy.npz"
        LegacySave().save(path, parent)

        loaded = RsWaveform.load(path)

        assert type(loaded) is MultiSegmentWaveform
        assert loaded.meta == {}
        assert loaded.parts[0].meta == {**FILE_META, "name": "left"}

    def test_the_legacy_saver_matches_the_suppressed_adapter_for_a_collection(
        self, tmp_path
    ):
        collection = _segments()
        adapter, legacy = io.BytesIO(), io.BytesIO()
        npz_model.encode(adapter, collection, _without_layout=True)
        saver = LegacySave()
        saver.save(
            legacy,
            _legacy_parent(
                (
                    collection.parts[0].iq,
                    {**FILE_META, "name": "first", "date": FIXED_DATE, "clock": 1e6},
                ),
                (collection.parts[1].iq, {**FILE_META, "name": "second", "clock": 2e6}),
            ),
        )

        assert _members(adapter.getvalue()).keys() == _members(legacy.getvalue()).keys()
        for name, value in _members(adapter.getvalue()).items():
            np.testing.assert_array_equal(value, _members(legacy.getvalue())[name])


class TestRoundTrip:
    @pytest.mark.parametrize("make", [_segments, _channels], ids=["seg", "chan"])
    def test_a_collection_comes_back_as_itself_without_as_type(self, tmp_path, make):
        original = make()

        loaded = RsWaveform.load(_save(original, tmp_path))

        assert type(loaded) is type(original)
        assert loaded == original
        assert loaded.meta == FILE_META
        assert loaded.parts[0].meta == original.parts[0].meta

    @pytest.mark.parametrize("make", [_segments, _channels], ids=["seg", "chan"])
    def test_a_collection_comes_back_through_its_classmethod(self, tmp_path, make):
        original = make()
        path = _save(original, tmp_path)

        assert type(original).load(path) == original

    @pytest.mark.parametrize("collection", [MultiSegmentWaveform, MultiChannelWaveform])
    def test_a_collection_of_one_part_comes_back_as_a_collection(
        self, tmp_path, collection
    ):
        original = collection.join(
            [Waveform(_samples(), 1e6, {"name": "only"})], {"copyright": "c"}
        )

        loaded = RsWaveform.load(_save(original, tmp_path))

        assert type(loaded) is collection
        assert len(loaded.parts) == 1
        assert loaded == original
        assert loaded.meta == {"copyright": "c"}
        assert loaded.parts[0].meta == {"name": "only"}

    def test_a_waveform_still_comes_back_as_a_waveform(self, tmp_path):
        original = Waveform(_samples(), 1e6, {"name": "a", "run": 3})

        loaded = RsWaveform.load(_save(original, tmp_path))

        assert type(loaded) is Waveform
        assert loaded == original

    def test_all_three_types_round_trip_through_a_stream(self):
        for original in (
            Waveform(_samples(), 1e6, {"name": "a"}),
            _segments(),
            _channels(),
        ):
            buffer = io.BytesIO()
            RsWaveform.save(original, buffer, format="npz")
            buffer.seek(0)

            loaded = RsWaveform.load(buffer, format="npz")

            assert type(loaded) is type(original)
            assert loaded == original

    def test_all_three_types_round_trip_through_the_adapter(self):
        for original in (
            Waveform(_samples(), 1e6, {"name": "a"}),
            _segments(),
            _channels(),
        ):
            buffer = io.BytesIO()
            npz_model.encode(buffer, original)
            buffer.seek(0)

            loaded = npz_model.decode(buffer)

            assert type(loaded) is type(original)
            assert loaded == original

    def test_a_collection_with_empty_file_metadata_comes_back_equal(self, tmp_path):
        original = _channels({})

        loaded = RsWaveform.load(_save(original, tmp_path))

        assert loaded == original
        assert loaded.meta == {}

    def test_rich_file_metadata_comes_back_with_its_types(self, tmp_path):
        rich = {"when": FIXED_DATE, "pair": (1, 2), "z": 1 + 2j, "raw": b"\x01"}

        loaded = RsWaveform.load(_save(_segments(rich), tmp_path))

        assert loaded.meta == rich
        assert type(loaded.meta["pair"]) is tuple

    def test_the_clocks_and_lengths_of_segments_come_back(self, tmp_path):
        loaded = RsWaveform.load(_save(_segments(), tmp_path))

        assert [float(part.clock) for part in loaded.parts] == [1e6, 2e6]
        assert [len(part.iq) for part in loaded.parts] == [8, 5]

    def test_a_window_applies_to_every_part_of_a_collection(self, tmp_path):
        path = _save(_channels(), tmp_path)

        loaded = RsWaveform.load(path, offset=2, count=3)

        assert type(loaded) is MultiChannelWaveform
        assert loaded.meta == FILE_META
        assert [len(part.iq) for part in loaded.parts] == [3, 3]
        np.testing.assert_array_equal(loaded.parts[0].iq, _samples(8, 1)[2:5])

    def test_dtype_applies_and_the_layout_stays(self, tmp_path):
        path = _save(_channels(), tmp_path)

        loaded = RsWaveform.load(path, dtype=np.complex128)

        assert type(loaded) is MultiChannelWaveform
        assert loaded.parts[0].iq.dtype == np.complex128

    def test_a_second_save_of_a_loaded_collection_gives_the_same_members(
        self, tmp_path
    ):
        first = _save(_channels(), tmp_path, "a.npz")
        again = _save(RsWaveform.load(first), tmp_path, "b.npz")

        assert _members(first).keys() == _members(again).keys()
        for name, value in _members(first).items():
            np.testing.assert_array_equal(value, _members(again)[name])


class TestReaderChoosesTheType:
    def test_an_explicit_type_wins_over_channels(self, tmp_path):
        path = _save(_channels(), tmp_path)

        loaded = MultiSegmentWaveform.load(path)

        assert type(loaded) is MultiSegmentWaveform
        assert loaded.meta == FILE_META
        assert loaded.parts == _channels().parts

    def test_an_explicit_type_wins_over_segments_when_the_parts_fit(self, tmp_path):
        equal = MultiSegmentWaveform.join(
            [Waveform(_samples(8, 1), 1e6), Waveform(_samples(8, 2), 1e6)], FILE_META
        )
        path = _save(equal, tmp_path)

        loaded = MultiChannelWaveform.load(path)

        assert type(loaded) is MultiChannelWaveform
        assert loaded.meta == FILE_META
        assert loaded.parts == equal.parts

    def test_channels_of_another_length_are_refused(self, tmp_path):
        path = _save(_segments(), tmp_path)

        with pytest.raises(ValueError, match="samples"):
            MultiChannelWaveform.load(path)

    def test_channels_of_another_clock_are_refused(self, tmp_path):
        other_clock = MultiSegmentWaveform.join(
            [Waveform(_samples(8, 1), 1e6), Waveform(_samples(8, 2), 2e6)]
        )
        path = _save(other_clock, tmp_path)

        with pytest.raises(ValueError, match="clock"):
            MultiChannelWaveform.load(path)

    def test_a_file_with_channels_in_its_layout_but_unequal_parts_is_refused(
        self, tmp_path
    ):
        path = _hand_made(
            tmp_path / "bad.npz",
            [Waveform(_samples(8, 1), 1e6), Waveform(_samples(5, 2), 1e6)],
            layout=np.array("channels"),
        )

        with pytest.raises(ValueError, match="samples"):
            RsWaveform.load(path)

    def test_a_subclass_gets_an_instance_of_itself(self, tmp_path):
        class Mine(MultiChannelWaveform):
            pass

        loaded = Mine.load(_save(_channels(), tmp_path))

        assert type(loaded) is Mine
        assert loaded.meta == FILE_META

    def test_a_waveform_type_reads_a_collection_of_one_part_and_merges_the_metadata(
        self, tmp_path
    ):
        one = MultiSegmentWaveform.join(
            [Waveform(_samples(), 1e6, {"name": "only", "run": 99})],
            {"copyright": "c", "run": 1},
        )
        path = _save(one, tmp_path)

        for loaded in (Waveform.load(path), npz_model.decode(path, as_type=Waveform)):
            assert type(loaded) is Waveform
            assert loaded.meta == {"copyright": "c", "run": 99, "name": "only"}

    def test_a_waveform_subclass_reads_a_collection_of_one_part(self, tmp_path):
        class Mine(Waveform):
            pass

        one = MultiChannelWaveform.join([Waveform(_samples(), 1e6, {"n": 1})], {"f": 2})

        loaded = Mine.load(_save(one, tmp_path))

        assert type(loaded) is Mine
        assert loaded.meta == {"f": 2, "n": 1}

    def test_a_waveform_type_refuses_a_collection_of_several_parts(self, tmp_path):
        path = _save(_channels(), tmp_path)

        with pytest.raises(RsWaveform.errors.RsWaveformError, match="channels"):
            Waveform.load(path)
        with pytest.raises(ValueError, match="holds 2 entries"):
            npz_model.decode(path, as_type=Waveform)

    def test_a_waveform_without_file_metadata_keeps_its_meta_object(self, tmp_path):
        one = MultiSegmentWaveform.join([Waveform(_samples(), 1e6, {"n": 1})], {})

        loaded = npz_model.decode(_save(one, tmp_path), as_type=Waveform)

        assert loaded.meta == {"n": 1}


class TestFilesWithoutLayout:
    def test_one_entry_loads_as_a_waveform(self, tmp_path):
        path = _hand_made(tmp_path / "a.npz", [Waveform(_samples(), 1e6, {"n": 1})])

        loaded = RsWaveform.load(path)

        assert type(loaded) is Waveform
        assert loaded.meta == {"n": 1}

    def test_several_entries_load_as_segments_with_empty_file_metadata(self, tmp_path):
        path = _hand_made(
            tmp_path / "a.npz",
            [Waveform(_samples(8, 1), 1e6, {"n": 1}), Waveform(_samples(8, 2), 1e6)],
        )

        loaded = RsWaveform.load(path)

        assert type(loaded) is MultiSegmentWaveform
        assert loaded.meta == {}
        assert loaded.parts[0].meta == {"n": 1}

    def test_a_collection_type_keeps_all_metadata_on_the_part(self, tmp_path):
        path = _hand_made(tmp_path / "a.npz", [Waveform(_samples(), 1e6, {"n": 1})])

        loaded = MultiChannelWaveform.load(path)

        assert loaded.meta == {}
        assert loaded.parts[0].meta == {"n": 1}

    def test_a_file_metadata_member_without_a_layout_is_ignored(self, tmp_path):
        path = _hand_made(
            tmp_path / "a.npz",
            [Waveform(_samples(), 1e6, {"n": 1})],
            file_meta=np.array(meta_json.dumps({"f": 1})),
        )

        loaded = RsWaveform.load(path)

        assert type(loaded) is Waveform
        assert loaded.meta == {"n": 1}
        assert MultiSegmentWaveform.load(path).meta == {}

    def test_a_layout_without_file_metadata_gives_empty_file_metadata(self, tmp_path):
        path = _hand_made(
            tmp_path / "a.npz",
            [Waveform(_samples(8, 1), 1e6, {"n": 1}), Waveform(_samples(8, 2), 1e6)],
            layout=np.array("channels"),
        )

        loaded = RsWaveform.load(path)

        assert type(loaded) is MultiChannelWaveform
        assert loaded.meta == {}
        assert loaded.parts[0].meta == {"n": 1}

    def test_the_files_of_the_legacy_saver_load_as_before(self, tmp_path):
        path = tmp_path / "legacy.npz"
        LegacySave().save(
            path,
            _legacy_parent(
                (_samples(8, 1), {"clock": 1e6, "n": 1}),
                (_samples(8, 2), {"clock": 1e6, "n": 2}),
            ),
        )

        loaded = RsWaveform.load(path)

        assert type(loaded) is MultiSegmentWaveform
        assert loaded.meta == {}
        assert [part.meta for part in loaded.parts] == [{"n": 1}, {"n": 2}]


class TestUnknownLayout:
    def test_an_unknown_value_warns_and_reads_the_file_without_a_layout(self, tmp_path):
        path = _hand_made(
            tmp_path / "a.npz",
            [Waveform(_samples(8, 1), 1e6), Waveform(_samples(8, 2), 1e6)],
            layout=np.array("tracks"),
            file_meta=np.array(meta_json.dumps({"f": 1})),
        )

        with pytest.warns(UserWarning, match="unknown layout 'tracks'"):
            loaded = RsWaveform.load(path)

        assert type(loaded) is MultiSegmentWaveform
        assert loaded.meta == {}

    def test_an_unknown_value_with_one_entry_gives_a_waveform(self, tmp_path):
        path = _hand_made(
            tmp_path / "a.npz",
            [Waveform(_samples(), 1e6, {"n": 1})],
            layout=np.array("tracks"),
        )

        with pytest.warns(UserWarning, match="unknown layout"):
            loaded = RsWaveform.load(path)

        assert type(loaded) is Waveform
        assert loaded.meta == {"n": 1}

    def test_the_letter_case_must_match(self, tmp_path):
        path = _hand_made(
            tmp_path / "a.npz",
            [Waveform(_samples(8, 1), 1e6), Waveform(_samples(8, 2), 1e6)],
            layout=np.array("Channels"),
        )

        with pytest.warns(UserWarning, match="unknown layout 'Channels'"):
            assert type(RsWaveform.load(path)) is MultiSegmentWaveform

    def test_an_explicit_type_still_wins_and_the_warning_is_given(self, tmp_path):
        path = _hand_made(
            tmp_path / "a.npz",
            [Waveform(_samples(8, 1), 1e6), Waveform(_samples(8, 2), 1e6)],
            layout=np.array("tracks"),
        )

        with pytest.warns(UserWarning, match="unknown layout"):
            loaded = MultiChannelWaveform.load(path)

        assert type(loaded) is MultiChannelWaveform

    @pytest.mark.parametrize(
        ("layout", "described"),
        [
            (np.array(3), r"shape \(\) and dtype int64"),
            (np.array(["segments", "channels"]), r"shape \(2,\) and dtype <U8"),
            (np.array("x" * 40), r"shape \(\) and dtype <U40"),
        ],
        ids=["number", "array", "long"],
    )
    def test_a_member_that_is_not_one_short_text_is_unknown(
        self, tmp_path, layout, described
    ):
        path = _hand_made(
            tmp_path / "a.npz",
            [Waveform(_samples(8, 1), 1e6), Waveform(_samples(8, 2), 1e6)],
            layout=layout,
        )

        with pytest.warns(UserWarning, match=f"unknown layout '<array of {described}"):
            loaded = RsWaveform.load(path)

        assert type(loaded) is MultiSegmentWaveform

    def test_a_known_value_does_not_warn(self, tmp_path):
        path = _save(_channels(), tmp_path)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            RsWaveform.load(path)

    def test_an_unreadable_file_metadata_is_not_read_for_an_unknown_layout(
        self, tmp_path
    ):
        path = _hand_made(
            tmp_path / "a.npz",
            [Waveform(_samples(), 1e6)],
            layout=np.array("tracks"),
            file_meta=np.array("{not json"),
        )

        with pytest.warns(UserWarning, match="unknown layout"):
            assert type(RsWaveform.load(path)) is Waveform


class TestMalformedFileMeta:
    @pytest.mark.parametrize(
        "text", ["{not json", "[1, 2]", '{"__ndarray__": 1, "dtype": "O"}', "3"]
    )
    def test_a_bad_member_raises_a_value_error_naming_it(self, tmp_path, text):
        path = _hand_made(
            tmp_path / "a.npz",
            [Waveform(_samples(), 1e6)],
            layout=np.array("segments"),
            file_meta=np.array(text),
        )

        with pytest.raises(ValueError, match="file_meta"):
            npz_model.decode(path)

    def test_the_public_load_reports_it_as_a_file_error(self, tmp_path):
        path = _hand_made(
            tmp_path / "a.npz",
            [Waveform(_samples(), 1e6)],
            layout=np.array("segments"),
            file_meta=np.array("{not json"),
        )

        with pytest.raises(RsWaveform.errors.WaveformFileError, match="file_meta"):
            RsWaveform.load(path)

    def test_an_object_array_is_not_unpickled(self, tmp_path):
        path = tmp_path / "a.npz"
        arrays = {
            "format": np.array("rswaveform-npz-3"),
            "count": np.array(1),
            "iq_0": _samples(),
            "meta_0": np.array(meta_json.dumps({})),
            "layout": np.array("segments"),
            "file_meta": np.array([{"a": 1}], dtype=object),
        }
        np.savez(path, **arrays)  # ty: ignore[invalid-argument-type]

        with pytest.raises(ValueError, match="allow_pickle"):
            npz_model.decode(path)


class TestOlderReaders:
    @pytest.mark.parametrize("make", [_segments, _channels], ids=["seg", "chan"])
    def test_the_legacy_loader_reads_samples_and_clocks_of_a_new_file(
        self, tmp_path, make
    ):
        original = make()
        path = _save(original, tmp_path)

        parent = LegacyLoad().load(path)

        assert len(parent.storages) == 2
        for storage, part in zip(parent.storages, original.parts, strict=True):
            np.testing.assert_array_equal(storage.data, part.iq)
            assert storage.data.dtype == part.iq.dtype
            assert float(storage.meta["clock"]) == float(part.clock)
            assert storage.meta["name"] == part.meta["name"]

    def test_the_legacy_loader_of_a_stream_of_a_new_file(self):
        buffer = io.BytesIO()
        RsWaveform.save(_channels(), buffer, format="npz")
        buffer.seek(0)

        assert len(LegacyLoad().load(buffer).storages) == 2

    def test_the_entries_are_counted_without_the_new_members(self, tmp_path):
        with np.load(_save(_channels(), tmp_path)) as content:
            assert int(content["count"]) == 2
            assert {"layout", "file_meta"} <= set(content.files)

    def test_a_reader_that_only_knows_the_entries_sees_the_parts_of_the_collection(
        self, tmp_path
    ):
        """What the entries alone hold: the part metadata, no file metadata."""
        original = _segments()
        content = _members(_save(original, tmp_path))

        for index, part in enumerate(original.parts):
            stored = meta_json.loads(str(content[f"meta_{index}"]))
            assert stored == {**part.meta, "clock": part.clock}
            np.testing.assert_array_equal(content[f"iq_{index}"], part.iq)


def _iq_tar_channels() -> MultiChannelWaveform:
    """The channels of a reference iq.tar file, with a center frequency added."""
    source = Path(__file__).parent / "data" / "dummy_multi_channel.iq.tar"
    channels = RsWaveform.load(source)
    assert isinstance(channels, MultiChannelWaveform)
    meta: Any = {**channels.meta, "center_frequency": 2.4e9}
    return MultiChannelWaveform.join(channels.parts, meta)


def _storage_view(parent: ParentStorage) -> list[tuple[bytes, str, list]]:
    """Samples, dtype and the metadata items in order, for an exact comparison."""
    return [
        (storage.data.tobytes(), str(storage.data.dtype), list(storage.meta.items()))
        for storage in parent.storages
    ]


class TestLegacyReadersKeepTheFileMetadata:
    """The legacy API sees a collection as an older version stored it.

    An older version merged the file metadata into every entry, the keys of the entry
    on top. The typed load does not merge: the file metadata is on the collection.
    """

    @pytest.mark.parametrize("make", [_segments, _channels], ids=["seg", "chan"])
    def test_a_new_file_gives_the_storages_of_the_file_that_an_older_version_wrote(
        self, tmp_path, make
    ):
        original = make()
        new = _save(original, tmp_path)
        old = tmp_path / "old.npz"
        npz_model.encode(old, original, _without_layout=True)

        assert _storage_view(LegacyLoad().load(new)) == _storage_view(
            LegacyLoad().load(old)
        )

    def test_the_storages_hold_the_file_and_the_part_keys_and_the_part_wins(
        self, tmp_path
    ):
        collection = MultiSegmentWaveform.join(
            [
                Waveform(_samples(8, 1), 1e6, {"name": "own", "run": 99}),
                Waveform(_samples(8, 2), 2e6),
            ],
            {"copyright": "c", "run": 1},
        )

        storages = LegacyLoad().load(_save(collection, tmp_path)).storages

        assert dict(storages[0].meta.items()) == {
            "copyright": "c",
            "run": 99,
            "name": "own",
            "clock": 1e6,
        }
        assert dict(storages[1].meta.items()) == {
            "copyright": "c",
            "run": 1,
            "clock": 2e6,
        }

    def test_the_file_metadata_is_not_shared_between_the_storages(self, tmp_path):
        collection = _segments({"nested": {"a": [1, 2]}})

        storages = LegacyLoad().load(_save(collection, tmp_path)).storages
        storages[0].meta["nested"]["a"].append(3)

        assert storages[1].meta["nested"] == {"a": [1, 2]}

    def test_a_collection_without_file_metadata_gives_the_entries_as_stored(
        self, tmp_path
    ):
        storages = LegacyLoad().load(_save(_channels({}), tmp_path)).storages

        assert [dict(s.meta.items()) for s in storages] == [
            {"name": "left", "date": FIXED_DATE, "clock": 1e6},
            {"name": "right", "clock": 1e6},
        ]

    def test_the_typed_load_does_not_count_the_file_metadata_twice(self, tmp_path):
        path = _save(_channels(), tmp_path)

        typed = RsWaveform.load(path)

        assert typed.meta == FILE_META
        assert all(not set(FILE_META) & set(part.meta) for part in typed.parts)

    def test_a_clock_key_of_the_file_metadata_is_not_merged_into_the_entries(
        self, tmp_path
    ):
        collection = _segments({"clock": 5e6, "run": 1})

        storages = LegacyLoad().load(_save(collection, tmp_path)).storages

        assert [float(s.meta["clock"]) for s in storages] == [1e6, 2e6]
        assert all(s.meta["run"] == 1 for s in storages)

    def test_a_part_with_the_default_clock_does_not_get_the_clock_of_the_file(
        self, tmp_path
    ):
        collection = MultiSegmentWaveform.join(
            [Waveform(_samples(), DefaultClock(1e9), {"n": 1})], {"clock": 5e6}
        )

        storages = LegacyLoad().load(_save(collection, tmp_path)).storages
        typed = RsWaveform.load(_save(collection, tmp_path, "t.npz"))

        assert "clock" not in storages[0].meta
        assert typed.meta == {"clock": 5e6}
        assert typed.parts[0].clock == 1e9

    @pytest.mark.parametrize("without_layout", [False, True], ids=["new", "legacy"])
    def test_the_readers_agree_on_the_clock_of_a_default_clock_part(
        self, tmp_path, without_layout
    ):
        """A ``clock`` key of the file is never the clock of a part, in any file."""
        collection = MultiSegmentWaveform.join(
            [Waveform(_samples(), DefaultClock(1e9)), Waveform(_samples(), 2e6)],
            {"clock": 5e6, "run": 1},
        )
        path = tmp_path / "a.npz"
        npz_model.encode(path, collection, _without_layout=without_layout)

        typed = [float(part.clock) for part in RsWaveform.load(path).parts]
        old = [
            float(s.meta["clock"]) if "clock" in s.meta else 1e9
            for s in LegacyLoad().load(path).storages
        ]

        assert typed == old == [1e9, 2e6]

    def test_the_entry_reader_merges_the_file_metadata(self, tmp_path):
        original = _segments()
        results = npz_model.decode_entries(_save(original, tmp_path))

        for result, part in zip(results, original.parts, strict=True):
            assert result.waveform is not None
            assert result.waveform.meta == {**FILE_META, **part.meta}
            assert result.stored is not None
            assert result.stored.meta == {**FILE_META, **part.meta, "clock": part.clock}

    def test_read_meta_merges_the_file_metadata(self, tmp_path):
        metas = npz_model.read_meta(_save(_segments(), tmp_path))

        assert [set(meta) for meta in metas] == [
            {*FILE_META, "name", "date", "clock"},
            {*FILE_META, "name", "clock"},
        ]

    def test_convert_to_iq_tar_keeps_what_the_collection_held(self, tmp_path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            channels = _iq_tar_channels()
            npz_path = _save(channels, tmp_path, "channels.npz")
            RsWaveform.convert(npz_path, tmp_path / "back.iq.tar")
            back = RsWaveform.load(tmp_path / "back.iq.tar")
        assert isinstance(back, MultiChannelWaveform)

        for key in ("center_frequency", "comment", "date"):
            assert key in channels.meta
            assert back.meta[key] == channels.meta[key]

    def test_convert_matches_the_conversion_of_the_file_of_an_older_version(
        self, tmp_path
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            channels = _iq_tar_channels()
            new = _save(channels, tmp_path, "new.npz")
            old = tmp_path / "old.npz"
            npz_model.encode(old, channels, _without_layout=True)
            RsWaveform.convert(new, tmp_path / "new.iq.tar")
            RsWaveform.convert(old, tmp_path / "old.iq.tar")
            from_new = RsWaveform.load(tmp_path / "new.iq.tar")
            from_old = RsWaveform.load(tmp_path / "old.iq.tar")

        assert from_new == from_old

    def test_read_many_merges_the_file_metadata(self, tmp_path):
        path = _save(_channels(), tmp_path)

        (parent,) = RsWaveform.read_many([path])

        assert all(
            storage.meta[key] == value
            for storage in parent.storages
            for key, value in FILE_META.items()
        )

    def test_the_legacy_facade_merges_the_file_metadata(self, tmp_path):
        from RsWaveform.legacy.rswaveform import RsWaveform as Facade

        facade = Facade(load=LegacyLoad)
        facade.load(_save(_channels(), tmp_path))

        assert facade.meta[0]["comment"] == "whole file"
        assert facade.meta[0]["name"] == "left"

    def test_the_legacy_loader_logs_an_unknown_layout_and_ignores_the_members(
        self, tmp_path, caplog
    ):
        path = _hand_made(
            tmp_path / "a.npz",
            [Waveform(_samples(), 1e6, {"n": 1})],
            layout=np.array("tracks"),
            file_meta=np.array("{not json"),
        )

        with caplog.at_level("WARNING", logger="RsWaveform.npz.load"):
            parent = LegacyLoad().load(path)

        assert "unknown layout 'tracks'" in caplog.text
        assert [dict(s.meta.items()) for s in parent.storages] == [
            {"n": 1, "clock": 1e6}
        ]

    def test_the_legacy_loader_refuses_an_unreadable_file_metadata_of_a_known_layout(
        self, tmp_path
    ):
        path = _hand_made(
            tmp_path / "a.npz",
            [Waveform(_samples(), 1e6)],
            layout=np.array("segments"),
            file_meta=np.array("{not json"),
        )

        with pytest.raises(ValueError, match="file_meta"):
            LegacyLoad().load(path)

    def test_a_file_of_an_older_version_loads_exactly_as_before(self, tmp_path):
        old = _hand_made(
            tmp_path / "old.npz",
            [Waveform(_samples(8, 1), 1e6, {"n": 1}), Waveform(_samples(5, 2), 2e6)],
        )

        storages = LegacyLoad().load(old).storages

        assert [list(s.meta.items()) for s in storages] == [
            [("n", 1), ("clock", 1e6)],
            [("clock", 2e6)],
        ]


def _zip_with(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return path


def _npy(array: Any) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(array), allow_pickle=False)
    return buffer.getvalue()


def _forged_npy(shape: tuple[int, ...], descr: str) -> bytes:
    """A member whose header claims ``shape`` and ``descr`` but that holds no data."""
    buffer = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        buffer, {"descr": descr, "fortran_order": False, "shape": shape}
    )
    return buffer.getvalue()


def _entry_members(count: int = 1) -> dict[str, bytes]:
    members = {
        "format.npy": _npy(np.array("rswaveform-npz-3")),
        "count.npy": _npy(np.array(count)),
    }
    for index in range(count):
        members[f"iq_{index}.npy"] = _npy(_samples(8, index + 1))
        members[f"meta_{index}.npy"] = _npy(np.array(meta_json.dumps({"clock": 1e6})))
    return members


class TestCraftedMembers:
    def test_a_layout_member_without_the_npy_suffix_is_a_file_error(self, tmp_path):
        path = _zip_with(
            tmp_path / "a.npz", {**_entry_members(), "layout": b"segments"}
        )

        with pytest.raises(RsWaveform.errors.WaveformFileError, match="'layout'"):
            RsWaveform.load(path)
        with pytest.raises(ValueError, match="'layout'"):
            LegacyLoad().load(path)

    def test_a_raw_member_cannot_replace_the_checked_array_of_the_layout(
        self, tmp_path
    ):
        path = _zip_with(
            tmp_path / "a.npz",
            {
                **_entry_members(),
                "layout.npy": _npy("channels"),
                "layout": b"segments",
            },
        )

        loaded = RsWaveform.load(path)

        assert type(loaded) is MultiChannelWaveform

    def test_the_size_guard_holds_when_both_members_exist(self, tmp_path):
        big = _npy(np.array("x" * 5000))
        path = _zip_with(
            tmp_path / "a.npz",
            {**_entry_members(), "layout.npy": big, "layout": _npy("segments")},
        )

        with pytest.warns(UserWarning, match=r"unknown layout '<array of shape \(\)"):
            loaded = RsWaveform.load(path)

        assert type(loaded) is Waveform

    def test_a_long_layout_array_is_unknown_and_never_read(self, tmp_path):
        path = _zip_with(
            tmp_path / "a.npz",
            {**_entry_members(), "layout.npy": _npy(np.array("x" * 5000))},
        )

        with pytest.warns(UserWarning, match=r"unknown layout '<array of shape \(\)"):
            assert type(RsWaveform.load(path)) is Waveform

    def test_a_raw_file_meta_member_is_a_file_error(self, tmp_path):
        path = _zip_with(
            tmp_path / "a.npz",
            {**_entry_members(), "layout.npy": _npy("segments"), "file_meta": b"{}"},
        )

        with pytest.raises(RsWaveform.errors.WaveformFileError, match="file_meta"):
            RsWaveform.load(path)

    def test_the_array_members_are_read_when_a_raw_one_is_absent(self, tmp_path):
        path = _zip_with(
            tmp_path / "a.npz",
            {
                **_entry_members(),
                "layout.npy": _npy("segments"),
                "file_meta.npy": _npy(meta_json.dumps({"f": 1})),
            },
        )

        loaded = RsWaveform.load(path)

        assert type(loaded) is MultiSegmentWaveform
        assert loaded.meta == {"f": 1}

    @pytest.mark.parametrize(
        ("shape", "descr"),
        [
            ((10**12,), "<U1"),
            ((), "<U100000000"),
            ((2, 2), "<U4"),
            ((), "<i8"),
        ],
        ids=["many-elements", "huge-text", "array", "number"],
    )
    def test_a_file_meta_member_that_is_not_one_short_text_is_refused_unread(
        self, tmp_path, shape, descr
    ):
        path = _zip_with(
            tmp_path / "a.npz",
            {
                **_entry_members(),
                "layout.npy": _npy("segments"),
                "file_meta.npy": _forged_npy(shape, descr),
            },
        )

        with pytest.raises(RsWaveform.errors.WaveformFileError, match="file_meta"):
            RsWaveform.load(path)
        with pytest.raises(ValueError, match="file_meta"):
            npz_model.decode(path)
        with pytest.raises(ValueError, match="file_meta"):
            npz_model.read_meta(path)
        with pytest.raises(ValueError, match="file_meta"):
            LegacyLoad().load(path)

    def test_the_file_meta_guard_holds_when_a_raw_member_exists_too(self, tmp_path):
        path = _zip_with(
            tmp_path / "a.npz",
            {
                **_entry_members(),
                "layout.npy": _npy("segments"),
                "file_meta.npy": _forged_npy((10**12,), "<U1"),
                "file_meta": _npy(meta_json.dumps({"f": 1})),
            },
        )

        with pytest.raises(ValueError, match="file_meta"):
            npz_model.decode(path)

    def test_a_large_file_meta_member_is_read(self, tmp_path):
        text = meta_json.dumps({"note": "x" * 100_000})
        path = _zip_with(
            tmp_path / "a.npz",
            {
                **_entry_members(),
                "layout.npy": _npy("segments"),
                "file_meta.npy": _npy(text),
            },
        )

        assert len(RsWaveform.load(path).meta["note"]) == 100_000

    def test_the_file_meta_of_an_unknown_layout_is_still_not_read(self, tmp_path):
        path = _zip_with(
            tmp_path / "a.npz",
            {
                **_entry_members(),
                "layout.npy": _npy("tracks"),
                "file_meta.npy": _forged_npy((10**12,), "<U1"),
            },
        )

        with pytest.warns(UserWarning, match="unknown layout"):
            assert type(RsWaveform.load(path)) is Waveform


class TestClockKeyOfTheFileMetadata:
    def test_a_collection_keeps_the_key_as_stored(self, tmp_path):
        collection = _segments({"clock": 5e6, "run": 1})

        loaded = RsWaveform.load(_save(collection, tmp_path))

        assert loaded == collection
        assert loaded.meta == {"clock": 5e6, "run": 1}
        assert [float(part.clock) for part in loaded.parts] == [1e6, 2e6]

    def test_a_waveform_read_from_a_collection_gets_no_clock_key(self, tmp_path):
        one = MultiSegmentWaveform.join(
            [Waveform(_samples(), 3e6, {"n": 1})], {"clock": 5e6, "run": 1}
        )
        path = _save(one, tmp_path)

        for loaded in (Waveform.load(path), npz_model.decode(path, as_type=Waveform)):
            assert isinstance(loaded, Waveform)
            assert loaded.meta == {"run": 1, "n": 1}
            assert loaded.clock == 3e6

    def test_a_waveform_whose_file_metadata_is_only_a_clock_has_no_meta_keys(
        self, tmp_path
    ):
        one = MultiSegmentWaveform.join([Waveform(_samples(), 3e6)], {"clock": 5e6})

        loaded = Waveform.load(_save(one, tmp_path))

        assert loaded.meta == {}
        assert loaded.clock == 3e6
