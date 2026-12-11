"""read_many and write_many with the model types.

``read_many`` keeps its return type unless ``as_type`` is given; then it returns model
objects, loaded by the public ``load``. ``write_many`` accepts model objects next to
the legacy items and writes them with the public ``save``. The public functions are the
reference: the result of a bulk call must equal what a single call returns, and the
written bytes must equal what a single ``save`` writes.
"""

from __future__ import annotations

import inspect
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import RsWaveform
from RsWaveform import WaveformItem, _io, bulk
from RsWaveform.errors import ReadManyError, RsWaveformError, WriteManyError
from RsWaveform.legacy import ParentStorage
from RsWaveform.legacy.storage import Storage
from RsWaveform.model.multi import MultiChannelWaveform, MultiSegmentWaveform
from RsWaveform.model.waveform import Waveform
from RsWaveform.utility.file_handling import StagedFile

FIXED_DATE = datetime(2026, 3, 4, 5, 6, 7)
DATA = Path(__file__).parent / "data"

# Calls with arguments of a wrong type go through this, so that the type checker lets
# the tests pass them.
LOOSE: Any = RsWaveform
LOOSE_IO: Any = _io


def _samples(count: int = 16, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.uniform(-0.5, 0.5, count) + 1j * rng.uniform(-0.5, 0.5, count)
    return values.astype(np.complex64)


def _waveform(count: int = 16, seed: int = 5, clock: float = 2e6) -> Waveform:
    return Waveform(_samples(count, seed), clock, {"date": FIXED_DATE})


def _segments(count: int = 3) -> MultiSegmentWaveform:
    return MultiSegmentWaveform(
        [_waveform(8 + index, index, 1e6 * (index + 1)) for index in range(count)]
    )


def _channels(count: int = 2) -> MultiChannelWaveform:
    return MultiChannelWaveform([_waveform(8, index) for index in range(count)])


def _item(seed: int = 3) -> WaveformItem:
    return {"data": _samples(16, seed), "meta": {"clock": 1e6, "date": FIXED_DATE}}


def _single_files(folder: Path) -> list[Path]:
    """One file of each format that holds one waveform."""
    paths = [folder / name for name in ("a.wv", "b.iqw", "c.iq.tar", "d.npz")]
    for index, path in enumerate(paths):
        RsWaveform.save(_waveform(16, index), path)
    return paths


def _collection_files(folder: Path) -> dict[str, Path]:
    """One file of each format that holds several parts."""
    files = {
        "segments_wv": (folder / "s.wv", _segments()),
        "channels_iqtar": (folder / "ch.iq.tar", _channels()),
        "segments_npz": (folder / "seg.npz", _segments()),
    }
    for path, waveform in files.values():
        RsWaveform.save(waveform, path)
    return {name: path for name, (path, _) in files.items()}


def _bytes(path: Path) -> bytes:
    return path.read_bytes()


def _same(left: Any, right: Any) -> bool:
    return type(left) is type(right) and left == right


# --------------------------------------------------------------------------------
# read_many
# --------------------------------------------------------------------------------


class TestReadManyKeepsTheLegacyResult:
    def test_without_as_type_the_result_is_a_list_of_parent_storages(self, tmp_path):
        results = RsWaveform.read_many(_single_files(tmp_path))

        assert len(results) == 4
        assert all(type(result) is ParentStorage for result in results)

    def test_legacy_options_still_reach_the_legacy_loaders(self, tmp_path):
        path = tmp_path / "w.wv"
        RsWaveform.save(_waveform(), path)

        (result,) = RsWaveform.read_many([path], dtype=np.complex128)

        assert result.storages[0].data.dtype == np.complex128

    def test_no_model_loader_runs_without_as_type(self, tmp_path, monkeypatch):
        paths = _single_files(tmp_path)

        def refuse(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("the public load must not run")

        monkeypatch.setattr(_io, "load", refuse)

        assert len(RsWaveform.read_many(paths)) == 4

    def test_the_signature_shows_that_the_default_keeps_the_legacy_result(self):
        parameters = inspect.signature(RsWaveform.read_many).parameters

        assert "legacy" in repr(parameters["as_type"].default)


class TestReadManyAsTypeAuto:
    @pytest.mark.parametrize("as_type", [None, "auto"])
    def test_each_file_gives_what_it_holds(self, tmp_path, as_type):
        singles = _single_files(tmp_path)
        collections = _collection_files(tmp_path)
        paths = [*singles, *collections.values()]

        results = RsWaveform.read_many(paths, as_type=as_type)

        kinds = [type(result) for result in results]
        assert kinds == [
            Waveform,
            Waveform,
            Waveform,
            Waveform,
            MultiSegmentWaveform,
            MultiChannelWaveform,
            MultiSegmentWaveform,
        ]

    @pytest.mark.parametrize("as_type", [None, "auto"])
    def test_each_result_equals_the_single_file_load(self, tmp_path, as_type):
        paths = [*_single_files(tmp_path), *_collection_files(tmp_path).values()]

        results = RsWaveform.read_many(paths, as_type=as_type)

        for path, result in zip(paths, results, strict=True):
            assert _same(result, RsWaveform.load(path))

    def test_the_samples_are_those_of_the_file(self, tmp_path):
        path = tmp_path / "w.npz"
        RsWaveform.save(_waveform(16, 9), path)

        (result,) = RsWaveform.read_many([path], as_type="auto")

        assert isinstance(result, Waveform)
        np.testing.assert_array_equal(result.iq, _samples(16, 9))
        assert float(result.clock) == 2e6

    def test_the_order_of_the_paths_is_kept_with_threads(self, tmp_path):
        paths = []
        for index in range(8):
            path = tmp_path / f"o{index}.npz"
            RsWaveform.save(_waveform(4 + index, index), path)
            paths.append(path)
        reversed_paths = list(reversed(paths))

        serial = RsWaveform.read_many(reversed_paths, as_type="auto")
        threaded = RsWaveform.read_many(reversed_paths, as_type="auto", workers=4)

        assert [len(result.parts[0].iq) for result in serial] == [
            11,
            10,
            9,
            8,
            7,
            6,
            5,
            4,
        ]
        assert all(_same(a, b) for a, b in zip(serial, threaded, strict=True))

    def test_an_empty_list_gives_an_empty_list(self):
        assert RsWaveform.read_many([], as_type="auto") == []

    def test_the_files_are_read_by_the_public_load(self, tmp_path, monkeypatch):
        paths = _single_files(tmp_path)
        calls: list[tuple[Any, dict[str, Any]]] = []
        original = _io.load

        def spy(source: Any, /, **kwargs: Any) -> Any:
            calls.append((source, kwargs))
            return original(source, **kwargs)

        monkeypatch.setattr(_io, "load", spy)

        RsWaveform.read_many(paths, as_type="auto")

        assert [Path(source) for source, _ in calls] == paths
        assert [kwargs["format"] for _, kwargs in calls] == [
            "wv",
            "iqw",
            "iqtar",
            "npz",
        ]
        assert all(kwargs["as_type"] is None for _, kwargs in calls)


class TestReadManyAsTypeClass:
    def test_waveform_for_files_with_one_part(self, tmp_path):
        paths = _single_files(tmp_path)

        results = RsWaveform.read_many(paths, as_type=Waveform)

        assert [type(result) for result in results] == [Waveform] * 4
        for path, result in zip(paths, results, strict=True):
            assert result == RsWaveform.load(path, as_type=Waveform)

    def test_segments_collect_a_one_segment_file_as_in_the_single_load(self, tmp_path):
        paths = [tmp_path / "a.wv", tmp_path / "b.npz"]
        for path in paths:
            RsWaveform.save(_waveform(), path)

        results = RsWaveform.read_many(paths, as_type=MultiSegmentWaveform)

        assert [type(result) for result in results] == [MultiSegmentWaveform] * 2
        for path, result in zip(paths, results, strict=True):
            assert result == RsWaveform.load(path, as_type=MultiSegmentWaveform)
            assert len(result) == 1

    def test_channels_for_iqtar_and_npz(self, tmp_path):
        paths = [tmp_path / "c.iq.tar", tmp_path / "c.npz"]
        for path in paths:
            RsWaveform.save(_channels(), path)

        results = RsWaveform.read_many(paths, as_type=MultiChannelWaveform)

        assert [type(result) for result in results] == [MultiChannelWaveform] * 2
        for path, result in zip(paths, results, strict=True):
            assert result == RsWaveform.load(path, as_type=MultiChannelWaveform)
            assert len(result) == 2

    def test_a_subclass_gives_exactly_that_class(self, tmp_path):
        class Tagged(Waveform):
            pass

        paths = _single_files(tmp_path)[:2]

        results = RsWaveform.read_many(paths, as_type=Tagged)

        assert [type(result) for result in results] == [Tagged, Tagged]

    def test_a_file_with_several_parts_cannot_be_one_waveform(self, tmp_path):
        collections = _collection_files(tmp_path)
        good = tmp_path / "ok.wv"
        RsWaveform.save(_waveform(), good)
        paths = [good, collections["segments_wv"], good]

        with pytest.raises(ReadManyError) as info:
            RsWaveform.read_many(paths, as_type=Waveform)

        (failure,) = info.value.errors
        index, path, error = failure
        assert (index, path) == (1, collections["segments_wv"])
        assert isinstance(error, RsWaveformError)
        assert "MultiSegmentWaveform" in str(error)
        results = info.value.results
        assert results[1] is None
        assert type(results[0]) is Waveform and type(results[2]) is Waveform

    @pytest.mark.filterwarnings(
        "ignore:unexpected bytes:RsWaveform.errors.WvSpecWarning"
    )
    def test_an_unreadable_file_is_collected_with_the_others_loaded(self, tmp_path):
        good = tmp_path / "ok.npz"
        RsWaveform.save(_waveform(), good)
        bad = tmp_path / "bad.wv"
        bad.write_bytes(b"not a wv file")

        with pytest.raises(ReadManyError) as info:
            RsWaveform.read_many([bad, good], as_type="auto", workers=2)

        assert [index for index, _, _ in info.value.errors] == [0]
        assert info.value.results[0] is None
        assert type(info.value.results[1]) is Waveform

    def test_a_missing_file_is_collected(self, tmp_path):
        good = tmp_path / "ok.npz"
        RsWaveform.save(_waveform(), good)

        with pytest.raises(ReadManyError) as info:
            RsWaveform.read_many([tmp_path / "gone.wv", good], as_type=None)

        ((index, _, error),) = info.value.errors
        assert index == 0
        assert isinstance(error, FileNotFoundError)


class TestReadManyOptions:
    def test_target_format_names_the_format_of_every_file(self, tmp_path):
        path = tmp_path / "samples.bin"
        RsWaveform.save(_waveform(), path, format="wv")

        (result,) = RsWaveform.read_many([path], as_type="auto", target_format="wv")

        assert isinstance(result, Waveform)
        np.testing.assert_allclose(result.iq, _samples(), atol=2**-15)

    def test_a_load_option_reaches_the_public_load(self, tmp_path):
        path = tmp_path / "w.wv"
        RsWaveform.save(_waveform(), path)

        (result,) = RsWaveform.read_many([path], as_type=Waveform, dtype=np.complex128)

        assert result.iq.dtype == np.complex128

    def test_offset_and_count_select_the_samples(self, tmp_path):
        path = tmp_path / "w.npz"
        RsWaveform.save(_waveform(16, 4), path)

        (result,) = RsWaveform.read_many([path], as_type="auto", offset=4, count=5)

        assert isinstance(result, Waveform)
        np.testing.assert_array_equal(result.iq, _samples(16, 4)[4:9])

    def test_the_clock_of_an_iqw_file_can_be_given(self, tmp_path):
        path = tmp_path / "w.iqw"
        RsWaveform.save(_waveform(), path)

        (result,) = RsWaveform.read_many([path], as_type="auto", clock=3e6)

        assert isinstance(result, Waveform)
        assert float(result.clock) == 3e6

    def test_a_reference_file_loads_with_the_options_of_its_format(self):
        (result,) = RsWaveform.read_many([DATA / "dummy.wv"], as_type=Waveform)

        assert result == RsWaveform.load(DATA / "dummy.wv", as_type=Waveform)


class TestReadManyRefusesBadCallsBeforeReading:
    """A fault of the call, not of a file, raises before any file is opened."""

    @pytest.mark.parametrize("as_type", ["segments", "Waveform", 3, 1.5, b"auto"])
    def test_as_type_must_be_a_model_type_none_or_auto(self, tmp_path, as_type):
        with pytest.raises(TypeError, match="as_type"):
            LOOSE.read_many([tmp_path / "missing.wv"], as_type=as_type)

    @pytest.mark.parametrize("as_type", [int, dict, np.ndarray])
    def test_as_type_must_not_be_another_class(self, tmp_path, as_type):
        with pytest.raises(TypeError, match="as_type"):
            LOOSE.read_many([tmp_path / "missing.wv"], as_type=as_type)

    def test_an_instance_is_not_a_type(self, tmp_path):
        with pytest.raises(TypeError, match="as_type"):
            LOOSE.read_many([tmp_path / "missing.wv"], as_type=_waveform())

    @pytest.mark.parametrize(
        ("name", "as_type"),
        [
            ("a.wv", MultiChannelWaveform),
            ("a.iqw", MultiSegmentWaveform),
            ("a.iqw", MultiChannelWaveform),
            ("a.iq.tar", MultiSegmentWaveform),
        ],
    )
    def test_a_format_that_cannot_hold_the_type_raises_a_type_error(
        self, tmp_path, name, as_type
    ):
        good = tmp_path / "ok.npz"
        RsWaveform.save(_waveform(), good)
        # The first file does not exist: reading it would give a ReadManyError.
        with pytest.raises(TypeError, match="cannot hold"):
            RsWaveform.read_many([good, tmp_path / name], as_type=as_type)

    def test_the_message_names_the_format_and_the_accepted_types(self, tmp_path):
        with pytest.raises(TypeError) as info:
            RsWaveform.read_many([tmp_path / "a.wv"], as_type=MultiChannelWaveform)

        message = str(info.value)
        assert "wv" in message and "MultiChannelWaveform" in message
        assert "Waveform, MultiSegmentWaveform" in message

    def test_an_unknown_option_names_the_format(self, tmp_path):
        with pytest.raises(TypeError, match="iqw load does not take 'strict'"):
            RsWaveform.read_many([tmp_path / "a.iqw"], as_type="auto", strict=True)

    def test_format_is_not_an_option_use_target_format(self, tmp_path):
        with pytest.raises(TypeError, match="target_format"):
            RsWaveform.read_many([tmp_path / "a.wv"], as_type="auto", format="wv")

    def test_a_bad_option_value_is_not_reported_as_an_unreadable_file(self, tmp_path):
        with pytest.raises(ValueError, match="offset") as info:
            RsWaveform.read_many([tmp_path / "a.wv"], as_type="auto", offset=-1)

        assert not isinstance(info.value, ReadManyError)

    def test_an_unknown_suffix_is_refused_as_without_as_type(self, tmp_path):
        with pytest.raises(ValueError, match="x.bin"):
            RsWaveform.read_many([tmp_path / "x.bin"], as_type="auto")

    def test_an_unknown_target_format_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="nope"):
            RsWaveform.read_many(
                [tmp_path / "a.wv"], as_type="auto", target_format="nope"
            )

    def test_workers_below_one_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="workers"):
            RsWaveform.read_many([tmp_path / "a.wv"], as_type="auto", workers=0)

    def test_as_type_is_keyword_only(self, tmp_path):
        with pytest.raises(TypeError):
            LOOSE.read_many([tmp_path / "a.wv"], 1, "auto")


# --------------------------------------------------------------------------------
# write_many
# --------------------------------------------------------------------------------


def _single_save(waveform: Any, like: Path, **options: Any) -> bytes:
    """Return the bytes of a single ``save``; the file has the name of ``like``.

    The name matters: an iq.tar archive names its members after the file.
    """
    reference = like.parent / "reference" / like.name
    reference.parent.mkdir(exist_ok=True)
    RsWaveform.save(waveform, reference, **options)
    return _bytes(reference)


class TestWriteManyWritesModelObjects:
    @pytest.mark.parametrize("suffix", [".wv", ".iqw", ".iq.tar", ".npz"])
    def test_a_waveform_is_written_as_the_public_save_writes_it(self, tmp_path, suffix):
        waveform = _waveform()

        (written,) = RsWaveform.write_many([(tmp_path / f"w{suffix}", waveform)])

        assert written == tmp_path / f"w{suffix}"
        assert _bytes(written) == _single_save(waveform, written)

    @pytest.mark.parametrize("suffix", [".wv", ".npz"])
    def test_segments_are_written_as_the_public_save_writes_them(
        self, tmp_path, suffix
    ):
        segments = _segments()

        (written,) = RsWaveform.write_many([(tmp_path / f"s{suffix}", segments)])

        assert _bytes(written) == _single_save(segments, written)

    @pytest.mark.parametrize("suffix", [".iq.tar", ".npz"])
    def test_channels_are_written_as_the_public_save_writes_them(
        self, tmp_path, suffix
    ):
        channels = _channels()

        (written,) = RsWaveform.write_many([(tmp_path / f"c{suffix}", channels)])

        assert _bytes(written) == _single_save(channels, written)

    def test_all_segments_of_a_wv_collection_are_kept(self, tmp_path):
        RsWaveform.write_many([(tmp_path / "s.wv", _segments(4))])

        loaded = RsWaveform.load(tmp_path / "s.wv")

        assert isinstance(loaded, MultiSegmentWaveform)
        assert len(loaded) == 4

    def test_the_date_of_a_model_object_is_not_replaced_by_the_call_time(
        self, tmp_path
    ):
        waveform = _waveform()

        RsWaveform.write_many([(tmp_path / "w.npz", waveform)])

        assert RsWaveform.load(tmp_path / "w.npz").meta["date"] == FIXED_DATE

    def test_a_mapping_of_paths_to_model_objects_works(self, tmp_path):
        mapping = {tmp_path / "a.wv": _waveform(), tmp_path / "b.npz": _segments()}

        written = RsWaveform.write_many(mapping)

        assert written == list(mapping)

    def test_a_subclass_instance_is_written(self, tmp_path):
        class Tagged(Waveform):
            pass

        tagged = Tagged(_samples(), 2e6, {"date": FIXED_DATE})

        (written,) = RsWaveform.write_many([(tmp_path / "t.wv", tagged)])

        assert _bytes(written) == _single_save(tagged, written)

    def test_the_wv_function_takes_model_objects_too(self, tmp_path):
        from RsWaveform.wv import write_many as wv_write_many

        (written,) = wv_write_many([(tmp_path / "w.dat", _waveform())])

        assert _bytes(written) == _single_save(_waveform(), written, format="wv")

    def test_the_objects_are_encoded_by_the_encoder_of_the_public_save(
        self, tmp_path, monkeypatch
    ):
        calls: list[tuple[Any, Path, str, dict[str, Any]]] = []
        original = _io.encode_staged

        def spy(waveform: Any, staged: Path, format: str, **kwargs: Any) -> None:
            calls.append((waveform, staged, format, kwargs))
            original(waveform, staged, format, **kwargs)

        monkeypatch.setattr(_io, "encode_staged", spy)
        waveform = _waveform()

        RsWaveform.write_many([(tmp_path / "w.wv", waveform)])

        ((saved, staged, name, _),) = calls
        assert saved is waveform
        assert name == "wv"
        assert staged.name == "w.wv"
        assert staged.parent.parent == tmp_path  # the staging directory of the batch
        assert staged.parent.name.startswith(".rswaveform-")
        assert not staged.parent.exists()  # removed after the move

    def test_threads_give_the_same_files_as_one_thread(self, tmp_path):
        names = ["a.wv", "b.iqw", "c.iq.tar", "d.npz", "e.npz", "f.wv"]
        objects = [
            _waveform(),
            _waveform(),
            _channels(),
            _channels(),
            _segments(),
            _segments(),
        ]
        (tmp_path / "one").mkdir()
        (tmp_path / "many").mkdir()

        RsWaveform.write_many(
            [(tmp_path / "one" / n, o) for n, o in zip(names, objects, strict=True)]
        )
        RsWaveform.write_many(
            [(tmp_path / "many" / n, o) for n, o in zip(names, objects, strict=True)],
            workers=4,
        )

        for name in names:
            assert _bytes(tmp_path / "one" / name) == _bytes(tmp_path / "many" / name)

    def test_the_written_paths_come_back_in_input_order(self, tmp_path):
        names = ["z.wv", "y.npz", "x.iqw", "w.iq.tar"]
        pairs = [
            (tmp_path / "z.wv", _segments()),
            (tmp_path / "y.npz", _channels()),
            (tmp_path / "x.iqw", _waveform()),
            (tmp_path / "w.iq.tar", _channels()),
        ]

        written = RsWaveform.write_many(pairs, workers=3)

        assert [path.name for path in written] == names

    def test_a_round_trip_through_read_many_gives_the_object_back(self, tmp_path):
        original = {
            tmp_path / "w.npz": _waveform(),
            tmp_path / "s.npz": _segments(),
            tmp_path / "c.iq.tar": _channels(),
        }

        RsWaveform.write_many(original)
        results = RsWaveform.read_many(list(original), as_type="auto")

        assert [type(result) for result in results] == [
            Waveform,
            MultiSegmentWaveform,
            MultiChannelWaveform,
        ]
        np.testing.assert_array_equal(results[0].parts[0].iq, _samples())
        assert results[1].parts[2].iq.tolist() == _segments().parts[2].iq.tolist()
        assert results[2].parts[1].iq.tolist() == _channels().parts[1].iq.tolist()


class TestWriteManyMixedItems:
    def _legacy_items(self) -> list[tuple[str, Any]]:
        segment = Storage()
        segment.data = _samples(16, 7)
        segment.meta.update({"clock": 1e6, "date": FIXED_DATE})
        parent = ParentStorage()
        parent.storages = [segment]
        return [("legacy_item.wv", _item(1)), ("legacy_parent.npz", parent)]

    def test_legacy_and_model_items_can_share_one_call(self, tmp_path):
        mixed = tmp_path / "mixed"
        legacy_only = tmp_path / "legacy"
        mixed.mkdir()
        legacy_only.mkdir()
        legacy = self._legacy_items()

        RsWaveform.write_many(
            [
                (mixed / legacy[0][0], legacy[0][1]),
                (mixed / "model.wv", _waveform()),
                (mixed / legacy[1][0], legacy[1][1]),
                (mixed / "model.iq.tar", _channels()),
            ],
            workers=2,
        )
        RsWaveform.write_many([(legacy_only / n, item) for n, item in legacy])

        for name, _ in legacy:
            assert _bytes(mixed / name) == _bytes(legacy_only / name)
        assert _bytes(mixed / "model.wv") == _single_save(
            _waveform(), mixed / "model.wv"
        )
        assert _bytes(mixed / "model.iq.tar") == _single_save(
            _channels(), mixed / "model.iq.tar"
        )

    def test_a_mixed_mapping_and_a_legacy_instance_work(self, tmp_path):
        legacy = RsWaveform.legacy.RsWaveform()
        legacy.data[0] = _samples(16, 7)
        legacy.meta[0]["clock"] = 1e6
        mapping = {
            tmp_path / "a.npz": legacy,
            tmp_path / "b.npz": _waveform(),
            tmp_path / "c.npz": _item(),
        }

        written = RsWaveform.write_many(mapping)

        assert written == list(mapping)
        assert all(path.exists() for path in written)

    def test_legacy_items_still_get_the_start_time_of_the_call(self, tmp_path):
        item: WaveformItem = {"data": _samples(), "meta": {"clock": 1e6}}
        before = datetime.now().replace(microsecond=0)

        RsWaveform.write_many(
            [(tmp_path / "legacy.npz", item), (tmp_path / "model.npz", _waveform())]
        )

        legacy_date = RsWaveform.load(tmp_path / "legacy.npz").meta["date"]
        assert isinstance(legacy_date, datetime) and before <= legacy_date
        assert RsWaveform.load(tmp_path / "model.npz").meta["date"] == FIXED_DATE

    def test_a_wrong_item_is_still_refused_with_the_item_message(self, tmp_path):
        with pytest.raises(ValueError, match="item") as info:
            LOOSE.write_many([(tmp_path / "a.wv", _samples())])
        assert not (tmp_path / "a.wv").exists()
        assert "ndarray" in str(info.value)

    def test_the_item_message_names_every_accepted_kind(self, tmp_path):
        with pytest.raises(ValueError) as info:
            LOOSE.write_many([(tmp_path / "a.wv", 3)])

        message = str(info.value)
        for kind in (
            "WaveformItem",
            "RsWaveform",
            "ParentStorage",
            "Waveform",
            "MultiSegmentWaveform",
            "MultiChannelWaveform",
        ):
            assert kind in message

    @pytest.mark.parametrize("target_format", ["WV", "Npz"])
    def test_target_format_is_case_sensitive_for_every_kind_of_item(
        self, tmp_path, target_format
    ):
        for item in (_waveform(), _item()):
            with pytest.raises(ValueError, match="unknown format"):
                RsWaveform.write_many(
                    [(tmp_path / "a.dat", item)], target_format=target_format
                )
        with pytest.raises(ValueError, match="unknown format"):
            RsWaveform.read_many(
                [tmp_path / "a.dat"], as_type="auto", target_format=target_format
            )
        assert list(tmp_path.iterdir()) == []


class TestWriteManyRefusesBadCallsBeforeWriting:
    @pytest.mark.parametrize(
        ("name", "waveform", "kind"),
        [
            ("a.iqw", _segments(), "MultiSegmentWaveform"),
            ("a.iqw", _channels(), "MultiChannelWaveform"),
            ("a.wv", _channels(), "MultiChannelWaveform"),
            ("a.iq.tar", _segments(), "MultiSegmentWaveform"),
        ],
    )
    def test_a_format_that_cannot_hold_the_type_raises_a_type_error(
        self, tmp_path, name, waveform, kind
    ):
        good = tmp_path / "good.npz"

        with pytest.raises(TypeError, match=f"cannot hold {kind}") as info:
            RsWaveform.write_many([(good, _waveform()), (tmp_path / name, waveform)])

        assert name in str(info.value)
        assert "accepted types" in str(info.value)
        assert not good.exists()
        assert not (tmp_path / name).exists()

    def test_the_forced_format_decides(self, tmp_path):
        with pytest.raises(TypeError, match="cannot hold MultiSegmentWaveform"):
            RsWaveform.write_many(
                [(tmp_path / "s.npz", _segments())], target_format="iqw"
            )
        assert not (tmp_path / "s.npz").exists()

    def test_a_duplicate_target_is_refused_for_model_objects(self, tmp_path):
        with pytest.raises(ValueError, match="duplicate"):
            RsWaveform.write_many(
                [(tmp_path / "a.wv", _waveform()), (tmp_path / "a.wv", _segments())]
            )
        assert not (tmp_path / "a.wv").exists()

    def test_an_unknown_suffix_is_refused_for_model_objects(self, tmp_path):
        with pytest.raises(ValueError, match="b.bin"):
            RsWaveform.write_many(
                [(tmp_path / "a.wv", _waveform()), (tmp_path / "b.bin", _waveform())]
            )
        assert not (tmp_path / "a.wv").exists()

    def test_gain_and_scale_together_are_refused_for_a_wv_model_object(self, tmp_path):
        with pytest.raises(ValueError, match="gain"):
            RsWaveform.write_many(
                [(tmp_path / "a.wv", _waveform())], gain=0.5, scale=1.0
            )
        assert not (tmp_path / "a.wv").exists()

    @pytest.mark.parametrize("scale", [0.0, -1.0, float("nan")])
    def test_the_iqtar_scale_is_checked_for_model_objects(self, tmp_path, scale):
        with pytest.raises(ValueError, match="scale"):
            RsWaveform.write_many([(tmp_path / "a.iq.tar", _waveform())], scale=scale)
        assert not (tmp_path / "a.iq.tar").exists()


class TestWriteManyOptionsForModelObjects:
    def test_gain_reaches_a_wv_file_as_in_the_public_save(self, tmp_path):
        waveform = _waveform()

        (written,) = RsWaveform.write_many([(tmp_path / "w.wv", waveform)], gain=0.5)

        assert _bytes(written) == _single_save(waveform, written, gain=0.5)

    def test_rounding_reaches_a_wv_file_as_in_the_public_save(self, tmp_path):
        samples = np.full(8, -1 + 0j, np.complex64)  # -16383.5 codes at gain 0.5
        waveform = Waveform(samples, 1e6, {"date": FIXED_DATE})
        away = _single_save(waveform, tmp_path / "even.wv", gain=0.5)

        (written,) = RsWaveform.write_many(
            [(tmp_path / "even.wv", waveform)], gain=0.5, rounding="half_up"
        )

        assert _bytes(written) == _single_save(
            waveform, written, gain=0.5, rounding="half_up"
        )
        assert _bytes(written) != away

    def test_the_deprecated_wv_scale_reaches_the_file(self, tmp_path):
        waveform = _waveform()
        with pytest.warns(DeprecationWarning):
            reference = _single_save(waveform, tmp_path / "w.wv", scale=0.5)

        with pytest.warns(DeprecationWarning):
            (written,) = RsWaveform.write_many(
                [(tmp_path / "w.wv", waveform)], scale=0.5
            )

        assert _bytes(written) == reference

    def test_the_iqtar_scale_reaches_the_archive(self, tmp_path):
        waveform = _waveform()

        (written,) = RsWaveform.write_many(
            [(tmp_path / "w.iq.tar", waveform)], scale=2.0
        )

        assert _bytes(written) == _single_save(waveform, written, scale=2.0)
        assert _bytes(written) != _single_save(waveform, written)

    def test_the_iqtar_scale_defaults_to_the_metadata_of_the_object(self, tmp_path):
        waveform = Waveform(
            _samples(), 2e6, {"date": FIXED_DATE, "full_scale_volts": 3}
        )

        (written,) = RsWaveform.write_many([(tmp_path / "w.iq.tar", waveform)])

        assert _bytes(written) == _single_save(waveform, written)

    def test_iqtar_ignores_gain_with_a_warning(self, tmp_path):
        waveform = _waveform()

        with pytest.warns(UserWarning, match="gain"):
            (written,) = RsWaveform.write_many(
                [(tmp_path / "w.iq.tar", waveform)], gain=0.5
            )

        assert _bytes(written) == _single_save(waveform, written)

    def test_iqw_ignores_gain_with_a_warning(self, tmp_path):
        waveform = _waveform()

        with pytest.warns(UserWarning, match="stores no gain"):
            (written,) = RsWaveform.write_many(
                [(tmp_path / "w.iqw", waveform)], gain=0.5
            )

        assert _bytes(written) == _single_save(waveform, written)

    @pytest.mark.parametrize("workers", [1, 3])
    def test_the_deprecated_wv_scale_warns_once_for_the_call(self, tmp_path, workers):
        pairs = [(tmp_path / f"w{index}.wv", _waveform(8, index)) for index in range(3)]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            RsWaveform.write_many(pairs, scale=0.5, workers=workers)

        messages = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert len(messages) == 1
        assert "scale argument is deprecated" in str(messages[0].message)

    def test_the_deprecated_wv_scale_warns_once_for_a_mixed_call(self, tmp_path):
        pairs = [
            (tmp_path / "a.wv", _waveform()),
            (tmp_path / "b.wv", _item()),
            (tmp_path / "c.wv", _segments()),
        ]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            RsWaveform.write_many(pairs, scale=0.5)

        assert len([w for w in caught if "scale argument" in str(w.message)]) == 1

    def test_the_warning_filters_are_restored_after_the_call(self, tmp_path):
        before = list(warnings.filters)

        with pytest.warns(DeprecationWarning):
            RsWaveform.write_many([(tmp_path / "w.wv", _waveform())], scale=0.5)

        assert list(warnings.filters) == before

    @pytest.mark.filterwarnings("ignore:the scale argument:DeprecationWarning")
    def test_other_deprecation_warnings_of_a_save_are_not_hidden(
        self, tmp_path, monkeypatch
    ):
        def noisy(waveform: Any, staged: Any, format: str, **kwargs: Any) -> None:
            warnings.warn("another deprecation", DeprecationWarning, stacklevel=1)
            Path(staged).write_bytes(b"x")

        monkeypatch.setattr(_io, "encode_staged", noisy)

        with pytest.warns(DeprecationWarning, match="another deprecation"):
            RsWaveform.write_many([(tmp_path / "w.wv", _waveform())], scale=0.5)

    def test_npz_warns_once_for_the_call_not_once_per_object(self, tmp_path):
        pairs = [
            (tmp_path / f"n{index}.npz", _waveform(8, index)) for index in range(3)
        ]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            RsWaveform.write_many(pairs, gain=0.5)

        messages = [
            str(w.message) for w in caught if "stores no gain" in str(w.message)
        ]
        assert len(messages) == 1

    def test_rounding_is_ignored_for_other_formats_with_one_warning(self, tmp_path):
        with pytest.warns(UserWarning, match="rounding applies to wv files only"):
            RsWaveform.write_many(
                [(tmp_path / "w.npz", _waveform())], rounding="half_even"
            )


class TestWriteManyKeepsTheWriteGuarantees:
    def test_a_failing_object_is_collected_and_the_others_are_written(self, tmp_path):
        bad = Waveform(_samples(), 1e6, {"date": FIXED_DATE, "x": object()})
        pairs = [
            (tmp_path / "a.wv", _waveform()),
            (tmp_path / "bad.npz", bad),
            (tmp_path / "c.npz", _waveform()),
        ]

        with pytest.raises(WriteManyError) as info:
            RsWaveform.write_many(pairs, workers=2)

        ((index, target, error),) = info.value.errors
        assert (index, target) == (1, tmp_path / "bad.npz")
        assert isinstance(error, TypeError)
        assert (tmp_path / "a.wv").exists() and (tmp_path / "c.npz").exists()

    def test_a_failing_object_leaves_no_file_and_keeps_an_old_one(self, tmp_path):
        old = tmp_path / "old.npz"
        old.write_bytes(b"old content")
        bad = Waveform(_samples(), 1e6, {"date": FIXED_DATE, "x": object()})

        with pytest.raises(WriteManyError):
            RsWaveform.write_many([(old, bad), (tmp_path / "new.npz", bad)])

        assert old.read_bytes() == b"old content"
        assert not (tmp_path / "new.npz").exists()
        assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []

    def test_an_existing_file_is_replaced(self, tmp_path):
        target = tmp_path / "w.wv"
        target.write_bytes(b"old content")

        RsWaveform.write_many([(target, _waveform())])

        assert _bytes(target) == _single_save(_waveform(), target)

    def test_legacy_items_keep_their_failures_in_a_mixed_call(self, tmp_path):
        item: WaveformItem = {"data": _samples(), "meta": {"x": object()}}
        pairs = [(tmp_path / "bad.npz", item), (tmp_path / "ok.npz", _waveform())]

        with pytest.raises(WriteManyError) as info:
            RsWaveform.write_many(pairs)

        assert [index for index, _, _ in info.value.errors] == [0]
        assert (tmp_path / "ok.npz").exists()


LOUD = np.array([1.5 + 0.0j, 0.2 + 2.0j, -0.1 - 0.1j], dtype=np.complex64)


class _Interrupt(BaseException):
    """Stands for ``KeyboardInterrupt``, which pytest would take as its own."""


def _loud(clock: float = 1e6) -> Waveform:
    """A waveform that a wv save clips."""
    return Waveform(LOUD, clock, {"date": FIXED_DATE})


def _names(folder: Path) -> list[str]:
    """The names in ``folder``, hidden staging directories included."""
    return sorted(path.name for path in folder.iterdir())


@pytest.fixture
def as_error():
    """Return a function that turns one warning category into an error."""
    contexts: list[Any] = []

    def make(category: type[Warning]) -> None:
        context = warnings.catch_warnings()
        context.__enter__()
        contexts.append(context)
        warnings.simplefilter("ignore")
        warnings.simplefilter("error", category)

    yield make
    for context in reversed(contexts):
        context.__exit__(None, None, None)


class TestWriteManyStagesModelObjects:
    @pytest.mark.parametrize("workers", [1, 3])
    def test_an_error_filter_for_clipping_writes_no_wv_file(
        self, tmp_path, as_error, workers
    ):
        pairs = [(tmp_path / f"{index}.wv", _loud()) for index in range(4)]
        pairs.append((tmp_path / "quiet.wv", _waveform()))
        as_error(RsWaveform.ClippingWarning)

        with pytest.raises(RsWaveform.ClippingWarning):
            RsWaveform.write_many(pairs, workers=workers)

        assert _names(tmp_path) == []

    @pytest.mark.parametrize("workers", [1, 3])
    def test_an_error_filter_for_the_clock_writes_no_iqw_file(
        self, tmp_path, as_error, workers
    ):
        pairs = [
            (tmp_path / f"{index}.iqw", _waveform(clock=2e6)) for index in range(3)
        ]
        as_error(RsWaveform.ClockNotStoredWarning)

        with pytest.raises(RsWaveform.ClockNotStoredWarning):
            RsWaveform.write_many(pairs, workers=workers)

        assert _names(tmp_path) == []

    @pytest.mark.parametrize("workers", [1, 3])
    def test_an_error_filter_writes_no_file_of_a_mixed_list(
        self, tmp_path, as_error, workers
    ):
        legacy: WaveformItem = {"data": _samples(), "meta": {"clock": 1e6}}
        pairs = [
            (tmp_path / "legacy.wv", legacy),
            (tmp_path / "quiet.wv", _waveform()),
            (tmp_path / "model.npz", _waveform()),
            (tmp_path / "channels.iq.tar", _channels()),
            (tmp_path / "loud.wv", _loud()),
        ]
        as_error(RsWaveform.ClippingWarning)

        with pytest.raises(RsWaveform.ClippingWarning):
            RsWaveform.write_many(pairs, workers=workers)

        assert _names(tmp_path) == []

    def test_a_clipping_legacy_item_stops_a_mixed_list_too(self, tmp_path, as_error):
        loud: WaveformItem = {"data": LOUD, "meta": {"clock": 1e6}}
        pairs = [(tmp_path / "a.wv", _waveform()), (tmp_path / "b.wv", loud)]
        as_error(RsWaveform.ClippingWarning)

        with pytest.raises(RsWaveform.ClippingWarning):
            RsWaveform.write_many(pairs)

        assert _names(tmp_path) == []

    @pytest.mark.parametrize(
        ("suffix", "category", "waveform"),
        [
            (".wv", RsWaveform.ClippingWarning, _loud()),
            (".iqw", RsWaveform.ClockNotStoredWarning, _waveform(clock=2e6)),
        ],
    )
    def test_an_error_filter_keeps_the_content_of_existing_targets(
        self, tmp_path, as_error, suffix, category, waveform
    ):
        old = tmp_path / f"old{suffix}"
        other = tmp_path / "other.npz"
        RsWaveform.save(_waveform(), old)
        RsWaveform.save(_waveform(), other)
        before = (old.read_bytes(), other.read_bytes())
        as_error(category)

        with pytest.raises(category):
            RsWaveform.write_many([(other, _waveform(8)), (old, waveform)])

        assert (old.read_bytes(), other.read_bytes()) == before
        assert _names(tmp_path) == sorted([old.name, other.name])

    @pytest.mark.parametrize("workers", [1, 3])
    def test_the_clipping_warning_comes_once_from_the_calling_thread(
        self, tmp_path, workers
    ):
        pairs = [(tmp_path / f"{index}.wv", _loud()) for index in range(4)]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            RsWaveform.write_many(pairs, workers=workers)

        clipped = [w for w in caught if w.category is RsWaveform.ClippingWarning]
        assert len(clipped) == 1
        assert clipped[0].filename == __file__
        assert "4 files" in str(clipped[0].message)

    @pytest.mark.parametrize("workers", [1, 3])
    def test_the_clock_warning_comes_once_per_clock_from_the_calling_thread(
        self, tmp_path, workers
    ):
        pairs = [
            (tmp_path / f"{index}.iqw", _waveform(clock=2e6)) for index in range(4)
        ]
        pairs.append((tmp_path / "other.iqw", _waveform(clock=3e6)))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            RsWaveform.write_many(pairs, workers=workers)

        dropped = [w for w in caught if w.category is RsWaveform.ClockNotStoredWarning]
        assert len(dropped) == 2
        assert {w.filename for w in dropped} == {__file__}

    def test_the_warnings_come_before_any_target_is_moved(self, tmp_path, monkeypatch):
        pairs = [(tmp_path / f"{index}.wv", _loud()) for index in range(3)]
        pairs.append((tmp_path / "x.iqw", _waveform(clock=2e6)))
        seen: list[int] = []
        real = StagedFile.commit

        def commit(self: StagedFile) -> None:
            seen.append(len(caught))
            real(self)

        monkeypatch.setattr(StagedFile, "commit", commit)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            RsWaveform.write_many(pairs, workers=2)

        assert len(seen) == 4
        assert (
            min(seen) == 2
        )  # the clipping and the clock warning, before the first move

    @pytest.mark.parametrize("suffix", [".wv", ".iqw"])
    def test_a_file_has_the_bytes_of_a_single_save_when_it_warns(
        self, tmp_path, suffix
    ):
        waveform = _loud(2e6)
        target = tmp_path / f"w{suffix}"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            expected = _single_save(waveform, target)
            RsWaveform.write_many([(target, waveform)])

        assert _bytes(target) == expected

    def test_a_batch_uses_no_staging_directory_inside_another(
        self, tmp_path, monkeypatch
    ):
        folders: list[list[Path]] = []
        original = _io.encode_staged

        def spy(waveform: Any, staged: Path, format: str, **kwargs: Any) -> None:
            folders.append([p for p in tmp_path.rglob("*") if p.is_dir()])
            original(waveform, staged, format, **kwargs)

        monkeypatch.setattr(_io, "encode_staged", spy)
        pairs = [(tmp_path / f"{index}.wv", _waveform(8, index)) for index in range(3)]

        RsWaveform.write_many(pairs, workers=2)

        assert folders
        for listing in folders:
            assert listing
            assert all(p.parent == tmp_path for p in listing)
            assert all(p.name.startswith(".rswaveform-") for p in listing)
        assert _names(tmp_path) == ["0.wv", "1.wv", "2.wv"]

    @pytest.mark.parametrize("workers", [1, 3])
    def test_an_interrupt_while_a_model_object_is_written_leaves_no_staging(
        self, tmp_path, monkeypatch, workers
    ):
        original = _io.encode_staged
        calls: list[Path] = []

        def interrupting(
            waveform: Any, staged: Path, format: str, **kwargs: Any
        ) -> None:
            calls.append(staged)
            if len(calls) == 3:
                raise _Interrupt
            original(waveform, staged, format, **kwargs)

        monkeypatch.setattr(_io, "encode_staged", interrupting)
        pairs = [(tmp_path / f"{index}.wv", _waveform(8, index)) for index in range(5)]

        with pytest.raises(_Interrupt) as raised:
            RsWaveform.write_many(pairs, workers=workers)

        assert raised.value.__traceback__ is not None
        assert _names(tmp_path) == []

    def test_an_interrupt_keeps_the_content_of_an_existing_target(
        self, tmp_path, monkeypatch
    ):
        target = tmp_path / "old.wv"
        target.write_bytes(b"old content")

        def interrupting(*args: Any, **kwargs: Any) -> None:
            raise _Interrupt

        monkeypatch.setattr(_io, "encode_staged", interrupting)

        with pytest.raises(_Interrupt):
            RsWaveform.write_many([(target, _waveform())])

        assert _names(tmp_path) == ["old.wv"]
        assert target.read_bytes() == b"old content"

    def test_a_batch_of_iqtar_and_npz_objects_moves_each_file_at_once(
        self, tmp_path, monkeypatch
    ):
        calls: list[int] = []

        real = _io.encode_staged

        def spy(waveform: Any, staged: Path, format: str, **kwargs: Any) -> None:
            calls.append(len([n for n in _names(tmp_path) if not n.startswith(".")]))
            real(waveform, staged, format, **kwargs)

        monkeypatch.setattr(_io, "encode_staged", spy)
        pairs = [
            (tmp_path / "a.npz", _waveform()),
            (tmp_path / "b.iq.tar", _channels()),
            (tmp_path / "c.npz", _waveform()),
        ]

        RsWaveform.write_many(pairs)

        assert calls == [0, 1, 2]  # each file was moved before the next was written


class TestEncodeStaged:
    """The encoding half of ``save`` that ``write_many`` uses for model objects."""

    @pytest.mark.parametrize("name", ["wv", "WV", "iqtar", "npz"])
    def test_it_writes_the_bytes_of_a_single_save(self, tmp_path, name):
        suffix = {"wv": ".wv", "WV": ".wv", "iqtar": ".iq.tar", "npz": ".npz"}[name]
        waveform = _waveform()
        staged = tmp_path / f"w{suffix}"

        _io.encode_staged(waveform, staged, name)

        assert _bytes(staged) == _single_save(waveform, staged)
        assert _names(tmp_path) == ["reference", f"w{suffix}"]

    def test_it_refuses_an_object_that_is_not_a_model_object(self, tmp_path):
        with pytest.raises(TypeError, match="got ndarray"):
            LOOSE_IO.encode_staged(_samples(), tmp_path / "w.wv", "wv")

        assert _names(tmp_path) == []

    def test_it_refuses_a_type_the_format_cannot_hold(self, tmp_path):
        with pytest.raises(TypeError, match="wv"):
            _io.encode_staged(_channels(), tmp_path / "w.wv", "wv")

        assert _names(tmp_path) == []

    def test_it_refuses_an_option_the_format_does_not_know(self, tmp_path):
        with pytest.raises(TypeError, match="npz"):
            _io.encode_staged(_waveform(), tmp_path / "w.npz", "npz", bogus=1)

        assert _names(tmp_path) == []

    def test_it_refuses_an_unknown_format(self, tmp_path):
        with pytest.raises(ValueError, match="unknown"):
            _io.encode_staged(_waveform(), tmp_path / "w.wv", "nope")

        assert _names(tmp_path) == []


def test_the_item_union_names_the_model_types():
    union = bulk.WriteItem
    members = set(getattr(union, "__args__", ()))
    assert {Waveform, MultiSegmentWaveform, MultiChannelWaveform} <= members
