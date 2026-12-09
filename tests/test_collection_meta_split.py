"""The format decides the metadata split of a file that is loaded as a collection.

A file with one part that is loaded as a collection looks like a file with several
parts of the same format:

* wv keeps ``comment``, ``rms`` and ``peak`` on the part and the other keys on the file;
* npz keeps all metadata on the part, because the file has none of its own;
* iq.tar keeps all metadata on the file, because the parts have none of their own.

The clock is the field of a part in every format: the loaders put no ``clock`` key in
``meta``. ``split()`` and ``join()`` round trip the collection.
"""

from __future__ import annotations

import dataclasses
import io
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import RsWaveform
from RsWaveform import _registry
from RsWaveform.model._equality import _same_meta
from RsWaveform.model.multi import MultiChannelWaveform, MultiSegmentWaveform
from RsWaveform.model.waveform import Waveform

DATA = Path(__file__).parent / "data"
SINGLE_WV = DATA / "dummy.wv"
MULTI_WV = DATA / "dummy_mwv.wv"
SINGLE_IQTAR = DATA / "dummy.iq.tar"
MULTI_IQTAR = DATA / "dummy_multi_channel.iq.tar"
FIXED_DATE = datetime(2026, 3, 4, 5, 6, 7)
WV_PART_KEYS = {"comment", "rms", "peak"}

pytestmark = pytest.mark.filterwarnings(
    "ignore:this multichannel file:RsWaveform.errors.IqTarSpecWarning"
)


def _samples(count: int = 8, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.uniform(-0.5, 0.5, count) + 1j * rng.uniform(-0.5, 0.5, count)
    return values.astype(np.complex64)


def _saved(waveform: Any, tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    waveform.save(path)
    return path


# --------------------------------------------------------------------------------
# wv
# --------------------------------------------------------------------------------


class TestWv:
    def test_a_one_segment_file_keeps_comment_rms_and_peak_on_the_part(self):
        single = Waveform.load(SINGLE_WV)

        loaded = MultiSegmentWaveform.load(SINGLE_WV)

        assert len(loaded) == 1
        assert set(loaded.parts[0].meta) <= WV_PART_KEYS
        assert not WV_PART_KEYS & set(loaded.meta)
        assert loaded.parts[0].meta == {
            key: value for key, value in single.meta.items() if key in WV_PART_KEYS
        }
        assert _same_meta(
            loaded.meta,
            {k: v for k, v in single.meta.items() if k not in WV_PART_KEYS},
        )

    def test_a_one_segment_file_splits_like_a_file_with_several_segments(self):
        one = MultiSegmentWaveform.load(SINGLE_WV)
        several = MultiSegmentWaveform.load(MULTI_WV)

        for loaded in (one, several):
            assert all(set(part.meta) <= WV_PART_KEYS for part in loaded.parts)
            assert not WV_PART_KEYS & set(loaded.meta)
            assert all("clock" not in part.meta for part in loaded.parts)

    @pytest.mark.parametrize("path", [SINGLE_WV, MULTI_WV], ids=["one", "several"])
    def test_split_and_join_round_trip(self, path):
        loaded = MultiSegmentWaveform.load(path)

        assert MultiSegmentWaveform.join(loaded.parts, loaded.meta) == loaded
        merged = MultiSegmentWaveform.join(loaded.split())
        assert [part.clock for part in merged] == [part.clock for part in loaded]
        for left, right in zip(merged, loaded.split(), strict=True):
            assert left == right

    def test_a_one_segment_collection_splits_back_to_the_waveform(self):
        single = Waveform.load(SINGLE_WV)

        assert MultiSegmentWaveform.load(SINGLE_WV).split() == [single]

    def test_the_clock_is_the_field_and_not_a_meta_key(self):
        single = Waveform.load(SINGLE_WV)

        loaded = MultiSegmentWaveform.load(SINGLE_WV)

        assert "clock" not in single.meta
        assert loaded[0].clock == single.clock

    def test_a_one_segment_collection_saves_and_reloads_alike(self, tmp_path):
        loaded = MultiSegmentWaveform.load(SINGLE_WV)

        path = _saved(loaded, tmp_path, "again.wv")

        again = MultiSegmentWaveform.load(path)
        assert again.parts[0].meta == loaded.parts[0].meta
        assert _same_meta(again.meta, loaded.meta)
        assert _same_meta(Waveform.load(path).meta, Waveform.load(SINGLE_WV).meta)

    def test_the_subclass_and_the_stock_collection_split_alike(self):
        class Tagged(MultiSegmentWaveform):
            pass

        loaded = Tagged.load(SINGLE_WV)

        assert type(loaded) is Tagged
        assert loaded.parts == MultiSegmentWaveform.load(SINGLE_WV).parts
        assert _same_meta(loaded.meta, MultiSegmentWaveform.load(SINGLE_WV).meta)

    def test_a_window_of_a_one_segment_file_splits_the_same_way(self):
        loaded = MultiSegmentWaveform.load(SINGLE_WV, offset=1, count=2)

        assert len(loaded[0].iq) == 2
        assert set(loaded.parts[0].meta) <= WV_PART_KEYS
        assert not WV_PART_KEYS & set(loaded.meta)

    def test_a_file_with_several_segments_is_unchanged(self):
        assert MultiSegmentWaveform.load(MULTI_WV) == RsWaveform.load(MULTI_WV)
        assert type(RsWaveform.load(MULTI_WV)) is MultiSegmentWaveform

    def test_a_one_segment_file_without_a_collection_type_stays_a_waveform(self):
        assert type(RsWaveform.load(SINGLE_WV)) is Waveform


# --------------------------------------------------------------------------------
# npz
# --------------------------------------------------------------------------------


def _npz_parts() -> list[Waveform]:
    return [
        Waveform(_samples(8, 1), 1e6, {"comment": "a", "date": FIXED_DATE}),
        Waveform(_samples(8, 2), 2e6, {"comment": "b"}),
    ]


class TestNpz:
    @pytest.mark.parametrize("collection", [MultiSegmentWaveform, MultiChannelWaveform])
    def test_a_one_entry_file_keeps_all_metadata_on_the_part(
        self, tmp_path, collection
    ):
        waveform = Waveform(_samples(), 1e6, {"comment": "a", "date": FIXED_DATE})
        path = _saved(waveform, tmp_path, "one.npz")

        loaded = collection.load(path)

        assert len(loaded) == 1
        assert loaded.meta == {}
        assert loaded.parts[0].meta == {"comment": "a", "date": FIXED_DATE}
        assert loaded.parts[0].clock == 1e6

    @pytest.mark.parametrize("collection", [MultiSegmentWaveform, MultiChannelWaveform])
    def test_a_one_entry_file_looks_like_a_file_with_several_entries(
        self, tmp_path, collection
    ):
        one = collection.load(
            _saved(Waveform(_samples(), 1e6, {"comment": "a"}), tmp_path, "one.npz")
        )
        several = collection.load(
            _saved(
                collection.join([Waveform(_samples(), 1e6, {"comment": "a"})] * 2),
                tmp_path,
                "several.npz",
            )
        )

        assert one.meta == several.meta == {}
        assert one.parts[0].meta == several.parts[0].meta == {"comment": "a"}

    @pytest.mark.parametrize("count", [1, 2])
    def test_split_and_join_round_trip(self, tmp_path, count):
        parts = _npz_parts()[:count]
        path = _saved(MultiSegmentWaveform.join(parts), tmp_path, "parts.npz")

        loaded = MultiSegmentWaveform.load(path)

        assert MultiSegmentWaveform.join(loaded.parts, loaded.meta) == loaded
        assert loaded.split() == list(loaded.parts)
        assert MultiSegmentWaveform.join(loaded.split()) == loaded

    def test_a_one_entry_collection_splits_back_to_the_waveform(self, tmp_path):
        waveform = Waveform(_samples(), 1e6, {"comment": "a", "n": 3})
        path = _saved(waveform, tmp_path, "one.npz")

        assert MultiSegmentWaveform.load(path).split() == [Waveform.load(path)]

    def test_no_clock_key_is_in_the_meta_of_a_part(self, tmp_path):
        path = _saved(MultiSegmentWaveform.join(_npz_parts()), tmp_path, "two.npz")

        loaded = MultiSegmentWaveform.load(path)

        assert [part.clock for part in loaded] == [1e6, 2e6]
        assert all("clock" not in part.meta for part in loaded)
        assert (
            "clock"
            not in Waveform.load(_saved(_npz_parts()[0], tmp_path, "w.npz")).meta
        )

    def test_a_file_without_a_clock_loads_with_the_default_clock_and_no_key(
        self, tmp_path
    ):
        path = _saved(Waveform(_samples(), 1e9, {"comment": "x"}), tmp_path, "d.npz")

        loaded = Waveform.load(path)

        assert loaded.clock == 1e9
        assert "clock" not in loaded.meta

    def test_a_clock_key_in_the_input_meta_is_replaced_by_the_field_on_save(
        self, tmp_path
    ):
        waveform = Waveform(_samples(), 5e6, {"clock": 123.0, "comment": "x"})
        path = _saved(waveform, tmp_path, "k.npz")

        loaded = Waveform.load(path)

        assert loaded.clock == 5e6
        assert loaded.meta == {"comment": "x"}


# --------------------------------------------------------------------------------
# iq.tar
# --------------------------------------------------------------------------------


class TestIqTar:
    def test_a_one_channel_file_keeps_all_metadata_on_the_file(self):
        single = Waveform.load(SINGLE_IQTAR)

        loaded = MultiChannelWaveform.load(SINGLE_IQTAR)

        assert len(loaded) == 1
        assert loaded.meta == single.meta
        assert loaded.parts[0].meta == {}
        assert loaded.parts[0].clock == single.clock

    def test_a_one_channel_file_looks_like_a_file_with_several_channels(self):
        one = MultiChannelWaveform.load(SINGLE_IQTAR)
        several = MultiChannelWaveform.load(MULTI_IQTAR)

        assert all(part.meta == {} for part in one.parts)
        assert all(part.meta == {} for part in several.parts)
        assert set(one.meta) == set(several.meta)

    @pytest.mark.parametrize(
        "path", [SINGLE_IQTAR, MULTI_IQTAR], ids=["one", "several"]
    )
    def test_split_and_join_round_trip(self, path):
        loaded = MultiChannelWaveform.load(path)

        assert MultiChannelWaveform.join(loaded.parts, loaded.meta) == loaded
        assert all(split.meta == loaded.meta for split in loaded.split())

    def test_a_one_channel_collection_splits_back_to_the_waveform(self):
        assert MultiChannelWaveform.load(SINGLE_IQTAR).split() == [
            Waveform.load(SINGLE_IQTAR)
        ]

    @pytest.mark.parametrize(
        "path", [SINGLE_IQTAR, MULTI_IQTAR], ids=["one", "several"]
    )
    def test_no_clock_key_is_in_the_meta(self, path):
        loaded = RsWaveform.load(path)

        assert "clock" not in loaded.meta
        assert all("clock" not in part.meta for part in loaded.parts)
        assert all(part.clock == loaded.parts[0].clock for part in loaded.parts)
        assert loaded.parts[0].clock > 0


# --------------------------------------------------------------------------------
# The clock field wins on save, also after the field was replaced
# --------------------------------------------------------------------------------


class TestReplacedClock:
    @pytest.mark.parametrize(
        ("name", "samples_per_part"),
        [("a.wv", 8), ("a.iq.tar", 8), ("a.npz", 8)],
    )
    def test_a_replaced_clock_is_the_saved_clock(
        self, tmp_path, name, samples_per_part
    ):
        path = tmp_path / name
        Waveform(_samples(samples_per_part), 1e6, {"date": FIXED_DATE}).save(path)
        loaded = Waveform.load(path)

        changed = dataclasses.replace(loaded, clock=2.5e6)
        again = tmp_path / ("again_" + name)
        changed.save(again)

        assert "clock" not in loaded.meta
        assert Waveform.load(again).clock == 2.5e6
        assert Waveform.load(path).clock == 1e6

    @pytest.mark.parametrize("name", ["a.wv", "a.iq.tar", "a.npz"])
    def test_a_loaded_waveform_keeps_its_clock_on_a_second_save(self, tmp_path, name):
        path = tmp_path / name
        Waveform(_samples(), 3e6, {"date": FIXED_DATE}).save(path)
        loaded = Waveform.load(path)

        again = tmp_path / ("again_" + name)
        loaded.save(again)

        assert Waveform.load(again).clock == 3e6

    def test_a_replaced_clock_of_a_collection_part_is_saved(self, tmp_path):
        parts = [Waveform(_samples(), 1e6), Waveform(_samples(8, 2), 2e6)]
        path = _saved(MultiSegmentWaveform.join(parts), tmp_path, "s.npz")
        loaded = MultiSegmentWaveform.load(path)

        changed = dataclasses.replace(
            loaded,
            parts=[dataclasses.replace(part, clock=4e6) for part in loaded.parts],
        )
        again = _saved(changed, tmp_path, "t.npz")

        assert [part.clock for part in MultiSegmentWaveform.load(again)] == [4e6, 4e6]

    def test_the_clock_in_the_meta_of_a_hand_built_waveform_does_not_win(
        self, tmp_path
    ):
        waveform = Waveform(_samples(), 2e6, {"clock": 9e9, "date": FIXED_DATE})

        for name in ("h.wv", "h.iq.tar", "h.npz"):
            path = _saved(waveform, tmp_path, name)
            assert Waveform.load(path).clock == 2e6


# --------------------------------------------------------------------------------
# Adapters without an ``as_type`` parameter keep the generic wrap
# --------------------------------------------------------------------------------


@pytest.fixture
def registry_state():
    saved = dict(_registry._ADAPTERS)
    yield
    _registry._ADAPTERS.clear()
    _registry._ADAPTERS.update(saved)


class TestGenericAdapterFallback:
    def _register(self, decode: Any) -> None:
        _registry.register_adapter(
            _registry.FormatAdapter(
                "plain",
                (Waveform, MultiSegmentWaveform),
                decode,
                lambda target, waveform, **options: None,
                lambda source, **options: {},
            )
        )

    def test_an_adapter_with_a_catch_all_gets_no_as_type_and_the_file_keeps_the_meta(
        self, registry_state
    ):
        seen: dict[str, Any] = {}

        def decode(source: Any, **options: Any) -> Waveform:
            seen.update(options)
            return Waveform(_samples(), 1e6, {"comment": "c"})

        self._register(decode)

        loaded = MultiSegmentWaveform.load(io.BytesIO(), format="plain")

        assert "as_type" not in seen
        assert loaded.meta == {"comment": "c"}
        assert loaded.parts[0].meta == {}

    def test_an_adapter_with_an_as_type_parameter_gets_the_collection_class(
        self, registry_state
    ):
        seen: list[Any] = []

        def decode(source: Any, *, as_type: Any = None) -> Any:
            seen.append(as_type)
            return as_type.join([Waveform(_samples(), 1e6, {"comment": "p"})], {"f": 1})

        self._register(decode)

        loaded = MultiSegmentWaveform.load(io.BytesIO(), format="plain")

        assert seen == [MultiSegmentWaveform]
        assert loaded.meta == {"f": 1}
        assert loaded.parts[0].meta == {"comment": "p"}

    def test_an_adapter_with_an_as_type_parameter_gets_none_for_a_waveform(
        self, registry_state
    ):
        seen: list[Any] = []

        def decode(source: Any, *, as_type: Any = None) -> Any:
            seen.append(as_type)
            return Waveform(_samples(), 1e6)

        self._register(decode)

        Waveform.load(io.BytesIO(), format="plain")
        RsWaveform.load(io.BytesIO(), format="plain")

        assert seen == [None, None]
