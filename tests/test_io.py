"""Behavior of the public ``load`` and ``save`` and of the typed classmethods.

The tests describe the public contract: the called class decides the return type,
``RsWaveform.load`` returns what the file holds, a wrong type raises with a hint or
a ``TypeError`` that names the accepted types, and every source or target can be a
``str``, a path or a binary stream. The legacy loaders are the independent reference
for the samples of the reference files.
"""

from __future__ import annotations

import contextlib
import io
import os
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import RsWaveform
from RsWaveform import _registry, iqtar, iqw, wv
from RsWaveform.errors import (
    ClippingWarning,
    ClockNotStoredWarning,
    RsWaveformError,
    WvParseError,
)
from RsWaveform.legacy.meta.defaults import DEFAULT_CLOCK_HZ
from RsWaveform.model.multi import MultiChannelWaveform, MultiSegmentWaveform
from RsWaveform.model.protocol import WaveformLike
from RsWaveform.model.waveform import Waveform
from RsWaveform.npz import _model as npz_model

DATA = Path(__file__).parent / "data"
SINGLE_WV = DATA / "dummy.wv"
MULTI_WV = DATA / "dummy_mwv.wv"
SINGLE_IQTAR = DATA / "dummy.iq.tar"
MULTI_IQTAR = DATA / "dummy_multi_channel.iq.tar"
SINGLE_IQW = DATA / "dummy.iqw"
FIXED_DATE = datetime(2026, 3, 4, 5, 6, 7)

# Calls with arguments of a wrong type go through these, so that the type checker
# lets the tests pass them.
LOOSE: Any = RsWaveform

# The reference file with several channels has the layout of 0.5, which is reported.
pytestmark = pytest.mark.filterwarnings(
    "ignore:this multichannel file:RsWaveform.errors.IqTarSpecWarning"
)


def _samples(count: int = 16, seed: int = 5, dtype: Any = np.complex64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.uniform(-0.5, 0.5, count) + 1j * rng.uniform(-0.5, 0.5, count)
    return values.astype(dtype)


def _waveform(count: int = 16, seed: int = 5, clock: float = 2e6) -> Waveform:
    return Waveform(_samples(count, seed), clock, {"date": FIXED_DATE})


def _storable(format_: str) -> float:
    """Return a clock that a save to ``format_`` keeps: iqw stores none."""
    return DEFAULT_CLOCK_HZ if format_ == "iqw" else 2e6


def _warns_if_clock_is_lost(format_: str):
    """Expect the clock warning for iqw, which stores no clock, and none for others."""
    if format_ == "iqw":
        return pytest.warns(ClockNotStoredWarning, match="2000000 Hz")
    return contextlib.nullcontext()


def _legacy_samples(loader: Any, path: Path, **options: Any) -> list[np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parent = loader.load(str(path), **options)
    return [storage.data for storage in parent.storages]


def _npz_file(path: Path, waveform: Any) -> Path:
    waveform.save(path)
    return path


@pytest.fixture
def registry_state():
    """Restore the adapter registry after a test that registers an adapter."""
    saved = dict(_registry._ADAPTERS)
    yield
    _registry._ADAPTERS.clear()
    _registry._ADAPTERS.update(saved)


# --------------------------------------------------------------------------------
# load: what the file holds
# --------------------------------------------------------------------------------


class TestLoadReturnsWhatTheFileHolds:
    def test_single_segment_wv_is_a_waveform(self):
        loaded = RsWaveform.load(SINGLE_WV)

        assert type(loaded) is Waveform
        expected = _legacy_samples(wv.Load(), SINGLE_WV)[0]
        np.testing.assert_array_equal(loaded.iq, expected)

    def test_multi_segment_wv_is_a_multi_segment_waveform(self):
        loaded = RsWaveform.load(MULTI_WV)

        assert type(loaded) is MultiSegmentWaveform
        expected = _legacy_samples(wv.Load(), MULTI_WV)
        assert len(loaded) == len(expected) > 1
        for part, samples in zip(loaded, expected, strict=True):
            np.testing.assert_array_equal(part.iq, samples)

    def test_single_channel_iqtar_is_a_waveform(self):
        loaded = RsWaveform.load(SINGLE_IQTAR)

        assert type(loaded) is Waveform
        expected = _legacy_samples(iqtar.Load(), SINGLE_IQTAR)[0]
        np.testing.assert_array_equal(loaded.iq, expected)

    def test_multi_channel_iqtar_is_a_multi_channel_waveform(self):
        loaded = RsWaveform.load(MULTI_IQTAR)

        assert type(loaded) is MultiChannelWaveform
        expected = _legacy_samples(iqtar.Load(), MULTI_IQTAR)
        assert len(loaded) == len(expected) > 1
        for part, samples in zip(loaded, expected, strict=True):
            np.testing.assert_array_equal(part.iq, samples)

    def test_iqw_is_a_waveform_with_the_default_clock_of_one_gigahertz(self):
        loaded = RsWaveform.load(SINGLE_IQW)

        assert type(loaded) is Waveform
        assert float(loaded.clock) == 1e9
        np.testing.assert_array_equal(
            loaded.iq, _legacy_samples(iqw.Load(), SINGLE_IQW)[0]
        )

    def test_npz_with_one_entry_is_a_waveform(self, tmp_path):
        path = _npz_file(tmp_path / "one.npz", _waveform())

        assert type(RsWaveform.load(path)) is Waveform

    def test_npz_with_several_entries_is_a_multi_segment_waveform(self, tmp_path):
        parts = [_waveform(8, 1), _waveform(8, 2)]
        path = tmp_path / "two.npz"
        npz_model.encode(path, MultiChannelWaveform(parts), _without_layout=True)

        loaded = RsWaveform.load(path)

        assert type(loaded) is MultiSegmentWaveform
        assert len(loaded) == 2

    def test_result_satisfies_the_waveform_like_protocol(self):
        assert isinstance(RsWaveform.load(SINGLE_WV), WaveformLike)
        assert isinstance(RsWaveform.load(MULTI_WV), WaveformLike)


# --------------------------------------------------------------------------------
# load: sources
# --------------------------------------------------------------------------------


REFERENCE = [
    pytest.param(SINGLE_WV, None, id="wv"),
    pytest.param(SINGLE_IQTAR, None, id="iqtar"),
    pytest.param(SINGLE_IQW, None, id="iqw"),
]


class TestLoadSources:
    @pytest.mark.parametrize(("path", "format_"), REFERENCE)
    def test_str_path_and_stream_give_equal_results(self, path, format_):
        from_str = RsWaveform.load(str(path))
        from_path = RsWaveform.load(path)
        with open(path, "rb") as handle:
            from_file = RsWaveform.load(handle, format=_format_of(path))
        from_bytes = RsWaveform.load(
            io.BytesIO(path.read_bytes()), format=_format_of(path)
        )

        for other in (from_path, from_file, from_bytes):
            assert other == from_str

    def test_pathlike_that_is_not_a_path_object_is_accepted(self):
        class Location:
            def __fspath__(self) -> str:
                return str(SINGLE_WV)

        assert RsWaveform.load(Location()) == RsWaveform.load(SINGLE_WV)

    def test_stream_is_read_from_its_current_position(self):
        # The wv adapter reads from the position of the stream, as legacy does.
        content = b"junk" + SINGLE_WV.read_bytes()
        stream = io.BytesIO(content)
        stream.seek(4)

        assert RsWaveform.load(stream, format="wv") == RsWaveform.load(SINGLE_WV)

    def test_stream_is_not_closed(self):
        stream = io.BytesIO(SINGLE_WV.read_bytes())

        RsWaveform.load(stream, format="wv")

        assert not stream.closed

    def test_format_overrides_the_suffix(self, tmp_path):
        odd = tmp_path / "samples.bin"
        odd.write_bytes(SINGLE_IQW.read_bytes())

        assert RsWaveform.load(odd, format="iqw") == RsWaveform.load(SINGLE_IQW)

    def test_a_missing_file_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            RsWaveform.load(tmp_path / "missing.wv")

    @pytest.mark.parametrize("name", ["a.wv", "A.WV", "a.IQ.TAR", "a.iqw", "a.npz"])
    def test_suffix_detection_is_case_insensitive(self, name, tmp_path):
        with pytest.raises(FileNotFoundError):  # the format was found, the file not
            RsWaveform.load(tmp_path / name)

    def test_unknown_suffix_raises_value_error_with_a_hint_for_format(self, tmp_path):
        path = tmp_path / "x.dat"
        path.write_bytes(b"")

        with pytest.raises(ValueError, match=r"x\.dat.*format="):
            RsWaveform.load(path)

    def test_stream_without_format_raises_value_error(self):
        with pytest.raises(ValueError, match="format"):
            RsWaveform.load(io.BytesIO(SINGLE_WV.read_bytes()))

    def test_unknown_format_raises_value_error_naming_it(self):
        with pytest.raises(ValueError, match="unknown format 'bogus'"):
            RsWaveform.load(SINGLE_WV, format="bogus")

    def test_unknown_format_lists_the_known_formats(self):
        with pytest.raises(ValueError, match="wv.*iqw.*iqtar.*npz"):
            RsWaveform.load(SINGLE_WV, format="bogus")

    def test_format_must_be_a_string(self):
        with pytest.raises(TypeError, match="format"):
            LOOSE.load(SINGLE_WV, format=3)

    @pytest.mark.parametrize("source", [b"abc", 3, None, ["a.wv"]])
    def test_other_source_types_raise_type_error(self, source):
        with pytest.raises(TypeError, match="source"):
            RsWaveform.load(source, format="wv")

    def test_pathlike_that_gives_bytes_raises_type_error(self, tmp_path):
        class BytesLocation:
            def __fspath__(self) -> bytes:
                return b"a.wv"

        with pytest.raises(TypeError, match="source"):
            LOOSE.load(BytesLocation())
        with pytest.raises(TypeError, match="target"):
            LOOSE.save(_waveform(), BytesLocation())
        assert list(tmp_path.iterdir()) == []

    def test_text_stream_raises_type_error(self):
        with pytest.raises(TypeError, match="binary"):
            LOOSE.load(io.StringIO("text"), format="wv")


def _format_of(path: Path) -> str:
    return "iqtar" if path.name.endswith(".iq.tar") else path.suffix.lstrip(".")


# --------------------------------------------------------------------------------
# typed loading
# --------------------------------------------------------------------------------


class TestWaveformLoad:
    def test_loads_a_single_segment_wv(self):
        loaded = Waveform.load(SINGLE_WV)

        assert type(loaded) is Waveform
        assert loaded == RsWaveform.load(SINGLE_WV)

    def test_multi_segment_wv_raises_with_a_hint(self):
        with pytest.raises(RsWaveformError, match="MultiSegmentWaveform.load"):
            Waveform.load(MULTI_WV)

    def test_multi_segment_wv_error_is_the_package_error_type(self):
        with pytest.raises(RsWaveformError) as info:
            Waveform.load(MULTI_WV)

        assert "segments" in str(info.value)

    def test_multi_channel_iqtar_raises_with_a_hint(self):
        with pytest.raises(RsWaveformError, match="MultiChannelWaveform.load"):
            Waveform.load(MULTI_IQTAR)

    def test_multi_entry_npz_raises_with_a_hint(self, tmp_path):
        path = tmp_path / "two.npz"
        npz_model.encode(
            path, MultiSegmentWaveform([_waveform()] * 2), _without_layout=True
        )

        with pytest.raises(RsWaveformError, match="MultiSegmentWaveform.load"):
            Waveform.load(path)

    def test_multi_entry_npz_of_channels_raises_with_a_hint(self, tmp_path):
        path = _npz_file(tmp_path / "two.npz", MultiChannelWaveform([_waveform()] * 2))

        with pytest.raises(RsWaveformError, match="MultiChannelWaveform.load"):
            Waveform.load(path)

    def test_loads_iqw_with_a_clock(self):
        loaded = Waveform.load(SINGLE_IQW, clock=3e6)

        assert float(loaded.clock) == 3e6

    def test_a_subclass_gets_an_instance_of_itself(self):
        class Tagged(Waveform):
            pass

        loaded = Tagged.load(SINGLE_WV)

        assert type(loaded) is Tagged
        assert loaded == Waveform.load(SINGLE_WV)

    def test_loaded_samples_are_complex_one_dimensional(self):
        loaded = Waveform.load(SINGLE_IQTAR)

        assert loaded.iq.ndim == 1
        assert np.iscomplexobj(loaded.iq)


class TestMultiSegmentWaveformLoad:
    def test_loads_a_multi_segment_wv(self):
        loaded = MultiSegmentWaveform.load(MULTI_WV)

        assert type(loaded) is MultiSegmentWaveform
        assert loaded == RsWaveform.load(MULTI_WV)

    def test_wraps_a_single_segment_wv(self):
        single = Waveform.load(SINGLE_WV)

        loaded = MultiSegmentWaveform.load(SINGLE_WV)

        assert type(loaded) is MultiSegmentWaveform
        assert len(loaded) == 1
        np.testing.assert_array_equal(loaded[0].iq, single.iq)
        assert loaded[0].clock == single.clock

    def test_a_wrapped_segment_keeps_all_metadata_once(self):
        single = Waveform.load(SINGLE_WV)

        loaded = MultiSegmentWaveform.load(SINGLE_WV)

        # The merged view of the one part is the metadata of the single waveform.
        assert loaded.split()[0] == single

    def test_loads_a_multi_entry_npz(self, tmp_path):
        parts = [_waveform(8, 1), _waveform(12, 2, 3e6)]
        path = _npz_file(tmp_path / "seg.npz", MultiSegmentWaveform(parts))

        loaded = MultiSegmentWaveform.load(path)

        assert [len(part.iq) for part in loaded] == [8, 12]

    def test_wraps_a_single_entry_npz(self, tmp_path):
        path = _npz_file(tmp_path / "one.npz", _waveform())

        loaded = MultiSegmentWaveform.load(path)

        assert len(loaded) == 1

    def test_iqtar_is_refused_with_the_accepted_types(self):
        with pytest.raises(TypeError, match=r"iqtar.*Waveform, MultiChannelWaveform"):
            MultiSegmentWaveform.load(SINGLE_IQTAR)

    def test_iqw_is_refused_with_the_accepted_types(self):
        with pytest.raises(TypeError, match=r"iqw.*accepted types: Waveform$"):
            MultiSegmentWaveform.load(SINGLE_IQW)

    def test_a_subclass_gets_an_instance_of_itself(self):
        class Tagged(MultiSegmentWaveform):
            pass

        loaded = Tagged.load(MULTI_WV)

        assert type(loaded) is Tagged
        assert loaded.parts == MultiSegmentWaveform.load(MULTI_WV).parts


class TestMultiChannelWaveformLoad:
    def test_loads_a_multi_channel_iqtar(self):
        loaded = MultiChannelWaveform.load(MULTI_IQTAR)

        assert type(loaded) is MultiChannelWaveform
        assert loaded == RsWaveform.load(MULTI_IQTAR)

    def test_wraps_a_single_channel_iqtar_with_the_file_metadata_on_the_collection(
        self,
    ):
        single = Waveform.load(SINGLE_IQTAR)

        loaded = MultiChannelWaveform.load(SINGLE_IQTAR)

        assert len(loaded) == 1
        np.testing.assert_array_equal(loaded[0].iq, single.iq)
        assert loaded[0].meta == {}
        assert loaded.meta == single.meta

    def test_wv_is_refused_with_the_accepted_types(self):
        with pytest.raises(TypeError, match=r"wv.*Waveform, MultiSegmentWaveform"):
            MultiChannelWaveform.load(SINGLE_WV)

    def test_wv_refusal_happens_before_the_file_is_read(self, tmp_path):
        with pytest.raises(TypeError):  # not FileNotFoundError
            MultiChannelWaveform.load(tmp_path / "missing.wv")

    def test_iqw_is_refused(self):
        with pytest.raises(TypeError, match="iqw"):
            MultiChannelWaveform.load(SINGLE_IQW)

    def test_npz_entries_of_one_length_and_clock_load_as_channels(self, tmp_path):
        channels = MultiChannelWaveform([_waveform(8, 1), _waveform(8, 2)])
        path = _npz_file(tmp_path / "ch.npz", channels)

        loaded = MultiChannelWaveform.load(path)

        assert type(loaded) is MultiChannelWaveform
        for left, right in zip(loaded, channels, strict=True):
            np.testing.assert_array_equal(left.iq, right.iq)
            assert left.clock == right.clock

    def test_npz_entries_of_different_length_raise_naming_the_channel(self, tmp_path):
        segments = MultiSegmentWaveform([_waveform(8, 1), _waveform(9, 2)])
        path = _npz_file(tmp_path / "seg.npz", segments)

        with pytest.raises(ValueError, match="channel 1"):
            MultiChannelWaveform.load(path)

    def test_a_subclass_gets_an_instance_of_itself(self):
        class Tagged(MultiChannelWaveform):
            pass

        assert type(Tagged.load(MULTI_IQTAR)) is Tagged


class TestLoadAsType:
    def test_as_type_decides_the_result(self):
        assert type(RsWaveform.load(SINGLE_WV, as_type=Waveform)) is Waveform
        loaded = RsWaveform.load(SINGLE_WV, as_type=MultiSegmentWaveform)
        assert type(loaded) is MultiSegmentWaveform

    @pytest.mark.parametrize("as_type", [int, WaveformLike, np.ndarray, "Waveform"])
    def test_as_type_must_be_a_model_type(self, as_type):
        with pytest.raises(TypeError, match="as_type"):
            LOOSE.load(SINGLE_WV, as_type=as_type)

    def test_the_classmethod_equals_load_with_as_type(self):
        assert Waveform.load(SINGLE_WV) == RsWaveform.load(SINGLE_WV, as_type=Waveform)


# --------------------------------------------------------------------------------
# load options
# --------------------------------------------------------------------------------


class TestLoadOptions:
    def test_offset_and_count_select_a_window(self):
        full = Waveform.load(SINGLE_IQTAR)

        window = Waveform.load(SINGLE_IQTAR, offset=2, count=3)

        np.testing.assert_array_equal(window.iq, full.iq[2:5])

    def test_offset_alone_skips_samples(self):
        full = Waveform.load(SINGLE_IQW)

        window = Waveform.load(SINGLE_IQW, offset=1)

        np.testing.assert_array_equal(window.iq, full.iq[1:])

    def test_offset_and_count_of_none_mean_the_whole_file(self):
        full = Waveform.load(SINGLE_IQW)

        assert Waveform.load(SINGLE_IQW, offset=None, count=None) == full

    def test_window_applies_through_a_stream(self):
        stream = io.BytesIO(SINGLE_IQW.read_bytes())

        window = Waveform.load(stream, format="iqw", offset=1, count=2)

        np.testing.assert_array_equal(window.iq, Waveform.load(SINGLE_IQW).iq[1:3])

    @pytest.mark.parametrize("bad", [True, 1.0, "1"])
    def test_a_window_value_that_is_not_an_integer_raises_type_error(self, bad):
        with pytest.raises(TypeError, match="offset"):
            Waveform.load(SINGLE_IQW, offset=bad)
        with pytest.raises(TypeError, match="count"):
            Waveform.load(SINGLE_IQW, count=bad)

    def test_a_negative_window_value_raises_value_error(self):
        with pytest.raises(ValueError, match="offset"):
            Waveform.load(SINGLE_IQW, offset=-1)

    def test_dtype_sets_the_precision(self):
        loaded = Waveform.load(SINGLE_WV, dtype=np.complex128)

        assert loaded.iq.dtype == np.complex128

    def test_strict_is_passed_to_the_wv_parser(self):
        header = (
            b"{TYPE: SMU-MWV}{CLOCK: 1e6}{LEVEL OFFS: 0,0}{SAMPLES: 2}"
            b"{MWV_SEGMENT_COUNT: 2}{MWV_SEGMENT_LENGTH: 2}{WAVEFORM-9:#"
        )
        raw = header + bytes(8) + b"}"

        with pytest.raises(WvParseError, match="MWV_SEGMENT_LENGTH"):
            RsWaveform.load(io.BytesIO(raw), format="wv", strict=True)

    def test_an_option_the_format_does_not_know_raises_type_error(self):
        with pytest.raises(TypeError, match="clock"):
            Waveform.load(SINGLE_WV, clock=1e6)

    def test_allow_pickle_is_passed_to_npz(self, tmp_path):
        path = _npz_file(tmp_path / "x.npz", _waveform())

        assert Waveform.load(path, allow_pickle=False) == Waveform.load(path)

    def test_legacy_block_layout_is_passed_to_iqtar(self):
        assert Waveform.load(SINGLE_IQTAR, legacy_block_layout=False) == Waveform.load(
            SINGLE_IQTAR
        )


# --------------------------------------------------------------------------------
# save
# --------------------------------------------------------------------------------


def _saved_bytes(waveform: Any, format_: str, **options: Any) -> bytes:
    buffer = io.BytesIO()
    waveform.save(buffer, format=format_, **options)
    return buffer.getvalue()


class TestSavePathsAndStreams:
    @pytest.mark.parametrize(
        ("name", "format_"),
        [("a.wv", "wv"), ("a.iqw", "iqw"), ("a.iq.tar", "iqtar"), ("a.npz", "npz")],
    )
    def test_path_str_and_stream_write_the_same_bytes(self, name, format_, tmp_path):
        waveform = _waveform(clock=_storable(format_))
        as_path = tmp_path / "path" / name
        as_str = tmp_path / "str" / name
        as_path.parent.mkdir()
        as_str.parent.mkdir()

        RsWaveform.save(waveform, as_path)
        RsWaveform.save(waveform, str(as_str))
        streamed = _saved_bytes(waveform, format_)

        assert as_path.read_bytes() == as_str.read_bytes()
        assert streamed  # not empty
        # An iq.tar archive names its members after the file, so a stream gives other
        # bytes; the content is the same.
        assert Waveform.load(io.BytesIO(streamed), format=format_) == Waveform.load(
            as_path
        )

    def test_method_and_function_are_the_same_operation(self, tmp_path):
        waveform = _waveform()
        left, right = tmp_path / "left.wv", tmp_path / "right.wv"

        waveform.save(left)
        RsWaveform.save(waveform, right)

        assert left.read_bytes() == right.read_bytes()

    def test_stream_is_not_closed_and_is_written_at_its_position(self):
        stream = io.BytesIO(b"head")
        stream.seek(0, io.SEEK_END)

        _waveform(clock=DEFAULT_CLOCK_HZ).save(stream, format="iqw")

        assert not stream.closed
        assert stream.getvalue().startswith(b"head")
        assert len(stream.getvalue()) == 4 + 8 * 16

    def test_save_returns_none(self, tmp_path):
        assert _waveform().save(tmp_path / "a.wv") is None
        assert RsWaveform.save(_waveform(), tmp_path / "b.wv") is None

    def test_format_overrides_the_suffix(self, tmp_path):
        target = tmp_path / "samples.bin"

        waveform = _waveform(clock=DEFAULT_CLOCK_HZ)

        waveform.save(target, format="iqw")

        assert target.read_bytes() == _saved_bytes(waveform, "iqw")

    def test_a_path_without_a_suffix_needs_a_format(self, tmp_path):
        with pytest.raises(ValueError, match="format="):
            _waveform().save(tmp_path / "noext")
        assert list(tmp_path.iterdir()) == []

    def test_a_stream_needs_a_format(self):
        with pytest.raises(ValueError, match="format"):
            _waveform().save(io.BytesIO())

    def test_unknown_format_raises_value_error(self, tmp_path):
        with pytest.raises(ValueError, match="unknown format 'bogus'"):
            _waveform().save(tmp_path / "a.wv", format="bogus")
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize("target", [b"a.wv", 3, None])
    def test_other_target_types_raise_type_error(self, target):
        with pytest.raises(TypeError, match="target"):
            _waveform().save(target, format="wv")

    def test_text_stream_raises_type_error(self):
        with pytest.raises(TypeError, match="binary"):
            LOOSE.save(_waveform(), io.StringIO(), format="wv")

    def test_npz_path_keeps_its_exact_name(self, tmp_path):
        target = tmp_path / "exact"

        _waveform().save(target, format="npz")

        assert sorted(path.name for path in tmp_path.iterdir()) == ["exact"]
        assert Waveform.load(target, format="npz") == Waveform.load(
            io.BytesIO(target.read_bytes()), format="npz"
        )

    def test_an_existing_file_is_replaced(self, tmp_path):
        target = tmp_path / "a.iqw"
        target.write_bytes(b"old content that is longer than the new one" * 20)

        _waveform(2, clock=DEFAULT_CLOCK_HZ).save(target)

        assert target.stat().st_size == 16


class TestSaveTypes:
    def test_waveform_like_objects_that_are_not_model_types_are_refused(self, tmp_path):
        class Duck:
            def parts(self):
                return (_waveform(),)

            def save(self, target, **options):  # pragma: no cover - never called
                raise AssertionError

        with pytest.raises(TypeError, match="Duck"):
            LOOSE.save(Duck(), tmp_path / "a.wv")

    @pytest.mark.parametrize("value", [np.zeros(4, dtype=complex), None, "text"])
    def test_other_objects_are_refused(self, value, tmp_path):
        with pytest.raises(TypeError, match="Waveform"):
            LOOSE.save(value, tmp_path / "a.wv")
        assert list(tmp_path.iterdir()) == []

    def test_a_legacy_object_is_refused_with_the_type_name(self, tmp_path):
        legacy = RsWaveform.legacy.ParentStorage()

        with pytest.raises(TypeError, match="ParentStorage"):
            LOOSE.save(legacy, tmp_path / "a.wv")

    def test_multi_channel_to_wv_names_the_accepted_types_and_writes_nothing(
        self, tmp_path
    ):
        channels = MultiChannelWaveform([_waveform(), _waveform()])

        with pytest.raises(TypeError, match=r"wv.*Waveform, MultiSegmentWaveform"):
            channels.save(tmp_path / "a.wv")

        assert list(tmp_path.iterdir()) == []

    def test_multi_segment_to_iqtar_is_refused(self, tmp_path):
        segments = MultiSegmentWaveform([_waveform(), _waveform()])

        with pytest.raises(TypeError, match="iqtar"):
            segments.save(tmp_path / "a.iq.tar")

        assert list(tmp_path.iterdir()) == []

    def test_multi_segment_to_iqw_is_refused(self, tmp_path):
        with pytest.raises(TypeError, match="iqw"):
            MultiSegmentWaveform([_waveform()]).save(tmp_path / "a.iqw")

    def test_refusal_leaves_an_existing_file_untouched(self, tmp_path):
        target = tmp_path / "a.wv"
        target.write_bytes(b"keep")

        with pytest.raises(TypeError):
            MultiChannelWaveform([_waveform()]).save(target)

        assert target.read_bytes() == b"keep"


class TestSaveIsAtomic:
    def _failing_waveform(self) -> Waveform:
        iq = _samples()
        iq[3] = complex("nan")
        return Waveform(iq, 2e6)

    def test_a_failing_save_leaves_no_file_and_no_staging_directory(self, tmp_path):
        target = tmp_path / "a.wv"

        with pytest.raises(ValueError, match="finite"):
            self._failing_waveform().save(target)

        assert list(tmp_path.iterdir()) == []

    def test_a_failing_save_keeps_the_old_content(self, tmp_path):
        target = tmp_path / "a.wv"
        target.write_bytes(b"keep")

        with pytest.raises(ValueError):
            self._failing_waveform().save(target)

        assert target.read_bytes() == b"keep"
        assert [path.name for path in tmp_path.iterdir()] == ["a.wv"]

    def test_a_missing_directory_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            _waveform().save(tmp_path / "missing" / "a.wv")


class TestSaveOptions:
    def test_gain_is_passed_to_wv(self, tmp_path):
        full, half = tmp_path / "full.wv", tmp_path / "half.wv"

        _waveform().save(full)
        _waveform().save(half, gain=0.5)

        loaded_full = Waveform.load(full)
        loaded_half = Waveform.load(half)
        np.testing.assert_allclose(loaded_half.iq, loaded_full.iq * 0.5, atol=2 / 32767)

    def test_an_option_the_format_does_not_know_raises_type_error(self, tmp_path):
        with pytest.raises(TypeError, match="legacy_block_layout"):
            _waveform().save(tmp_path / "a.wv", legacy_block_layout=True)

    def test_legacy_block_layout_is_passed_to_iqtar(self, tmp_path):
        modern, legacy = tmp_path / "m.iq.tar", tmp_path / "l.iq.tar"

        _waveform().save(modern)
        _waveform().save(legacy, legacy_block_layout=True)

        assert modern.read_bytes() != legacy.read_bytes()

    def test_dtype_is_passed_to_npz(self, tmp_path):
        target = tmp_path / "a.npz"

        _waveform().save(target, dtype=np.complex128)

        assert Waveform.load(target).iq.dtype == np.complex128


# --------------------------------------------------------------------------------
# round trips
# --------------------------------------------------------------------------------


class TestRoundTrips:
    def test_wv_waveform(self, tmp_path):
        original = _waveform()
        path = tmp_path / "a.wv"

        original.save(path)
        loaded = Waveform.load(path)

        np.testing.assert_allclose(loaded.iq, original.iq, atol=2 / 32767)
        assert float(loaded.clock) == float(original.clock)
        # An independent decoder reads what was written.
        legacy = _legacy_samples(wv.Load(), path)[0]
        np.testing.assert_array_equal(loaded.iq, legacy)

    def test_wv_multi_segment(self, tmp_path):
        original = MultiSegmentWaveform([_waveform(8, 1, 1e6), _waveform(12, 2, 2e6)])
        path = tmp_path / "a.wv"

        original.save(path)
        loaded = MultiSegmentWaveform.load(path)

        assert [len(part.iq) for part in loaded] == [8, 12]
        assert [float(part.clock) for part in loaded] == [1e6, 2e6]
        for part, source in zip(loaded, original, strict=True):
            np.testing.assert_allclose(part.iq, source.iq, atol=2 / 32767)

    def test_iqw_waveform_with_a_clock(self, tmp_path):
        original = _waveform()
        path = tmp_path / "a.iqw"

        with pytest.warns(ClockNotStoredWarning, match="2000000 Hz"):
            original.save(path)
        loaded = Waveform.load(path, clock=original.clock)

        np.testing.assert_array_equal(loaded.iq, original.iq)
        assert float(loaded.clock) == float(original.clock)
        np.testing.assert_array_equal(loaded.iq, _legacy_samples(iqw.Load(), path)[0])

    def test_iqtar_waveform(self, tmp_path):
        original = _waveform()
        path = tmp_path / "a.iq.tar"

        original.save(path)
        loaded = Waveform.load(path)

        np.testing.assert_array_equal(loaded.iq, original.iq)
        assert float(loaded.clock) == float(original.clock)

    def test_iqtar_multi_channel(self, tmp_path):
        original = MultiChannelWaveform([_waveform(8, 1), _waveform(8, 2)])
        path = tmp_path / "a.iq.tar"

        original.save(path)
        loaded = MultiChannelWaveform.load(path)

        assert len(loaded) == 2
        for part, source in zip(loaded, original, strict=True):
            np.testing.assert_array_equal(part.iq, source.iq)

    @pytest.mark.parametrize(
        "make",
        [
            lambda: _waveform(),
            lambda: MultiSegmentWaveform([_waveform(8, 1), _waveform(9, 2, 3e6)]),
            lambda: MultiChannelWaveform([_waveform(8, 1), _waveform(8, 2)]),
        ],
        ids=["waveform", "segments", "channels"],
    )
    def test_npz_keeps_samples_clock_and_metadata(self, make, tmp_path):
        original = make()
        path = tmp_path / "a.npz"

        original.save(path)
        loaded = RsWaveform.load(path)

        assert [part.clock for part in loaded.parts] == [
            part.clock for part in original.parts
        ]
        for left, right in zip(loaded.parts, original.parts, strict=True):
            np.testing.assert_array_equal(left.iq, right.iq)
            assert left.meta["date"] == FIXED_DATE

    def test_a_loaded_file_saves_in_another_format(self, tmp_path):
        loaded = Waveform.load(SINGLE_IQTAR)
        target = tmp_path / "converted.wv"

        loaded.save(target)
        again = Waveform.load(target)

        np.testing.assert_allclose(again.iq, loaded.iq, atol=2 / 32767)
        assert float(again.clock) == float(loaded.clock)

    def test_saving_does_not_change_the_waveform(self, tmp_path):
        original = _waveform()
        before = original.iq.copy()

        original.save(tmp_path / "a.wv")

        np.testing.assert_array_equal(original.iq, before)
        assert original.meta == {"date": FIXED_DATE}


# --------------------------------------------------------------------------------
# the registry seam and imports
# --------------------------------------------------------------------------------


class TestRegistry:
    def test_a_registered_adapter_is_reachable_by_format(self, registry_state):
        calls: list[Any] = []

        def decode(source, **options):
            calls.append(("decode", source, options))
            return Waveform(np.ones(2, dtype=np.complex64), 1e6)

        def encode(target, waveform, **options):
            calls.append(("encode", target, waveform, options))

        def read_meta(source, **options):  # pragma: no cover - not used here
            return {}

        _registry.register_adapter(
            _registry.FormatAdapter("fake", (Waveform,), decode, encode, read_meta)
        )

        loaded = RsWaveform.load(io.BytesIO(b"x"), format="fake", extra=1)
        _waveform().save(io.BytesIO(), format="fake", flag=True)

        assert isinstance(loaded, Waveform)
        assert calls[0][2] == {"extra": 1}
        assert calls[1][3] == {"flag": True}

    def test_a_registered_adapter_enforces_its_accepted_types(self, registry_state):
        _registry.register_adapter(
            _registry.FormatAdapter(
                "fake",
                (Waveform,),
                lambda source, **o: _waveform(),
                lambda target, waveform, **o: None,
                lambda source, **o: {},
            )
        )

        with pytest.raises(TypeError, match="fake.*Waveform"):
            MultiSegmentWaveform.load(io.BytesIO(b""), format="fake")

    def test_save_enforces_the_accepted_types_of_a_registered_adapter(
        self, registry_state
    ):
        written: list[Any] = []
        _registry.register_adapter(
            _registry.FormatAdapter(
                "fake",
                (Waveform,),
                lambda source, **o: _waveform(),
                lambda target, waveform, **o: written.append(waveform),
                lambda source, **o: {},
            )
        )

        with pytest.raises(TypeError, match="fake.*Waveform"):
            MultiSegmentWaveform([_waveform()]).save(io.BytesIO(), format="fake")

        assert written == []

    def test_the_known_formats_include_registered_ones(self, registry_state):
        _registry.register_adapter(
            _registry.FormatAdapter(
                "fake",
                (Waveform,),
                lambda source, **o: _waveform(),
                lambda target, waveform, **o: None,
                lambda source, **o: {},
            )
        )

        with pytest.raises(ValueError, match="fake"):
            RsWaveform.load(SINGLE_WV, format="bogus")

    def test_loading_does_not_register_the_builtin_adapters(self):
        before = _registry.adapter_names()

        RsWaveform.load(SINGLE_WV)
        RsWaveform.load(SINGLE_IQW)
        _waveform().save(io.BytesIO(), format="npz")

        assert _registry.adapter_names() == before


class TestImports:
    def test_the_root_io_name_stays_the_standard_library_module(self):
        assert RsWaveform.io is io

    def test_the_private_module_holds_the_public_functions(self):
        import importlib

        module = importlib.import_module("RsWaveform._io")

        assert module.load is RsWaveform.load
        assert module.save is RsWaveform.save

    def test_there_is_no_public_io_submodule(self):
        import importlib

        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("RsWaveform.io")
        from RsWaveform import io as imported

        assert imported is io

    def test_the_functions_report_the_root_package_as_their_module(self):
        assert RsWaveform.load.__module__ == "RsWaveform"
        assert RsWaveform.save.__module__ == "RsWaveform"

    def test_the_functions_pickle_by_reference(self):
        import pickle

        assert pickle.loads(pickle.dumps(RsWaveform.load)) is RsWaveform.load  # noqa: S301
        assert pickle.loads(pickle.dumps(RsWaveform.save)) is RsWaveform.save  # noqa: S301

    def test_the_annotations_resolve(self):
        import typing

        assert "source" in typing.get_type_hints(RsWaveform.load)
        assert "target" in typing.get_type_hints(RsWaveform.save)

    def test_a_clean_import_raises_no_warning(self):
        import subprocess
        import sys

        completed = subprocess.run(  # noqa: S603 - fixed arguments
            [sys.executable, "-W", "error", "-c", "import RsWaveform"],
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        )

        assert completed.returncode == 0, completed.stderr


# --------------------------------------------------------------------------------
# streams, as documented in the docstrings of load and save
# --------------------------------------------------------------------------------


class _NonSeekable(io.RawIOBase):
    """A readable stream that cannot seek, like a pipe or a socket."""

    def __init__(self, content: bytes) -> None:
        super().__init__()
        self._content = io.BytesIO(content)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def readinto(self, buffer: Any) -> int:
        chunk = self._content.read(len(buffer))
        buffer[: len(chunk)] = chunk
        return len(chunk)

    def seek(self, *args: Any) -> int:
        raise io.UnsupportedOperation("seek")

    def tell(self) -> int:
        raise io.UnsupportedOperation("tell")


def _saved(waveform: Any, format_: str) -> bytes:
    buffer = io.BytesIO()
    waveform.save(buffer, format=format_)
    return buffer.getvalue()


STREAM_FORMATS = ["wv", "iqw", "iqtar", "npz"]


class TestStreamDocumentation:
    @pytest.mark.parametrize("format_", STREAM_FORMATS)
    def test_a_bytesio_round_trip_after_rewind(self, format_):
        original = _waveform()
        buffer = io.BytesIO()

        with _warns_if_clock_is_lost(format_):
            original.save(buffer, format=format_)
        buffer.seek(0)
        loaded = (
            Waveform.load(buffer, format=format_, clock=original.clock)
            if (format_ == "iqw")
            else Waveform.load(buffer, format=format_)
        )

        np.testing.assert_allclose(loaded.iq, original.iq, atol=3e-5)
        assert float(loaded.clock) == float(original.clock)

    @pytest.mark.parametrize("format_", STREAM_FORMATS)
    def test_files_opened_in_binary_mode_work(self, format_, tmp_path):
        original = _waveform(clock=_storable(format_))
        path = tmp_path / "stream.bin"

        with open(path, "wb") as handle:
            original.save(handle, format=format_)
        with open(path, "rb") as handle:
            loaded = Waveform.load(handle, format=format_)

        assert len(loaded.iq) == len(original.iq)
        assert path.read_bytes() == _saved(original, format_)

    @pytest.mark.parametrize("format_", ["wv", "iqw"])
    def test_wv_and_iqw_read_a_stream_that_cannot_seek(self, format_):
        content = _saved(_waveform(clock=_storable(format_)), format_)

        pipe = io.BufferedReader(_NonSeekable(content))
        from_stream = Waveform.load(pipe, format=format_)

        assert from_stream == Waveform.load(io.BytesIO(content), format=format_)

    def test_multi_segment_wv_reads_a_stream_that_cannot_seek(self):
        content = _saved(MultiSegmentWaveform([_waveform(4, 1), _waveform(6, 2)]), "wv")

        loaded = MultiSegmentWaveform.load(
            io.BufferedReader(_NonSeekable(content)), format="wv"
        )

        assert [len(part.iq) for part in loaded] == [4, 6]

    @pytest.mark.parametrize("format_", ["iqtar", "npz"])
    def test_iqtar_and_npz_raise_unsupported_operation_without_seek(self, format_):
        content = _saved(_waveform(), format_)

        with pytest.raises(io.UnsupportedOperation):
            Waveform.load(io.BufferedReader(_NonSeekable(content)), format=format_)

    @pytest.mark.parametrize("format_", ["iqtar", "npz"])
    def test_reading_the_data_into_a_bytesio_first_works(self, format_):
        content = _saved(_waveform(), format_)
        pipe = io.BufferedReader(_NonSeekable(content))

        loaded = Waveform.load(io.BytesIO(pipe.read()), format=format_)

        np.testing.assert_array_equal(loaded.iq, _waveform().iq)

    def test_a_stream_without_format_gives_the_documented_message(self):
        with pytest.raises(ValueError, match="a stream has no suffix; pass format="):
            Waveform.load(io.BytesIO(b""))
        with pytest.raises(ValueError, match="a stream has no suffix; pass format="):
            _waveform().save(io.BytesIO())

    @pytest.mark.parametrize("format_", ["wv", "iqw", "npz"])
    def test_stream_and_path_write_the_same_bytes(self, format_, tmp_path):
        path = tmp_path / f"same.{format_}"
        waveform = _waveform(clock=_storable(format_))

        waveform.save(path)

        assert path.read_bytes() == _saved(waveform, format_)

    def test_iqtar_stream_and_path_differ_only_in_the_member_names(self, tmp_path):
        import tarfile

        path = tmp_path / "named.iq.tar"
        _waveform().save(path)
        streamed = _saved(_waveform(), "iqtar")

        with tarfile.open(path) as archive:
            from_path = sorted(archive.getnames())
        with tarfile.open(fileobj=io.BytesIO(streamed)) as archive:
            from_stream = sorted(archive.getnames())

        assert from_path == ["named.complex.1ch.float32", "named.xml"]
        assert from_stream == ["data.complex.1ch.float32", "data.xml"]
        assert Waveform.load(path) == Waveform.load(
            io.BytesIO(streamed), format="iqtar"
        )

    def test_a_stream_is_written_at_the_end_of_what_was_written(self):
        buffer = io.BytesIO()

        _waveform().save(buffer, format="wv")

        assert buffer.tell() == len(buffer.getvalue())

    def test_iqw_stores_no_clock_and_loads_the_default(self):
        with pytest.warns(ClockNotStoredWarning, match="iqw stores no clock"):
            content = _saved(_waveform(), "iqw")

        loaded = Waveform.load(io.BytesIO(content), format="iqw")

        assert float(loaded.clock) == 1e9
        given = Waveform.load(io.BytesIO(content), format="iqw", clock=2e6)
        assert float(given.clock) == 2e6

    def test_wv_round_trip_is_not_sample_exact_but_within_one_code(self):
        original = _waveform(256, seed=11)

        loaded = Waveform.load(io.BytesIO(_saved(original, "wv")), format="wv")

        error = np.max(np.abs(loaded.iq - original.iq))
        assert 0 < error <= 3e-5

    def test_wv_clips_each_part_to_full_scale(self):
        big = Waveform(np.array([1.5 + 0j, -2 + 0.25j], dtype=np.complex64), 1e6)

        with pytest.warns(ClippingWarning, match="clipped 2 values"):
            content = _saved(big, "wv")
        loaded = Waveform.load(io.BytesIO(content), format="wv")

        assert np.max(np.abs(loaded.iq.real)) <= 1 + 1e-4
        assert np.max(np.abs(loaded.iq.imag)) <= 1 + 1e-4
        assert loaded.iq[0].real == pytest.approx(1.0, abs=1e-4)

    def test_wv_gain_scales_the_loaded_samples(self):
        original = _waveform(256, seed=11)
        buffer = io.BytesIO()

        original.save(buffer, format="wv", gain=0.5)
        loaded = Waveform.load(io.BytesIO(buffer.getvalue()), format="wv")

        np.testing.assert_allclose(loaded.iq, original.iq * 0.5, atol=3e-5)

    def test_wv_scale_is_deprecated(self):
        with pytest.warns(DeprecationWarning):
            _waveform().save(io.BytesIO(), format="wv", scale=0.5)


# --------------------------------------------------------------------------------
# behavior that the review of the public API asked for
# --------------------------------------------------------------------------------


class _NonSeekableWriter(io.RawIOBase):
    """A writable stream that cannot seek, like a pipe."""

    def __init__(self) -> None:
        super().__init__()
        self.content = bytearray()

    def writable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def write(self, data: Any) -> int:
        self.content += bytes(data)
        return len(data)

    def seek(self, *args: Any) -> int:
        raise io.UnsupportedOperation("seek")

    def tell(self) -> int:
        raise io.UnsupportedOperation("tell")


class TestLoadReturnsTheClosedUnion:
    @pytest.mark.parametrize(
        "path", [SINGLE_WV, MULTI_WV, SINGLE_IQTAR, MULTI_IQTAR, SINGLE_IQW]
    )
    def test_the_result_is_one_of_the_three_model_types_and_saves(self, path, tmp_path):
        loaded = RsWaveform.load(path)

        assert type(loaded) in (Waveform, MultiSegmentWaveform, MultiChannelWaveform)
        RsWaveform.save(loaded, tmp_path / "again.npz")
        assert len(RsWaveform.load(tmp_path / "again.npz").parts) == len(loaded.parts)


class TestContentErrors:
    @pytest.mark.parametrize("format_", ["iqtar", "npz"])
    @pytest.mark.parametrize("content", [b"", b"junk" * 50], ids=["empty", "junk"])
    def test_a_bad_stream_raises_one_error_type_naming_the_format(
        self, format_, content
    ):
        with pytest.raises(RsWaveformError, match=rf"a stream as {format_}") as caught:
            RsWaveform.load(io.BytesIO(content), format=format_)

        assert isinstance(caught.value, RsWaveform.WaveformFileError)
        assert isinstance(caught.value, ValueError)
        assert caught.value.__cause__ is not None

    @pytest.mark.parametrize("format_", ["iqtar", "npz"])
    def test_a_bad_file_names_the_path(self, format_, tmp_path):
        path = tmp_path / f"bad.{format_}"
        path.write_bytes(b"junk" * 50)

        with pytest.raises(RsWaveform.WaveformFileError) as caught:
            RsWaveform.load(path, format=format_)

        assert "bad." in str(caught.value)
        assert f"as {format_}" in str(caught.value)

    def test_the_parse_errors_of_wv_pass_through(self):
        with pytest.raises(WvParseError):
            RsWaveform.load(io.BytesIO(b"junk" * 50), format="wv")

    def test_a_missing_file_is_not_wrapped(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            RsWaveform.load(tmp_path / "missing.npz")

    def test_a_stream_that_cannot_seek_is_not_wrapped(self):
        content = _saved(_waveform(), "iqtar")

        with pytest.raises(io.UnsupportedOperation) as caught:
            RsWaveform.load(io.BufferedReader(_NonSeekable(content)), format="iqtar")

        assert not isinstance(caught.value, RsWaveform.WaveformFileError)


class TestOptionMessages:
    def test_an_unknown_load_option_names_the_format_and_lists_the_options(self):
        with pytest.raises(TypeError) as caught:
            RsWaveform.load(SINGLE_WV, gain=0.5)

        # The hooks that the adapter takes are not listed.
        assert (
            str(caught.value) == "wv load does not take 'gain'; options: dtype, strict"
        )

    def test_an_unknown_save_option_names_the_format_and_lists_the_options(self):
        with pytest.raises(TypeError) as caught:
            _waveform().save(io.BytesIO(), format="iqw", bogus=1, other=2)

        assert str(caught.value) == (
            "iqw save does not take 'bogus', 'other'; options: scale, gain"
        )

    def test_a_registered_adapter_with_kwargs_takes_any_option(self, registry_state):
        _registry.register_adapter(
            _registry.FormatAdapter(
                "fake",
                (Waveform,),
                lambda source, **options: _waveform(),
                lambda target, waveform, **options: None,
                lambda source, **options: {},
            )
        )

        assert isinstance(RsWaveform.load(io.BytesIO(), format="fake", any=1), Waveform)

    def test_an_adapter_function_without_a_signature_takes_any_option(
        self, registry_state
    ):
        class Opaque:
            __signature__ = "not a signature"

            def __call__(self, *args: Any, **options: Any) -> Waveform:
                return _waveform(count=2)

        _registry.register_adapter(
            _registry.FormatAdapter(
                "opaque",
                (Waveform,),
                Opaque(),
                lambda target, waveform, **options: None,
                lambda source, **options: {},
            )
        )

        assert len(Waveform.load(io.BytesIO(), format="opaque", any=1).iq) == 2

    def test_a_name_that_clashes_with_a_positional_only_parameter_is_an_option(self):
        with pytest.raises(TypeError, match="wv load does not take 'source'"):
            RsWaveform.load(SINGLE_WV, source=1)
        with pytest.raises(TypeError, match="wv save does not take 'target'"):
            _waveform().save(io.BytesIO(), format="wv", target=1)

    def test_source_waveform_and_target_are_positional_only(self):
        with pytest.raises(TypeError):
            RsWaveform.load(source=SINGLE_WV)  # ty: ignore[no-matching-overload]
        with pytest.raises(TypeError):
            RsWaveform.save(waveform=_waveform(), target=io.BytesIO(), format="wv")  # ty: ignore[missing-argument]
        with pytest.raises(TypeError):
            Waveform.load(source=SINGLE_WV)  # ty: ignore[missing-argument]


class TestFormatCase:
    @pytest.mark.parametrize("name", ["WV", "Wv", "wV"])
    def test_format_is_case_insensitive_for_load_and_save(self, name):
        buffer = io.BytesIO()

        _waveform().save(buffer, format=name)
        loaded = Waveform.load(io.BytesIO(buffer.getvalue()), format=name)

        assert len(loaded.iq) == 16

    def test_an_unknown_format_keeps_the_name_as_given(self):
        with pytest.raises(ValueError, match="unknown format 'Nope'"):
            RsWaveform.load(io.BytesIO(), format="Nope")

    def test_a_registered_name_is_found_as_given(self, registry_state):
        _registry.register_adapter(
            _registry.FormatAdapter(
                "MixedCase",
                (Waveform,),
                lambda source, **options: _waveform(count=3),
                lambda target, waveform, **options: None,
                lambda source, **options: {},
            )
        )

        assert len(Waveform.load(io.BytesIO(), format="MixedCase").iq) == 3


class TestSaveTargets:
    def test_a_directory_raises_before_anything_is_encoded(self, tmp_path):
        with pytest.raises(IsADirectoryError) as caught:
            _waveform().save(tmp_path)

        assert caught.value.filename == str(tmp_path)
        assert list(tmp_path.iterdir()) == []

    def test_a_failing_replace_names_the_target_not_the_staged_file(
        self, tmp_path, monkeypatch
    ):
        target = tmp_path / "out.wv"

        def refuse(source, destination):
            raise PermissionError(13, "Access is denied", source, destination)

        monkeypatch.setattr("RsWaveform.utility.file_handling.os.replace", refuse)

        with pytest.raises(PermissionError) as caught:
            _waveform().save(target)

        assert caught.value.filename == str(target)
        assert caught.value.filename2 is None
        assert ".rswaveform-" not in str(caught.value)
        assert not target.exists()

    def test_an_error_that_does_not_name_a_staged_file_is_unchanged(
        self, tmp_path, monkeypatch
    ):
        import errno

        def refuse(source, destination):
            raise OSError(errno.ENOSPC, "No space left", "elsewhere")

        monkeypatch.setattr("RsWaveform.utility.file_handling.os.replace", refuse)

        with pytest.raises(OSError) as caught:
            _waveform().save(tmp_path / "out.wv")

        assert caught.value.filename == "elsewhere"

    def test_a_symbolic_link_is_written_through(self, tmp_path):
        real = tmp_path / "real.wv"
        link = tmp_path / "link.wv"
        _waveform(count=4).save(real)
        try:
            link.symlink_to(real)
        except (OSError, NotImplementedError):
            pytest.skip("symbolic links cannot be created here")

        _waveform(count=9).save(link)

        assert link.is_symlink()
        assert len(Waveform.load(real).iq) == 9

    def test_a_dangling_symbolic_link_creates_the_file_it_points_to(self, tmp_path):
        real = tmp_path / "later.wv"
        link = tmp_path / "link.wv"
        try:
            link.symlink_to(real)
        except (OSError, NotImplementedError):
            pytest.skip("symbolic links cannot be created here")

        _waveform().save(link)

        assert link.is_symlink()
        assert real.is_file()

    def test_the_type_guard_rejects_an_object_that_only_looks_like_a_model(self):
        class Duck:
            def parts(self):
                return []

            def save(self, target, **options):
                return None

        with pytest.raises(
            TypeError,
            match=(
                "waveform must be a Waveform, MultiSegmentWaveform or "
                "MultiChannelWaveform, got Duck"
            ),
        ):
            RsWaveform.save(Duck(), io.BytesIO(), format="wv")  # ty: ignore[invalid-argument-type]


class TestSeekableTargets:
    @pytest.mark.parametrize("format_", ["wv", "iqw", "npz"])
    def test_these_formats_write_to_a_stream_that_cannot_seek(self, format_):
        target = _NonSeekableWriter()
        buffered = io.BufferedWriter(target)
        waveform = _waveform(clock=_storable(format_))

        waveform.save(buffered, format=format_)
        buffered.flush()

        written = Waveform.load(io.BytesIO(bytes(target.content)), format=format_)
        expected = Waveform.load(io.BytesIO(_saved(waveform, format_)), format=format_)
        assert written == expected

    def test_iqtar_needs_a_stream_that_can_seek(self):
        with pytest.raises(io.UnsupportedOperation):
            _waveform().save(io.BufferedWriter(_NonSeekableWriter()), format="iqtar")


class TestIqTarDefaults:
    def test_a_saved_archive_holds_only_the_keys_the_waveform_has(self):
        import tarfile

        content = _saved(_waveform(), "iqtar")

        with tarfile.open(fileobj=io.BytesIO(content)) as archive:
            member = next(name for name in archive.getnames() if name.endswith(".xml"))
            handle = archive.extractfile(member)
            assert handle is not None
            text = handle.read().decode()
        assert "CenterFrequency" not in text
        assert "UserData" not in text
