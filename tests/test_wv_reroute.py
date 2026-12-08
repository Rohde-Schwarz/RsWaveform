"""The legacy wv ``Load`` and ``Save`` run on the wv adapter.

The legacy classes keep their behavior while the adapter in ``wv._model`` does the
decoding and encoding. The tests here pin the points where the typed model is stricter
or spells things differently, and the wiring of the hooks that subclasses override.
"""

from __future__ import annotations

import io
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from RsWaveform import codecs, wv
from RsWaveform.errors import WvParseError
from RsWaveform.legacy import Meta, ParentStorage, Storage
from RsWaveform.meta.defaults import DefaultClock
from RsWaveform.model.waveform import Waveform
from RsWaveform.wv import _model

from ._wvhelp import make_wv_from_codes

CODES = np.arange(40, dtype="<i2").reshape(-1, 2) * 37
FIXED_DATE = datetime(2020, 1, 2, 3, 4, 5)


def multi_segment_file(
    *, marker: bytes = b"", clocks: bytes = b"1000000.0,2000000.0"
) -> bytes:
    """Return a wv file with segments of 12 and 8 samples and their own comments."""
    raw = np.ascontiguousarray(CODES, dtype="<i2").tobytes()
    header = (
        b"{TYPE: SMU-MWV}{COPYRIGHT: X}{DATE: 2020-01-02;03:04:05}{SAMPLES: 20}"
        b"{CLOCK: 2000000.0}{MWV_SEGMENT_COUNT: 2}{MWV_SEGMENT_LENGTH: 12,8}"
        b"{MWV_SEGMENT_CLOCK: " + clocks + b"}"
        b"{MWV_SEGMENT_LEVEL_OFFS: -1.0,-2.0,-3.0,-4.0}"
        b"{MWV_SEGMENT0_COMMENT: first}{MWV_SEGMENT1_COMMENT: second}" + marker
    )
    return header + f"{{WAVEFORM-{len(raw) + 1}:#".encode() + raw + b"}"


def samples_of(waveform: object) -> np.ndarray:
    """Return the samples of a single-segment model."""
    assert isinstance(waveform, Waveform)
    return waveform.iq


def single_file(clock: float = 1e6, extra: bytes = b"") -> bytes:
    """Return a wv file with 20 samples; ``extra`` tags go in front of the clock."""
    return make_wv_from_codes(CODES, clock).replace(b"{CLOCK", extra + b"{CLOCK")


def storage(data, **meta) -> Storage:
    """Return a legacy ``Storage`` that holds ``data`` and ``meta``."""
    result = Storage()
    result.data = data
    result.meta.update(meta)
    return result


def parent_of(*storages: Storage) -> ParentStorage:
    """Return a legacy ``ParentStorage`` that holds ``storages``."""
    parent = ParentStorage()
    parent.storages = list(storages)
    return parent


def saved(parent: ParentStorage, **options) -> bytes:
    """Return the bytes of ``wv.Save().save(parent)``."""
    buffer = io.BytesIO()
    wv.Save().save(buffer, parent, **options)
    return buffer.getvalue()


# -- clocks the model refuses ------------------------------------------------------

REFUSED_CLOCKS = ["0", "-5", "nan", "inf", "-inf", "1e400"]


def same_clock(value: float, text: str) -> bool:
    """Return whether ``value`` is the float that the file text spells."""
    expected = float(text)
    return math.isnan(expected) if math.isnan(value) else value == expected


@pytest.mark.parametrize("clock", REFUSED_CLOCKS)
def test_legacy_load_keeps_a_clock_the_model_refuses(clock):
    parent = wv.Load().load(io.BytesIO(single_file(clock)))
    assert same_clock(parent.storages[0].meta["clock"], clock)
    np.testing.assert_array_equal(
        parent.storages[0].data,
        wv.Load().load(io.BytesIO(single_file())).storages[0].data,
    )


@pytest.mark.parametrize("clock", REFUSED_CLOCKS)
def test_legacy_load_in_chunks_keeps_a_clock_the_model_refuses(clock):
    parent = wv.Load().load_in_chunks(io.BytesIO(single_file(clock)), 5, 3)
    assert same_clock(parent.storages[0].meta["clock"], clock)
    assert len(parent.storages[0].data) == 5


@pytest.mark.parametrize("clock", REFUSED_CLOCKS)
def test_the_adapter_stays_strict_about_the_clock(clock):
    with pytest.raises(WvParseError, match="clock"):
        _model.decode(io.BytesIO(single_file(clock)))
    with pytest.raises(WvParseError, match="clock"):
        _model.decode(io.BytesIO(single_file(clock)), count=5, offset=3)


def test_legacy_load_keeps_a_segment_clock_of_zero():
    parent = wv.Load().load(io.BytesIO(multi_segment_file(clocks=b"0,2000000.0")))
    assert [s.meta["clock"] for s in parent.storages] == [0.0, 2e6]
    with pytest.raises(WvParseError, match="segment 0"):
        _model.decode(io.BytesIO(multi_segment_file(clocks=b"0,2000000.0")))


def test_legacy_load_without_a_clock_tag_keeps_the_default_clock():
    content = make_wv_from_codes(CODES).replace(b"{CLOCK: 1000000.0}", b"")
    with pytest.warns(UserWarning, match="CLOCK"):
        parent = wv.Load().load(io.BytesIO(content))
    clock = parent.storages[0].meta["clock"]
    assert isinstance(clock, DefaultClock)
    assert float(clock) == 1e9


# -- the window of load_in_chunks --------------------------------------------------


def test_legacy_negative_window_message_names_samples():
    with pytest.raises(ValueError, match="samples and offset must not be negative"):
        wv.Load().load_in_chunks(io.BytesIO(single_file()), -1, 0)
    with pytest.raises(ValueError, match="samples and offset must not be negative"):
        wv.Load().load_in_chunks(io.BytesIO(single_file()), 1, -1)


def test_adapter_negative_window_message_names_count_and_offset():
    with pytest.raises(ValueError, match="count must not be negative"):
        _model.decode(io.BytesIO(single_file()), count=-1)
    with pytest.raises(ValueError, match="offset must not be negative"):
        _model.decode(io.BytesIO(single_file()), count=1, offset=-1)


def test_legacy_load_in_chunks_still_reads_a_bool_as_an_integer():
    loaded = wv.Load().load_in_chunks(io.BytesIO(single_file()), 3, True)
    full = wv.Load().load(io.BytesIO(single_file())).storages[0].data
    np.testing.assert_array_equal(loaded.storages[0].data, full[1:4])
    with pytest.raises(TypeError, match="offset must be an int, not bool"):
        _model.decode(io.BytesIO(single_file()), count=3, offset=True)


@pytest.mark.parametrize("samples, offset", [(4, 1.0), (4.0, 0), (4, 2.5)])
def test_legacy_load_in_chunks_does_not_apply_the_shared_window_rule(samples, offset):
    with pytest.raises(TypeError) as legacy:
        wv.Load().load_in_chunks(io.BytesIO(single_file()), samples, offset)
    assert "must be an int" not in str(legacy.value)


# -- hooks ------------------------------------------------------------------------


class ReturnsList(wv.Load):
    """A subclass whose ``_extract_iq`` returns a list."""

    @staticmethod
    def _extract_iq(tags, dtype=np.complex64):
        return list(wv.Load._extract_iq(tags, dtype))


class ReturnsReal(wv.Load):
    """A subclass whose ``_extract_iq`` returns a real array."""

    @staticmethod
    def _extract_iq(tags, dtype=np.complex64):
        return wv.Load._extract_iq(tags, dtype).real


class ReturnsColumn(wv.Load):
    """A subclass whose ``_extract_iq`` returns a two-dimensional array."""

    @staticmethod
    def _extract_iq(tags, dtype=np.complex64):
        return wv.Load._extract_iq(tags, dtype).reshape(-1, 1)


@pytest.mark.parametrize(
    "loader, error",
    [(ReturnsList, TypeError), (ReturnsReal, TypeError), (ReturnsColumn, ValueError)],
)
def test_legacy_load_takes_what_the_extract_iq_hook_returns(loader, error):
    content = single_file()
    parent = loader().load(io.BytesIO(content))
    assert len(parent.storages[0].data) == 20
    with pytest.raises(error):
        _model.decode(io.BytesIO(content), extract_iq=loader()._extract_iq)


def test_legacy_load_does_not_copy_the_samples_of_the_hook():
    produced = []

    class Keeps(wv.Load):
        @staticmethod
        def _extract_iq(tags, dtype=np.complex64):
            produced.append(wv.Load._extract_iq(tags, dtype))
            return produced[-1]

    parent = Keeps().load(io.BytesIO(single_file()))
    assert np.shares_memory(parent.storages[0].data, produced[0])


def test_legacy_multi_segment_storages_are_views_of_one_array():
    parent = wv.Load().load(io.BytesIO(multi_segment_file()))
    first, second = (s.data for s in parent.storages)
    assert first.base is not None
    assert first.base is second.base
    assert (len(first), len(second)) == (12, 8)


class ChunkHook(wv.Load):
    """A subclass of 0.5.x that overrides ``_extract_iq_chunks``."""

    calls: list = []

    @staticmethod
    def _extract_iq_chunks(tags, nr_samples, samples_offset):
        ChunkHook.calls.append((sorted(tags), nr_samples, samples_offset))
        return wv.Load._extract_iq(tags) * 2


def test_legacy_load_in_chunks_calls_an_overridden_extract_iq_chunks():
    ChunkHook.calls = []
    plain = wv.Load().load_in_chunks(io.BytesIO(single_file()), 5, 3)
    parent = ChunkHook().load_in_chunks(io.BytesIO(single_file()), 5, 3)
    np.testing.assert_allclose(parent.storages[0].data, plain.storages[0].data * 2)
    ((tag_names, count, offset),) = ChunkHook.calls
    assert (count, offset) == (5, 0)
    assert "waveform" in tag_names


def test_extract_iq_chunks_wins_over_extract_iq_for_a_window_only():
    class Both(ChunkHook):
        @staticmethod
        def _extract_iq(tags, dtype=np.complex64):
            return wv.Load._extract_iq(tags, dtype) * 3

    content = single_file()
    plain = wv.Load().load(io.BytesIO(content)).storages[0].data
    window = Both().load_in_chunks(io.BytesIO(content), 5, 3).storages[0].data
    np.testing.assert_allclose(window, plain[3:8] * 2)
    whole = Both().load(io.BytesIO(content)).storages[0].data
    np.testing.assert_allclose(whole, plain * 3)


def test_extract_iq_override_alone_serves_a_window():
    class Halves(wv.Load):
        @staticmethod
        def _extract_iq(tags, dtype=np.complex64):
            return wv.Load._extract_iq(tags, dtype) * 0.5

    content = single_file()
    plain = wv.Load().load(io.BytesIO(content)).storages[0].data
    window = Halves().load_in_chunks(io.BytesIO(content), 5, 3).storages[0].data
    np.testing.assert_allclose(window, plain[3:8] * 0.5)


def test_an_unchanged_load_does_not_touch_the_deprecated_chunk_hook(recwarn):
    wv.Load().load_in_chunks(io.BytesIO(single_file()), 5, 3)
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


def test_calling_the_stock_chunk_hook_still_warns():
    tags = {"waveform": CODES.tobytes()}
    with pytest.warns(DeprecationWarning, match="_extract_iq_chunks"):
        wv.Load._extract_iq_chunks(tags, 2, 0)


def test_adapter_takes_an_extract_iq_chunks_hook_for_a_window_only():
    ChunkHook.calls = []
    content = single_file()
    plain = _model.decode(io.BytesIO(content))
    hooked = _model.decode(
        io.BytesIO(content),
        count=5,
        offset=3,
        extract_iq_chunks=ChunkHook._extract_iq_chunks,
    )
    np.testing.assert_allclose(samples_of(hooked), samples_of(plain)[3:8] * 2)
    assert len(ChunkHook.calls) == 1
    whole = _model.decode(
        io.BytesIO(content), extract_iq_chunks=ChunkHook._extract_iq_chunks
    )
    np.testing.assert_array_equal(samples_of(whole), samples_of(plain))
    assert len(ChunkHook.calls) == 1


def test_the_stock_chunk_hook_is_no_override(recwarn):
    content = single_file()
    stock = _model.decode(
        io.BytesIO(content),
        count=5,
        offset=3,
        extract_iq_chunks=wv.Load._extract_iq_chunks,
    )
    plain = _model.decode(io.BytesIO(content), count=5, offset=3)
    np.testing.assert_array_equal(samples_of(stock), samples_of(plain))
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


class SpyOn:
    """Replacement for one function of the adapter that records its call."""

    def __init__(self, monkeypatch, name):
        self.calls: list = []
        self.result = object()
        monkeypatch.setattr(_model, name, self)

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


def test_load_calls_the_adapter_and_passes_no_hook_for_an_unchanged_class(monkeypatch):
    spy = SpyOn(monkeypatch, "load_parent")
    assert wv.Load().load("a.wv", strict=True, dtype=np.complex128) is spy.result
    ((args, kwargs),) = spy.calls
    assert args == ("a.wv",)
    assert kwargs == {"strict": True, "dtype": np.complex128, "extract_iq": None}


def test_load_passes_the_bound_hook_of_a_subclass_to_the_adapter(monkeypatch):
    spy = SpyOn(monkeypatch, "load_parent")

    class Instance(wv.Load):
        def _extract_iq(self, tags):  # ty: ignore[incompatible-method-override]
            return np.zeros(1, dtype=np.complex64)

    loader = Instance()
    loader.load("a.wv")
    assert spy.calls[0][1]["extract_iq"] == loader._extract_iq
    assert spy.calls[0][1]["extract_iq"]({}).shape == (1,)

    spy.calls.clear()
    ReturnsList().load("a.wv")
    assert spy.calls[0][1]["extract_iq"] is ReturnsList._extract_iq


def test_load_in_chunks_passes_both_hooks_to_the_adapter(monkeypatch):
    spy = SpyOn(monkeypatch, "load_window_parent")
    assert wv.Load().load_in_chunks("a.wv", 5, 3, strict=True) is spy.result
    ((args, kwargs),) = spy.calls
    assert args == ("a.wv", 5, 3)
    assert kwargs == {"strict": True, "extract_iq": None, "extract_iq_chunks": None}

    spy.calls.clear()
    ChunkHook().load_in_chunks("a.wv", 5, 3)
    assert spy.calls[0][1]["extract_iq_chunks"] is ChunkHook._extract_iq_chunks
    assert spy.calls[0][1]["extract_iq"] is None


def test_load_meta_calls_the_adapter(monkeypatch):
    spy = SpyOn(monkeypatch, "load_meta_parent")
    assert wv.Load().load_meta("a.wv") is spy.result
    assert spy.calls == [(("a.wv",), {})]


def test_save_calls_the_adapter_with_the_resolved_options(monkeypatch):
    spy = SpyOn(monkeypatch, "save_parent")
    parent = parent_of(storage(np.zeros(2, dtype=np.complex64), clock=1e6))
    wv.Save().save("a.wv", parent, gain=0.5, rounding="half_even")
    ((args, kwargs),) = spy.calls
    assert args == ("a.wv", parent)
    assert kwargs == {
        "scale": None,
        "gain": 0.5,
        "rounding": "half_even",
        "prepare_data": None,
        "owner": "Save",
    }


def test_save_passes_an_overridden_prepare_data_to_the_adapter(monkeypatch):
    spy = SpyOn(monkeypatch, "save_parent")

    class Zeroing(wv.Save):
        @staticmethod
        def _prepare_data(data, scale=32767, rounding="half_away"):
            return np.zeros(2 * len(data.data), dtype="<i2")

    Zeroing().save("a.wv", parent_of())
    assert spy.calls[0][1]["prepare_data"] is Zeroing._prepare_data
    assert spy.calls[0][1]["owner"] == "Zeroing"


def test_prepare_data_hook_gets_the_storage_of_the_caller():
    seen = []

    class Records(wv.Save):
        @staticmethod
        def _prepare_data(data, scale=32767, rounding="half_away"):
            seen.append(data)
            return wv.Save._prepare_data(data, scale, rounding)

    samples = np.zeros(4, dtype=np.complex64)
    first, second = storage(samples, clock=1e6), storage(samples[:2], clock=2e6)
    buffer = io.BytesIO()
    Records().save(buffer, parent_of(first))
    assert seen[0] is first
    seen.clear()
    Records().save(buffer, parent_of(first, second))
    assert len(seen) == 1
    assert len(seen[0].data) == 6  # the joined samples of the segments


def test_the_adapter_names_its_hook_when_rounding_is_not_accepted():
    def hook(data, scale):
        return np.zeros(2 * len(data.data), dtype="<i2")

    waveform = _model.decode(io.BytesIO(single_file()))
    with pytest.raises(TypeError, match="the prepare_data hook overrides"):
        _model.encode(io.BytesIO(), waveform, prepare_data=hook, rounding="half_even")


def test_legacy_save_names_the_subclass_when_rounding_is_not_accepted():
    class Old(wv.Save):
        @staticmethod
        def _prepare_data(data, scale=32767):  # ty: ignore[incompatible-method-override]
            return wv.Save._prepare_data(data, scale)

    parent = parent_of(storage(np.zeros(2, dtype=np.complex64), clock=1e6))
    with pytest.raises(TypeError, match="Old overrides _prepare_data"):
        Old().save(io.BytesIO(), parent, rounding="half_even")


# -- metadata that reaches the codec and the file -----------------------------------


class Recording:
    """A payload codec that keeps the metadata it is asked to encode."""

    tags = ("WWAVEFORM",)
    api_version = 1

    def __init__(self):
        self.seen: list[dict] = []

    def decode(self, payload, tags):
        return bytes(payload)

    def encode(self, payload, meta):
        self.seen.append(dict(meta.items()))
        return bytes(payload)


@pytest.fixture
def recording_codec():
    codec = Recording()
    codecs.register_codec(codec)
    yield codec
    codecs.unregister_codec("WWAVEFORM")


def test_the_codec_gets_the_legacy_keys_of_the_storage(recording_codec):
    samples = np.linspace(0.1, 0.5, 6).astype(np.complex64)
    parent = parent_of(
        storage(
            samples,
            clock=1e6,
            date=FIXED_DATE,
            encryption_flag=True,
            level_offs=(-2.0, -1.0),
            marker_mode_1="RESTART",
            scalingfactor=3.0,
        )
    )
    saved(parent)
    (meta,) = recording_codec.seen
    assert meta["level_offs"] == (-2.0, -1.0)
    assert meta["rms"] is None
    assert meta["marker_mode_1"] == "RESTART"
    assert "marker_mode" not in meta
    assert meta["scalingfactor"] == 3.0
    assert "full_scale_volts" not in meta


def test_the_codec_gets_the_meta_of_the_first_segment_with_the_multi_type(
    recording_codec,
):
    samples = np.linspace(0.1, 0.5, 6).astype(np.complex64)
    parent = parent_of(
        storage(
            samples,
            clock=1e6,
            date=FIXED_DATE,
            encryption_flag=True,
            comment="one",
            level_offs=(-2.0, -1.0),
        ),
        storage(samples, clock=2e6, comment="two", level_offs=(-4.0, -3.0)),
    )
    saved(parent)
    (meta,) = recording_codec.seen
    assert meta["type"] == "SMU-MWV"
    assert meta["comment"] == "one"
    assert meta["level_offs"] == (-2.0, -1.0)
    assert meta["clock"] == 1e6


def test_legacy_save_takes_data_that_the_model_refuses():
    reference = np.linspace(0.1, 0.5, 6).astype(np.complex64)
    expected = saved(parent_of(storage(reference, clock=1e6, date=FIXED_DATE)))
    as_list = parent_of(storage(list(reference), clock=1e6, date=FIXED_DATE))
    assert saved(as_list) == expected
    real = parent_of(storage(reference.real, clock=1e6, date=FIXED_DATE))
    assert saved(real) == saved(
        parent_of(storage(reference.real + 0j, clock=1e6, date=FIXED_DATE))
    )


def test_legacy_save_keeps_the_legacy_clock_messages():
    samples = np.zeros(2, dtype=np.complex64)
    with pytest.raises(ValueError, match="Clock is a mandatory parameter!"):
        saved(parent_of(storage(samples, clock=None, date=FIXED_DATE)))
    with pytest.raises(ValueError, match="finite number above zero"):
        saved(parent_of(storage(samples, clock=0, date=FIXED_DATE)))


# -- what a legacy load returns -----------------------------------------------------


def test_legacy_load_returns_legacy_meta_with_its_default_keys():
    parent = wv.Load().load(io.BytesIO(single_file()))
    meta = parent.storages[0].meta
    assert type(meta) is Meta
    assert meta["scalingfactor"] == 1
    assert meta["center_frequency"] == 1e9
    assert meta["marker"] == {}
    assert meta["control_list"] is None


def test_legacy_load_keeps_marker_modes_under_the_legacy_keys():
    extra = b"{MARKER MODE 1: RESTART}{MARKER MODE 3: PULSE}{MARKER LIST 1: 0:3;5:2}"
    meta = wv.Load().load(io.BytesIO(single_file(extra=extra))).storages[0].meta
    assert meta["marker_mode_1"] == "RESTART"
    assert meta["marker_mode_3"] == "PULSE"
    assert "marker_mode" not in meta
    assert meta["marker"] == {"marker_list_1": [[0, 3], [5, 2]]}


def test_legacy_multi_segment_load_gives_each_segment_its_own_marker_dict():
    marker = b"{MARKER LIST 1: 0:3}"
    parent = wv.Load().load(io.BytesIO(multi_segment_file(marker=marker)))
    first, second = (s.meta["marker"] for s in parent.storages)
    assert first == second == {"marker_list_1": [[0, 3]]}
    assert first is not second
    first["marker_list_1"].append([9, 9])
    assert second == {"marker_list_1": [[0, 3]]}


def test_legacy_multi_segment_load_keeps_the_segment_and_file_keys():
    parent = wv.Load().load(io.BytesIO(multi_segment_file()))
    first, second = (s.meta for s in parent.storages)
    assert (first["comment"], second["comment"]) == ("first", "second")
    assert (first["clock"], second["clock"]) == (1e6, 2e6)
    assert (first["rms"], first["peak"]) == (-1.0, -2.0)
    assert (second["rms"], second["peak"]) == (-3.0, -4.0)
    assert first["samples"] == second["samples"] == 20  # the SAMPLES tag of the file
    assert first["type"] == second["type"] == "SMU-MWV"
    assert first["date"] == second["date"] == FIXED_DATE


def test_legacy_load_sets_the_filename_for_a_path_only(tmp_path):
    path = tmp_path / "x.wv"
    path.write_bytes(single_file())
    assert wv.Load().load(str(path)).filename == str(path)
    assert wv.Load().load(path).filename == ""
    assert wv.Load().load(io.BytesIO(single_file())).filename == ""
    assert wv.Load().load_in_chunks(str(path), 3, 0).filename == str(path)


# -- the legacy classes hold no decoder or encoder -----------------------------------

SOURCE = Path(_model.__file__).parent
DECODE_AND_ENCODE_NAMES = [
    "iter_tags",
    "decode_int16_iq",
    "encode_int16_iq",
    "get_codec",
    "frombuffer",
    "open_buffer",
    "read_file_handle",
    "write_file_handle",
    "resolve_wv_scale",
    "strptime",
]


@pytest.mark.parametrize("module", ["load.py", "save.py"])
@pytest.mark.parametrize("name", DECODE_AND_ENCODE_NAMES)
def test_the_legacy_modules_hold_no_decoder_or_encoder(module, name):
    assert name not in (SOURCE / module).read_text(encoding="utf-8")


def test_the_legacy_hooks_decode_the_payload_as_before():
    codes = np.arange(-4, 4, dtype="<i2")
    raw = codes.tobytes()
    expected = (codes[0::2] + 1j * codes[1::2]) / 32767
    plain = wv.Load._extract_iq({"waveform": raw}, np.complex128)
    assert plain.dtype == np.complex128
    np.testing.assert_allclose(plain, expected)
    with pytest.warns(DeprecationWarning, match="_extract_iq_chunks") as caught:
        chunk = wv.Load._extract_iq_chunks({"waveform": raw}, 2, 1)
    np.testing.assert_allclose(chunk, expected[1:3])
    assert caught[0].filename == __file__


def test_the_legacy_prepare_hook_quantizes_as_before():
    data = storage(np.array([0.5 + 0.25j, -1 + 1j], dtype=np.complex64), clock=1e6)
    codes = wv.Save._prepare_data(data)
    assert codes.dtype == np.dtype("<i2")
    assert codes.tolist() == [16384, 8192, -32767, 32767]
    assert wv.Save._prepare_data(data, 32767, "half_even").tolist() == codes.tolist()
