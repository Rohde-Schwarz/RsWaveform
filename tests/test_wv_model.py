"""Behavior of the wv adapter on the typed model.

The contract: ``decode`` reads a wv file into a ``Waveform`` (one segment) or a
``MultiSegmentWaveform`` and ``encode`` writes either one. The bytes and samples are
the ones the legacy ``wv.Load`` and ``wv.Save`` produce, for every reference file and
golden and for every option. The hooks ``extract_iq`` and ``prepare_data`` replace the
payload decode and encode like an override of the legacy subclass hooks does. The
payload codec of an encrypted tag is found through ``codecs.get_codec`` on every call.
"""

from __future__ import annotations

import io
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from RsWaveform import codecs, wv
from RsWaveform.errors import (
    ClippingWarning,
    CodecNotFoundError,
    EncryptionNotSupportedError,
    WvParseError,
    WvSpecWarning,
)
from RsWaveform.legacy import ParentStorage, Storage
from RsWaveform.legacy.meta.defaults import DefaultClock
from RsWaveform.model.multi import MultiChannelWaveform, MultiSegmentWaveform
from RsWaveform.model.waveform import Waveform
from RsWaveform.utility.clock import DEFAULT_CLOCK_WARNING
from RsWaveform.wv import _model

from ._wvhelp import make_wv_from_codes, payload_codes
from .test_legacy_contract import (
    EncryptingSave,
    KwargsSave,
    RecordingLoad,
    RoundingSave,
    TagsOnlyLoad,
    ThirdPartyLoad,
    ThirdPartySave,
    ZeroingSave,
)

DATA = Path(__file__).parent / "data"
GOLDENS = Path(__file__).parent / "goldens"
SINGLE_FILES = [
    DATA / "dummy.wv",
    DATA / "huge_dummy.wv",
    GOLDENS / "single.wv",
    GOLDENS / "single_odd.wv",
]
MULTI_FILES = [DATA / "dummy_mwv.wv"]
ALL_FILES = SINGLE_FILES + MULTI_FILES
NOW = datetime(2026, 1, 2, 3, 4, 5)
FILE_DATE = datetime(2025, 6, 7, 8, 9, 10)


@pytest.fixture(autouse=True)
def fixed_timestamp(monkeypatch):
    """Files without a DATE tag get the timestamp of the storage; pin it."""
    monkeypatch.setattr(ParentStorage, "timestamp", property(lambda self: NOW))


# Helpers: the legacy path and independent builders


def meta_of(values: Any) -> Any:
    """Return a copy of `values` that the type checker takes as typed metadata."""
    return dict(values)


def decode_one(source: Any, **options: Any) -> Waveform:
    result = _model.decode(source, **options)
    assert type(result) is Waveform
    return result


def legacy_load(path: Path, **options: Any) -> ParentStorage:
    return wv.Load().load(str(path), **options)


def legacy_bytes(parent: ParentStorage, **options: Any) -> bytes:
    buffer = io.BytesIO()
    wv.Save().save(buffer, parent, **options)
    return buffer.getvalue()


def adapter_bytes(waveform: Any, **options: Any) -> bytes:
    buffer = io.BytesIO()
    _model.encode(buffer, waveform, **options)
    return buffer.getvalue()


def random_iq(count: int, seed: int = 1, dtype: Any = np.complex64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    real = rng.uniform(-1, 1, count)
    imag = rng.uniform(-1, 1, count)
    return (real + 1j * imag).astype(dtype)


def legacy_storage(iq: np.ndarray, meta: dict[str, Any]) -> Storage:
    storage = Storage(no_defaults=True)
    storage.data = iq
    storage.meta.update(meta)
    return storage


def legacy_parent(*storages: Storage) -> ParentStorage:
    parent = ParentStorage(no_defaults=True)
    parent.storages = list(storages)
    return parent


def single_pair(
    clock: Any = 1e6,
    count: int = 64,
    dtype: Any = np.complex64,
    **meta: Any,
) -> tuple[Waveform, ParentStorage]:
    """Return a waveform and the legacy storages that hold the same values."""
    iq = random_iq(count, dtype=dtype)
    waveform = Waveform(iq, clock, meta_of(meta))
    parent = legacy_parent(legacy_storage(iq, {**meta, "clock": clock}))
    return waveform, parent


def multi_pair(
    clocks: tuple[Any, ...] = (1e6, 2e6),
    lengths: tuple[int, ...] = (16, 32),
    **file_meta: Any,
) -> tuple[MultiSegmentWaveform, ParentStorage]:
    """Return segments with file metadata and the legacy storages for them."""
    parts, storages = [], []
    for index, (clock, count) in enumerate(zip(clocks, lengths, strict=True)):
        iq = random_iq(count, seed=index)
        part_meta = {"comment": f"segment {index}"}
        parts.append(Waveform(iq, clock, meta_of(part_meta)))
        merged = {**file_meta, **part_meta, "clock": clock}
        storages.append(legacy_storage(iq, merged))
    return MultiSegmentWaveform(parts, meta_of(file_meta)), legacy_parent(*storages)


def expected_typed_meta(legacy_meta: Any) -> dict[str, Any]:
    """The decoded metadata: the legacy items without the clock; marker modes folded.

    Written out here so the test does not use the mapping code of the adapter.
    """
    items = dict(legacy_meta.items())
    items.pop("clock")
    modes = {
        int(key[-1]): items.pop(key)
        for key in [key for key in items if re.fullmatch(r"marker_mode_[1-4]", key)]
    }
    if modes:
        items["marker_mode"] = modes
    return items


def assert_same_meta(actual: dict[str, Any], legacy_meta: Any) -> None:
    probe = np.zeros(1, dtype=np.complex64)
    assert Waveform(probe, 1.0, meta_of(actual)) == Waveform(
        probe, 1.0, meta_of(expected_typed_meta(legacy_meta))
    )


def assert_same_typed_meta(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    probe = np.zeros(1, dtype=np.complex64)
    assert Waveform(probe, 1.0, meta_of(actual)) == Waveform(
        probe, 1.0, meta_of(expected)
    )


def wv_bytes_with(extra: bytes, codes: Any = None, clock: float = 1e6) -> bytes:
    codes = np.arange(8, dtype="<i2").reshape(-1, 2) if codes is None else codes
    return make_wv_from_codes(codes, clock).replace(b"{CLOCK", extra + b"{CLOCK")


# The adapter entry


def test_adapter_describes_the_wv_format():
    adapter = _model.ADAPTER
    assert adapter.name == "wv"
    assert adapter.accepted_types == (Waveform, MultiSegmentWaveform)
    assert adapter.decode is _model.decode
    assert adapter.encode is _model.encode
    assert adapter.read_meta is _model.read_meta


@pytest.mark.parametrize(
    "waveform",
    [
        MultiChannelWaveform([Waveform(random_iq(4), 1e6)]),
        random_iq(4),
        "file.wv",
        None,
    ],
    ids=["channels", "array", "str", "none"],
)
def test_encode_rejects_types_the_format_cannot_hold(waveform):
    buffer = io.BytesIO()
    with pytest.raises(TypeError, match="Waveform, MultiSegmentWaveform"):
        _model.encode(buffer, waveform)
    assert buffer.getvalue() == b""


# decode: samples and metadata equal the legacy load


@pytest.mark.parametrize("path", SINGLE_FILES, ids=lambda path: path.name)
def test_decode_single_segment_equals_legacy_load(path):
    legacy = legacy_load(path).storages[0]
    result = decode_one(path)
    assert type(result) is Waveform
    assert result.iq.dtype == legacy.data.dtype == np.complex64
    np.testing.assert_array_equal(result.iq, legacy.data)
    assert result.clock == legacy.meta["clock"]
    assert "clock" not in result.meta
    assert_same_meta(result.meta, legacy.meta)


@pytest.mark.parametrize("path", MULTI_FILES, ids=lambda path: path.name)
def test_decode_multi_segment_equals_legacy_load(path):
    legacy = legacy_load(path)
    result = _model.decode(path)
    assert type(result) is MultiSegmentWaveform
    assert len(result) == len(legacy.storages) > 1
    for part, storage in zip(result.split(), legacy.storages, strict=True):
        np.testing.assert_array_equal(part.iq, storage.data)
        assert part.clock == storage.meta["clock"]
        assert "clock" not in part.meta
        assert_same_meta(part.meta, storage.meta)


def test_decode_multi_segment_keeps_file_keys_on_the_container():
    result = _model.decode(DATA / "dummy_mwv.wv")
    assert isinstance(result, MultiSegmentWaveform)
    assert {"type", "copyright", "date", "reflevel", "samples"} <= set(result.meta)
    for part in result.parts:
        assert set(part.meta) == {"comment", "rms", "peak"}


def test_decode_multi_segment_with_different_clocks_and_comments():
    model, parent = multi_pair(
        clocks=(1e6, 2e6, 4e6),
        lengths=(16, 8, 24),
        copyright="tester",
        date=FILE_DATE,
    )
    result = _model.decode(io.BytesIO(legacy_bytes(parent)))
    assert isinstance(result, MultiSegmentWaveform)
    assert [part.clock for part in result.parts] == [1e6, 2e6, 4e6]
    assert [len(part.iq) for part in result.parts] == [16, 8, 24]
    assert [part.meta["comment"] for part in result.parts] == [
        "segment 0",
        "segment 1",
        "segment 2",
    ]
    assert result.meta["copyright"] == "tester"
    assert result.meta["date"] == FILE_DATE
    expected = np.concatenate([part.iq for part in model.parts])
    got = np.concatenate([part.iq for part in result.parts])
    # The file stores int16 codes: the samples agree to the code step.
    np.testing.assert_allclose(got, expected, atol=1 / 32767)


def test_decode_single_segment_file_with_segment_count_one_is_a_waveform():
    content = wv_bytes_with(b"{MWV_SEGMENT_COUNT: 1}")
    assert type(_model.decode(io.BytesIO(content))) is Waveform


def test_decode_complex128():
    legacy = legacy_load(GOLDENS / "single.wv", dtype=np.complex128).storages[0]
    result = decode_one(GOLDENS / "single.wv", dtype=np.complex128)
    assert result.iq.dtype == np.complex128
    np.testing.assert_array_equal(result.iq, legacy.data)


def test_decode_golden_codes_independent_of_the_legacy_decoder():
    codes = np.load(GOLDENS / "single.codes.npy")
    result = decode_one(GOLDENS / "single.wv")
    expected = (codes[:, 0] + 1j * codes[:, 1]) / 32767.0
    np.testing.assert_allclose(result.iq, expected, rtol=0, atol=1e-6)


def test_decode_marker_modes_become_a_dict():
    content = wv_bytes_with(b"{MARKER MODE 1: REGULAR}{MARKER MODE 3: UNCHANGED}")
    result = decode_one(io.BytesIO(content))
    assert result.meta["marker_mode"] == {1: "REGULAR", 3: "UNCHANGED"}
    assert "marker_mode_1" not in result.meta


def test_decode_keeps_unknown_tags():
    content = wv_bytes_with(b"{OWNER: R&S}")
    result = decode_one(io.BytesIO(content))
    assert ("OWNER", b"R&S") in result.meta["unknown_tags"]


def test_decode_empty_waveform():
    content = make_wv_from_codes(np.zeros((0, 2), dtype="<i2"))
    result = decode_one(io.BytesIO(content))
    assert isinstance(result, Waveform)
    assert result.iq.shape == (0,)


@pytest.mark.parametrize("kind", ["path", "str", "stream"])
def test_decode_accepts_paths_and_binary_streams(kind):
    path = GOLDENS / "single_odd.wv"
    source: Any = {
        "path": path,
        "str": str(path),
        "stream": io.BytesIO(path.read_bytes()),
    }[kind]
    expected = legacy_load(path).storages[0]
    np.testing.assert_array_equal(decode_one(source).iq, expected.data)


# decode: errors and warnings


def test_decode_missing_clock_keeps_the_default_clock_and_warns():
    content = make_wv_from_codes(np.zeros((2, 2), dtype="<i2"))
    content = content.replace(b"{CLOCK: 1000000.0}", b"")
    with pytest.warns(WvSpecWarning, match="CLOCK"):
        result = decode_one(io.BytesIO(content))
    assert isinstance(result.clock, DefaultClock)
    assert float(result.clock) == 1e9


def test_decode_strict_raises_on_a_spec_deviation():
    content = make_wv_from_codes(np.zeros((2, 2), dtype="<i2"))
    content = content.replace(b"{CLOCK: 1000000.0}", b"")
    with pytest.raises(WvParseError, match="CLOCK"):
        decode_one(io.BytesIO(content), strict=True)


@pytest.mark.parametrize("clock", [0, -5, float("nan"), float("inf")])
def test_decode_invalid_clock_is_a_parse_error(clock):
    content = make_wv_from_codes(np.zeros((2, 2), dtype="<i2"), clock=clock)
    with pytest.raises(WvParseError, match="clock") as info:
        decode_one(io.BytesIO(content))
    assert isinstance(info.value, ValueError)


@pytest.mark.parametrize(
    "content",
    [b"", b"{TYPE", b"{TYPE: SMU-WV,0}", make_wv_from_codes(np.zeros((2, 2)))[:-3]],
)
def test_decode_damaged_file_raises_the_legacy_parse_error(content):
    with pytest.raises(WvParseError):
        decode_one(io.BytesIO(content))


# decode: offset and count


@pytest.mark.parametrize(
    ("offset", "count"),
    [(0, 10), (5, 100), (2000, 48), (2040, 100), (0, 5000), (10_000, 3), (7, 0)],
)
def test_decode_window_equals_legacy_chunk_load(offset, count):
    path = GOLDENS / "single.wv"
    legacy = wv.Load().load_in_chunks(str(path), count, offset).storages[0]
    result = decode_one(path, offset=offset, count=count)
    assert type(result) is Waveform
    np.testing.assert_array_equal(result.iq, legacy.data)
    assert result.clock == legacy.meta["clock"]
    assert_same_meta(result.meta, legacy.meta)


def test_decode_window_is_a_slice_of_the_full_decode():
    full = decode_one(GOLDENS / "single.wv")
    window = decode_one(GOLDENS / "single.wv", offset=100, count=50)
    np.testing.assert_array_equal(window.iq, full.iq[100:150])


def test_decode_count_alone_reads_from_the_start():
    path = GOLDENS / "single.wv"
    legacy = wv.Load().load_in_chunks(str(path), 7, 0).storages[0]
    result = decode_one(path, count=7)
    np.testing.assert_array_equal(result.iq, legacy.data)
    assert len(result.iq) == 7


@pytest.mark.parametrize("offset", [1, 100, 2047, 2048, 5000])
def test_decode_offset_alone_reads_to_the_end(offset):
    full = decode_one(GOLDENS / "single.wv")
    result = decode_one(GOLDENS / "single.wv", offset=offset)
    assert type(result) is Waveform
    np.testing.assert_array_equal(result.iq, full.iq[offset:])
    assert result.clock == full.clock
    assert_same_typed_meta(result.meta, full.meta)


@pytest.mark.parametrize("offset", [1, 4096, 100_000, 100_030, 200_000])
def test_decode_offset_alone_cuts_a_file_of_more_than_one_chunk(offset):
    path = DATA / "huge_dummy.wv"
    full = decode_one(path)
    assert len(full.iq) == 100_030
    result = decode_one(path, offset=offset)
    np.testing.assert_array_equal(result.iq, full.iq[offset:])
    assert len(result.iq) == max(0, 100_030 - offset)
    assert_same_typed_meta(result.meta, full.meta)


def test_decode_offset_alone_keeps_the_control_list_and_the_encryption_flag():
    full = decode_one(DATA / "dummy.wv")
    assert full.meta["control_list"] is not None
    assert "encryption_flag" in full.meta
    result = decode_one(DATA / "dummy.wv", offset=10)
    np.testing.assert_array_equal(result.iq, full.iq[10:])
    assert_same_typed_meta(result.meta, full.meta)


def test_decode_offset_alone_works_for_complex128():
    waveform, _ = single_pair(count=300, dtype=np.complex128, comment="wide")
    content = adapter_bytes(waveform)
    full = decode_one(io.BytesIO(content), dtype=np.complex128)
    result = decode_one(io.BytesIO(content), dtype=np.complex128, offset=100)
    assert result.iq.dtype == np.complex128
    np.testing.assert_array_equal(result.iq, full.iq[100:])
    assert_same_typed_meta(result.meta, full.meta)


def test_decode_offset_alone_works_for_an_encrypted_file(reverse_codec):
    content, waveform = encrypted_file(comment="secret")
    full = decode_one(io.BytesIO(content))
    result = decode_one(io.BytesIO(content), offset=20)
    np.testing.assert_array_equal(result.iq, full.iq[20:])
    np.testing.assert_allclose(result.iq, waveform.iq[20:], atol=1 / 32767)
    assert result.meta["encryption_flag"] is True
    assert_same_typed_meta(result.meta, full.meta)


def test_decode_offset_alone_equals_the_chunk_load_of_the_rest():
    path = GOLDENS / "single_odd.wv"
    legacy = wv.Load().load_in_chunks(str(path), 1001 - 10, 10).storages[0]
    np.testing.assert_array_equal(decode_one(path, offset=10).iq, legacy.data)


def test_decode_window_with_none_values_is_the_full_decode():
    full = decode_one(GOLDENS / "single.wv")
    same = decode_one(GOLDENS / "single.wv", offset=None, count=None)
    np.testing.assert_array_equal(same.iq, full.iq)


def test_decode_window_accepts_numpy_integers():
    full = decode_one(GOLDENS / "single.wv")
    window = decode_one(GOLDENS / "single.wv", offset=np.int32(4), count=np.uint8(6))
    np.testing.assert_array_equal(window.iq, full.iq[4:10])


@pytest.mark.parametrize(
    "options",
    [
        {"offset": -1, "count": 3},
        {"offset": 0, "count": -1},
        {"offset": -1},
        {"count": -1},
    ],
)
def test_decode_window_rejects_negative_values(options):
    with pytest.raises(ValueError, match="negative"):
        decode_one(GOLDENS / "single.wv", **options)


@pytest.mark.parametrize(
    "options",
    [
        {"offset": 1.0},
        {"count": 2.0},
        {"offset": True},
        {"count": False},
        {"offset": np.bool_(True)},
        {"offset": "1"},
    ],
    ids=repr,
)
def test_decode_window_rejects_values_that_are_not_integers(options):
    with pytest.raises(TypeError, match="offset|count"):
        decode_one(GOLDENS / "single.wv", **options)


def test_decode_window_is_checked_before_the_file_is_read():
    with pytest.raises(TypeError, match="offset"):
        decode_one("no/such/file.wv", offset=1.5)
    with pytest.raises(ValueError, match="count"):
        decode_one("no/such/file.wv", count=-1)


@pytest.mark.parametrize("options", [{"offset": 0, "count": 1}, {"offset": 1}])
def test_decode_window_honors_strict(options):
    content = make_wv_from_codes(np.zeros((4, 2), dtype="<i2"))
    content = content.replace(b"{CLOCK: 1000000.0}", b"")
    with pytest.raises(WvParseError, match="CLOCK"):
        decode_one(io.BytesIO(content), strict=True, **options)
    with pytest.warns(WvSpecWarning, match="CLOCK"):
        decode_one(io.BytesIO(content), **options)


def test_decode_window_is_complex64_only():
    with pytest.raises(ValueError, match="complex64"):
        decode_one(GOLDENS / "single.wv", offset=0, count=4, dtype=np.complex128)
    window = decode_one(
        GOLDENS / "single.wv", offset=0, count=4, dtype=np.dtype("complex64")
    )
    assert window.iq.dtype == np.complex64


@pytest.mark.parametrize("options", [{"offset": 0, "count": 10}, {"offset": 1}])
def test_decode_window_of_a_multi_segment_file_raises(options):
    with pytest.raises(ValueError, match="multi segment"):
        _model.decode(DATA / "dummy_mwv.wv", **options)


def test_decode_window_of_an_encrypted_file_raises(reverse_codec):
    waveform, _ = single_pair(encryption_flag=True)
    content = adapter_bytes(waveform)
    with pytest.raises(EncryptionNotSupportedError):
        decode_one(io.BytesIO(content), offset=0, count=2)


# read_meta


@pytest.mark.parametrize("path", SINGLE_FILES, ids=lambda path: path.name)
def test_read_meta_equals_legacy_meta_only_load(path):
    legacy = wv.Load().load_meta(str(path)).storages[0].meta
    meta = _model.read_meta(path)
    assert isinstance(meta, dict)
    assert meta["clock"] == legacy["clock"]
    probe = np.zeros(1, dtype=np.complex64)
    expected = {**expected_typed_meta(legacy), "clock": legacy["clock"]}
    assert Waveform(probe, 1.0, meta) == Waveform(probe, 1.0, meta_of(expected))


def test_read_meta_does_not_decode_samples(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("samples were decoded")

    monkeypatch.setattr(wv.Load, "_extract_iq", staticmethod(fail))
    assert (_model.read_meta(DATA / "huge_dummy.wv")["samples"] or 0) > 0


# encode: bytes equal the legacy save


@pytest.mark.parametrize("path", ALL_FILES, ids=lambda path: path.name)
def test_encode_of_a_decoded_reference_file_equals_the_legacy_save(path):
    expected = legacy_bytes(legacy_load(path))
    assert adapter_bytes(_model.decode(path)) == expected


@pytest.mark.parametrize("name", ["single", "single_odd"])
def test_encode_of_a_decoded_golden_keeps_the_codes(name):
    codes = np.load(GOLDENS / f"{name}.codes.npy")
    result = adapter_bytes(decode_one(GOLDENS / f"{name}.wv"))
    np.testing.assert_array_equal(payload_codes(result), codes)


OPTIONS = [
    {},
    {"gain": 0.5},
    {"gain": 1.0},
    {"rounding": "half_even"},
    {"rounding": "half_up"},
    {"gain": 0.25, "rounding": "half_even"},
]
OPTION_IDS = ["default", "gain-half", "gain-one", "even", "up", "gain-quarter-even"]


@pytest.mark.parametrize("options", OPTIONS, ids=OPTION_IDS)
@pytest.mark.parametrize("path", [SINGLE_FILES[0], SINGLE_FILES[3], MULTI_FILES[0]])
def test_encode_options_equal_the_legacy_save_for_files(path, options):
    legacy = legacy_load(path)
    expected = legacy_bytes(legacy, **options)
    assert adapter_bytes(_model.decode(path), **options) == expected


@pytest.mark.parametrize("options", OPTIONS, ids=OPTION_IDS)
@pytest.mark.parametrize(
    "meta",
    [{}, {"comment": "c", "copyright": "x", "date": FILE_DATE, "reflevel": -3.5}],
    ids=["bare", "tagged"],
)
def test_encode_options_equal_the_legacy_save_for_built_waveforms(options, meta):
    waveform, parent = single_pair(**meta)
    assert adapter_bytes(waveform, **options) == legacy_bytes(parent, **options)


@pytest.mark.parametrize("options", OPTIONS, ids=OPTION_IDS)
def test_encode_options_equal_the_legacy_save_for_built_segments(options):
    segments, parent = multi_pair(copyright="x", date=FILE_DATE, reflevel=-1.0)
    assert adapter_bytes(segments, **options) == legacy_bytes(parent, **options)


def test_encode_levels_follow_the_gain_like_the_legacy_save():
    waveform, parent = single_pair()
    full = adapter_bytes(waveform)
    half = adapter_bytes(waveform, gain=0.5)
    assert full != half
    assert half == legacy_bytes(parent, gain=0.5)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_encode_equals_the_legacy_save_for_both_complex_dtypes(dtype):
    waveform, parent = single_pair(dtype=dtype, comment="d")
    assert adapter_bytes(waveform) == legacy_bytes(parent)


@pytest.mark.parametrize("clock", [1e6, np.float32(2e6), np.float64(3e6), 4000000])
def test_encode_clock_types_equal_the_legacy_save(clock):
    waveform, parent = single_pair(clock=clock)
    assert adapter_bytes(waveform) == legacy_bytes(parent)


def test_encode_scale_is_deprecated_like_in_the_legacy_save():
    waveform, parent = single_pair()
    with pytest.warns(DeprecationWarning, match="scale"):
        expected = legacy_bytes(parent, scale=32768, rounding="half_even")
    with pytest.warns(DeprecationWarning, match="scale"):
        got = adapter_bytes(waveform, scale=32768, rounding="half_even")
    assert got == expected


def test_encode_rounding_modes_decide_the_ties():
    # scale 2 maps 0.25 to the tie 0.5 and -0.25 to -0.5
    waveform = Waveform(np.array([0.25 - 0.25j], dtype=np.complex64), 1e6)

    def codes(rounding: str) -> list[int]:
        with pytest.warns(DeprecationWarning):
            content = adapter_bytes(waveform, scale=2, rounding=rounding)
        return payload_codes(content).ravel().tolist()

    assert codes("half_away") == [1, -1]
    assert codes("half_up") == [1, 0]
    assert codes("half_even") == [0, 0]


def test_encode_scale_and_gain_together_raise():
    waveform, _ = single_pair()
    with pytest.raises(ValueError, match="scale or gain"):
        _model.encode(io.BytesIO(), waveform, scale=1, gain=0.5)


@pytest.mark.parametrize("gain", [0, -0.5, 1.5, float("nan")])
def test_encode_rejects_a_gain_outside_zero_to_one(gain):
    waveform, _ = single_pair()
    buffer = io.BytesIO()
    with pytest.raises(ValueError, match="gain"):
        _model.encode(buffer, waveform, gain=gain)
    assert buffer.getvalue() == b""


def test_encode_rejects_an_unknown_rounding_mode_and_writes_nothing():
    waveform, _ = single_pair()
    buffer = io.BytesIO()
    with pytest.raises(ValueError, match="rounding"):
        _model.encode(buffer, waveform, rounding="up")
    assert buffer.getvalue() == b""


def test_encode_segment_collection_with_one_part_writes_a_single_segment_file():
    waveform, _ = single_pair(comment="one")
    collection = MultiSegmentWaveform([waveform])
    assert adapter_bytes(collection) == adapter_bytes(waveform)
    assert b"MWV_SEGMENT_COUNT" not in adapter_bytes(collection)


def test_encode_accepts_subclasses():
    class Tagged(Waveform):
        pass

    class Segments(MultiSegmentWaveform):
        pass

    waveform, _ = single_pair()
    tagged = Tagged(waveform.iq, waveform.clock, meta_of(waveform.meta))
    assert adapter_bytes(tagged) == adapter_bytes(waveform)
    segments, _ = multi_pair()
    again = Segments(list(segments.parts), meta_of(segments.meta))
    assert adapter_bytes(again) == adapter_bytes(segments)


def test_encode_file_metadata_applies_to_all_segments_and_the_part_wins():
    iq = random_iq(8)
    segments = MultiSegmentWaveform(
        [Waveform(iq, 1e6, {"comment": "a"}), Waveform(iq, 2e6, {"comment": "b"})],
        {"copyright": "file", "comment": "file comment"},
    )
    content = adapter_bytes(segments)
    assert b"{COPYRIGHT:file}" in content
    assert b"{MWV_SEGMENT0_COMMENT:a}" in content
    assert b"{MWV_SEGMENT1_COMMENT:b}" in content


def test_encode_writes_the_typed_level_keys_like_the_legacy_level_entry():
    iq = random_iq(8)
    typed = Waveform(iq, 1e6, {"rms": -3.0, "peak": -1.0})
    legacy = legacy_parent(
        legacy_storage(iq, {"clock": 1e6, "level_offs": (-3.0, -1.0)})
    )
    assert adapter_bytes(typed) == legacy_bytes(legacy)


def test_encode_does_not_change_the_model():
    waveform, _ = single_pair(comment="keep", marker_mode={1: "REGULAR"})
    before = (waveform.iq.copy(), dict(waveform.meta), waveform.clock)
    adapter_bytes(waveform, gain=0.5)
    np.testing.assert_array_equal(waveform.iq, before[0])
    assert waveform.meta == before[1]
    assert waveform.clock == before[2]


def test_encode_missing_clock_default_warns_and_writes_one_gigahertz():
    iq = random_iq(8)
    waveform = Waveform(iq, DefaultClock(1e9))
    parent = legacy_parent(legacy_storage(iq, {"clock": DefaultClock(1e9)}))
    with pytest.warns(UserWarning, match=DEFAULT_CLOCK_WARNING) as caught:
        got = adapter_bytes(waveform)
    assert len([w for w in caught if DEFAULT_CLOCK_WARNING in str(w.message)]) == 1
    with pytest.warns(UserWarning, match=DEFAULT_CLOCK_WARNING):
        expected = legacy_bytes(parent)
    assert got == expected


def test_encode_with_a_set_clock_does_not_warn(recwarn):
    waveform, _ = single_pair(clock=2e6)
    adapter_bytes(waveform)
    assert not [w for w in recwarn if DEFAULT_CLOCK_WARNING in str(w.message)]


def test_encode_to_a_path_and_a_stream_write_the_same_bytes(tmp_path):
    waveform, _ = single_pair(comment="p")
    for target in (tmp_path / "a.wv", str(tmp_path / "b.wv")):
        _model.encode(target, waveform)
    assert (tmp_path / "a.wv").read_bytes() == adapter_bytes(waveform)
    assert (tmp_path / "b.wv").read_bytes() == adapter_bytes(waveform)


def test_failed_encode_leaves_no_file(tmp_path):
    bad = Waveform(np.array([np.nan + 0j], dtype=np.complex64), 1e6)
    target = tmp_path / "bad.wv"
    with pytest.raises(ValueError, match="finite"):
        _model.encode(target, bad)
    assert not target.exists()


def test_round_trip_through_the_adapter_keeps_the_samples_to_one_code_step():
    waveform, _ = single_pair(comment="rt", date=FILE_DATE)
    result = decode_one(io.BytesIO(adapter_bytes(waveform)))
    np.testing.assert_allclose(result.iq, waveform.iq, atol=1 / 32767)
    assert result.clock == waveform.clock
    assert result.meta["comment"] == "rt"
    assert result.meta["date"] == FILE_DATE


# The split of file and segment metadata


def test_file_and_part_meta_moves_equal_file_keys_to_the_container():
    metas = [
        {"type": "SMU-MWV", "copyright": "x", "clock": 1.0, "comment": "same"},
        {"type": "SMU-MWV", "copyright": "x", "clock": 2.0, "comment": "same"},
    ]
    file_meta, parts = _model._file_and_part_meta(metas)
    assert file_meta == {"type": "SMU-MWV", "copyright": "x"}
    assert parts == [
        {"clock": 1.0, "comment": "same"},
        {"clock": 2.0, "comment": "same"},
    ]


def test_file_and_part_meta_keeps_a_differing_or_missing_key_on_the_parts():
    metas = [
        {"copyright": "x", "date": 1, "extra": True},
        {"copyright": "y", "date": 1},
        {"copyright": "x", "date": 1},
    ]
    file_meta, parts = _model._file_and_part_meta(metas)
    assert file_meta == {"date": 1}
    assert parts == [
        {"copyright": "x", "extra": True},
        {"copyright": "y"},
        {"copyright": "x"},
    ]


def test_file_and_part_meta_keeps_a_key_with_the_value_none_on_the_parts_that_hold_it():
    file_meta, parts = _model._file_and_part_meta([{"extra": None}, {}])
    assert file_meta == {}
    assert parts == [{"extra": None}, {}]
    file_meta, parts = _model._file_and_part_meta([{"extra": None}, {"extra": None}])
    assert file_meta == {"extra": None}
    assert parts == [{}, {}]


def test_file_and_part_meta_compares_arrays_and_nested_values_by_value():
    metas = [
        {"control_list": np.array([True, False]), "marker": {"a": [[1, 2]]}, "rms": 1},
        {"control_list": np.array([True, False]), "marker": {"a": [[1, 2]]}, "rms": 1},
    ]
    file_meta, parts = _model._file_and_part_meta(metas)
    assert set(file_meta) == {"control_list", "marker"}
    assert parts == [{"rms": 1}, {"rms": 1}]


def test_file_and_part_meta_with_one_segment_moves_the_file_keys():
    file_meta, parts = _model._file_and_part_meta(
        [{"type": "t", "clock": 1.0, "rms": 0.0, "peak": 0.0, "comment": "c"}]
    )
    assert file_meta == {"type": "t"}
    assert parts == [{"clock": 1.0, "rms": 0.0, "peak": 0.0, "comment": "c"}]


# Hooks: extract_iq


class _Reverse:
    """Test codec for the encrypted tag: the stored bytes are reversed."""

    tags = ("WWAVEFORM",)
    api_version = 1

    def __init__(self) -> None:
        self.decoded: list[dict[str, Any]] = []
        self.encoded: list[dict[str, Any]] = []

    def decode(self, payload, tags):
        self.decoded.append(dict(tags))
        return bytes(payload)[::-1]

    def encode(self, payload, meta):
        self.encoded.append(dict(meta.items()))
        return bytes(payload)[::-1]


class _Xor(_Reverse):
    """A second test codec, to see which codec was used."""

    def decode(self, payload, tags):
        return bytes(b ^ 0x5A for b in payload)

    def encode(self, payload, meta):
        return bytes(b ^ 0x5A for b in payload)


@pytest.fixture
def reverse_codec():
    codec = _Reverse()
    codecs.register_codec(codec, replace=True)
    yield codec
    codecs.unregister_codec("WWAVEFORM")


def encrypted_file(**meta: Any) -> tuple[bytes, Waveform]:
    """Return an encrypted wv file and its source, without the codec registry.

    The file is a plain one with the tag renamed to ``WWAVEFORM`` and the payload
    reversed, which is what the reverse codec stores.
    """
    waveform, _ = single_pair(encryption_flag=True, **meta)
    plain = adapter_bytes(Waveform(waveform.iq, waveform.clock, meta_of(meta)))
    match = re.search(rb"\{WAVEFORM-(\d+):#", plain)
    assert match
    end = match.end() + int(match.group(1)) - 1
    payload = plain[match.end() : end][::-1]
    content = (
        plain[: match.start()]
        + b"{WWAVEFORM-"
        + plain[match.start() + 10 : match.end()]
    )
    return content + payload + plain[end:], waveform


def test_extract_iq_hook_replaces_the_payload_decode():
    seen: list[dict[str, Any]] = []

    def double(tags):
        seen.append(dict(tags))
        return 2 * wv.Load._extract_iq(tags)

    stock = decode_one(GOLDENS / "single.wv")
    result = decode_one(GOLDENS / "single.wv", extract_iq=double)
    np.testing.assert_array_equal(result.iq, 2 * stock.iq)
    assert isinstance(seen[0]["waveform"], bytes)
    assert result.meta == stock.meta


def test_extract_iq_hook_equals_the_legacy_subclass_override():
    class DoubleLoad(wv.Load):
        @staticmethod
        def _extract_iq(tags):  # ty: ignore[incompatible-method-override]
            return 2 * wv.Load._extract_iq(tags)

    legacy = DoubleLoad().load(str(GOLDENS / "single.wv")).storages[0]
    result = decode_one(
        GOLDENS / "single.wv", extract_iq=lambda tags: 2 * wv.Load._extract_iq(tags)
    )
    np.testing.assert_array_equal(result.iq, legacy.data)


CONTRACT_LOADS = [ThirdPartyLoad, TagsOnlyLoad, RecordingLoad]
CONTRACT_SAVES = [
    ThirdPartySave,
    KwargsSave,
    RoundingSave,
    ZeroingSave,
    EncryptingSave,
]


@pytest.mark.parametrize("load_cls", CONTRACT_LOADS, ids=lambda cls: cls.__name__)
def test_extract_iq_hook_equals_the_contract_load_subclass(load_cls):
    path = GOLDENS / "single.wv"
    legacy_loader, hook_loader = load_cls(), load_cls()
    legacy = legacy_loader.load(str(path)).storages[0]
    result = decode_one(path, extract_iq=hook_loader._extract_iq)
    np.testing.assert_array_equal(result.iq, legacy.data)
    assert result.clock == legacy.meta["clock"]
    assert getattr(hook_loader, "seen", b"") == getattr(legacy_loader, "seen", b"")


def test_extract_iq_hook_of_the_contract_gets_the_dtype_like_the_load_subclass():
    path = GOLDENS / "single.wv"
    legacy = ThirdPartyLoad().load(str(path), dtype=np.complex128).storages[0]
    result = decode_one(
        path, extract_iq=ThirdPartyLoad._extract_iq, dtype=np.complex128
    )
    assert result.iq.dtype == np.complex128
    np.testing.assert_array_equal(result.iq, legacy.data)
    with pytest.raises(TypeError):
        TagsOnlyLoad().load(str(path), dtype=np.complex128)
    with pytest.raises(TypeError):
        decode_one(path, extract_iq=TagsOnlyLoad()._extract_iq, dtype=np.complex128)


def test_extract_iq_hook_with_only_tags_works_for_the_default_dtype():
    calls: list[dict[str, Any]] = []

    def hook(tags, **options):
        calls.append(options)
        return wv.Load._extract_iq(tags, **options)

    decode_one(GOLDENS / "single.wv", extract_iq=hook)
    assert calls == [{}]
    only_tags = decode_one(
        GOLDENS / "single.wv", extract_iq=lambda tags: wv.Load._extract_iq(tags)
    )
    assert only_tags.iq.dtype == np.complex64


def test_extract_iq_hook_gets_the_dtype_only_when_it_is_not_complex64():
    calls: list[dict[str, Any]] = []

    def hook(tags, **options):
        calls.append(options)
        return wv.Load._extract_iq(tags, **options)

    result = decode_one(GOLDENS / "single.wv", extract_iq=hook, dtype=np.complex128)
    assert calls == [{"dtype": np.complex128}]
    assert result.iq.dtype == np.complex128


def test_extract_iq_hook_with_only_tags_fails_for_another_dtype():
    with pytest.raises(TypeError):
        decode_one(
            GOLDENS / "single.wv",
            extract_iq=lambda tags: wv.Load._extract_iq(tags),
            dtype=np.complex128,
        )


def test_extract_iq_hook_receives_the_window_of_a_chunk_load():
    lengths: list[int] = []

    def hook(tags):
        lengths.append(len(tags["waveform"]))
        return wv.Load._extract_iq(tags)

    result = decode_one(GOLDENS / "single.wv", extract_iq=hook, offset=10, count=5)
    assert lengths == [20]
    assert len(result.iq) == 5


def test_extract_iq_hook_exceptions_propagate():
    def fail(tags):
        raise RuntimeError("hook failed")

    with pytest.raises(RuntimeError, match="hook failed"):
        decode_one(GOLDENS / "single.wv", extract_iq=fail)


@pytest.mark.parametrize(
    ("result", "error", "message"),
    [
        (lambda: [0j] * 2048, TypeError, "numpy.ndarray"),
        (lambda: np.zeros(2048, dtype=np.float32), TypeError, "complex"),
        (lambda: np.zeros(2048, dtype=np.int16), TypeError, "complex"),
        (lambda: np.zeros((2048, 1), dtype=np.complex64), ValueError, "1-D"),
    ],
    ids=["list", "float", "int", "two-dimensional"],
)
def test_extract_iq_hook_must_return_a_one_dimensional_complex_array(
    result, error, message
):
    with pytest.raises(error, match=message):
        decode_one(GOLDENS / "single.wv", extract_iq=lambda tags: result())


def test_extract_iq_hook_may_return_complex128_for_the_default_dtype():
    result = decode_one(
        GOLDENS / "single.wv",
        extract_iq=lambda tags: np.zeros(2048, dtype=np.complex128),
    )
    assert result.iq.dtype == np.complex128


def test_decode_runs_the_codec_of_an_encrypted_file(reverse_codec):
    content, waveform = encrypted_file(comment="secret")
    result = decode_one(io.BytesIO(content))
    np.testing.assert_allclose(result.iq, waveform.iq, atol=1 / 32767)
    assert len(reverse_codec.decoded) == 1
    assert result.meta["encryption_flag"] is True


def test_extract_iq_override_skips_the_codec_and_logs_at_debug_level(
    reverse_codec, caplog
):
    content, waveform = encrypted_file()

    def without_decrypting(tags):
        return wv.Load._extract_iq(tags)

    with caplog.at_level(logging.DEBUG, logger="RsWaveform"):
        result = decode_one(io.BytesIO(content), extract_iq=without_decrypting)
    assert reverse_codec.decoded == []
    assert not np.allclose(result.iq, waveform.iq, atol=1e-3)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any(
        r.levelno == logging.DEBUG and "_extract_iq is overridden" in r.getMessage()
        for r in caplog.records
    )


def test_extract_iq_override_that_decrypts_itself_gets_the_plain_samples(
    reverse_codec,
):
    content, waveform = encrypted_file()

    def decrypting(tags):
        tags["waveform"] = bytes(tags["waveform"])[::-1]
        return wv.Load._extract_iq(tags)

    result = decode_one(io.BytesIO(content), extract_iq=decrypting)
    np.testing.assert_allclose(result.iq, waveform.iq, atol=1 / 32767)
    assert reverse_codec.decoded == []


def test_stock_extract_iq_passed_as_the_hook_still_runs_the_codec(reverse_codec):
    content, _ = encrypted_file()
    default = decode_one(io.BytesIO(content))
    explicit = decode_one(io.BytesIO(content), extract_iq=wv.Load._extract_iq)
    np.testing.assert_array_equal(explicit.iq, default.iq)
    assert len(reverse_codec.decoded) == 2


# Hooks: prepare_data


def test_prepare_data_hook_gets_a_storage_over_the_samples_and_the_scale():
    calls: list[tuple[Any, float, dict[str, Any]]] = []

    def hook(data, scale, **options):
        calls.append((data, scale, options))
        return wv.Save._prepare_data(data, scale)

    waveform, _ = single_pair(comment="h", clock=2e6)
    got = adapter_bytes(waveform, prepare_data=hook)
    ((storage, scale, options),) = calls
    assert isinstance(storage, Storage)
    assert storage.data is waveform.iq
    assert storage.meta["clock"] == 2e6
    assert storage.meta["comment"] == "h"
    assert scale == 32767
    assert options == {}
    assert got == adapter_bytes(waveform)


def test_prepare_data_hook_gets_the_scale_of_the_gain():
    scales: list[float] = []

    def hook(data, scale):
        scales.append(scale)
        return wv.Save._prepare_data(data, scale)

    waveform, _ = single_pair()
    adapter_bytes(waveform, gain=0.5, prepare_data=hook)
    assert scales == [32767 * 0.5]
    with pytest.warns(DeprecationWarning):
        adapter_bytes(waveform, scale=1000, prepare_data=hook)
    assert scales[-1] == 1000


def test_prepare_data_hook_gets_rounding_only_when_it_is_not_half_away():
    seen: list[dict[str, Any]] = []

    def hook(data, scale, **options):
        seen.append(options)
        return wv.Save._prepare_data(data, scale, **options)

    waveform, _ = single_pair()
    adapter_bytes(waveform, prepare_data=hook)
    adapter_bytes(waveform, prepare_data=hook, rounding="half_away")
    adapter_bytes(waveform, prepare_data=hook, rounding="half_even")
    assert seen == [{}, {}, {"rounding": "half_even"}]


def test_prepare_data_hook_with_a_rounding_parameter_gets_it_by_keyword():
    seen: list[str] = []

    def hook(data, scale, rounding="half_away"):
        seen.append(rounding)
        return wv.Save._prepare_data(data, scale, rounding)

    waveform, _ = single_pair()
    adapter_bytes(waveform, prepare_data=hook, rounding="half_up")
    assert seen == ["half_up"]


def test_prepare_data_hook_without_rounding_support_raises_for_another_mode():
    def hook(data, scale):
        return wv.Save._prepare_data(data, scale)

    waveform, _ = single_pair()
    buffer = io.BytesIO()
    with pytest.raises(TypeError, match="rounding"):
        _model.encode(buffer, waveform, prepare_data=hook, rounding="half_even")
    assert buffer.getvalue() == b""
    assert adapter_bytes(waveform, prepare_data=hook) == adapter_bytes(waveform)


def xor_hook(data, scale):
    prepared = wv.Save._prepare_data(data, scale)
    data.meta["encryption_flag"] = True
    return (prepared ^ 0x1111).astype(np.int16)


def test_prepare_data_hook_equals_the_legacy_subclass_override():
    class XorSave(wv.Save):
        @staticmethod
        def _prepare_data(data, scale=32767):  # ty: ignore[incompatible-method-override]
            return xor_hook(data, scale)

    waveform, parent = single_pair(comment="x")
    buffer = io.BytesIO()
    XorSave().save(buffer, parent)
    assert adapter_bytes(waveform, prepare_data=xor_hook) == buffer.getvalue()
    assert b"{WWAVEFORM-" in buffer.getvalue()


@pytest.mark.parametrize("save_cls", CONTRACT_SAVES, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize(
    "options", [{}, {"rounding": "half_even"}], ids=["plain", "even"]
)
def test_prepare_data_hook_equals_the_contract_save_subclass(save_cls, options):
    waveform, _ = single_pair(comment="c", clock=2e6)
    _, parent = single_pair(comment="c", clock=2e6)
    legacy, adapter = io.BytesIO(), io.BytesIO()
    outcomes = []
    for write in (
        lambda: save_cls().save(legacy, parent, **options),
        lambda: _model.encode(
            adapter, waveform, prepare_data=save_cls._prepare_data, **options
        ),
    ):
        try:
            write()
            outcomes.append(None)
        except TypeError as exc:
            outcomes.append(type(exc))
    assert outcomes[0] == outcomes[1]
    if outcomes[0] is None:
        assert adapter.getvalue() == legacy.getvalue()
    else:
        assert adapter.getvalue() == b""
        assert save_cls is ThirdPartySave


def test_prepare_data_hook_changes_to_the_storage_do_not_reach_the_model():
    waveform, _ = single_pair(comment="m")
    adapter_bytes(waveform, prepare_data=xor_hook)
    assert "encryption_flag" not in waveform.meta
    assert waveform.meta == {"comment": "m"}


def test_prepare_data_hook_shares_the_samples_and_nested_values_with_the_model():
    waveform, _ = single_pair(comment="s", marker={"list": [1, 2]})
    before = waveform.iq.copy()

    def hook(data, scale):
        data.data *= 2
        data.meta["marker"]["list"].append(3)
        data.meta["added"] = "x"
        del data.meta["comment"]
        return wv.Save._prepare_data(data, scale)

    with pytest.warns(ClippingWarning):  # the hook doubles the samples
        adapter_bytes(waveform, prepare_data=hook)
    np.testing.assert_array_equal(waveform.iq, 2 * before)
    assert waveform.meta["marker"] == {"list": [1, 2, 3]}
    assert waveform.meta["comment"] == "s"
    assert "added" not in waveform.meta


def test_prepare_data_override_skips_the_codec(reverse_codec):
    waveform, _ = single_pair(encryption_flag=True)
    content = adapter_bytes(waveform, prepare_data=xor_hook)
    assert reverse_codec.encoded == []
    match = re.search(rb"\{WWAVEFORM-(\d+):#", content)
    assert match
    stored = np.frombuffer(
        content[match.end() : match.end() + int(match.group(1)) - 1], dtype="<i2"
    )
    plain = payload_codes(adapter_bytes(Waveform(waveform.iq, 1e6))).ravel()
    np.testing.assert_array_equal(stored, plain ^ 0x1111)


def test_prepare_data_override_logs_nothing_above_debug_level(reverse_codec, caplog):
    waveform, _ = single_pair(encryption_flag=True)
    with caplog.at_level(logging.DEBUG, logger="RsWaveform"):
        adapter_bytes(waveform, prepare_data=xor_hook)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_stock_prepare_data_passed_as_the_hook_still_runs_the_codec(reverse_codec):
    waveform, _ = single_pair(encryption_flag=True)
    default = adapter_bytes(waveform)
    explicit = adapter_bytes(waveform, prepare_data=wv.Save._prepare_data)
    assert explicit == default
    assert len(reverse_codec.encoded) == 2


def test_prepare_data_hook_exceptions_propagate_and_write_nothing(tmp_path):
    def fail(data, scale):
        raise RuntimeError("hook failed")

    waveform, _ = single_pair()
    target = tmp_path / "x.wv"
    with pytest.raises(RuntimeError, match="hook failed"):
        _model.encode(target, waveform, prepare_data=fail)
    assert not target.exists()


# The codec path


def plain_payload(waveform: Waveform) -> bytes:
    plain = Waveform(waveform.iq, waveform.clock)
    return payload_codes(adapter_bytes(plain)).tobytes()


@pytest.mark.parametrize("flag", ["encryption_flag", "encryption"])
def test_encode_encrypts_through_the_codec_like_the_legacy_save(reverse_codec, flag):
    waveform, parent = single_pair(**{flag: True}, comment="e", date=FILE_DATE)
    got = adapter_bytes(waveform)
    assert got == legacy_bytes(parent)
    match = re.search(rb"\{WWAVEFORM-(\d+):#", got)
    assert match
    stored = got[match.end() : match.end() + int(match.group(1)) - 1]
    assert stored == plain_payload(waveform)[::-1]


def test_codec_gets_the_same_meta_as_in_the_legacy_save(reverse_codec):
    waveform, parent = single_pair(
        encryption_flag=True, comment="meta", date=FILE_DATE, rms=-3.0, peak=-1.0
    )
    legacy_bytes(parent)
    legacy_meta = reverse_codec.encoded.pop()
    adapter_bytes(waveform)
    assert reverse_codec.encoded == [legacy_meta]
    assert legacy_meta["comment"] == "meta"


def test_codec_gets_the_same_meta_for_segments_as_in_the_legacy_save(reverse_codec):
    segments, parent = multi_pair(encryption_flag=True, copyright="x", date=FILE_DATE)
    got = adapter_bytes(segments)
    assert got == legacy_bytes(parent)
    legacy_meta = reverse_codec.encoded[-1]
    assert reverse_codec.encoded[0] == legacy_meta
    assert legacy_meta["type"] == "SMU-MWV"


def test_decode_decrypts_like_the_legacy_load(reverse_codec):
    content, _ = encrypted_file(comment="d")
    legacy = wv.Load().load(io.BytesIO(content)).storages[0]
    legacy_tags = reverse_codec.decoded.pop()
    result = decode_one(io.BytesIO(content))
    np.testing.assert_array_equal(result.iq, legacy.data)
    assert reverse_codec.decoded == [legacy_tags]


def test_encrypted_round_trip_through_the_adapter(reverse_codec):
    waveform, _ = single_pair(encryption_flag=True)
    result = decode_one(io.BytesIO(adapter_bytes(waveform)))
    np.testing.assert_allclose(result.iq, waveform.iq, atol=1 / 32767)


def test_the_codec_is_looked_up_on_every_call_and_not_cached():
    waveform, _ = single_pair(encryption_flag=True)
    codecs.register_codec(_Reverse(), replace=True)
    try:
        first = adapter_bytes(waveform)
    finally:
        codecs.unregister_codec("WWAVEFORM")
    codecs.register_codec(_Xor(), replace=True)
    try:
        second = adapter_bytes(waveform)
        decoded = decode_one(io.BytesIO(second))
    finally:
        codecs.unregister_codec("WWAVEFORM")
    assert first != second
    np.testing.assert_allclose(decoded.iq, waveform.iq, atol=1 / 32767)


@pytest.fixture
def no_codec(monkeypatch):
    codecs.clear_codec_cache()
    monkeypatch.setattr(codecs, "_discover", lambda: {})
    yield
    codecs.clear_codec_cache()


def test_encode_without_a_codec_raises_and_writes_nothing(no_codec, tmp_path):
    waveform, _ = single_pair(encryption_flag=True)
    target = tmp_path / "enc.wv"
    with pytest.raises(CodecNotFoundError, match="WWAVEFORM"):
        _model.encode(target, waveform)
    assert not target.exists()
    buffer = io.BytesIO()
    with pytest.raises(CodecNotFoundError):
        _model.encode(buffer, waveform)
    assert buffer.getvalue() == b""


def test_decode_without_a_codec_raises(no_codec):
    content, _ = encrypted_file()
    with pytest.raises(CodecNotFoundError, match="WWAVEFORM"):
        decode_one(io.BytesIO(content))


class _Entry:
    """Stand-in for an ``importlib.metadata`` entry point."""

    def __init__(self, name, target=None, error=None):
        self.name = name
        self._target = target
        self._error = error

    def load(self):
        if self._error is not None:
            raise self._error
        return self._target


@pytest.fixture
def entry_points(monkeypatch):
    def install(*entries: _Entry) -> None:
        codecs.clear_codec_cache()
        monkeypatch.setattr(codecs, "_entry_points", lambda: list(entries))

    yield install
    codecs.clear_codec_cache()


@pytest.mark.parametrize("entry_name", ["WWAVEFORM", "other-name"])
def test_codec_from_an_entry_point_encrypts_and_decrypts_the_same(
    entry_points, entry_name
):
    waveform, _ = single_pair(encryption_flag=True, comment="ep")
    codecs.register_codec(_Reverse(), replace=True)
    try:
        expected = adapter_bytes(waveform)
    finally:
        codecs.unregister_codec("WWAVEFORM")
    entry_points(_Entry(entry_name, target=_Reverse))
    assert adapter_bytes(waveform) == expected
    decoded = decode_one(io.BytesIO(expected))
    np.testing.assert_allclose(decoded.iq, waveform.iq, atol=1 / 32767)


def test_broken_entry_point_warns_and_is_named_in_the_error(entry_points):
    broken = _Entry("broken-plugin", error=ImportError("No module named 'crypto'"))
    entry_points(broken)
    waveform, _ = single_pair(encryption_flag=True)
    with (
        pytest.warns(RuntimeWarning, match="broken-plugin"),
        pytest.raises(CodecNotFoundError, match="broken-plugin"),
    ):
        _model.encode(io.BytesIO(), waveform)


def test_broken_entry_point_is_named_when_decoding(entry_points):
    content, _ = encrypted_file()
    entry_points(_Entry("broken-plugin", error=ImportError("gone")))
    with (
        pytest.warns(RuntimeWarning, match="broken-plugin"),
        pytest.raises(CodecNotFoundError, match="broken-plugin"),
    ):
        decode_one(io.BytesIO(content))


def test_decode_invalid_segment_clock_names_the_segment():
    _, parent = multi_pair(clocks=(1e6, 2e6))
    content = legacy_bytes(parent)
    assert b"{MWV_SEGMENT_CLOCK:1000000.0,2000000.0}" in content
    broken = content.replace(
        b"{MWV_SEGMENT_CLOCK:1000000.0,2000000.0}",
        b"{MWV_SEGMENT_CLOCK:1000000.0,0.0}",
    )
    with pytest.raises(WvParseError, match="segment 1.*clock"):
        decode_one(io.BytesIO(broken))


@pytest.mark.parametrize("bad", [Waveform, MultiChannelWaveform, int, "x"])
def test_decode_as_type_must_be_a_segment_collection(bad):
    path = Path(__file__).parent / "data" / "dummy.wv"

    with pytest.raises(TypeError, match="as_type must be MultiSegmentWaveform"):
        _model.decode(path, as_type=bad)


def test_decode_as_type_gives_that_class_for_a_file_with_one_segment():
    class Tagged(MultiSegmentWaveform):
        pass

    path = Path(__file__).parent / "data" / "dummy.wv"

    loaded = _model.decode(path, as_type=Tagged)

    assert type(loaded) is Tagged
    assert len(loaded) == 1
    assert set(loaded.parts[0].meta) <= {"comment", "rms", "peak"}


def test_decode_as_type_names_the_segment_of_an_invalid_clock():
    raw = make_wv_from_codes(np.arange(8, dtype="<i2").reshape(-1, 2), clock=0)

    with pytest.raises(WvParseError, match="segment 0"):
        _model.decode(io.BytesIO(raw), as_type=MultiSegmentWaveform)
