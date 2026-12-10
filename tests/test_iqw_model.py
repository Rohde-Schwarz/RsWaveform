"""Behavior of the iqw adapter on the typed model.

The adapter reads an iqw file into a ``Waveform`` and writes a ``Waveform`` to an iqw
file. An iqw file is raw interleaved little-endian float32 I and Q values with no
header, so it holds no clock and no metadata and only one segment. The legacy
``iqw.Load`` and ``iqw.Save`` are the reference for the bytes and for the values.
"""

from __future__ import annotations

import io
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from RsWaveform import _registry
from RsWaveform.errors import ClockNotStoredWarning
from RsWaveform.iqw import Load as LegacyLoad
from RsWaveform.iqw import Save as LegacySave
from RsWaveform.iqw import _model as iqw_model
from RsWaveform.iqw._model import ADAPTER, read_meta
from RsWaveform.iqw._model import decode as _typed_decode
from RsWaveform.iqw._model import encode as _typed_encode
from RsWaveform.legacy import ParentStorage, Storage
from RsWaveform.legacy.meta.defaults import DEFAULT_CLOCK_HZ, DefaultClock
from RsWaveform.model.multi import MultiChannelWaveform, MultiSegmentWaveform
from RsWaveform.model.waveform import Waveform


def decode(source: Any, **options: Any) -> Any:
    """Call the adapter with loosely typed arguments, as the tests pass wrong ones."""
    return _typed_decode(source, **options)


def encode(target: Any, waveform: Any, **options: Any) -> None:
    """Call the adapter with loosely typed arguments, as the tests pass wrong ones."""
    _typed_encode(target, waveform, **options)


DATA = Path(__file__).parent / "data"
REFERENCE_FILES = [DATA / "dummy.iqw", DATA / "dummy_huge.iqw"]


def _samples(count: int = 12, dtype: Any = np.complex64, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.uniform(-1, 1, count) + 1j * rng.uniform(-1, 1, count)
    return values.astype(dtype)


def _iqw_bytes(samples: np.ndarray) -> bytes:
    """Return the bytes of an iqw file: interleaved little-endian float32."""
    flat = np.empty(2 * len(samples), dtype="<f4")
    flat[0::2] = samples.real
    flat[1::2] = samples.imag
    return flat.tobytes()


def _legacy_bytes(samples: np.ndarray, saver: Any = None) -> bytes:
    storage = Storage()
    storage.data = samples
    parent = ParentStorage()
    parent.storages = [storage]
    out = io.BytesIO()
    (saver or LegacySave()).save(out, parent)
    return out.getvalue()


def _adapter_bytes(
    samples: np.ndarray, clock: Any = DEFAULT_CLOCK_HZ, **options: Any
) -> bytes:
    out = io.BytesIO()
    encode(out, Waveform(samples, clock), **options)
    return out.getvalue()


class _Pipe(io.BytesIO):
    """A stream that cannot seek and records the sizes of its reads."""

    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.read_sizes: list[int] = []

    def seekable(self) -> bool:
        return False

    def read(self, size: int | None = -1) -> bytes:
        self.read_sizes.append(-1 if size is None else size)
        return super().read(size)


class _SeekRecorder(io.BytesIO):
    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.read_sizes: list[int] = []

    def read(self, size: int | None = -1) -> bytes:
        self.read_sizes.append(-1 if size is None else size)
        return super().read(size)


# --- the adapter object ---------------------------------------------------------------


def test_adapter_is_named_iqw_and_accepts_only_waveform():
    assert ADAPTER.name == "iqw"
    assert ADAPTER.accepted_types == (Waveform,)


def test_adapter_holds_the_module_functions():
    assert ADAPTER.decode is _typed_decode
    assert ADAPTER.encode is _typed_encode
    assert ADAPTER.read_meta is read_meta


def test_adapter_can_be_registered_and_looked_up():
    _registry.register_adapter(ADAPTER)
    try:
        assert _registry.get_adapter("iqw") is ADAPTER
    finally:
        _registry.unregister_adapter("iqw")


def test_importing_the_package_does_not_register_the_adapter():
    assert "iqw" not in _registry.adapter_names()


# --- decode: values equal the legacy loader -------------------------------------------


@pytest.mark.parametrize("path", REFERENCE_FILES, ids=lambda p: p.name)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_decode_reference_file_equals_legacy_load(path, dtype):
    expected = LegacyLoad().load(str(path), dtype=dtype).storages[0].data
    waveform = decode(str(path), dtype=dtype)
    assert isinstance(waveform, Waveform)
    assert waveform.iq.dtype == expected.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(waveform.iq, expected)


def test_decode_default_dtype_is_complex64():
    assert decode(str(REFERENCE_FILES[0])).iq.dtype == np.complex64


def test_decode_reads_every_sample_of_a_distinct_valued_file(tmp_path):
    samples = (np.arange(40) + 1j * np.arange(40, 80)).astype(np.complex64)
    path = tmp_path / "ramp.iqw"
    path.write_bytes(_iqw_bytes(samples))
    np.testing.assert_array_equal(decode(str(path)).iq, samples)


def test_decode_result_owns_its_memory_after_the_file_is_gone(tmp_path):
    samples = _samples(64)
    path = tmp_path / "gone.iqw"
    path.write_bytes(_iqw_bytes(samples))
    waveform = decode(str(path))
    path.unlink()  # a memory map that outlived the call would block this on Windows
    np.testing.assert_array_equal(waveform.iq, samples)
    assert waveform.iq.flags.writeable


def test_decode_an_empty_file_gives_an_empty_waveform(tmp_path):
    path = tmp_path / "empty.iqw"
    path.write_bytes(b"")
    waveform = decode(str(path))
    assert waveform.iq.shape == (0,)
    assert waveform.iq.dtype == np.complex64


def test_decode_a_partial_sample_raises_value_error(tmp_path):
    path = tmp_path / "cut.iqw"
    path.write_bytes(_iqw_bytes(_samples(3))[:-4])
    with pytest.raises(ValueError, match="channel layout"):
        decode(str(path))


@pytest.mark.parametrize("dtype", [np.float32, "float32", np.int16])
def test_decode_rejects_a_dtype_that_is_not_complex64_or_complex128(dtype):
    with pytest.raises(ValueError, match="complex64 or complex128"):
        decode(str(REFERENCE_FILES[0]), dtype=dtype)


# --- decode: sources ------------------------------------------------------------------


def test_decode_accepts_str_path_and_stream_with_the_same_result():
    path = REFERENCE_FILES[1]
    from_str = decode(str(path))
    from_path = decode(path)
    from_stream = decode(io.BytesIO(path.read_bytes()))
    np.testing.assert_array_equal(from_str.iq, from_path.iq)
    np.testing.assert_array_equal(from_str.iq, from_stream.iq)


def test_decode_reads_a_stream_from_its_current_position():
    samples = _samples(5)
    stream = io.BytesIO(b"junk" + _iqw_bytes(samples))
    stream.seek(4)
    np.testing.assert_array_equal(decode(stream).iq, samples)


def test_decode_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        decode(str(tmp_path / "missing.iqw"))


# --- decode: clock and metadata -------------------------------------------------------


def test_decode_without_clock_uses_the_default_clock_and_no_metadata():
    waveform = decode(str(REFERENCE_FILES[0]))
    assert type(waveform.clock) is DefaultClock
    assert waveform.clock == 1e9
    assert waveform.meta == {}


def test_decode_metadata_is_a_new_dict_per_call():
    first = decode(str(REFERENCE_FILES[0]))
    second = decode(str(REFERENCE_FILES[0]))
    assert first.meta is not second.meta
    first.meta["comment"] = "changed"
    assert second.meta == {}


def test_decode_keeps_a_given_clock_object():
    clock = np.float32(2e6)
    waveform = decode(str(REFERENCE_FILES[0]), clock=clock)
    assert waveform.clock is clock
    assert waveform.meta == {}


@pytest.mark.parametrize("clock", [0, -1.0, float("nan"), float("inf"), True, "1e6"])
def test_decode_rejects_an_invalid_clock(clock):
    with pytest.raises(ValueError, match="clock"):
        decode(str(REFERENCE_FILES[0]), clock=clock)


# --- decode: offset and count ---------------------------------------------------------


@pytest.mark.parametrize(
    ("count", "offset"), [(10, 5), (1, 0), (3, 7), (0, 4), (10, 0), (4, 16)]
)
def test_decode_offset_and_count_equal_legacy_load_in_chunks(count, offset):
    path = str(REFERENCE_FILES[1])
    expected = LegacyLoad().load_in_chunks(path, count, offset).storages[0].data
    waveform = decode(path, offset=offset, count=count)
    assert waveform.iq.shape == expected.shape
    np.testing.assert_array_equal(waveform.iq, expected)


def test_decode_offset_and_count_select_the_right_samples(tmp_path):
    samples = (np.arange(20) + 1j * np.arange(100, 120)).astype(np.complex64)
    path = tmp_path / "ramp.iqw"
    path.write_bytes(_iqw_bytes(samples))
    np.testing.assert_array_equal(
        decode(str(path), offset=6, count=5).iq, samples[6:11]
    )


def test_decode_offset_alone_reads_to_the_end(tmp_path):
    samples = _samples(9)
    path = tmp_path / "tail.iqw"
    path.write_bytes(_iqw_bytes(samples))
    np.testing.assert_array_equal(decode(str(path), offset=4).iq, samples[4:])


def test_decode_count_alone_reads_from_the_start(tmp_path):
    samples = _samples(9)
    path = tmp_path / "head.iqw"
    path.write_bytes(_iqw_bytes(samples))
    np.testing.assert_array_equal(decode(str(path), count=4).iq, samples[:4])


def test_decode_window_past_the_end_returns_the_samples_that_exist(tmp_path):
    samples = _samples(6)
    path = tmp_path / "short.iqw"
    path.write_bytes(_iqw_bytes(samples))
    np.testing.assert_array_equal(decode(str(path), offset=4, count=10).iq, samples[4:])
    assert decode(str(path), offset=10, count=2).iq.shape == (0,)


def test_decode_window_with_dtype_complex128():
    path = str(REFERENCE_FILES[1])
    waveform = decode(path, offset=2, count=4, dtype=np.complex128)
    expected = LegacyLoad().load(path, dtype=np.complex128).storages[0].data[2:6]
    assert waveform.iq.dtype == np.complex128
    np.testing.assert_array_equal(waveform.iq, expected)


def test_decode_window_does_not_read_the_skipped_samples():
    samples = np.arange(10, dtype=np.complex64)
    stream = _SeekRecorder(_iqw_bytes(samples))
    waveform = decode(stream, offset=4, count=3)
    np.testing.assert_array_equal(waveform.iq, samples[4:7])
    assert sum(stream.read_sizes) == 3 * 8


def test_decode_window_skips_by_reading_from_a_stream_that_cannot_seek():
    samples = np.arange(10, dtype=np.complex64)
    stream = _Pipe(_iqw_bytes(samples))
    waveform = decode(stream, offset=4, count=3)
    np.testing.assert_array_equal(waveform.iq, samples[4:7])


def test_decode_window_skip_past_the_end_of_a_pipe_gives_no_samples():
    stream = _Pipe(_iqw_bytes(_samples(3)))
    assert decode(stream, offset=50, count=2).iq.shape == (0,)


@pytest.mark.parametrize("option", ["offset", "count"])
def test_decode_accepts_none_for_each_window_value_independently(option):
    expected = decode(str(REFERENCE_FILES[0])).iq
    waveform = decode(str(REFERENCE_FILES[0]), **{option: None})
    np.testing.assert_array_equal(waveform.iq, expected)
    both = decode(str(REFERENCE_FILES[0]), offset=None, count=None)
    np.testing.assert_array_equal(both.iq, expected)


def test_decode_offset_none_with_a_count_reads_from_the_start():
    expected = decode(str(REFERENCE_FILES[0]), count=3).iq
    np.testing.assert_array_equal(
        decode(str(REFERENCE_FILES[0]), offset=None, count=3).iq, expected
    )


@pytest.mark.parametrize("option", ["offset", "count"])
def test_decode_rejects_a_negative_window_value(option):
    with pytest.raises(ValueError, match=option):
        decode(str(REFERENCE_FILES[1]), **{option: -1})


@pytest.mark.parametrize("value", [1.5, "2", True])
@pytest.mark.parametrize("option", ["offset", "count"])
def test_decode_rejects_a_window_value_that_is_not_an_int(option, value):
    with pytest.raises(TypeError, match=option):
        decode(str(REFERENCE_FILES[1]), **{option: value})


def test_decode_accepts_numpy_integers_for_the_window():
    path = str(REFERENCE_FILES[1])
    expected = decode(path, offset=2, count=3).iq
    np.testing.assert_array_equal(
        decode(path, offset=np.int64(2), count=np.int32(3)).iq, expected
    )


# --- decode: the extract_iq hook ------------------------------------------------------


class _HalvingLoad(LegacyLoad):
    def _extract_iq(self, content: bytes) -> np.ndarray:
        return super()._extract_iq(content) / 2


def test_decode_hook_gives_the_result_of_the_legacy_subclass():
    path = str(REFERENCE_FILES[1])
    loader = _HalvingLoad()
    expected = loader.load_in_chunks(path, 4, 3).storages[0].data
    waveform = decode(path, offset=3, count=4, extract_iq=loader._extract_iq)
    np.testing.assert_array_equal(waveform.iq, expected)
    assert waveform.iq.dtype == expected.dtype


def test_decode_hook_receives_the_bytes_of_the_window():
    seen: list[Any] = []
    samples = _samples(10)
    stream = io.BytesIO(_iqw_bytes(samples))

    def hook(content: bytes) -> np.ndarray:
        seen.append(content)
        return LegacyLoad()._extract_iq(content)

    decode(stream, offset=2, count=3, extract_iq=hook)
    assert len(seen) == 1
    assert type(seen[0]) is bytes
    assert seen[0] == _iqw_bytes(samples)[2 * 8 : 5 * 8]


def test_decode_hook_without_a_window_receives_the_whole_file():
    seen: list[Any] = []
    samples = _samples(10)

    def hook(content: bytes) -> np.ndarray:
        seen.append(bytes(content))
        return LegacyLoad()._extract_iq(content)

    decode(io.BytesIO(_iqw_bytes(samples)), extract_iq=hook)
    assert seen == [_iqw_bytes(samples)]


def test_decode_without_a_hook_does_not_call_the_loader_hook(monkeypatch):
    def fail(self: Any, content: bytes) -> np.ndarray:
        raise AssertionError("the default decode must not use the legacy hook")

    monkeypatch.setattr(LegacyLoad, "_extract_iq", fail)
    decode(str(REFERENCE_FILES[0]))
    decode(str(REFERENCE_FILES[1]), offset=1, count=2)


def test_decode_hook_result_must_be_a_complex_array():
    with pytest.raises(TypeError, match="complex"):
        decode(str(REFERENCE_FILES[0]), extract_iq=lambda content: np.zeros(3))
    with pytest.raises(TypeError, match="numpy.ndarray"):
        decode(str(REFERENCE_FILES[0]), extract_iq=lambda content: [1j])
    with pytest.raises(ValueError, match="1-D"):
        decode(
            str(REFERENCE_FILES[0]),
            extract_iq=lambda content: np.zeros((2, 2), complex),
        )


def test_decode_hook_result_keeps_the_dtype_the_hook_chose():
    waveform = decode(
        str(REFERENCE_FILES[0]),
        extract_iq=lambda content: np.zeros(2, dtype=np.complex128),
    )
    assert waveform.iq.dtype == np.complex128


@pytest.mark.parametrize("dtype", [None, np.complex64, "complex64", np.dtype("c8")])
def test_decode_hook_accepts_the_default_dtype_of_the_legacy_loader(dtype):
    loader = LegacyLoad()
    expected = loader.load_in_chunks(str(REFERENCE_FILES[0]), 4, 3).storages[0].data
    waveform = decode(
        str(REFERENCE_FILES[0]),
        dtype=dtype,
        offset=3,
        count=4,
        extract_iq=loader._extract_iq,
    )
    np.testing.assert_array_equal(waveform.iq, expected)
    assert waveform.iq.dtype == expected.dtype


def test_decode_hook_real_result_is_rejected_where_the_legacy_loader_keeps_it():
    class RealLoad(LegacyLoad):
        def _extract_iq(self, content: bytes) -> np.ndarray:
            return np.arange(3, dtype=np.float64)

    legacy = RealLoad().load_in_chunks(str(REFERENCE_FILES[0]), 3, 0).storages[0].data
    assert legacy.dtype == np.float64
    with pytest.raises(TypeError, match="complex"):
        decode(str(REFERENCE_FILES[0]), count=3, extract_iq=RealLoad()._extract_iq)


def test_decode_hook_with_another_dtype_raises_value_error():
    with pytest.raises(ValueError, match="complex64"):
        decode(
            str(REFERENCE_FILES[0]),
            dtype=np.complex128,
            extract_iq=LegacyLoad()._extract_iq,
        )


def test_decode_hook_error_propagates():
    def hook(content: bytes) -> np.ndarray:
        raise RuntimeError("hook failed")

    with pytest.raises(RuntimeError, match="hook failed"):
        decode(str(REFERENCE_FILES[0]), extract_iq=hook)


def test_decode_hook_must_be_callable():
    with pytest.raises(TypeError, match="extract_iq"):
        decode(str(REFERENCE_FILES[0]), extract_iq="not callable")


# --- encode: bytes equal the legacy saver ---------------------------------------------


@pytest.mark.parametrize("path", REFERENCE_FILES, ids=lambda p: p.name)
def test_encode_of_a_decoded_reference_file_gives_the_file_bytes(path):
    out = io.BytesIO()
    encode(out, decode(str(path)))
    assert out.getvalue() == path.read_bytes()


@pytest.mark.parametrize("path", REFERENCE_FILES, ids=lambda p: p.name)
def test_encode_of_a_decoded_complex128_reference_gives_the_file_bytes(path):
    out = io.BytesIO()
    encode(out, decode(str(path), dtype=np.complex128))
    assert out.getvalue() == path.read_bytes()


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("count", [0, 1, 2, 17, 1000])
def test_encode_equals_the_legacy_saver(dtype, count):
    samples = _samples(count, dtype, seed=count)
    assert _adapter_bytes(samples) == _legacy_bytes(samples)
    assert _adapter_bytes(samples) == _iqw_bytes(samples.astype(np.complex64))


def test_encode_equals_the_legacy_saver_for_special_values():
    samples = np.array(
        [
            complex(np.nan, np.inf),
            complex(-np.inf, -0.0),
            complex(0.0, -0.0),
            complex(1e-320, -1e-320),
            complex(3.4e38, -3.4e38),
            complex(1e300, -1e300),
        ],
        dtype=np.complex128,
    )
    with np.errstate(over="ignore"):
        assert _adapter_bytes(samples) == _legacy_bytes(samples)


def test_encode_equals_the_legacy_saver_for_a_non_contiguous_array():
    base = _samples(40)
    strided = base[::3]
    assert not strided.flags.c_contiguous
    assert _adapter_bytes(strided) == _legacy_bytes(strided)
    assert _adapter_bytes(strided) == _iqw_bytes(strided)


def test_encode_writes_the_same_bytes_in_every_write_block(monkeypatch):
    samples = _samples(50)
    monkeypatch.setattr(iqw_model, "_WRITE_BLOCK", 24)
    assert _adapter_bytes(samples) == _iqw_bytes(samples)


def test_encode_ignores_the_clock_and_the_metadata():
    samples = _samples(6)
    plain = _adapter_bytes(samples)
    out = io.BytesIO()
    with pytest.warns(ClockNotStoredWarning, match="7000000 Hz"):
        encode(out, Waveform(samples, 7e6, {"comment": "x", "rms": 1.0}))
    assert out.getvalue() == plain


def test_encode_real_samples_assigned_after_construction_equal_the_legacy_saver():
    waveform = Waveform(_samples(2), DEFAULT_CLOCK_HZ)
    real = np.array([0.5, -0.25, 1.0, 2.0])
    waveform.iq = real  # the constructor checked the old array only
    out = io.BytesIO()
    encode(out, waveform)
    assert out.getvalue() == _legacy_bytes(real)


def test_encode_does_not_change_the_waveform():
    samples = _samples(6, np.complex128)
    waveform = Waveform(samples, 2e6, {"comment": "x"})
    before = samples.copy()
    with pytest.warns(ClockNotStoredWarning):
        encode(io.BytesIO(), waveform)
    assert waveform.iq is samples
    np.testing.assert_array_equal(samples, before)
    assert waveform.meta == {"comment": "x"}
    assert waveform.clock == 2e6


def test_encode_returns_none():
    assert encode(io.BytesIO(), Waveform(_samples(2), DEFAULT_CLOCK_HZ)) is None


def test_encode_accepts_a_waveform_subclass():
    class Special(Waveform):
        pass

    samples = _samples(4)
    out = io.BytesIO()
    encode(out, Special(samples, DEFAULT_CLOCK_HZ))
    assert out.getvalue() == _iqw_bytes(samples)


# --- encode: targets ------------------------------------------------------------------


def test_encode_to_a_str_path_and_a_path_object(tmp_path):
    samples = _samples(8)
    by_str, by_path = tmp_path / "a.iqw", tmp_path / "b.iqw"
    encode(str(by_str), Waveform(samples, DEFAULT_CLOCK_HZ))
    encode(by_path, Waveform(samples, DEFAULT_CLOCK_HZ))
    assert by_str.read_bytes() == by_path.read_bytes() == _iqw_bytes(samples)


def test_encode_to_a_path_replaces_an_existing_file(tmp_path):
    path = tmp_path / "old.iqw"
    path.write_bytes(b"x" * 1000)
    samples = _samples(2)
    encode(str(path), Waveform(samples, DEFAULT_CLOCK_HZ))
    assert path.read_bytes() == _iqw_bytes(samples)


def test_encode_to_a_stream_appends_at_the_current_position():
    out = io.BytesIO()
    out.write(b"head")
    samples = _samples(3)
    encode(out, Waveform(samples, DEFAULT_CLOCK_HZ))
    assert out.getvalue() == b"head" + _iqw_bytes(samples)


def test_encode_then_decode_round_trips_complex64_exactly(tmp_path):
    samples = _samples(33)
    path = str(tmp_path / "rt.iqw")
    encode(path, Waveform(samples, DEFAULT_CLOCK_HZ))
    np.testing.assert_array_equal(decode(path).iq, samples)


# --- encode: types --------------------------------------------------------------------


def _wrong_types() -> list[Any]:
    iq = _samples(4)
    return [
        MultiSegmentWaveform.join([Waveform(iq, DEFAULT_CLOCK_HZ)]),
        MultiChannelWaveform.join([Waveform(iq, DEFAULT_CLOCK_HZ)]),
        iq,
        ParentStorage(),
        None,
        "samples",
        [Waveform(iq, DEFAULT_CLOCK_HZ)],
    ]


@pytest.mark.parametrize("wrong", _wrong_types(), ids=lambda w: type(w).__name__)
def test_encode_wrong_type_raises_type_error_naming_the_accepted_type(wrong):
    out = io.BytesIO()
    with pytest.raises(TypeError, match=r"iqw.*Waveform"):
        encode(out, wrong)
    assert out.getvalue() == b""


def test_encode_wrong_type_writes_no_file(tmp_path):
    path = tmp_path / "never.iqw"
    with pytest.raises(TypeError):
        encode(
            str(path),
            MultiSegmentWaveform.join([Waveform(_samples(2), DEFAULT_CLOCK_HZ)]),
        )
    assert not path.exists()


def test_encode_error_message_names_the_given_type():
    with pytest.raises(TypeError, match="MultiChannelWaveform"):
        encode(
            io.BytesIO(),
            MultiChannelWaveform.join([Waveform(_samples(2), DEFAULT_CLOCK_HZ)]),
        )


# --- encode: scale and gain -----------------------------------------------------------


def _warning_texts(call: Any) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [str(w.message) for w in caught if issubclass(w.category, UserWarning)]


@pytest.mark.parametrize(
    "options", [{"scale": 0.5}, {"gain": 0.5}, {"scale": 2.0, "gain": 0.25}]
)
def test_encode_warns_like_the_legacy_saver_and_writes_unchanged_samples(options):
    samples = _samples(5)
    storage = Storage()
    storage.data = samples
    parent = ParentStorage()
    parent.storages = [storage]
    legacy = _warning_texts(lambda: LegacySave().save(io.BytesIO(), parent, **options))
    out = io.BytesIO()
    adapter = _warning_texts(
        lambda: encode(out, Waveform(samples, DEFAULT_CLOCK_HZ), **options)
    )
    assert adapter == legacy
    assert len(adapter) == 1
    assert out.getvalue() == _iqw_bytes(samples)


@pytest.mark.parametrize("options", [{}, {"scale": 1.0}, {"gain": 1.0}, {"gain": None}])
def test_encode_without_a_gain_or_scale_does_not_warn(options):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        encode(io.BytesIO(), Waveform(_samples(2), DEFAULT_CLOCK_HZ), **options)


def test_encode_warning_points_at_the_caller_of_encode():
    with pytest.warns(UserWarning) as record:
        encode(io.BytesIO(), Waveform(_samples(2), DEFAULT_CLOCK_HZ), scale=0.5)
    assert record[0].filename == __file__


# --- encode: the prepare_data hook ----------------------------------------------------


class _NegatingSave(LegacySave):
    @staticmethod
    def _prepare_data(iq_samples: np.ndarray) -> np.ndarray:
        return -LegacySave._prepare_data(iq_samples)


def test_encode_hook_gives_the_bytes_of_the_legacy_subclass():
    samples = _samples(9)
    expected = _legacy_bytes(samples, _NegatingSave())
    assert expected != _legacy_bytes(samples)
    out = io.BytesIO()
    encode(
        out,
        Waveform(samples, DEFAULT_CLOCK_HZ),
        prepare_data=_NegatingSave._prepare_data,
    )
    assert out.getvalue() == expected


def test_encode_hook_receives_the_samples_of_the_waveform():
    samples = _samples(4, np.complex128)
    seen: list[Any] = []

    def hook(iq_samples: np.ndarray) -> np.ndarray:
        seen.append(iq_samples)
        return LegacySave._prepare_data(iq_samples)

    encode(io.BytesIO(), Waveform(samples, DEFAULT_CLOCK_HZ), prepare_data=hook)
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], samples)


def test_encode_hook_output_is_written_as_little_endian_float32():
    out = io.BytesIO()
    encode(
        out,
        Waveform(_samples(2), DEFAULT_CLOCK_HZ),
        prepare_data=lambda iq: np.array([1.5, -2.5, 3.0, 4.0], dtype=np.float64),
    )
    assert out.getvalue() == np.array([1.5, -2.5, 3.0, 4.0], dtype="<f4").tobytes()


def test_encode_hook_failure_leaves_no_file(tmp_path):
    path = tmp_path / "hook.iqw"

    def hook(iq_samples: np.ndarray) -> np.ndarray:
        raise RuntimeError("hook failed")

    with pytest.raises(RuntimeError, match="hook failed"):
        encode(str(path), Waveform(_samples(2), DEFAULT_CLOCK_HZ), prepare_data=hook)
    assert not path.exists()


def test_encode_without_a_hook_does_not_call_the_saver_hook(monkeypatch):
    def fail(iq_samples: np.ndarray) -> np.ndarray:
        raise AssertionError("the default encode must not use the legacy hook")

    monkeypatch.setattr(LegacySave, "_prepare_data", staticmethod(fail))
    encode(io.BytesIO(), Waveform(_samples(2), DEFAULT_CLOCK_HZ))


def test_encode_hook_must_be_callable():
    with pytest.raises(TypeError, match="prepare_data"):
        encode(io.BytesIO(), Waveform(_samples(2), DEFAULT_CLOCK_HZ), prepare_data="no")


# --- read_meta ------------------------------------------------------------------------


def test_read_meta_returns_one_empty_dict_for_the_one_segment():
    assert read_meta(str(REFERENCE_FILES[0])) == [{}]


def test_read_meta_returns_new_dicts():
    first = read_meta(str(REFERENCE_FILES[0]))
    first[0]["x"] = 1
    assert read_meta(str(REFERENCE_FILES[0])) == [{}]


def test_read_meta_accepts_a_path_object_and_a_stream():
    assert read_meta(REFERENCE_FILES[0]) == [{}]
    assert read_meta(io.BytesIO(REFERENCE_FILES[0].read_bytes())) == [{}]


def test_read_meta_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_meta(str(tmp_path / "missing.iqw"))


def test_read_meta_does_not_read_the_samples():
    stream = _SeekRecorder(_iqw_bytes(_samples(100)))
    read_meta(stream)
    assert sum(size for size in stream.read_sizes if size > 0) == 0
    assert -1 not in stream.read_sizes


def test_importing_the_adapter_module_with_warnings_as_errors_is_silent():
    import subprocess
    import sys

    result = subprocess.run(  # noqa: S603
        [sys.executable, "-W", "error", "-c", "import RsWaveform.iqw._model"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


# --- decode: a window that does not fit a file position ------------------------------


MAX_SAMPLES = sys.maxsize // 8


@pytest.mark.parametrize("option", ["offset", "count"])
@pytest.mark.parametrize("value", [MAX_SAMPLES + 1, 2**62, 2**100])
def test_decode_rejects_a_window_value_that_overflows_a_file_position(option, value):
    message = rf"{option} {value} is too large: it is more than {MAX_SAMPLES} samples"
    with pytest.raises(ValueError, match=message):
        decode(str(REFERENCE_FILES[0]), **{option: value})


@pytest.mark.parametrize("option", ["offset", "count"])
def test_decode_overflowing_value_is_refused_for_streams_and_hooks_too(option):
    stream = io.BytesIO(_iqw_bytes(_samples(3)))
    with pytest.raises(ValueError, match=option):
        decode(stream, **{option: 2**62})
    with pytest.raises(ValueError, match=option):
        decode(
            str(REFERENCE_FILES[0]),
            extract_iq=LegacyLoad()._extract_iq,
            **{option: 2**62},
        )


@pytest.mark.parametrize("option", ["offset", "count"])
def test_decode_accepts_the_largest_window_value_that_fits(option):
    samples = _samples(3)
    path_like = io.BytesIO(_iqw_bytes(samples))
    waveform = decode(path_like, **{option: MAX_SAMPLES})
    expected = samples if option == "count" else samples[:0]
    np.testing.assert_array_equal(waveform.iq, expected)


def test_decode_largest_offset_with_a_stream_that_is_not_at_its_start():
    stream = io.BytesIO(b"\x00" * 16 + _iqw_bytes(_samples(3)))
    stream.seek(16)
    assert decode(stream, offset=MAX_SAMPLES).iq.shape == (0,)


def test_decode_largest_offset_from_a_path_gives_no_samples():
    assert decode(str(REFERENCE_FILES[0]), offset=MAX_SAMPLES).iq.shape == (0,)
    assert decode(str(REFERENCE_FILES[0]), offset=MAX_SAMPLES, count=5).iq.shape == (0,)


def test_decode_reads_a_count_in_blocks(monkeypatch):
    samples = _samples(40)
    monkeypatch.setattr(iqw_model, "_READ_BLOCK", 24)  # three samples per block
    waveform = decode(io.BytesIO(_iqw_bytes(samples)), offset=1, count=30)
    np.testing.assert_array_equal(waveform.iq, samples[1:31])


class _RecordingStream(io.BytesIO):
    """A stream that records the size of every read and can cap what a read gives."""

    def __init__(self, content: bytes, cap: int | None = None) -> None:
        super().__init__(content)
        self.sizes: list[int] = []
        self.cap = cap

    def read(self, size: int | None = -1) -> bytes:
        assert size is not None
        self.sizes.append(size)
        if self.cap is not None and size > self.cap:
            size = self.cap
        return super().read(size)


def test_decode_reads_a_count_in_blocks_of_the_block_size(monkeypatch):
    samples = _samples(40)
    monkeypatch.setattr(iqw_model, "_READ_BLOCK", 24)  # three samples per block
    stream = _RecordingStream(_iqw_bytes(samples))
    waveform = decode(stream, offset=1, count=30)
    np.testing.assert_array_equal(waveform.iq, samples[1:31])
    assert stream.sizes == [24] * 10


def test_decode_collects_the_short_reads_of_a_stream():
    samples = _samples(40)
    stream = _RecordingStream(_iqw_bytes(samples), cap=5)
    waveform = decode(stream, count=30)
    np.testing.assert_array_equal(waveform.iq, samples[:30])


def test_decode_the_largest_count_that_fits_from_a_path(tmp_path):
    samples = _samples(5)
    path = tmp_path / "five.iqw"
    path.write_bytes(_iqw_bytes(samples))
    np.testing.assert_array_equal(decode(str(path), count=MAX_SAMPLES).iq, samples)
    np.testing.assert_array_equal(
        decode(str(path), offset=2, count=MAX_SAMPLES).iq, samples[2:]
    )


def test_decode_offset_is_relative_to_the_position_of_a_stream():
    samples = _samples(6)
    stream = io.BytesIO(b"\x00" * 16 + _iqw_bytes(samples))
    stream.seek(16)
    waveform = decode(stream, offset=2, count=3)
    np.testing.assert_array_equal(waveform.iq, samples[2:5])


def test_decode_leaves_a_stream_at_the_end_of_the_data_for_a_window_past_it():
    content = b"\x00" * 16 + _iqw_bytes(_samples(3))
    stream = io.BytesIO(content)
    stream.seek(16)
    assert decode(stream, offset=1000).iq.shape == (0,)
    assert stream.tell() == len(content)


def test_decode_asks_a_seekable_stream_for_no_more_than_it_holds():
    samples = _samples(2)  # 16 bytes
    stream = _RecordingStream(_iqw_bytes(samples))
    waveform = decode(stream, count=10**6)
    np.testing.assert_array_equal(waveform.iq, samples)
    assert max(stream.sizes) <= 16


def test_decode_asks_for_the_bytes_left_after_the_offset_and_the_position():
    samples = _samples(5)  # 40 bytes
    stream = _RecordingStream(b"\x00" * 8 + _iqw_bytes(samples))
    stream.seek(8)
    waveform = decode(stream, offset=2, count=10**6)
    np.testing.assert_array_equal(waveform.iq, samples[2:])
    assert max(stream.sizes) <= 24
    assert stream.tell() == 48


def test_decode_a_count_from_a_small_file_reads_the_samples_that_exist(tmp_path):
    samples = _samples(2)
    path = tmp_path / "small.iqw"
    path.write_bytes(_iqw_bytes(samples))
    np.testing.assert_array_equal(decode(str(path), count=10**6).iq, samples)
    assert decode(str(path), offset=5, count=10**6).iq.shape == (0,)


def test_decode_asks_a_pipe_for_blocks_of_the_count_as_before():
    samples = _samples(6)
    stream = _Pipe(_iqw_bytes(samples))
    waveform = decode(stream, offset=1, count=10**6)
    np.testing.assert_array_equal(waveform.iq, samples[1:])


class _Unseekable(io.BytesIO):
    """A stream that can neither seek nor tell, like a pipe."""

    def seekable(self) -> bool:
        return False

    def tell(self) -> int:
        raise io.UnsupportedOperation("tell")

    def seek(self, *args: Any, **kwargs: Any) -> int:
        raise io.UnsupportedOperation("seek")


def test_decode_a_count_from_a_stream_that_cannot_seek_or_tell():
    samples = _samples(6)
    stream = _Unseekable(_iqw_bytes(samples))
    waveform = decode(stream, offset=1, count=10**6)
    np.testing.assert_array_equal(waveform.iq, samples[1:])
    assert decode(_Unseekable(_iqw_bytes(samples)), count=2).iq.shape == (2,)
