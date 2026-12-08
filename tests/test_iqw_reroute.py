"""The legacy iqw loader and saver run on the adapter and keep their behavior.

Two groups: tests that the legacy classes call the adapter, and tests that pin what a
legacy caller sees. The second group was written against the loader and saver before
they were rerouted, with an expectation built from the file format alone (interleaved
little-endian float32 values), so a wrong adapter call fails them.
"""

from __future__ import annotations

import ast
import io
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from RsWaveform import Iqw
from RsWaveform.conversion import convert
from RsWaveform.iqw import Load, Save
from RsWaveform.iqw import _model as iqw_model
from RsWaveform.legacy import Meta, ParentStorage, Storage
from RsWaveform.legacy.meta.defaults import DefaultClock
from RsWaveform.model.waveform import Waveform

SAMPLES = (np.arange(10) + 1j * (np.arange(10) + 100)).astype(np.complex64)
SOURCE = Path(__file__).resolve().parents[1] / "src" / "RsWaveform" / "iqw"


def _file_bytes(samples: np.ndarray) -> bytes:
    pairs = np.stack([samples.real, samples.imag], axis=-1)
    return np.ascontiguousarray(pairs, dtype="<f4").tobytes()


def _parent(data: Any) -> ParentStorage:
    storage = Storage()
    storage.data = data
    parent = ParentStorage()
    parent.storages = [storage]
    return parent


def _saved(parent: ParentStorage, saver: Save | None = None, **options: Any) -> bytes:
    buffer = io.BytesIO()
    (saver or Save()).save(buffer, parent, **options)
    return buffer.getvalue()


@pytest.fixture
def iqw_path(tmp_path) -> str:
    path = tmp_path / "samples.iqw"
    path.write_bytes(_file_bytes(SAMPLES))
    return str(path)


@pytest.fixture(params=["path", "stream"])
def source(request, iqw_path):
    """The same file as a path and as an in-memory stream."""
    if request.param == "path":
        return iqw_path
    return io.BytesIO(Path(iqw_path).read_bytes())


class _Spy:
    """Record the calls of an adapter function and pass them on."""

    def __init__(self, monkeypatch, name: str) -> None:
        self.calls: list[tuple[tuple, dict]] = []
        self.results: list[Any] = []
        original = getattr(iqw_model, name)

        def spy(*args, **kwargs):
            self.calls.append((args, kwargs))
            result = original(*args, **kwargs)
            self.results.append(result)
            return result

        monkeypatch.setattr(iqw_model, name, spy)


# --- the legacy classes run on the adapter --------------------------------------------


def test_load_decodes_through_the_adapter(monkeypatch, iqw_path):
    spy = _Spy(monkeypatch, "decode")
    parent = Load().load(iqw_path, dtype=np.complex128)
    assert len(spy.calls) == 1
    args, kwargs = spy.calls[0]
    assert args == (iqw_path,)
    assert np.dtype(kwargs["dtype"]) == np.complex128
    assert "extract_iq" not in kwargs
    assert parent.storages[0].data.dtype == np.complex128


def test_load_gives_the_array_of_the_adapter_without_a_copy(monkeypatch, iqw_path):
    spy = _Spy(monkeypatch, "decode")
    parent = Load().load(iqw_path)
    assert parent.storages[0].data is spy.results[0].iq


def test_load_in_chunks_decodes_the_window_through_the_adapter(monkeypatch, iqw_path):
    spy = _Spy(monkeypatch, "decode")
    loader = Load()
    parent = loader.load_in_chunks(iqw_path, 3, 4)
    assert len(spy.calls) == 1
    args, kwargs = spy.calls[0]
    assert args == (iqw_path,)
    assert (kwargs["offset"], kwargs["count"]) == (4, 3)
    window = _file_bytes(SAMPLES[4:7])
    np.testing.assert_array_equal(kwargs["extract_iq"](window), SAMPLES[4:7])
    assert parent.storages[0].data is spy.results[0].iq


def test_save_encodes_through_the_adapter(monkeypatch):
    spy = _Spy(monkeypatch, "encode")
    parent = _parent(SAMPLES)
    buffer = io.BytesIO()
    Save().save(buffer, parent)
    assert len(spy.calls) == 1
    args, kwargs = spy.calls[0]
    assert args[0] is buffer
    assert isinstance(args[1], Waveform)
    assert args[1].iq is SAMPLES
    assert kwargs.get("prepare_data") is None
    assert buffer.getvalue() == _file_bytes(SAMPLES)


def test_save_passes_an_overriding_hook_to_the_adapter(monkeypatch):
    class Negating(Save):
        @staticmethod
        def _prepare_data(iq_samples):
            return -Save._prepare_data(iq_samples)

    spy = _Spy(monkeypatch, "encode")
    saver = Negating()
    _saved(_parent(SAMPLES), saver)
    assert spy.calls[0][1]["prepare_data"] == saver._prepare_data


# --- what a legacy caller of load sees ------------------------------------------------


def test_load_returns_the_samples_of_the_file(source):
    parent = Load().load(source)
    assert parent.number_of_storages() == 1
    np.testing.assert_array_equal(parent.storages[0].data, SAMPLES)
    assert parent.storages[0].data.dtype == np.complex64


def test_load_keeps_a_complex128_request(source):
    data = Load().load(source, dtype=np.complex128).storages[0].data
    assert data.dtype == np.complex128
    np.testing.assert_array_equal(data, SAMPLES.astype(np.complex128))


@pytest.mark.parametrize("dtype", [None, np.float32, "int8", "f8"])
def test_load_refuses_a_dtype_that_is_not_complex64_or_complex128(source, dtype):
    with pytest.raises(ValueError, match="complex64 or complex128"):
        Load().load(source, dtype=dtype)


def test_load_has_no_meta_data_and_no_clock(source):
    meta = Load().load(source).storages[0].meta
    assert isinstance(meta, Meta)
    assert dict(meta.items()) == {}
    assert "clock" not in meta


def test_load_sets_the_filename_for_a_path_only(iqw_path):
    assert Load().load(iqw_path).filename == iqw_path
    assert Load().load(io.BytesIO(_file_bytes(SAMPLES))).filename == ""


def test_load_of_a_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        Load().load(str(tmp_path / "missing.iqw"))


def test_load_refuses_a_file_that_does_not_hold_whole_samples():
    with pytest.raises(ValueError, match="multiple|payload size"):
        Load().load(io.BytesIO(b"\x00" * 12))


def test_load_of_an_empty_file_gives_no_samples():
    data = Load().load(io.BytesIO(b"")).storages[0].data
    assert data.shape == (0,)
    assert data.dtype == np.complex64


def test_load_ignores_an_overridden_extract_hook(source):
    class Halving(Load):
        def _extract_iq(self, content):
            return super()._extract_iq(content) / 2

    np.testing.assert_array_equal(Halving().load(source).storages[0].data, SAMPLES)


def test_load_meta_raises_the_plain_exception(iqw_path):
    with pytest.raises(Exception, match="does not contain meta data") as raised:
        Load().load_meta(iqw_path)
    assert type(raised.value) is Exception


# --- what a legacy caller of load_in_chunks sees --------------------------------------


def test_load_in_chunks_returns_the_window(source):
    parent = Load().load_in_chunks(source, 3, 4)
    assert parent.number_of_storages() == 1
    np.testing.assert_array_equal(parent.storages[0].data, SAMPLES[4:7])
    assert parent.storages[0].data.dtype == np.complex64


def test_load_in_chunks_meta_holds_the_legacy_defaults(source):
    meta = Load().load_in_chunks(source, 3, 4).storages[0].meta
    assert meta == Meta()
    assert isinstance(meta["clock"], DefaultClock)


def test_load_in_chunks_sets_the_filename_for_a_path_only(iqw_path):
    assert Load().load_in_chunks(iqw_path, 1, 0).filename == iqw_path
    assert Load().load_in_chunks(io.BytesIO(_file_bytes(SAMPLES)), 1, 0).filename == ""


@pytest.mark.parametrize(
    ("samples", "offset", "expected"),
    [
        (4, 0, SAMPLES[0:4]),
        (10, 0, SAMPLES),
        (0, 0, SAMPLES[0:0]),
        (0, 3, SAMPLES[0:0]),
        (100, 3, SAMPLES[3:]),  # a window past the end gives the samples that exist
        (3, 10, SAMPLES[0:0]),  # an offset at the end
        (3, 20, SAMPLES[0:0]),  # an offset past the end
        (np.int64(3), np.int32(4), SAMPLES[4:7]),
        (np.uint8(3), np.uint16(4), SAMPLES[4:7]),
        (True, 2, SAMPLES[2:3]),  # a bool counts as the integer, as it always did
        (2, True, SAMPLES[1:3]),
        (np.True_, np.True_, SAMPLES[1:2]),
    ],
    ids=str,
)
def test_load_in_chunks_accepts_what_it_always_accepted(
    source, samples, offset, expected
):
    data = Load().load_in_chunks(source, samples, offset).storages[0].data
    np.testing.assert_array_equal(data, expected)
    assert data.dtype == np.complex64


@pytest.mark.parametrize(
    ("samples", "offset"),
    [
        (3.0, 0),  # a float never was a window, whole number or not
        (3, 1.0),
        (3, 0.5),
        (np.float64(3), 0),
        (3, np.float32(1)),
        (None, 0),  # None means "all" for the adapter, but not for this method
        (3, None),
        ("3", 0),
        (3, "0"),
        ([3], 0),
    ],
    ids=str,
)
def test_load_in_chunks_refuses_what_it_always_refused_with_type_error(
    source, samples, offset
):
    with pytest.raises(TypeError):
        Load().load_in_chunks(source, samples, offset)


@pytest.mark.parametrize(
    ("samples", "offset", "expected"),
    [
        (-1, 0, SAMPLES),  # a negative count reads to the end, as read(-1) does
        (-1, 4, SAMPLES[4:]),
        (-7, 2, SAMPLES[2:]),
        (-1, 10, SAMPLES[0:0]),
        (-1, 20, SAMPLES[0:0]),
        (np.int64(-1), np.int32(3), SAMPLES[3:]),
        (-(10**30), 1, SAMPLES[1:]),
    ],
    ids=str,
)
def test_load_in_chunks_reads_to_the_end_for_a_negative_count(
    source, samples, offset, expected
):
    data = Load().load_in_chunks(source, samples, offset).storages[0].data
    np.testing.assert_array_equal(data, expected)
    assert data.dtype == np.complex64


def test_load_in_chunks_reads_to_the_end_of_a_path_and_calls_the_hook(tmp_path):
    path = tmp_path / "all.iqw"
    path.write_bytes(_file_bytes(SAMPLES))
    seen = []

    class Recording(Load):
        def _extract_iq(self, content):
            seen.append(bytes(content))
            return super()._extract_iq(content)

    data = Recording().load_in_chunks(str(path), -1, 6).storages[0].data
    np.testing.assert_array_equal(data, SAMPLES[6:])
    assert seen == [_file_bytes(SAMPLES[6:])]


@pytest.mark.parametrize(("samples", "offset"), [(2, -1), (-3, -3), (-1, -1)])
def test_load_in_chunks_refuses_a_negative_offset(source, samples, offset):
    with pytest.raises(ValueError, match="negative"):
        Load().load_in_chunks(source, samples, offset)


@pytest.mark.parametrize("samples", [-1.0, np.float64(-1)])
def test_load_in_chunks_still_refuses_a_negative_float(source, samples):
    with pytest.raises(TypeError):
        Load().load_in_chunks(source, samples, 0)


def test_load_in_chunks_of_a_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        Load().load_in_chunks(str(tmp_path / "missing.iqw"), 1, 0)


def test_load_in_chunks_refuses_a_window_that_cuts_a_sample():
    with pytest.raises(ValueError, match="multiple|payload size"):
        Load().load_in_chunks(io.BytesIO(b"\x00" * 83), 20, 0)


def test_load_in_chunks_calls_the_overridden_extract_hook(source):
    seen = []

    class Halving(Load):
        def _extract_iq(self, content):
            seen.append(bytes(content))
            return super()._extract_iq(content) / 2

    data = Halving().load_in_chunks(source, 3, 4).storages[0].data
    np.testing.assert_array_equal(data, SAMPLES[4:7] / 2)
    assert seen == [_file_bytes(SAMPLES[4:7])]


def test_load_in_chunks_calls_the_overridden_extract_data_hook(source):
    class Doubling(Load):
        @staticmethod
        def _extract_data(content):
            return Load._extract_data(content) * 2

    data = Doubling().load_in_chunks(source, 3, 4).storages[0].data
    np.testing.assert_array_equal(data, SAMPLES[4:7] * 2)


@pytest.mark.parametrize(
    "result",
    [
        pytest.param(np.arange(3.0), id="real"),
        pytest.param(np.ones((2, 2), dtype=np.complex64), id="two-dimensional"),
        pytest.param([1 + 1j, 2 + 2j], id="list"),
        pytest.param(np.ma.masked_array([1j, 2j]), id="masked"),
    ],
)
def test_load_in_chunks_keeps_what_the_hook_returns_as_it_is(result):
    class Returning(Load):
        def _extract_iq(self, content):
            return result

    data = Returning().load_in_chunks(io.BytesIO(_file_bytes(SAMPLES)), 3, 0)
    assert data.storages[0].data is result


def test_load_in_chunks_gives_the_array_of_the_hook_without_a_copy():
    returned = []

    class Recording(Load):
        def _extract_iq(self, content):
            returned.append(super()._extract_iq(content))
            return returned[-1]

    data = Recording().load_in_chunks(io.BytesIO(_file_bytes(SAMPLES)), 3, 0)
    assert data.storages[0].data is returned[0]


# --- the clock that iqw never had -----------------------------------------------------


def test_a_loaded_iqw_has_no_clock_so_a_conversion_asks_for_one(tmp_path, iqw_path):
    with pytest.raises(ValueError, match="(?i)clock"):
        convert(iqw_path, str(tmp_path / "out.wv"))


def test_iqw_class_has_no_clock_in_its_meta_after_a_load(iqw_path):
    assert "clock" not in Iqw(file=iqw_path).meta[0]


# --- what a legacy caller of save sees ------------------------------------------------


def test_save_writes_the_samples_as_interleaved_float32():
    assert _saved(_parent(SAMPLES)) == _file_bytes(SAMPLES)


def test_save_rounds_complex128_samples_to_float32():
    samples = np.array([0.1 + 0.2j, 1e-3 - 3.3j])
    expected = np.array([0.1, 0.2, 1e-3, -3.3], dtype="<f4").tobytes()
    assert _saved(_parent(samples)) == expected


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(np.array([0.5, -1.5, 2.0]), id="real-float64"),
        pytest.param(np.array([1, 2, 3], dtype=np.int16), id="real-int16"),
        pytest.param(np.array([0.25, 0.5], dtype=np.float16), id="real-float16"),
        pytest.param([1 + 2j, 3 - 4j], id="list-complex"),
        pytest.param([0.5, 1.5], id="list-real"),
        pytest.param(np.array([1 + 2j], dtype=np.clongdouble), id="clongdouble"),
        pytest.param(np.zeros(0, dtype=np.complex64), id="empty"),
    ],
)
def test_save_accepts_the_data_it_always_accepted(data):
    expected = np.asarray(data).astype(np.complex128)
    assert _saved(_parent(data)) == _file_bytes(expected)


def test_save_writes_a_two_dimensional_array_in_row_order():
    data = (np.arange(6) + 1j * np.arange(6)).reshape(2, 3).astype(np.complex64)
    assert _saved(_parent(data)) == _file_bytes(data.reshape(-1))


def test_save_writes_a_fortran_ordered_array_in_logical_order():
    data = np.asfortranarray((np.arange(6) * (1 + 1j)).reshape(2, 3)).astype(
        np.complex64
    )
    assert _saved(_parent(data)) == _file_bytes(data.reshape(-1))


def test_save_writes_to_a_path(tmp_path):
    path = tmp_path / "out.iqw"
    Save().save(str(path), _parent(SAMPLES))
    assert path.read_bytes() == _file_bytes(SAMPLES)


def test_save_writes_to_a_stream_at_its_position_and_leaves_it_open():
    buffer = io.BytesIO(b"abc")
    buffer.seek(3)
    Save().save(buffer, _parent(SAMPLES))
    assert not buffer.closed
    assert buffer.getvalue() == b"abc" + _file_bytes(SAMPLES)


def test_save_of_no_storage_writes_an_empty_file():
    parent = ParentStorage()
    parent.storages = []
    assert _saved(parent) == b""


def test_save_of_no_storage_to_a_path_creates_an_empty_file(tmp_path):
    parent = ParentStorage()
    parent.storages = []
    path = tmp_path / "empty.iqw"
    Save().save(str(path), parent)
    assert path.exists()
    assert path.stat().st_size == 0


@pytest.mark.parametrize("meta", [None, "missing"], ids=["none", "deleted"])
def test_save_does_not_need_the_meta_of_the_storage(meta):
    parent = _parent(SAMPLES)
    if meta is None:
        parent.storages[0].meta = None  # ty: ignore[invalid-assignment]
    else:
        del parent.storages[0].meta
    assert _saved(parent) == _file_bytes(SAMPLES)


@pytest.mark.parametrize("hook", [None, 3, "text"])
def test_a_prepare_hook_that_is_not_callable_raises_type_error(tmp_path, hook):
    class Broken(Save):
        _prepare_data = hook

    path = tmp_path / "out.iqw"
    with pytest.raises(TypeError, match="not callable"):
        Broken().save(str(path), _parent(SAMPLES))
    assert not path.exists()


def test_a_prepare_hook_that_is_not_callable_is_not_looked_at_without_a_storage():
    class Broken(Save):
        _prepare_data = None

    parent = ParentStorage()
    parent.storages = []
    assert _saved(parent, Broken()) == b""


def test_the_protected_write_methods_still_write(tmp_path):
    saver = Save()
    path = tmp_path / "out.iqw"
    saver._write(str(path), _parent(SAMPLES))
    assert path.read_bytes() == _file_bytes(SAMPLES)
    buffer = io.BytesIO()
    saver._write_data(buffer, _parent(SAMPLES[:3]).storages[0])
    assert buffer.getvalue() == _file_bytes(SAMPLES[:3])


def test_the_protected_write_appends_the_storages_one_after_the_other():
    parent = _parent(SAMPLES[:4])
    parent.add_storage(Storage())
    parent.storages[1].data = SAMPLES[4:7]
    buffer = io.BytesIO()
    Save()._write(buffer, parent)
    assert buffer.getvalue() == _file_bytes(SAMPLES[:7])


def test_the_protected_write_data_calls_an_overridden_prepare_hook():
    class Halving(Save):
        @staticmethod
        def _prepare_data(iq_samples):
            return Save._prepare_data(iq_samples) / 2

    buffer = io.BytesIO()
    Halving()._write_data(buffer, _parent(SAMPLES).storages[0])
    assert buffer.getvalue() == _file_bytes(SAMPLES / 2)


# --- a subclass that overrides the write helpers is called, as it always was ----------


class _Header(Save):
    """Writes a header, then what the base class writes."""

    calls: list[Any]

    def __init__(self) -> None:
        self.calls = []

    def _write(self, file, data):
        self.calls.append(("_write", file, data))
        file.write(b"HDR")
        super()._write(file, data)


class _PerStorage(Save):
    """Writes a marker before the samples of every storage."""

    def __init__(self) -> None:
        self.seen: list[Storage] = []

    def _write_data(self, file, data):
        self.seen.append(data)
        file.write(b"<")
        super()._write_data(file, data)


class _Replacing(Save):
    """Replaces the encoding of one storage by its own."""

    def _write_data(self, file, data):
        file.write(np.asarray(data.data).real.astype("<f8").tobytes())


def test_save_calls_an_overridden_write_with_the_file_and_the_storage():
    saver = _Header()
    parent = _parent(SAMPLES)
    buffer = io.BytesIO()
    saver.save(buffer, parent)
    assert saver.calls == [("_write", buffer, parent)]
    assert buffer.getvalue() == b"HDR" + _file_bytes(SAMPLES)


def test_save_calls_an_overridden_write_that_opens_the_path_itself(tmp_path):
    class Own(Save):
        def _write(self, file, data):
            with open(file, "wb") as handle:
                handle.write(b"own:" + np.asarray(data.storages[0].data).tobytes())

    path = tmp_path / "own.iqw"
    Own().save(str(path), _parent(SAMPLES))
    assert path.read_bytes() == b"own:" + SAMPLES.tobytes()


def test_save_calls_an_overridden_write_data_once_per_storage():
    saver = _PerStorage()
    parent = _parent(SAMPLES)
    assert _saved(parent, saver) == b"<" + _file_bytes(SAMPLES)
    assert saver.seen == [parent.storages[0]]


def test_save_lets_an_overridden_write_data_replace_the_encoding():
    assert _saved(_parent(SAMPLES), _Replacing()) == (
        SAMPLES.real.astype("<f8").tobytes()
    )


def test_an_overridden_write_data_is_not_called_without_a_storage():
    saver = _PerStorage()
    parent = ParentStorage()
    parent.storages = []
    assert _saved(parent, saver) == b""
    assert saver.seen == []


def test_an_overridden_write_data_to_a_path_creates_the_file(tmp_path):
    parent = ParentStorage()
    parent.storages = []
    path = tmp_path / "empty.iqw"
    _PerStorage().save(str(path), parent)
    assert path.read_bytes() == b""


def test_an_overridden_write_still_gets_the_checks_and_the_warning_of_save():
    saver = _Header()
    two = _parent(SAMPLES)
    two.add_storage(Storage())
    with pytest.raises(ValueError, match="one segment"):
        saver.save(io.BytesIO(), two)
    assert saver.calls == []
    with pytest.warns(UserWarning, match="scale") as caught:
        saver.save(io.BytesIO(), _parent(SAMPLES), scale=2.0)
    assert len(caught) == 1
    assert caught[0].filename == __file__


def test_an_overridden_write_data_still_uses_an_overridden_prepare_hook():
    class Halving(_PerStorage):
        @staticmethod
        def _prepare_data(iq_samples):
            return Save._prepare_data(iq_samples) / 2

    assert _saved(_parent(SAMPLES), Halving()) == b"<" + _file_bytes(SAMPLES / 2)


def test_an_overridden_write_data_is_found_in_a_subclass_of_the_subclass():
    class Deeper(_PerStorage):
        pass

    assert _saved(_parent(SAMPLES), Deeper()) == b"<" + _file_bytes(SAMPLES)


def test_a_failing_hook_leaves_a_file_when_a_write_helper_is_overridden(tmp_path):
    # The adapter path leaves no file; the overridden path opens the file first, as
    # the saver always did.
    class Broken(_PerStorage):
        @staticmethod
        def _prepare_data(iq_samples):
            raise RuntimeError("boom")

    path = tmp_path / "partial.iqw"
    with pytest.raises(RuntimeError, match="boom"):
        Broken().save(str(path), _parent(SAMPLES))
    assert path.read_bytes() == b"<"


def test_a_subclass_without_an_override_still_goes_through_the_adapter(monkeypatch):
    class Plain(Save):
        def _write(self, file, data):  # same name as the base, but not an override
            raise AssertionError("not reached")

    del Plain._write  # the attribute of the base class is visible again
    calls = []
    real = iqw_model.encode
    monkeypatch.setattr(
        iqw_model, "encode", lambda *a, **k: (calls.append(a), real(*a, **k))[1]
    )
    assert _saved(_parent(SAMPLES), Plain()) == _file_bytes(SAMPLES)
    assert len(calls) == 1


def test_a_loaded_storage_keeps_the_attribute_order_of_a_storage(source):
    # Storage.serialize() pickles the attributes in this order.
    assert list(vars(Load().load(source).storages[0])) == ["data", "meta"]
    chunk = Load().load_in_chunks(source, 3, 1)
    assert list(vars(chunk.storages[0])) == ["data", "meta"]


def test_save_of_no_storage_does_not_call_the_prepare_hook():
    class Recording(Save):
        calls = 0

        @staticmethod
        def _prepare_data(iq_samples):
            Recording.calls += 1
            return Save._prepare_data(iq_samples)

    parent = ParentStorage()
    parent.storages = []
    _saved(parent, Recording())
    assert Recording.calls == 0


def test_save_refuses_a_second_segment_before_writing(tmp_path):
    parent = _parent(SAMPLES)
    parent.add_storage(Storage())
    path = tmp_path / "out.iqw"
    with pytest.raises(ValueError, match="one segment"):
        Save().save(str(path), parent)
    assert not path.exists()


def test_save_ignores_the_meta_data_and_the_clock():
    parent = _parent(SAMPLES)
    parent.storages[0].meta.update({"clock": None, "comment": "x"})
    assert _saved(parent) == _file_bytes(SAMPLES)


@pytest.mark.parametrize(
    "options", [{"scale": 2.0}, {"gain": 0.5}, {"scale": 3, "gain": 2}]
)
def test_save_warns_that_scale_and_gain_are_ignored_and_writes_the_samples(options):
    with pytest.warns(UserWarning, match="iqw stores no gain"):
        written = _saved(_parent(SAMPLES), **options)
    assert written == _file_bytes(SAMPLES)


def test_the_scale_warning_points_at_the_caller_of_save():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _saved(_parent(SAMPLES), scale=2.0)
    (warning,) = [w for w in caught if "iqw stores no gain" in str(w.message)]
    assert Path(warning.filename) == Path(__file__)


@pytest.mark.parametrize("options", [{}, {"scale": 1.0}, {"gain": 1.0}, {"gain": None}])
def test_save_does_not_warn_for_the_neutral_scale_and_gain(options):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _saved(_parent(SAMPLES), **options)


def test_save_calls_an_overridden_prepare_hook_with_the_samples_of_the_storage():
    seen = []

    class Negating(Save):
        @staticmethod
        def _prepare_data(iq_samples):
            seen.append(iq_samples)
            return -Save._prepare_data(iq_samples)

    parent = _parent(SAMPLES)
    written = _saved(parent, Negating())
    assert written == (-np.frombuffer(_file_bytes(SAMPLES), dtype="<f4")).tobytes()
    assert len(seen) == 1 and seen[0] is parent.storages[0].data


@pytest.mark.parametrize(
    "data",
    [
        pytest.param([1 + 2j, 3 + 4j], id="list"),
        pytest.param(np.array([1.0, 2.0]), id="real"),
        pytest.param(np.ones((2, 2), dtype=np.complex64), id="two-dimensional"),
    ],
)
def test_the_prepare_hook_gets_the_data_as_an_array_without_a_conversion(data):
    seen = []

    class Recording(Save):
        @staticmethod
        def _prepare_data(iq_samples):
            seen.append(iq_samples)
            return np.zeros(2, dtype="<f4")

    _saved(_parent(data), Recording())
    assert isinstance(seen[0], np.ndarray)
    np.testing.assert_array_equal(seen[0], np.asarray(data))
    assert seen[0].dtype == np.asarray(data).dtype
    assert seen[0].shape == np.asarray(data).shape


def test_the_prepare_hook_output_is_written_as_float32():
    class Fixed(Save):
        @staticmethod
        def _prepare_data(iq_samples):
            return np.array([1.5, 2.5, 3.5], dtype=np.float64)

    assert (
        _saved(_parent(SAMPLES), Fixed())
        == np.array([1.5, 2.5, 3.5], dtype="<f4").tobytes()
    )


def test_a_failing_prepare_hook_leaves_no_file_behind(tmp_path):
    class Failing(Save):
        @staticmethod
        def _prepare_data(iq_samples):
            raise RuntimeError("hook failed")

    path = tmp_path / "out.iqw"
    with pytest.raises(RuntimeError, match="hook failed"):
        Failing().save(str(path), _parent(SAMPLES))
    assert not path.exists()


def test_the_default_prepare_hook_keeps_its_float64_contract():
    interleaved = Save._prepare_data(SAMPLES)
    assert interleaved.dtype == np.dtype("<f8")
    np.testing.assert_array_equal(
        interleaved, np.frombuffer(_file_bytes(SAMPLES), dtype="<f4")
    )


def test_the_default_extract_hooks_keep_their_contract():
    content = _file_bytes(SAMPLES)
    np.testing.assert_array_equal(Load._extract_data(content), SAMPLES)
    np.testing.assert_array_equal(Load()._extract_iq(content), SAMPLES)
    i_values = np.frombuffer(Load._extract_pairs(content, 0), dtype="<f4")
    np.testing.assert_array_equal(i_values, SAMPLES.real)


def test_a_saved_file_loads_back_to_the_same_samples(tmp_path):
    path = str(tmp_path / "round.iqw")
    Save().save(path, _parent(SAMPLES))
    np.testing.assert_array_equal(Load().load(path).storages[0].data, SAMPLES)


# --- the legacy classes hold no decode or encode code ---------------------------------


def _names_used(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = [node.id for node in ast.walk(tree) if isinstance(node, ast.Name)]
    return names + [
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    ]


@pytest.mark.parametrize("name", ["load.py", "save.py"])
def test_the_legacy_modules_hold_no_byte_level_code(name):
    used = set(_names_used(SOURCE / name))
    forbidden = {"memoryview", "ascontiguousarray", "view", "astype", "seek", "tell"}
    assert used & forbidden == set()


def test_the_legacy_loader_does_not_read_the_file_itself():
    used = _names_used(SOURCE / "load.py")
    assert set(used) & {"open_buffer", "read_file_handle", "read", "fp"} == set()
    # The default of the hook is the one place that decodes bytes.
    assert used.count("decode_float_iq") == 1


def test_the_legacy_saver_does_not_write_the_file_itself():
    used = _names_used(SOURCE / "save.py")
    assert set(used) & {"write", "open"} == set()
    # Only the delegating ``_write`` opens a handle, for a subclass that calls it.
    assert used.count("write_file_handle") == 1
    # The default of the hook is the one place that encodes samples.
    assert used.count("encode_float_iq") == 1
