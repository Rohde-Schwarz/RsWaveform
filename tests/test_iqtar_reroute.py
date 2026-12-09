"""The legacy iq.tar ``Load`` and ``Save`` run on the adapter and keep their behavior.

``Load.load``, ``Load.load_in_chunks`` and ``Save.save`` call the adapter in
``RsWaveform.iqtar._model`` and wrap the result with the legacy view. These tests pin
what the legacy classes did before, so a change in the adapter cannot leak into legacy
calls:

* the bytes of every legacy save (hashes of files written by the 0.6 saver),
* the metadata defaults, the clock rules and the error types of the legacy loader,
* the arguments that the adapter refuses but the legacy methods accepted.
"""

from __future__ import annotations

import hashlib
import io
import pickle
import tarfile
import warnings
import zipfile
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest

import RsWaveform
from RsWaveform import iqtar, npz
from RsWaveform.conversion import convert
from RsWaveform.errors import IqTarParseError, IqTarSpecWarning
from RsWaveform.iqtar import _model
from RsWaveform.legacy import ParentStorage, Storage
from RsWaveform.legacy.meta import Meta
from RsWaveform.legacy.meta.defaults import DefaultClock
from RsWaveform.utility.file_handling import read_file_handle_tar

DATA_DIR = Path(__file__).parent / "data"
REFERENCE_FILES = (
    "dummy.iq.tar",
    "dummy_huge.iq.tar",
    "dummy_iso_time.iq.tar",
    "dummy_multi_channel.iq.tar",
)
FIXED = datetime(2022, 2, 3, 4, 5, 6, 7)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _c64(n: int = 4, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)


def _c128(n: int = 4, seed: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal(n) + 1j * rng.standard_normal(n)


def _storage(data: Any, **meta: Any) -> Storage:
    storage = Storage()
    storage.data = data
    storage.meta.update(meta)
    return storage


def _parent(*storages: Storage) -> ParentStorage:
    parent = ParentStorage()
    parent.storages = list(storages)
    parent._timestamp = FIXED
    return parent


_DEFAULT: Any = object()


def _one(data: Any = _DEFAULT, **meta: Any) -> ParentStorage:
    meta.setdefault("clock", 1e6)
    return _parent(_storage(_c64() if data is _DEFAULT else data, **meta))


_DIGEST_ZONE = timezone(timedelta(hours=1))
_real_archive_mtime = _model._archive_mtime


def _zoned_archive_mtime(moment: datetime) -> int:
    """Read naive dates in a fixed zone so that digests do not depend on the host."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=_DIGEST_ZONE)
    return _real_archive_mtime(moment)


def _digest(parent: ParentStorage, *args: Any, **kwargs: Any) -> str:
    """Return the SHA-1 of the saved stream.

    The writer name carries a fixed version and the tar header time of a naive date
    is read in a fixed zone, so that the result is the same on every host.
    """
    buffer = io.BytesIO()
    with (
        mock.patch.object(RsWaveform, "__version__", "0+test"),
        mock.patch.object(_model, "_archive_mtime", _zoned_archive_mtime),
    ):
        iqtar.Save().save(buffer, parent, *args, **kwargs)
    return hashlib.sha1(buffer.getvalue(), usedforsecurity=False).hexdigest()


def _no_defaults() -> ParentStorage:
    storage = Storage(no_defaults=True)
    storage.data = _c64()
    storage.meta.update(clock=1e6, center_frequency=5e8, comment="x")
    return _parent(storage)


def _plain_dict_meta() -> ParentStorage:
    storage = Storage()
    storage.data = _c64()
    storage.meta = {"clock": 1e6, "comment": "dict meta", "center_frequency": 1e6}  # ty: ignore[invalid-assignment]
    return _parent(storage)


def _load(source: Any, **options: Any) -> ParentStorage:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return iqtar.Load().load(source, **options)


def _xml(**elements: str | None) -> bytes:
    fields = {
        "Name": "<Name>Python iq.tar Writer (x)</Name>",
        "Comment": "<Comment>c</Comment>",
        "DateTime": "<DateTime>2021-05-17T13:45:30.123456</DateTime>",
        "Samples": "<Samples>4</Samples>",
        "Clock": '<Clock unit="Hz">1000000</Clock>',
        "Format": "<Format>complex</Format>",
        "DataType": "<DataType>float32</DataType>",
        "ScalingFactor": '<ScalingFactor unit="V">1</ScalingFactor>',
        "NumberOfChannels": "<NumberOfChannels>1</NumberOfChannels>",
        "DataFilename": "<DataFilename>d.bin</DataFilename>",
    }
    fields.update(elements)
    body = "\n".join(text for text in fields.values() if text)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<RS_IQ_TAR_FileFormat fileFormatVersion="2">\n{body}\n'
        "</RS_IQ_TAR_FileFormat>\n"
    ).encode()


def _archive(xml: bytes, payload: bytes | None = None) -> bytes:
    if payload is None:
        payload = _c64().view(np.float32).astype("<f4").tobytes()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:") as tar:
        for name, content in (("d.bin", payload), ("d.xml", xml)):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def _clock_file(text: str | None) -> bytes:
    clock = None if text is None else f'<Clock unit="Hz">{text}</Clock>'
    return _archive(_xml(Clock=clock))


# --------------------------------------------------------------------------- #
# Routing: the legacy methods use the adapter, and nothing else decodes or encodes
# --------------------------------------------------------------------------- #


class _Spy:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        real = getattr(_model, name)

        def spy(*args: Any, **kwargs: Any) -> Any:
            self.calls.append((args, kwargs))
            return real(*args, **kwargs)

        monkeypatch.setattr(_model, name, spy)


def test_load_decodes_through_the_adapter(monkeypatch):
    spy = _Spy(monkeypatch, "decode")
    iqtar.Load().load(str(DATA_DIR / "dummy.iq.tar"), strict=True, dtype=np.complex128)
    assert len(spy.calls) == 1
    _args, kwargs = spy.calls[0]
    assert kwargs["strict"] is True
    assert kwargs["dtype"] == np.complex128
    assert kwargs.get("offset") is None and kwargs.get("count") is None


def test_load_passes_the_block_layout_option_to_the_adapter(monkeypatch):
    spy = _Spy(monkeypatch, "decode")
    iqtar.Load().load(
        str(DATA_DIR / "dummy_multi_channel.iq.tar"), legacy_block_layout=True
    )
    assert spy.calls[0][1]["legacy_block_layout"] is True


def test_load_in_chunks_reads_its_window_through_the_adapter(monkeypatch):
    spy = _Spy(monkeypatch, "decode")
    iqtar.Load().load_in_chunks(str(DATA_DIR / "dummy_huge.iq.tar"), 3, 5)
    assert len(spy.calls) == 1
    kwargs = spy.calls[0][1]
    assert (kwargs["offset"], kwargs["count"]) == (5, 3)


def test_save_encodes_through_the_adapter(monkeypatch):
    spy = _Spy(monkeypatch, "encode")
    iqtar.Save().save(io.BytesIO(), _one(), 2.5, legacy_block_layout=True)
    assert len(spy.calls) == 1
    args, kwargs = spy.calls[0]
    assert kwargs["scale"] == 2.5
    assert kwargs["legacy_block_layout"] is True
    assert args[1].clock == 1e6


@pytest.mark.parametrize("name", ["_read", "_read_in_chunks", "_decode"])
def test_the_legacy_loader_holds_no_decode_code(name):
    assert not hasattr(iqtar.Load, name)


@pytest.mark.parametrize("name", ["_write", "_encode_channels"])
def test_the_legacy_saver_holds_no_encode_code(name):
    assert not hasattr(iqtar.Save, name)


def test_load_returns_what_the_adapter_decoded_as_legacy_storages():
    with pytest.warns(IqTarSpecWarning):
        waveform = _model.decode(DATA_DIR / "dummy_multi_channel.iq.tar")
    parent = _load(str(DATA_DIR / "dummy_multi_channel.iq.tar"))
    assert type(parent) is ParentStorage
    assert parent.number_of_storages() == len(waveform.parts())
    for storage, part in zip(parent.storages, waveform.parts(), strict=True):
        assert type(storage) is Storage
        assert type(storage.meta) is Meta
        np.testing.assert_array_equal(storage.data, part.iq)


# --------------------------------------------------------------------------- #
# Load: what the legacy loader returned
# --------------------------------------------------------------------------- #


def test_loaded_metadata_holds_the_legacy_default_keys():
    parent = _load(io.BytesIO(_archive(_xml())))
    meta = parent.storages[0].meta
    assert meta["center_frequency"] == 1e9
    assert meta["copyright"] == "Rohde & Schwarz"
    assert meta["type"] == ("SMU-WV", 0)
    assert meta["comment"] == "c"
    assert meta["scalingfactor"] == 1.0
    assert "datafilename" not in meta and "numberofchannels" not in meta


def test_a_file_without_clock_gets_the_default_clock():
    meta = _load(io.BytesIO(_clock_file(None))).storages[0].meta
    assert isinstance(meta["clock"], DefaultClock)
    assert meta["clock"] == 1e9


def test_a_file_without_scaling_factor_keeps_the_default_one():
    meta = _load(io.BytesIO(_archive(_xml(ScalingFactor=None)))).storages[0].meta
    assert meta["scalingfactor"] == 1


@pytest.mark.parametrize("text", ["0", "-5", "0.0"])
def test_a_clock_of_zero_or_below_loads_as_it_always_did(text):
    parent = _load(io.BytesIO(_clock_file(text)))
    assert parent.storages[0].meta["clock"] == float(text)
    assert len(parent.storages[0].data) == 4


def test_a_clock_of_zero_or_below_loads_for_several_channels():
    xml = _xml(
        Clock='<Clock unit="Hz">-1</Clock>',
        NumberOfChannels="<NumberOfChannels>2</NumberOfChannels>",
    )
    payload = np.zeros(16, dtype="<f4").tobytes()
    parent = _load(io.BytesIO(_archive(xml, payload)))
    assert [s.meta["clock"] for s in parent.storages] == [-1.0, -1.0]


def test_a_clock_of_zero_still_raises_on_the_adapter():
    with pytest.raises(IqTarParseError, match="clock must be above zero"):
        _model.decode(io.BytesIO(_clock_file("0")))


def test_the_channels_of_a_loaded_file_do_not_share_their_metadata():
    parent = _load(str(DATA_DIR / "dummy_multi_channel.iq.tar"))
    first, second = parent.storages
    first.meta["comment"] = "changed"
    assert second.meta["comment"] != "changed"
    assert first.meta is not second.meta


def test_the_filename_is_set_for_a_text_path_only():
    path = DATA_DIR / "dummy.iq.tar"
    assert _load(str(path)).filename == str(path)
    assert _load(path).filename == ""
    assert _load(io.BytesIO(path.read_bytes())).filename == ""
    chunk = iqtar.Load().load_in_chunks(str(path), 1, 0)
    assert chunk.filename == str(path)


def test_the_multichannel_warning_points_at_the_caller_of_load():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        iqtar.Load().load(str(DATA_DIR / "dummy_multi_channel.iq.tar"))
    relevant = [w for w in caught if issubclass(w.category, IqTarSpecWarning)]
    assert relevant
    assert all(w.filename == __file__ for w in relevant)


def test_load_meta_keeps_the_data_file_name_and_the_channel_count():
    meta = iqtar.Load().load_meta(str(DATA_DIR / "dummy_multi_channel.iq.tar"))
    items = meta.storages[0].meta
    assert items["datafilename"]
    assert items["numberofchannels"] == 2
    assert items["center_frequency"] == 1e9


# --------------------------------------------------------------------------- #
# load_in_chunks: arguments that the adapter refuses but the legacy method accepted
# --------------------------------------------------------------------------- #


def _chunk(samples: Any, offset: Any) -> ParentStorage:
    return iqtar.Load().load_in_chunks(
        str(DATA_DIR / "dummy_huge.iq.tar"), samples, offset
    )


@pytest.mark.parametrize("flag", [True, np.True_])
def test_a_bool_window_is_read_as_one(flag):
    expected = _chunk(1, 1).storages[0].data
    np.testing.assert_array_equal(_chunk(flag, flag).storages[0].data, expected)


@pytest.mark.parametrize("flag", [False, np.False_])
def test_a_false_window_value_is_zero(flag):
    assert len(_chunk(flag, 2).storages[0].data) == 0
    np.testing.assert_array_equal(
        _chunk(2, flag).storages[0].data, _chunk(2, 0).storages[0].data
    )


@pytest.mark.parametrize(("samples", "offset"), [(None, 1), (1, None), (None, None)])
def test_none_in_a_window_raises_type_error_as_before(samples, offset):
    with pytest.raises(TypeError, match="not supported between"):
        _chunk(samples, offset)


def test_a_negative_window_value_raises_the_legacy_message():
    with pytest.raises(ValueError, match="samples and offset must not be negative"):
        _chunk(-1, 0)
    with pytest.raises(ValueError, match="samples and offset must not be negative"):
        _chunk(1, -1)


@pytest.mark.parametrize("value", [1.0, 1.5, float("nan")])
def test_a_float_window_value_raises_type_error(value):
    with pytest.raises(TypeError):
        _chunk(value, 1)
    with pytest.raises(TypeError):
        _chunk(1, value)


@pytest.mark.parametrize("value", [2**70, 2**63])
def test_a_window_value_beyond_a_file_position_raises_value_error(value):
    with pytest.raises(ValueError):
        _chunk(1, value)


def test_a_chunk_of_a_multichannel_file_is_refused():
    with pytest.raises(ValueError, match="only supported for single channel"):
        iqtar.Load().load_in_chunks(str(DATA_DIR / "dummy_multi_channel.iq.tar"), 1, 1)


def test_a_chunk_beyond_the_end_is_empty():
    assert len(_chunk(5, 10**6).storages[0].data) == 0


# --------------------------------------------------------------------------- #
# Save: scale, gain and the checks that run before anything is written
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("scale", [True, np.True_])
def test_a_bool_scale_is_the_number_one(scale):
    assert _digest(_one(), scale) == _digest(_one(), 1.0)


def test_a_false_scale_is_refused_as_zero():
    with pytest.raises(ValueError, match="positive, finite"):
        iqtar.Save().save(io.BytesIO(), _one(), False)


def test_a_none_scale_raises_type_error_and_writes_nothing():
    buffer = io.BytesIO()
    with pytest.raises(TypeError, match="NoneType"):
        iqtar.Save().save(buffer, _one(), None)  # ty: ignore[invalid-argument-type]
    assert buffer.getvalue() == b""


@pytest.mark.parametrize("scale", [0, -1, float("nan"), float("inf")])
def test_a_scale_that_is_not_positive_and_finite_is_refused(scale):
    with pytest.raises(ValueError, match="positive, finite"):
        iqtar.Save().save(io.BytesIO(), _one(), scale)


def test_a_numeric_text_scale_is_read_as_a_number():
    assert _digest(_one(), "2") == _digest(_one(), 2.0)


def test_the_scalingfactor_of_the_metadata_is_ignored_even_if_it_is_a_bool():
    reference = _digest(_one(), 3.0)
    assert _digest(_one(scalingfactor=True), 3.0) == reference
    assert _digest(_one(scalingfactor=7), 3.0) == reference
    assert _digest(_one(scalingfactor="abc"), 3.0) == reference
    assert _digest(_one(full_scale_volts=True), 3.0) == reference
    assert _digest(_one(scalingfactor=2, full_scale_volts=3), 3.0) == reference


def test_the_default_scale_writes_one_whatever_the_metadata_says():
    assert _digest(_one(scalingfactor=5)) == _digest(_one(), 1.0)


def test_a_gain_other_than_one_warns_and_is_ignored():
    with pytest.warns(UserWarning, match="stores no gain"):
        gained = _digest(_one(), gain=0.5)
    assert gained == _digest(_one())


def test_the_scale_is_checked_before_the_samples():
    with pytest.raises(ValueError, match="positive, finite"):
        iqtar.Save().save(io.BytesIO(), _one(np.zeros((2, 2), np.complex64)), 0)


def test_a_missing_clock_is_refused_with_the_legacy_message():
    storage = Storage(no_defaults=True)
    storage.data = _c64()
    buffer = io.BytesIO()
    with pytest.raises(ValueError, match="Clock is a mandatory parameter!"):
        iqtar.Save().save(buffer, _parent(storage))
    assert buffer.getvalue() == b""


@pytest.mark.parametrize("clock", [0, -1, float("nan"), float("inf"), "1e6", True])
def test_an_invalid_clock_is_refused_with_the_legacy_message(clock):
    with pytest.raises(ValueError, match="Clock must be a finite number above zero"):
        iqtar.Save().save(io.BytesIO(), _one(clock=clock))


def test_only_the_clock_of_the_first_channel_counts():
    parent = _parent(_storage(_c64(), clock=1e6), _storage(_c64(), clock=2e6))
    reference = _parent(_storage(_c64(), clock=1e6), _storage(_c64(), clock=1e6))
    assert _digest(parent) == _digest(reference)


def test_the_clock_of_a_later_channel_is_not_checked():
    parent = _parent(_storage(_c64(), clock=1e6), _storage(_c64(), clock=None))
    reference = _parent(_storage(_c64(), clock=1e6), _storage(_c64(), clock=1e6))
    assert _digest(parent) == _digest(reference)


def test_the_default_clock_warns_once_and_is_written():
    storage = _storage(_c64())
    assert isinstance(storage.meta["clock"], DefaultClock)
    with pytest.warns(UserWarning, match="no clock set") as caught:
        digest = _digest(_parent(storage))
    assert len(caught) == 1
    assert digest == _digest(_one(clock=1e9))


def test_channels_of_different_lengths_are_refused_before_the_clock_is_checked():
    parent = _parent(_storage(_c64(4), clock=1e6), _storage(_c64(5), clock=None))
    with pytest.raises(ValueError, match="all channels must have the same number"):
        iqtar.Save().save(io.BytesIO(), parent)


def test_a_save_without_storages_raises_index_error():
    with pytest.raises(IndexError):
        iqtar.Save().save(io.BytesIO(), _parent())


def test_a_failed_save_leaves_no_partial_stream():
    buffer = io.BytesIO()
    with pytest.raises(ValueError, match="XML 1.0"):
        iqtar.Save().save(buffer, _one(comment="a\x00b"))
    assert buffer.getvalue() == b""


# --------------------------------------------------------------------------- #
# Save: samples of any shape and type that the legacy saver accepted
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "samples",
    [
        np.arange(4, dtype=np.float32),
        np.arange(4),
        [1 + 1j, 2, 3j, 4],
        np.zeros(0, dtype=np.complex64),
        np.zeros(0),
        _c64(8)[::2],
        _c64().astype(">c8"),
        np.asfortranarray(_c64()),
        np.ones(4, dtype=np.clongdouble),
        np.array([1 + 1j, 2], dtype=object),
        np.ma.masked_array(_c64(), mask=[True, False, False, False]),
    ],
    ids=[
        "float32",
        "int64",
        "list",
        "empty-complex",
        "empty-real",
        "strided",
        "big-endian",
        "fortran",
        "clongdouble",
        "object",
        "masked",
    ],
)
def test_samples_are_converted_as_the_legacy_saver_converted_them(samples):
    stream = io.BytesIO()
    iqtar.Save().save(stream, _one(samples))
    loaded = _load(io.BytesIO(stream.getvalue()))
    expected = np.asarray(samples).astype(np.complex128).astype(np.complex64)
    np.testing.assert_array_equal(loaded.storages[0].data, expected)


@pytest.mark.parametrize(
    ("shape", "length"), [((4, 1), 4), ((4, 1, 1), 4), ((1, 1), 1), ((0, 3), 0)]
)
def test_a_column_of_samples_is_written_like_a_one_dimensional_array(shape, length):
    flat = np.full(length, 1 + 2j, dtype=np.complex64)
    assert _digest(_one(flat.reshape(shape))) == _digest(_one(flat))


@pytest.mark.parametrize("shape", [(2, 4), (1, 4), (3, 2, 2)])
def test_samples_that_are_not_a_vector_or_a_column_are_refused_before_writing(shape):
    buffer = io.BytesIO()
    with pytest.raises(ValueError, match="one-dimensional"):
        iqtar.Save().save(buffer, _one(np.ones(shape, dtype=np.complex64)))
    assert buffer.getvalue() == b""


@pytest.mark.parametrize("samples", [None, np.array(1 + 1j)], ids=["none", "scalar"])
def test_samples_without_a_length_raise_type_error(samples):
    with pytest.raises(TypeError, match="unsized"):
        iqtar.Save().save(io.BytesIO(), _one(samples))


def test_samples_that_are_text_raise_value_error():
    with pytest.raises(ValueError, match="malformed string"):
        iqtar.Save().save(io.BytesIO(), _one(np.array(["a", "b"])))


def test_the_saver_does_not_change_the_storages():
    samples = _c64()
    parent = _one(samples, comment="keep")
    meta_before = dict(parent.storages[0].meta.items())
    iqtar.Save().save(io.BytesIO(), parent)
    assert parent.storages[0].data is samples
    assert dict(parent.storages[0].meta.items()) == meta_before
    assert parent.timestamp == FIXED


def test_a_date_that_is_not_a_datetime_is_replaced_by_the_time_of_the_parent_storage():
    buffer = io.BytesIO()
    iqtar.Save().save(buffer, _one(date="2020-01-01"))
    buffer.seek(0)
    with tarfile.open(fileobj=buffer) as tar:
        xml = next(m for m in tar.getmembers() if m.name.endswith(".xml"))
        handle = tar.extractfile(xml)
        assert handle is not None
        text = handle.read().decode()
        mtimes = {m.mtime for m in tar.getmembers()}
    assert f"<DateTime>{FIXED.isoformat()}</DateTime>" in text
    assert mtimes == {int(FIXED.timestamp())}


def test_the_date_of_the_metadata_is_kept_if_it_is_a_datetime():
    moment = datetime(2020, 1, 2, 3, 4, 5)
    buffer = io.BytesIO()
    iqtar.Save().save(buffer, _one(date=moment))
    assert f"<DateTime>{moment.isoformat()}</DateTime>".encode() in buffer.getvalue()


def test_a_center_frequency_of_none_is_written_as_text():
    buffer = io.BytesIO()
    iqtar.Save().save(buffer, _one(center_frequency=None))
    assert b'<CenterFrequency unit="Hz">None</CenterFrequency>' in buffer.getvalue()


def test_metadata_without_defaults_writes_no_center_frequency_unless_given():
    buffer = io.BytesIO()
    storage = Storage(no_defaults=True)
    storage.data = _c64()
    storage.meta.update(clock=1e6)
    iqtar.Save().save(buffer, _parent(storage))
    assert b"CenterFrequency" not in buffer.getvalue()
    assert b"<Comment>Created with RsWaveform</Comment>" in buffer.getvalue()


def test_a_saver_hook_still_controls_the_xml(monkeypatch):
    seen: list[str] = []
    real = iqtar.Save._build_xml

    def recording(self, data, data_type, filename, factor):
        seen.append(factor)
        return real(self, data, data_type, filename, factor)

    monkeypatch.setattr(iqtar.Save, "_build_xml", recording)
    iqtar.Save().save(io.BytesIO(), _one(), 4.0)
    assert seen == ["4"]


# --------------------------------------------------------------------------- #
# Byte identity with the 0.6 saver
# --------------------------------------------------------------------------- #

SAVE_CASES: dict[str, Callable[[], tuple[ParentStorage, dict[str, Any]]]] = {
    "single": lambda: (_one(), {}),
    "single-scale": lambda: (_one(), {"scale": 2.5}),
    "single-c128": lambda: (_one(_c128()), {}),
    "single-float-samples": lambda: (_one(np.arange(4, dtype=np.float32)), {}),
    "single-list-samples": lambda: (_one([1 + 1j, 2, 3j, 4]), {}),
    "single-int-samples": lambda: (_one(np.arange(4)), {}),
    "single-column": lambda: (_one(_c64().reshape(-1, 1)), {}),
    "single-empty": lambda: (_one(np.zeros(0, np.complex64)), {}),
    "single-bool-scale": lambda: (_one(), {"scale": True}),
    "single-text-scale": lambda: (_one(), {"scale": "2"}),
    "single-gain-one": lambda: (_one(), {"gain": 1.0}),
    "single-date": lambda: (_one(date=datetime(2020, 1, 2, 3, 4, 5)), {}),
    "single-date-text": lambda: (_one(date="2020-01-01"), {}),
    "single-date-none": lambda: (_one(date=None), {}),
    "single-comment-none": lambda: (_one(comment=None), {}),
    "single-comment-xml": lambda: (_one(comment="a<b>&'\" größe ✓"), {}),
    "single-name": lambda: (_one(name="Mine"), {}),
    "single-name-legacy": lambda: (_one(name="Python iq.tar Writer (x)"), {}),
    "single-datatype-float64": lambda: (_one(datatype="float64"), {}),
    "single-datatype-upper": lambda: (_one(datatype="FLOAT64"), {}),
    "single-datatype-int16": lambda: (_one(datatype="int16"), {}),
    "single-center-zero": lambda: (_one(center_frequency=0), {}),
    "single-center-text": lambda: (_one(center_frequency="2.4e9"), {}),
    "single-center-float": lambda: (_one(center_frequency=2.4e9), {}),
    "single-int-clock": lambda: (_one(clock=1000000), {}),
    "single-numpy-clock": lambda: (_one(clock=np.float32(1e6)), {}),
    "single-meta-scalingfactor": lambda: (_one(scalingfactor=7), {"scale": 3}),
    "single-unknown-meta": lambda: (_one(zzz=[1, 2], level_offs="x"), {}),
    "single-no-defaults": lambda: (_no_defaults(), {}),
    "single-plain-dict-meta": lambda: (_plain_dict_meta(), {}),
    "two-channels": lambda: (
        _parent(_storage(_c64(), clock=1e6), _storage(_c64(seed=9), clock=1e6)),
        {},
    ),
    "two-channels-block": lambda: (
        _parent(_storage(_c64(), clock=1e6), _storage(_c64(seed=9), clock=1e6)),
        {"legacy_block_layout": True},
    ),
    "three-channels-mixed": lambda: (
        _parent(
            _storage(_c64(), clock=1e6, comment="first"),
            _storage(_c128(), clock=1e6, comment="second"),
            _storage(np.arange(4, dtype=np.float32), clock=1e6),
        ),
        {"scale": 0.25},
    ),
    "two-channels-clocks-differ": lambda: (
        _parent(_storage(_c64(), clock=1e6), _storage(_c64(), clock=2e6)),
        {},
    ),
}

# SHA-1 of the stream that the 0.6 saver wrote for each case above.
EXPECTED_DIGESTS: dict[str, str] = {
    "single": "66ce1e156ca238e6679a54bad75906ce030c8b4e",
    "single-bool-scale": "66ce1e156ca238e6679a54bad75906ce030c8b4e",
    "single-c128": "1d92abc6b5fea3c6e5a80ba4ceff38118e95031a",
    "single-center-float": "85d8bac09305750de4883bb3ccf24f9958bd203b",
    "single-center-text": "5f0a416ba6fdbce42dadc10c3bacc1fda833390e",
    "single-center-zero": "045d9ad584ea318c6365d9aa7c487dedf11e6e51",
    "single-column": "66ce1e156ca238e6679a54bad75906ce030c8b4e",
    "single-comment-none": "3cf51b60b5270f5c92eb617e5af41c6b8d5aa0db",
    "single-comment-xml": "72e0dcf6c9afe30fef7e9f6011e8d3c908c155d5",
    "single-datatype-float64": "51974a7971ee585ec5aca2fe22fb657ff9b288f8",
    "single-datatype-int16": "66ce1e156ca238e6679a54bad75906ce030c8b4e",
    "single-datatype-upper": "51974a7971ee585ec5aca2fe22fb657ff9b288f8",
    "single-date": "4533dda622237edd4dc345ba4e1761650f05ad9a",
    "single-date-none": "66ce1e156ca238e6679a54bad75906ce030c8b4e",
    "single-date-text": "66ce1e156ca238e6679a54bad75906ce030c8b4e",
    "single-empty": "71ed609cbfe2c157e8bd168b69fab07089f55410",
    "single-float-samples": "cffdb3b7920aef8e1bb2d232a3840689ef659960",
    "single-gain-one": "66ce1e156ca238e6679a54bad75906ce030c8b4e",
    "single-int-clock": "4badbcc35450832808735f8dc8e8e6f0d5c4b647",
    "single-int-samples": "cffdb3b7920aef8e1bb2d232a3840689ef659960",
    "single-list-samples": "ebd2d6a0c5c41707e2dee4c84263c27952984794",
    "single-meta-scalingfactor": "bf6e62896708d5a776b26f21f86aa6357b69366e",
    "single-name": "c60724957843ea4073f95e0fc8a2f50faeb37500",
    "single-name-legacy": "66ce1e156ca238e6679a54bad75906ce030c8b4e",
    "single-no-defaults": "b7200fb7848377f4080bceb0f8ca40e296189c4d",
    "single-numpy-clock": "66ce1e156ca238e6679a54bad75906ce030c8b4e",
    "single-plain-dict-meta": "0c8b591a9ba8d318e075e42ba98e82df899eb921",
    "single-scale": "40396453156060c635f9fb6193ba1dfe6bd2cbcd",
    "single-text-scale": "ea28dab321348d986d63ce64e43fa7b9828c024f",
    "single-unknown-meta": "66ce1e156ca238e6679a54bad75906ce030c8b4e",
    "three-channels-mixed": "9c16ab09a0474746d5c59f7dc8bd0b7f7e47d3fd",
    "two-channels": "f61e440c808b3a5e6a034c30038ebe26d9cae0e6",
    "two-channels-block": "e314910f62bcda1333609885a71c0755e3f5aa20",
    "two-channels-clocks-differ": "3c7caa3b6a24c57cbcab361f6be54f2554c8a289",
}


@pytest.mark.parametrize("name", sorted(SAVE_CASES))
def test_save_writes_the_bytes_of_the_legacy_saver(name):
    parent, options = SAVE_CASES[name]()
    assert _digest(parent, **options) == EXPECTED_DIGESTS[name]


def test_every_save_case_has_a_pinned_digest():
    assert set(EXPECTED_DIGESTS) == set(SAVE_CASES)


@pytest.mark.parametrize("layout", [False, True])
@pytest.mark.parametrize("name", REFERENCE_FILES)
def test_a_reference_file_loaded_and_saved_again_keeps_its_samples_and_header(
    name, layout
):
    parent = _load(str(DATA_DIR / name), legacy_block_layout=layout)
    buffer = io.BytesIO()
    iqtar.Save().save(buffer, parent, legacy_block_layout=layout)
    again = _load(io.BytesIO(buffer.getvalue()), legacy_block_layout=layout)
    assert again.number_of_storages() == parent.number_of_storages()
    for old, new in zip(parent.storages, again.storages, strict=True):
        np.testing.assert_array_equal(old.data, new.data)
        assert new.meta["clock"] == old.meta["clock"]
        assert new.meta["comment"] == old.meta["comment"]


# --------------------------------------------------------------------------- #
# The key order of the loaded metadata is the one of the 0.6 loader
# --------------------------------------------------------------------------- #

# The default keys of the legacy Meta first, then the keys of the file that are no
# default, in the order in which the loader reads the XML.
REFERENCE_KEY_ORDER = [
    "type",
    "copyright",
    "comment",
    "clock",
    "marker",
    "control_length",
    "control_list",
    "rms",
    "peak",
    "samples",
    "reflevel",
    "date",
    "scalingfactor",
    "datatype",
    "format",
    "name",
    "center_frequency",
]


def _file_style_meta(path: Path) -> Meta:
    """Return the metadata as the 0.6 loader built it: ``Meta(**keys of the XML)``."""
    loader = iqtar.Load()
    with read_file_handle_tar(str(path)) as tar, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        keys = loader._extract_meta(loader._split_data_via_tags(loader._read_xml(tar)))
    keys.pop("datafilename")
    keys.pop("numberofchannels", None)
    return Meta(**keys)


def _npz_member(parent: ParentStorage, member: str) -> bytes:
    buffer = io.BytesIO()
    npz.Save().save(buffer, parent)
    with zipfile.ZipFile(buffer) as archive:
        return archive.read(member)


@pytest.mark.parametrize("name", REFERENCE_FILES)
def test_the_loaded_metadata_has_the_key_order_of_the_legacy_loader(name):
    for storage in _load(str(DATA_DIR / name)).storages:
        assert list(storage.meta) == REFERENCE_KEY_ORDER


def test_the_chunk_of_a_file_has_the_key_order_of_the_legacy_loader():
    parent = iqtar.Load().load_in_chunks(str(DATA_DIR / "dummy_huge.iq.tar"), 3, 5)
    assert list(parent.storages[0].meta) == REFERENCE_KEY_ORDER


@pytest.mark.parametrize("name", REFERENCE_FILES)
def test_the_loaded_metadata_is_the_one_built_from_the_keys_of_the_file(name):
    path = DATA_DIR / name
    expected = _file_style_meta(path)
    for storage in _load(str(path)).storages:
        assert storage.meta == expected
        assert repr(storage.meta) == repr(expected)
        assert pickle.dumps(storage.meta) == pickle.dumps(expected)


@pytest.mark.parametrize("name", ["dummy.iq.tar", "dummy_multi_channel.iq.tar"])
def test_converting_a_reference_file_to_npz_writes_the_metadata_of_the_legacy_loader(
    name, tmp_path
):
    path = DATA_DIR / name
    target = tmp_path / "converted.npz"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        convert(str(path), str(target))
    expected = _load(str(path))
    for storage in expected.storages:
        storage.meta = _file_style_meta(path)
    with zipfile.ZipFile(target) as archive:
        for index in range(expected.number_of_storages()):
            member = f"meta_{index}.npy"
            assert archive.read(member) == _npz_member(expected, member)


# --------------------------------------------------------------------------- #
# Subclasses of Load and Save keep control through their helpers
# --------------------------------------------------------------------------- #


class _CommentTagsLoad(iqtar.Load):
    def _split_data_via_tags(self, content, strict=False):
        tags = super()._split_data_via_tags(content, strict)
        tags["comment"] = ["from the tags", None]
        return tags


class _ExtractingLoad(iqtar.Load):
    def _extract_meta(self, tags, strict=False):
        meta = super()._extract_meta(tags, strict)
        meta["name"] = "from the extraction"
        return meta


class _RecordingLoad(iqtar.Load):
    def __init__(self) -> None:
        self.opened: list[str] = []

    def _open_member(self, tar, filename):
        self.opened.append(filename)
        return super()._open_member(tar, filename)


class _CustomXmlSave(iqtar.Save):
    @staticmethod
    def _write_comment(file, data):
        file.write(b"<Comment>from the subclass</Comment>\n")

    @staticmethod
    def _write_overhead(file, name="RsWaveform"):
        iqtar.Save._write_overhead(file, "Custom Writer")


class _WholeXmlSave(iqtar.Save):
    def _build_xml(self, data, data_type, filename, factor):
        xml = super()._build_xml(data, data_type, filename, factor)
        return xml.replace(b"<Format>", b"<!-- from the subclass -->\n<Format>")


def _xml_of(buffer: io.BytesIO) -> str:
    with tarfile.open(fileobj=io.BytesIO(buffer.getvalue())) as tar:
        member = next(m for m in tar.getmembers() if m.name.endswith(".xml"))
        handle = tar.extractfile(member)
        assert handle is not None
        return handle.read().decode()


def _chunk_of(loader: iqtar.Load) -> ParentStorage:
    return loader.load_in_chunks(str(DATA_DIR / "dummy_huge.iq.tar"), 3, 5)


def _whole(loader: iqtar.Load) -> ParentStorage:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return loader.load(str(DATA_DIR / "dummy.iq.tar"))


@pytest.mark.parametrize("read", [_whole, _chunk_of], ids=["load", "load_in_chunks"])
def test_a_loader_that_overrides_the_tag_split_controls_the_metadata(read):
    assert read(_CommentTagsLoad()).storages[0].meta["comment"] == "from the tags"


@pytest.mark.parametrize("read", [_whole, _chunk_of], ids=["load", "load_in_chunks"])
def test_a_loader_that_overrides_the_meta_extraction_controls_the_metadata(read):
    assert read(_ExtractingLoad()).storages[0].meta["name"] == "from the extraction"


@pytest.mark.parametrize(
    ("read", "name"),
    [(_whole, "dummy.iq.tar"), (_chunk_of, "dummy_huge.iq.tar")],
    ids=["load", "load_in_chunks"],
)
def test_a_loader_that_overrides_the_member_lookup_is_asked_for_the_data(read, name):
    loader = _RecordingLoad()
    read(loader)
    meta = iqtar.Load().load_meta(str(DATA_DIR / name)).storages[0].meta
    assert loader.opened == [meta["datafilename"]]


def test_a_saver_that_overrides_the_xml_pieces_controls_the_file():
    buffer = io.BytesIO()
    _CustomXmlSave().save(buffer, _one())
    xml = _xml_of(buffer)
    assert "<Comment>from the subclass</Comment>" in xml
    assert "<Name>Custom Writer</Name>" in xml


def test_a_saver_that_overrides_the_whole_xml_controls_the_file():
    buffer = io.BytesIO()
    _WholeXmlSave().save(buffer, _one())
    assert "<!-- from the subclass -->" in _xml_of(buffer)


# --------------------------------------------------------------------------- #
# Cases that a mutation of the wrappers found uncovered
# --------------------------------------------------------------------------- #


def test_real_float64_samples_keep_their_precision_in_a_float64_file():
    samples = np.array([1 / 3, 2 / 3, 0.1, 1e-9])
    buffer = io.BytesIO()
    iqtar.Save().save(buffer, _one(samples, datatype="float64"))
    again = _load(io.BytesIO(buffer.getvalue()), dtype=np.complex128)
    np.testing.assert_array_equal(again.storages[0].data, samples.astype(np.complex128))


@pytest.mark.parametrize("text", ["0", "-5"])
def test_a_chunk_of_a_file_with_a_clock_of_zero_or_below_loads(text):
    parent = iqtar.Load().load_in_chunks(io.BytesIO(_clock_file(text)), 2, 1)
    assert parent.storages[0].meta["clock"] == float(text)
    assert len(parent.storages[0].data) == 2
