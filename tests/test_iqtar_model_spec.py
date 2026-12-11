"""Behavior of the iq.tar adapter of the typed model, written from its specification.

The contract of the private module ``RsWaveform.iqtar._model``:

* ``decode`` reads an iq.tar archive (path or binary stream) into a ``Waveform`` (one
  channel) or a ``MultiChannelWaveform`` (more channels). The samples are the ones the
  legacy loader returns. The metadata is a plain dict with the typed key names of the
  file and no keys from legacy defaults. Warnings and errors are those of the legacy
  loader. ``offset`` and ``count`` read a window of a single-channel file.
* ``read_meta`` returns the same file-level metadata without decoding samples.
* ``encode`` writes the bytes the legacy saver writes for the same content. The
  ScalingFactor is ``scale``, else the metadata ``full_scale_volts``, else 1. With
  ``scale`` the samples are written unchanged; without it they are stored divided by
  ``full_scale_volts``, so that ``decode`` returns them within the precision of the
  stored samples. Waveforms of other types raise ``TypeError`` and nothing is written.
* ``ADAPTER`` bundles the three functions as a ``FormatAdapter`` named ``iqtar``.
  Importing the module registers nothing and does not change the legacy classes.

The reference files in ``tests/data`` and archives built in memory serve as inputs.
"""

import copy
import datetime
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast
from xml.sax.saxutils import escape

import numpy as np
import pytest

import RsWaveform
from RsWaveform._registry import FormatAdapter
from RsWaveform.errors import IqTarParseError, IqTarSpecWarning
from RsWaveform.iqtar import Load, Save, _model
from RsWaveform.iqtar._model import ADAPTER
from RsWaveform.legacy import ParentStorage
from RsWaveform.legacy.meta.defaults import DefaultClock
from RsWaveform.model.multi import MultiChannelWaveform, MultiSegmentWaveform
from RsWaveform.model.waveform import Waveform

DATA_DIR = Path(__file__).parent / "data"
REFERENCE_FILES = (
    "dummy.iq.tar",
    "dummy_huge.iq.tar",
    "dummy_iso_time.iq.tar",
    "dummy_multi_channel.iq.tar",
)
# The tests check result types and option handling at run time, so the type checker
# sees the three functions without their static signatures.
decode: Callable[..., Any] = _model.decode
encode: Callable[..., Any] = _model.encode
read_meta: Callable[..., Any] = _model.read_meta

FIXED_DATE = datetime.datetime(2021, 5, 17, 13, 45, 30, 123456)
NEVER_KEPT_KEYS = {"scalingfactor", "datafilename", "numberofchannels"}
_COMMENT = "RS WaveForm, TheAE-RA"

# What each reference file holds, read from its XML. The DateTime of the iso time
# file carries a UTC offset and seven fractional digits; its value is checked against
# the legacy loader in ``test_the_date_of_the_iso_time_file_is_the_legacy_date``.
REFERENCE_META: dict[str, dict[str, Any]] = {
    "dummy.iq.tar": {
        "name": "Python iq.tar Writer (iqdata.py)",
        "comment": _COMMENT,
        "date": datetime.datetime(2023, 3, 1, 10, 19, 37, 43312),
        "samples": 2,
        "clock": 10000.0,
        "format": "complex",
        "datatype": "float32",
        "full_scale_volts": 1.0,
    },
    "dummy_huge.iq.tar": {
        "name": "Python iq.tar Writer",
        "comment": _COMMENT,
        "date": datetime.datetime(2023, 4, 11, 10, 32, 30, 586434),
        "samples": 100015,
        "clock": 10000.0,
        "format": "complex",
        "datatype": "float32",
        "full_scale_volts": 1.0,
    },
    "dummy_iso_time.iq.tar": {
        "name": "Python iq.tar Writer (iqdata.py)",
        "comment": _COMMENT,
        "samples": 2,
        "clock": 10000.0,
        "format": "complex",
        "datatype": "float32",
        "full_scale_volts": 1.0,
    },
    "dummy_multi_channel.iq.tar": {
        "name": "Python iq.tar Writer",
        "comment": _COMMENT,
        "date": datetime.datetime(2023, 3, 3, 8, 9, 25, 842264),
        "samples": 2,
        "clock": 10000.0,
        "format": "complex",
        "datatype": "float32",
        "full_scale_volts": 1.0,
    },
}


# --------------------------------------------------------------------------- #
# Helpers: reference files, legacy loader and saver
# --------------------------------------------------------------------------- #


@pytest.fixture(params=REFERENCE_FILES)
def reference(request) -> Path:
    return DATA_DIR / request.param


def decode_quiet(source: Any, **options: Any) -> Any:
    """Decode and ignore spec warnings, for inputs whose warnings do not matter."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IqTarSpecWarning)
        return decode(source, **options)


def decode_without_warnings(source: Any, **options: Any) -> Any:
    """Decode and fail on any warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return decode(source, **options)


def legacy_load(source: Any, **options: Any) -> ParentStorage:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IqTarSpecWarning)
        return Load().load(source, **options)


def legacy_channels(source: Any, **options: Any) -> list[np.ndarray]:
    return [storage.data for storage in legacy_load(source, **options).storages]


def channels_of(result: Any) -> list[np.ndarray]:
    return [part.iq for part in result.parts]


def decoded_reference_meta(path: Path) -> dict[str, Any]:
    """The meta of a decode: the keys of the file, without the clock (a field)."""
    return {
        key: value
        for key, value in expected_reference_meta(path).items()
        if key != "clock"
    }


def expected_reference_meta(path: Path) -> dict[str, Any]:
    meta = dict(REFERENCE_META[path.name])
    if path.name == "dummy_iso_time.iq.tar":
        meta["date"] = legacy_load(path).storages[0].meta["date"]
    return meta


# --------------------------------------------------------------------------- #
# Helpers: archives built in memory
# --------------------------------------------------------------------------- #


def float_channels(count: int, length: int = 4) -> list[np.ndarray]:
    """Channels whose values are exact in float32, also after a factor of 2.5."""
    t = np.arange(length)
    return [
        (t + 1) * 0.25 * (c + 1) - 1j * (t + 2) * 0.125 * (c + 1) for c in range(count)
    ]


def int_channels(count: int, length: int = 4) -> list[np.ndarray]:
    """Channels of raw int16 codes; the loaded value is the code divided by 2**15."""
    t = np.arange(length)
    return [(100 * (c + 1) + t) - 1j * (50 * (c + 1) + t) for c in range(count)]


def random_channels(
    count: int, length: int = 16, dtype: Any = np.complex64, seed: int = 3
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [
        (rng.standard_normal(length) + 1j * rng.standard_normal(length)).astype(dtype)
        for _ in range(count)
    ]


def divided(chan: np.ndarray, value: float) -> np.ndarray:
    """``chan`` divided by ``value`` part by part, at the precision of ``chan``."""
    real = chan.real.dtype.type(value)
    result = np.empty_like(chan)
    result.real, result.imag = chan.real / real, chan.imag / real
    return result


def wire_payload(chans: list[np.ndarray], data_type: str, layout: str) -> bytes:
    """Raw member bytes: time interleaved (default) or channel after channel."""
    wire = "<i2" if data_type == "int16" else "<f4"
    pairs = [np.stack([c.real, c.imag], axis=1).astype(wire) for c in chans]
    axis = 1 if layout == "interleaved" else 0
    return np.stack(pairs, axis=axis).tobytes()


def expected_samples(
    chans: list[np.ndarray],
    data_type: str,
    scale: float = 1.0,
    dtype: Any = np.complex64,
) -> list[np.ndarray]:
    divisor = 32768 if data_type == "int16" else 1
    return [(c / divisor * scale).astype(dtype) for c in chans]


def binary_name(channels: int, data_type: str) -> str:
    return f"d.complex.{channels}ch.{data_type}"


def _element(tag: str, text: str, unit: str | None = None) -> str:
    attribute = f' unit="{unit}"' if unit else ""
    return f"<{tag}{attribute}>{text}</{tag}>"


def xml_elements(
    *,
    samples: int,
    channels: int = 1,
    data_type: str = "float32",
    clock: str = "1000",
    scaling: str = "1",
    name: str | None = "test",
    comment: str | None = None,
    date: str | None = None,
    center_frequency: str | None = None,
) -> dict[str, str]:
    """The elements of a well-formed file, in the order of the specification."""
    elements: dict[str, str] = {}
    if name is not None:
        elements["Name"] = _element("Name", escape(name))
    if comment is not None:
        elements["Comment"] = _element("Comment", escape(comment))
    if date is not None:
        elements["DateTime"] = _element("DateTime", date)
    elements["Samples"] = _element("Samples", str(samples))
    elements["Clock"] = _element("Clock", clock, "Hz")
    elements["Format"] = _element("Format", "complex")
    elements["DataType"] = _element("DataType", data_type)
    elements["ScalingFactor"] = _element("ScalingFactor", scaling, "V")
    elements["NumberOfChannels"] = _element("NumberOfChannels", str(channels))
    elements["DataFilename"] = _element(
        "DataFilename", binary_name(channels, data_type)
    )
    if center_frequency is not None:
        elements["UserData"] = (
            "<UserData><RohdeSchwarz><SpectrumAnalyzer>"
            + _element("CenterFrequency", center_frequency, "Hz")
            + "</SpectrumAnalyzer></RohdeSchwarz></UserData>"
        )
    return elements


def render_xml(elements: dict[str, str]) -> bytes:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<RS_IQ_TAR_FileFormat fileFormatVersion="2">\n'
        + "\n".join(elements.values())
        + "\n</RS_IQ_TAR_FileFormat>\n"
    ).encode()


def build_tar(members: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, payload in members:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def archive(
    chans: list[np.ndarray],
    *,
    data_type: str = "float32",
    layout: str = "interleaved",
    samples: int | None = None,
    edit: Callable[[dict[str, str]], dict[str, str]] | None = None,
    **xml_options: Any,
) -> bytes:
    """An iq.tar archive that holds ``chans``; ``edit`` may damage its XML."""
    elements = xml_elements(
        samples=len(chans[0]) if samples is None else samples,
        channels=len(chans),
        data_type=data_type,
        **xml_options,
    )
    if edit is not None:
        elements = edit(elements)
    payload = wire_payload(chans, data_type, layout)
    return build_tar(
        [
            (binary_name(len(chans), data_type), payload),
            ("d.xml", render_xml(elements)),
        ]
    )


def without(tag: str) -> Callable[[dict[str, str]], dict[str, str]]:
    return lambda elements: {k: v for k, v in elements.items() if k != tag}


def replace_text(tag: str, text: str) -> Callable[[dict[str, str]], dict[str, str]]:
    def edit(elements: dict[str, str]) -> dict[str, str]:
        elements = dict(elements)
        elements[tag] = re.sub(
            rf"(<{tag}[^>]*>)[^<]*(</{tag}>)", rf"\g<1>{text}\g<2>", elements[tag]
        )
        return elements

    return edit


def name_moved_last(elements: dict[str, str]) -> dict[str, str]:
    moved = dict(elements)
    moved["Name"] = moved.pop("Name")
    return moved


def members_of(content: bytes) -> dict[str, bytes]:
    """The members of a written archive by name, in archive order."""
    result: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(content)) as tar:
        for member in tar.getmembers():
            handle = tar.extractfile(member)
            assert handle is not None, f"{member.name} is not a regular file"
            result[member.name] = handle.read()
    return result


def xml_of(content: bytes) -> str:
    members = members_of(content)
    (xml_name,) = [name for name in members if name.endswith(".xml")]
    return members[xml_name].decode("utf-8")


def element_text(xml: str, tag: str) -> str:
    found = re.search(rf"<{tag}[^>]*>([^<]*)</{tag}>", xml)
    assert found is not None, f"no {tag} element in {xml}"
    return found.group(1)


# --------------------------------------------------------------------------- #
# Helpers: encoding
# --------------------------------------------------------------------------- #


class _SubWaveform(Waveform):
    """A subclass: the writer accepts it like a Waveform."""


class _SubMultiChannel(MultiChannelWaveform):
    """A subclass: the writer accepts it like a MultiChannelWaveform."""


def model_of(
    chans: list[np.ndarray],
    *,
    clock: Any = 1e6,
    meta: dict[str, Any] | None = None,
) -> Waveform | MultiChannelWaveform:
    """One channel: the metadata is the waveform's. More: the file's."""
    file_meta: Any = dict(meta or {})
    if len(chans) == 1:
        return Waveform(chans[0], clock, file_meta)
    return MultiChannelWaveform([Waveform(c, clock) for c in chans], file_meta)


def legacy_parent(
    chans: list[np.ndarray], meta: dict[str, Any], clock: Any
) -> ParentStorage:
    """A legacy ParentStorage with the same keys; no legacy defaults leak in."""
    legacy_meta = {
        ("scalingfactor" if key == "full_scale_volts" else key): value
        for key, value in meta.items()
    }
    legacy_meta["clock"] = clock
    parent = ParentStorage(len(chans), no_defaults=True)
    for storage, chan in zip(parent.storages, chans, strict=True):
        storage.data = chan
        storage.meta.update(legacy_meta)
    return parent


def legacy_bytes(
    chans: list[np.ndarray],
    meta: dict[str, Any],
    *,
    clock: Any = 1e6,
    scale: float = 1.0,
    legacy_block_layout: bool = False,
) -> bytes:
    buf = io.BytesIO()
    Save().save(
        buf,
        legacy_parent(chans, meta, clock),
        scale,
        legacy_block_layout=legacy_block_layout,
    )
    return buf.getvalue()


def adapter_bytes(
    chans: list[np.ndarray],
    meta: dict[str, Any],
    *,
    clock: Any = 1e6,
    scale: float | None = None,
    legacy_block_layout: bool = False,
) -> bytes:
    buf = io.BytesIO()
    encode(
        buf,
        model_of(chans, clock=clock, meta=meta),
        scale=scale,
        legacy_block_layout=legacy_block_layout,
    )
    return buf.getvalue()


def warnings_of(call: Callable[[], Any]) -> list[tuple[type, str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [(w.category, str(w.message)) for w in caught]


class Sink:
    """A write target, a stream or a path, that can tell whether it was touched."""

    def __init__(self, kind: str, directory: Path) -> None:
        self.directory = directory
        self.stream = io.BytesIO() if kind == "stream" else None
        self.target: Any = (
            self.stream if self.stream is not None else directory / "out.iq.tar"
        )

    def untouched(self) -> bool:
        if self.stream is not None:
            return self.stream.getvalue() == b""
        return os.listdir(self.directory) == []

    def content(self) -> bytes:
        if self.stream is not None:
            return self.stream.getvalue()
        return Path(self.target).read_bytes()

    def source(self) -> Any:
        """Something ``decode`` can read the written archive from."""
        return io.BytesIO(self.content()) if self.stream is not None else self.target


@pytest.fixture(params=["stream", "path"])
def sink(request, tmp_path) -> Sink:
    return Sink(request.param, tmp_path)


# --------------------------------------------------------------------------- #
# ADAPTER and the module
# --------------------------------------------------------------------------- #


def test_adapter_is_a_format_adapter_named_iqtar():
    assert isinstance(ADAPTER, FormatAdapter)
    assert ADAPTER.name == "iqtar"


def test_adapter_accepts_waveform_and_multichannel_in_this_order():
    assert ADAPTER.accepted_types == (Waveform, MultiChannelWaveform)


def test_adapter_operations_are_the_module_functions():
    assert ADAPTER.decode is decode
    assert ADAPTER.encode is encode
    assert ADAPTER.read_meta is read_meta


def test_adapter_refuses_a_multi_segment_waveform():
    segments = MultiSegmentWaveform([Waveform(np.zeros(2, np.complex64), 1e6)])
    with pytest.raises(TypeError):
        ADAPTER.check_accepts(segments)
    ADAPTER.check_accepts(Waveform(np.zeros(2, np.complex64), 1e6))
    ADAPTER.check_accepts(model_of(random_channels(2)))


_IMPORT_PROBE = """
import io, json, sys, warnings

from RsWaveform import _registry
from RsWaveform.iqtar import Load, Save


def snapshot(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parent = Load().load(path)
    saved = io.BytesIO()
    Save().save(saved, parent, 1.0)
    channels = [
        [s.data.dtype.str, s.data.tobytes().hex(), repr(sorted(s.meta.items()))]
        for s in parent.storages
    ]
    return [channels, saved.getvalue().hex()]


names_before = list(_registry.adapter_names())
legacy_before = snapshot(sys.argv[1])
import RsWaveform.iqtar._model
names_after = list(_registry.adapter_names())
legacy_after = snapshot(sys.argv[1])
print(json.dumps([names_before, names_after, legacy_before, legacy_after]))
"""


def test_importing_the_module_registers_nothing_and_keeps_the_legacy_classes():
    result = subprocess.run(  # noqa: S603 - fixed arguments, current interpreter
        [sys.executable, "-c", _IMPORT_PROBE, str(DATA_DIR / "dummy.iq.tar")],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    names_before, names_after, legacy_before, legacy_after = json.loads(
        result.stdout.strip().splitlines()[-1]
    )
    assert names_after == names_before
    assert legacy_after == legacy_before


def test_legacy_load_and_save_are_unchanged_after_using_the_adapter():
    def snapshot() -> tuple[list[tuple[bytes, str]], bytes]:
        parent = legacy_load(DATA_DIR / "dummy.iq.tar")
        saved = io.BytesIO()
        Save().save(saved, parent, 1.0)
        samples = [
            (s.data.tobytes(), repr(sorted(s.meta.items()))) for s in parent.storages
        ]
        return samples, saved.getvalue()

    before = snapshot()
    waveform = decode(DATA_DIR / "dummy.iq.tar")
    read_meta(DATA_DIR / "dummy.iq.tar")
    encode(io.BytesIO(), waveform, scale=2.5)
    assert snapshot() == before


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda p: decode(p, True), id="decode-strict"),
        pytest.param(lambda p: decode(p, False, True), id="decode-layout"),
        pytest.param(lambda p: read_meta(p, True), id="read_meta-strict"),
        pytest.param(lambda p: encode(io.BytesIO(), decode(p), 2.5), id="encode-scale"),
    ],
)
def test_options_are_keyword_only(call):
    with pytest.raises(TypeError):
        call(DATA_DIR / "dummy.iq.tar")


# --------------------------------------------------------------------------- #
# decode: result types, sources and samples
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("name", "channels"),
    [
        ("dummy.iq.tar", 1),
        ("dummy_huge.iq.tar", 1),
        ("dummy_iso_time.iq.tar", 1),
        ("dummy_multi_channel.iq.tar", 2),
    ],
)
def test_reference_file_decodes_to_the_type_of_its_channel_count(name, channels):
    result = decode_quiet(DATA_DIR / name)
    assert type(result) is (Waveform if channels == 1 else MultiChannelWaveform)
    assert len(result.parts) == channels
    assert all(isinstance(part, Waveform) for part in result.parts)


@pytest.mark.parametrize("count", [2, 3])
def test_more_than_one_channel_decodes_to_a_multichannel_waveform(count):
    raw = archive(float_channels(count))
    result = decode_without_warnings(io.BytesIO(raw))
    assert type(result) is MultiChannelWaveform
    assert len(result.parts) == count


def test_one_channel_decodes_to_a_waveform():
    result = decode_without_warnings(io.BytesIO(archive(float_channels(1))))
    assert type(result) is Waveform


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("legacy_block_layout", [False, True])
def test_reference_samples_equal_the_legacy_loader_values_and_dtype(
    reference, legacy_block_layout, dtype
):
    options = {"legacy_block_layout": legacy_block_layout, "dtype": dtype}
    expected = legacy_channels(reference, **options)
    got = channels_of(decode_quiet(reference, **options))
    assert len(got) == len(expected)
    for actual, wanted in zip(got, expected, strict=True):
        assert actual.dtype == wanted.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(actual, wanted)


def test_samples_default_to_complex64():
    result = decode_quiet(DATA_DIR / "dummy.iq.tar")
    assert result.iq.dtype == np.complex64


def test_single_channel_reference_samples_are_the_stored_float32_values():
    result = decode(DATA_DIR / "dummy.iq.tar")
    expected = np.array([0.2 + 0.4j, 0.6 + 0.8j], dtype=np.complex64)
    np.testing.assert_array_equal(result.iq, expected)


def test_multichannel_reference_is_time_interleaved_by_default():
    result = decode_quiet(DATA_DIR / "dummy_multi_channel.iq.tar")
    first, second = channels_of(result)
    np.testing.assert_array_equal(
        first, np.array([0.2 + 0.4j, 0.2 + 0.4j], dtype=np.complex64)
    )
    np.testing.assert_array_equal(
        second, np.array([0.6 + 0.8j, 0.6 + 0.8j], dtype=np.complex64)
    )


def test_multichannel_reference_with_legacy_block_layout_reads_channel_by_channel():
    result = decode(DATA_DIR / "dummy_multi_channel.iq.tar", legacy_block_layout=True)
    expected = np.array([0.2 + 0.4j, 0.6 + 0.8j], dtype=np.complex64)
    for channel in channels_of(result):
        np.testing.assert_array_equal(channel, expected)


@pytest.mark.parametrize("layout_name", ["interleaved", "block"])
@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize(
    ("data_type", "make_channels"),
    [("float32", float_channels), ("int16", int_channels)],
)
@pytest.mark.parametrize("scale", [1, 2.5])
def test_own_archives_give_the_stored_values_times_the_scaling_factor(
    layout_name, count, data_type, make_channels, scale
):
    chans = make_channels(count)
    raw = archive(chans, data_type=data_type, layout=layout_name, scaling=str(scale))
    result = decode_without_warnings(
        io.BytesIO(raw), legacy_block_layout=layout_name == "block"
    )
    expected = expected_samples(chans, data_type, scale)
    for actual, wanted in zip(channels_of(result), expected, strict=True):
        assert actual.dtype == np.complex64
        np.testing.assert_array_equal(actual, wanted)


@pytest.mark.parametrize("layout_name", ["interleaved", "block"])
@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("data_type", ["float32", "int16"])
@pytest.mark.parametrize("scale", [1, 2.5])
def test_own_archives_equal_the_legacy_loader(layout_name, count, data_type, scale):
    chans = (float_channels if data_type == "float32" else int_channels)(count)
    raw = archive(chans, data_type=data_type, layout=layout_name, scaling=str(scale))
    block = layout_name == "block"
    expected = legacy_channels(io.BytesIO(raw), legacy_block_layout=block)
    got = channels_of(
        decode_without_warnings(io.BytesIO(raw), legacy_block_layout=block)
    )
    for actual, wanted in zip(got, expected, strict=True):
        assert actual.dtype == wanted.dtype
        np.testing.assert_array_equal(actual, wanted)


def test_default_layout_does_not_read_block_data_in_place_of_interleaved_data():
    chans = float_channels(2)
    raw = archive(chans, layout="block")
    wrong = channels_of(decode_without_warnings(io.BytesIO(raw)))
    right = channels_of(
        decode_without_warnings(io.BytesIO(raw), legacy_block_layout=True)
    )
    assert not np.array_equal(wrong[0], right[0])
    for actual, wanted in zip(right, expected_samples(chans, "float32"), strict=True):
        np.testing.assert_array_equal(actual, wanted)


def test_complex128_option_returns_complex128_arrays_with_the_same_values():
    chans = float_channels(2)
    raw = archive(chans, scaling="2.5")
    result = decode_without_warnings(io.BytesIO(raw), dtype=np.complex128)
    expected = expected_samples(chans, "float32", 2.5, np.complex128)
    for actual, wanted in zip(channels_of(result), expected, strict=True):
        assert actual.dtype == np.complex128
        np.testing.assert_array_equal(actual, wanted)


def test_an_empty_file_decodes_to_an_empty_waveform():
    raw = archive([np.zeros(0, dtype=np.complex128)], samples=0, clock="2000")
    result = decode_without_warnings(io.BytesIO(raw))
    assert type(result) is Waveform
    assert result.iq.shape == (0,)
    assert result.iq.dtype == np.complex64
    assert result.clock == 2000.0
    assert result.meta["samples"] == 0


@pytest.mark.parametrize("kind", ["str", "path", "bytesio", "file", "buffered"])
def test_every_kind_of_source_gives_the_same_waveform(kind):
    path = DATA_DIR / "dummy.iq.tar"
    expected = decode(path)
    if kind == "str":
        result = decode(str(path))
    elif kind == "path":
        result = decode(path)
    elif kind == "bytesio":
        result = decode(io.BytesIO(path.read_bytes()))
    elif kind == "buffered":
        result = decode(io.BufferedReader(io.BytesIO(path.read_bytes())))
    else:
        with path.open("rb") as handle:
            result = decode(handle)
    assert result == expected
    assert result.iq.dtype == np.complex64


def test_a_multichannel_stream_decodes_like_the_path():
    path = DATA_DIR / "dummy_multi_channel.iq.tar"
    from_stream = decode_quiet(io.BytesIO(path.read_bytes()))
    from_path = decode_quiet(path)
    assert from_stream == from_path


# --------------------------------------------------------------------------- #
# decode: clock
# --------------------------------------------------------------------------- #


def test_reference_clock_is_the_file_clock_as_float(reference):
    result = decode_quiet(reference)
    assert [part.clock for part in result.parts] == [10000.0] * len(result.parts)
    assert all(isinstance(part.clock, float) for part in result.parts)


@pytest.mark.parametrize(
    ("text", "value"),
    [("1e6", 1000000.0), ("2500000.5", 2500000.5), ("48000", 48000.0)],
)
def test_clock_of_an_own_archive_is_the_clock_element(text, value):
    result = decode_without_warnings(io.BytesIO(archive(float_channels(1), clock=text)))
    assert result.clock == value
    assert isinstance(result.clock, float)


def test_all_channels_share_the_file_clock():
    raw = archive(float_channels(3), clock="3e6")
    result = decode_without_warnings(io.BytesIO(raw))
    assert [part.clock for part in result.parts] == [3e6, 3e6, 3e6]


@pytest.mark.parametrize("text", ["0", "0.0", "-1", "-2.5e6"])
@pytest.mark.parametrize("strict", [False, True])
def test_a_clock_that_is_zero_or_negative_is_a_parse_error(text, strict):
    raw = archive(float_channels(1), clock=text)
    with pytest.raises(IqTarParseError):
        decode(io.BytesIO(raw), strict=strict)


# --------------------------------------------------------------------------- #
# decode: metadata
# --------------------------------------------------------------------------- #


def test_reference_meta_is_exactly_what_the_file_holds(reference):
    result = decode_quiet(reference)
    assert result.meta == decoded_reference_meta(reference)


def test_reference_meta_has_the_keys_of_the_file_and_no_others(reference):
    meta = decode_quiet(reference).meta
    assert set(meta) == set(decoded_reference_meta(reference))
    assert "center_frequency" not in meta
    assert "clock" not in meta


def test_meta_values_have_the_types_of_the_specification(reference):
    meta = decode_quiet(reference).meta
    assert type(meta) is dict
    assert type(meta["name"]) is str
    assert type(meta["comment"]) is str
    assert isinstance(meta["date"], datetime.datetime)
    assert type(meta["samples"]) is int
    assert "clock" not in meta
    assert type(meta["format"]) is str
    assert type(meta["datatype"]) is str
    assert type(meta["full_scale_volts"]) is float


def test_the_date_of_the_iso_time_file_is_the_legacy_date():
    legacy_date = (
        legacy_load(DATA_DIR / "dummy_iso_time.iq.tar").storages[0].meta["date"]
    )
    date = decode(DATA_DIR / "dummy_iso_time.iq.tar").meta["date"]
    assert date == legacy_date
    assert date is not None
    assert date.utcoffset() == legacy_date.utcoffset()


def test_legacy_key_names_and_dropped_elements_never_appear(reference):
    meta = decode_quiet(reference).meta
    assert not NEVER_KEPT_KEYS & set(meta)


def test_the_meta_of_a_multichannel_file_is_file_level_and_the_parts_hold_none():
    result = decode_quiet(DATA_DIR / "dummy_multi_channel.iq.tar")
    assert result.meta == decoded_reference_meta(
        DATA_DIR / "dummy_multi_channel.iq.tar"
    )
    assert [part.meta for part in result.parts] == [{}, {}]


def test_an_own_archive_gives_every_typed_key():
    raw = archive(
        float_channels(1),
        name="My <wave> & more",
        comment="a < b & c",
        date="2020-01-02T03:04:05",
        clock="2500000.5",
        scaling="2.5",
        center_frequency="2.4e9",
    )
    meta = decode_without_warnings(io.BytesIO(raw)).meta
    assert meta == {
        "name": "My <wave> & more",
        "comment": "a < b & c",
        "date": datetime.datetime(2020, 1, 2, 3, 4, 5),
        "samples": 4,
        "format": "complex",
        "datatype": "float32",
        "full_scale_volts": 2.5,
        "center_frequency": 2.4e9,
    }
    assert type(meta["center_frequency"]) is float


def test_the_date_keeps_its_fractional_seconds():
    raw = archive(float_channels(1), date="2020-01-02T03:04:05.250000")
    date = decode_without_warnings(io.BytesIO(raw)).meta["date"]
    assert date == datetime.datetime(2020, 1, 2, 3, 4, 5, 250000)


def test_optional_elements_that_are_missing_give_no_keys():
    raw = archive(float_channels(1), name="only")
    meta = decode_without_warnings(io.BytesIO(raw)).meta
    assert meta == {
        "name": "only",
        "samples": 4,
        "format": "complex",
        "datatype": "float32",
        "full_scale_volts": 1.0,
    }


def test_the_meta_of_an_own_multichannel_archive_is_file_level():
    raw = archive(
        float_channels(3), comment="three", date="2020-01-02T03:04:05", scaling="2"
    )
    result = decode_without_warnings(io.BytesIO(raw))
    assert result.meta == {
        "name": "test",
        "comment": "three",
        "date": datetime.datetime(2020, 1, 2, 3, 4, 5),
        "samples": 4,
        "format": "complex",
        "datatype": "float32",
        "full_scale_volts": 2.0,
    }
    assert [part.meta for part in result.parts] == [{}, {}, {}]


# --------------------------------------------------------------------------- #
# decode: strictness, warnings and errors
# --------------------------------------------------------------------------- #

DEVIATIONS: dict[str, tuple[Callable[[], bytes], str]] = {
    "element-order": (
        lambda: archive(float_channels(1), edit=name_moved_last),
        "order",
    ),
    "zero-scaling-factor": (
        lambda: archive(float_channels(1), scaling="0"),
        "ScalingFactor",
    ),
    "samples-do-not-match-the-binary": (
        lambda: archive(float_channels(1), samples=7),
        "Samples",
    ),
    "unparsable-datetime": (
        lambda: archive(float_channels(1), date="not a date"),
        "DateTime",
    ),
}


@pytest.mark.parametrize("case", sorted(DEVIATIONS))
def test_a_deviation_from_the_specification_warns(case):
    make, match = DEVIATIONS[case]
    with pytest.warns(IqTarSpecWarning, match=match):
        decode(io.BytesIO(make()))


@pytest.mark.parametrize("case", sorted(DEVIATIONS))
def test_a_deviation_from_the_specification_raises_in_strict_mode(case):
    make, match = DEVIATIONS[case]
    with pytest.raises(IqTarParseError, match=match):
        decode(io.BytesIO(make()), strict=True)


def test_a_missing_mandatory_element_raises_in_strict_mode():
    raw = archive(float_channels(1), edit=without("Clock"))
    with pytest.raises(IqTarParseError, match="Clock"):
        decode(io.BytesIO(raw), strict=True)


def test_a_zero_scaling_factor_is_applied_and_gives_zero_samples():
    raw = archive(float_channels(1), scaling="0")
    with pytest.warns(IqTarSpecWarning, match="ScalingFactor"):
        result = decode(io.BytesIO(raw))
    np.testing.assert_array_equal(result.iq, np.zeros(4, dtype=np.complex64))


def test_an_unparsable_datetime_gives_no_date():
    raw = archive(float_channels(1), date="not a date")
    with pytest.warns(IqTarSpecWarning, match="DateTime"):
        result = decode(io.BytesIO(raw))
    assert result.meta.get("date") is None


def test_the_element_order_of_the_legacy_writer_is_accepted_silently():
    def scrambled(elements: dict[str, str]) -> dict[str, str]:
        late = {k: elements[k] for k in ("DateTime", "Comment")}
        rest = {k: v for k, v in elements.items() if k not in late}
        return {**rest, **late}

    raw = archive(
        float_channels(1),
        name="Python iq.tar Writer (iqdata.py)",
        comment="old",
        date="2023-03-01T10:19:37",
        edit=scrambled,
    )
    for strict in (False, True):
        result = decode_without_warnings(io.BytesIO(raw), strict=strict)
        assert result.meta["comment"] == "old"
        assert result.meta["date"] == datetime.datetime(2023, 3, 1, 10, 19, 37)


@pytest.mark.parametrize("name", ["dummy.iq.tar", "dummy_huge.iq.tar"])
@pytest.mark.parametrize("strict", [False, True])
def test_single_channel_files_of_the_legacy_writer_load_silently(name, strict):
    result = decode_without_warnings(DATA_DIR / name, strict=strict)
    assert result == decode(DATA_DIR / name)


def test_the_iso_time_file_loads_silently_in_strict_mode():
    path = DATA_DIR / "dummy_iso_time.iq.tar"
    assert decode_without_warnings(path, strict=True) == decode(path)


def test_the_multichannel_reference_loads_silently_in_strict_mode_with_block_layout():
    path = DATA_DIR / "dummy_multi_channel.iq.tar"
    result = decode_without_warnings(path, strict=True, legacy_block_layout=True)
    assert result == decode_quiet(path, legacy_block_layout=True)


def test_a_multichannel_file_of_the_legacy_writer_warns_about_the_block_layout():
    with pytest.warns(IqTarSpecWarning, match="legacy_block_layout"):
        decode(DATA_DIR / "dummy_multi_channel.iq.tar")


def test_the_block_layout_option_silences_the_legacy_writer_warning():
    decode_without_warnings(
        DATA_DIR / "dummy_multi_channel.iq.tar", legacy_block_layout=True
    )


def test_a_multichannel_file_of_another_writer_does_not_warn_about_the_layout():
    decode_without_warnings(io.BytesIO(archive(float_channels(2))))


@pytest.mark.parametrize(
    "tag", ["Clock", "ScalingFactor", "Samples", "NumberOfChannels"]
)
def test_an_element_that_is_not_a_number_is_a_parse_error(tag):
    raw = archive(float_channels(1), edit=replace_text(tag, "abc"))
    with pytest.raises(IqTarParseError):
        decode(io.BytesIO(raw))


@pytest.mark.parametrize(
    ("tag", "text"),
    [
        ("Clock", "nan"),
        ("Clock", "inf"),
        ("ScalingFactor", "nan"),
        ("Samples", "-1"),
        ("NumberOfChannels", "0"),
        ("NumberOfChannels", "-2"),
    ],
)
def test_an_element_with_an_impossible_number_is_a_parse_error(tag, text):
    raw = archive(float_channels(1), edit=replace_text(tag, text))
    with pytest.raises(IqTarParseError):
        decode(io.BytesIO(raw))


def _no_xml() -> bytes:
    return build_tar([("d.bin", bytes(16))])


def _no_data_filename() -> bytes:
    return archive(float_channels(1), edit=without("DataFilename"))


def _missing_data_member() -> bytes:
    xml = render_xml(xml_elements(samples=2))
    return build_tar([("d.xml", xml)])


def _two_xml_members() -> bytes:
    xml = render_xml(xml_elements(samples=2))
    return build_tar(
        [("a.xml", xml), ("b.xml", xml), (binary_name(1, "float32"), bytes(16))]
    )


def _duplicate_data_member() -> bytes:
    xml = render_xml(xml_elements(samples=2))
    name = binary_name(1, "float32")
    return build_tar([("d.xml", xml), (name, bytes(16)), (name, bytes(16))])


BAD_ARCHIVES: dict[str, Callable[[], bytes]] = {
    "channel-count-does-not-fit-the-binary": lambda: build_tar(
        [
            (binary_name(3, "float32"), bytes(16)),
            ("d.xml", render_xml(xml_elements(samples=2, channels=3))),
        ]
    ),
    "unsupported-datatype": lambda: archive(
        float_channels(1), edit=replace_text("DataType", "int24")
    ),
    "unsupported-format": lambda: archive(
        float_channels(1), edit=replace_text("Format", "quaternion")
    ),
    "unsupported-scaling-unit": lambda: archive(
        float_channels(1),
        edit=lambda e: {**e, "ScalingFactor": e["ScalingFactor"].replace('"V"', '"A"')},
    ),
    "no-xml": _no_xml,
    "no-data-filename": _no_data_filename,
    "missing-data-member": _missing_data_member,
    "two-xml-members": _two_xml_members,
    "duplicate-data-member": _duplicate_data_member,
}


@pytest.mark.parametrize("case", sorted(BAD_ARCHIVES))
def test_a_malformed_archive_is_a_parse_error(case):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IqTarSpecWarning)
        with pytest.raises(IqTarParseError):
            decode(io.BytesIO(BAD_ARCHIVES[case]()))


def _doctype_documents() -> dict[str, bytes]:
    entity_doc = '<x xmlns:q="u">&a;</x>'
    bomb = '<!DOCTYPE x [<!ENTITY a "aaaa">]>' + entity_doc
    prolog = '<?xml version="1.0" encoding="{enc}"?>'
    return {
        "utf8": (prolog.format(enc="UTF-8") + bomb).encode("utf-8"),
        "utf16-with-bom": (prolog.format(enc="UTF-16") + bomb).encode("utf-16"),
        "doctype-only": ("<!DOCTYPE x>" + entity_doc.replace("&a;", "")).encode(),
        "lowercase": bomb.replace("DOCTYPE", "doctype").encode(),
        "after-a-long-comment": ("<!--" + "a" * 5000 + "-->" + bomb).encode(),
    }


@pytest.mark.parametrize("variant", sorted(_doctype_documents()))
def test_a_doctype_or_entity_declaration_is_a_parse_error(variant):
    raw = build_tar(
        [
            (binary_name(1, "float32"), bytes(16)),
            ("d.xml", _doctype_documents()[variant]),
        ]
    )
    with pytest.raises(IqTarParseError):
        decode(io.BytesIO(raw))


def _pax_tar(members: list[tuple[tarfile.TarInfo, bytes | None]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for info, payload in members:
            tar.addfile(info, io.BytesIO(payload) if payload is not None else None)
    return buf.getvalue()


def _info(name: str, size: int, **fields: Any) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size = size
    for key, value in fields.items():
        setattr(info, key, value)
    return info


def _limit_xml(**options: Any) -> bytes:
    return render_xml(xml_elements(samples=1, **options))


def _sparse_data_member() -> bytes:
    name = binary_name(1, "float32")
    sparse_map = b"1\n0\n8\n".ljust(512, b"\0") + b"abcdefgh"
    info = _info(name, len(sparse_map))
    info.pax_headers = {
        "GNU.sparse.major": "1",
        "GNU.sparse.minor": "0",
        "GNU.sparse.realsize": str(10 * 2**30),
        "GNU.sparse.name": name,
    }
    xml = _limit_xml()
    return _pax_tar([(info, sparse_map), (_info("d.xml", len(xml)), xml)])


def _announced_size_exceeds_the_archive() -> bytes:
    name = binary_name(1, "float32")
    good = build_tar([(name, bytes(8)), ("d.xml", _limit_xml())])
    header = _info(name, 10 * 2**30).tobuf(tarfile.GNU_FORMAT)
    return header + good[512:]


def _symlink_data_member() -> bytes:
    link = _info(
        binary_name(1, "float32"), 0, type=tarfile.SYMTYPE, linkname="elsewhere"
    )
    xml = _limit_xml()
    return _pax_tar([(link, None), (_info("d.xml", len(xml)), xml)])


def _too_many_members() -> bytes:
    xml = _limit_xml()
    members: list[tuple[tarfile.TarInfo, bytes | None]] = [
        (_info(f"m{i}", 0), b"") for i in range(5000)
    ]
    members.append((_info("d.xml", len(xml)), xml))
    return _pax_tar(members)


def _oversized_xml() -> bytes:
    return build_tar(
        [
            (binary_name(1, "float32"), bytes(8)),
            ("d.xml", _limit_xml(name="a" * (2 * 2**20))),
        ]
    )


UNSAFE_ARCHIVES: dict[str, Callable[[], bytes]] = {
    "sparse-data-member": _sparse_data_member,
    "announced-size-exceeds-the-archive": _announced_size_exceeds_the_archive,
    "symlink-as-data-member": _symlink_data_member,
    "too-many-members": _too_many_members,
    "oversized-xml-member": _oversized_xml,
}


@pytest.mark.parametrize("case", sorted(UNSAFE_ARCHIVES))
def test_an_unsafe_archive_is_a_parse_error(case):
    with pytest.raises(IqTarParseError):
        decode(io.BytesIO(UNSAFE_ARCHIVES[case]()))


def test_nothing_is_extracted_to_disk_even_for_a_member_path_that_climbs_up(
    tmp_path, monkeypatch
):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    name = "../evil.bin"
    elements = xml_elements(samples=2)
    elements["DataFilename"] = _element("DataFilename", name)
    raw = build_tar([(name, bytes(16)), ("d.xml", render_xml(elements))])
    try:
        decode(io.BytesIO(raw))
    except IqTarParseError:
        pass
    assert os.listdir(work) == []
    assert not (tmp_path / "evil.bin").exists()


# --------------------------------------------------------------------------- #
# decode: window of samples
# --------------------------------------------------------------------------- #

WINDOWS = [
    (0, None),
    (0, 10),
    (3, 4),
    (None, 4),
    (6, None),
    (9, 1),
    (2, 0),
    (10, 3),
    (15, 3),
    (8, 100),
]

SINGLE_CHANNEL_FORMATS = [
    pytest.param("float32", float_channels, 1, id="float32"),
    pytest.param("float32", float_channels, 2.5, id="float32-scaled"),
    pytest.param("int16", int_channels, 1, id="int16"),
    pytest.param("int16", int_channels, 2.5, id="int16-scaled"),
]


def _slice_of(values: np.ndarray, offset: int | None, count: int | None) -> np.ndarray:
    start = offset or 0
    stop = None if count is None else start + count
    return values[start:stop]


@pytest.mark.parametrize(("offset", "count"), WINDOWS)
@pytest.mark.parametrize(
    ("data_type", "make_channels", "scale"), SINGLE_CHANNEL_FORMATS
)
def test_a_window_equals_the_slice_of_the_full_decode(
    offset, count, data_type, make_channels, scale
):
    raw = archive(make_channels(1, 10), data_type=data_type, scaling=str(scale))
    full = decode_without_warnings(io.BytesIO(raw))
    window = decode_without_warnings(io.BytesIO(raw), offset=offset, count=count)
    assert type(window) is Waveform
    assert window.iq.dtype == np.complex64
    np.testing.assert_array_equal(window.iq, _slice_of(full.iq, offset, count))
    assert window.clock == full.clock


@pytest.mark.parametrize(("offset", "count"), [(3, 4), (None, 2), (7, None)])
def test_a_window_of_an_int16_file_has_the_scaled_values(offset, count):
    chans = int_channels(1, 10)
    raw = archive(chans, data_type="int16", scaling="2.5")
    window = decode_without_warnings(io.BytesIO(raw), offset=offset, count=count)
    expected = _slice_of(expected_samples(chans, "int16", 2.5)[0], offset, count)
    np.testing.assert_array_equal(window.iq, expected)


@pytest.mark.parametrize(("offset", "count"), WINDOWS)
def test_a_window_keeps_the_meta_of_a_full_decode(offset, count):
    raw = archive(
        float_channels(1, 10),
        comment="windowed",
        date="2020-01-02T03:04:05",
        center_frequency="1e9",
    )
    full = decode_without_warnings(io.BytesIO(raw))
    window = decode_without_warnings(io.BytesIO(raw), offset=offset, count=count)
    assert window.meta == full.meta
    assert window.meta["samples"] == 10


def test_a_window_beyond_the_end_is_empty_and_not_an_error():
    raw = archive(float_channels(1, 10))
    window = decode_without_warnings(io.BytesIO(raw), offset=25, count=4)
    assert window.iq.shape == (0,)
    assert window.iq.dtype == np.complex64


def test_a_window_that_reaches_past_the_end_is_shorter():
    raw = archive(float_channels(1, 10))
    window = decode_without_warnings(io.BytesIO(raw), offset=8, count=100)
    assert window.iq.shape == (2,)


def test_a_window_with_complex128_equals_the_slice_of_the_complex128_decode():
    raw = archive(float_channels(1, 10), scaling="2.5")
    full = decode_without_warnings(io.BytesIO(raw), dtype=np.complex128)
    window = decode_without_warnings(
        io.BytesIO(raw), dtype=np.complex128, offset=2, count=5
    )
    assert window.iq.dtype == np.complex128
    np.testing.assert_array_equal(window.iq, full.iq[2:7])


@pytest.mark.parametrize("name", REFERENCE_FILES[:3])
def test_offset_zero_without_count_equals_the_full_decode_of_a_single_channel_file(
    name,
):
    full = decode(DATA_DIR / name)
    window = decode(DATA_DIR / name, offset=0)
    assert type(window) is Waveform
    assert window == full
    assert window.iq.dtype == full.iq.dtype


@pytest.mark.parametrize(
    ("offset", "count", "length"),
    [(2, 3, 3), (None, 5, 5), (99990, None, 25), (100000, 1000, 15), (100015, 3, 0)],
)
def test_a_window_of_the_large_reference_file_equals_the_slice(offset, count, length):
    path = DATA_DIR / "dummy_huge.iq.tar"
    full = decode(path)
    window = decode(path, offset=offset, count=count)
    assert len(window.iq) == length
    np.testing.assert_array_equal(window.iq, _slice_of(full.iq, offset, count))
    assert window.meta == full.meta
    assert window.meta["samples"] == 100015


def test_a_window_can_be_read_from_a_stream_and_from_a_path():
    path = DATA_DIR / "dummy_huge.iq.tar"
    from_path = decode(path, offset=5, count=7)
    from_stream = decode(io.BytesIO(path.read_bytes()), offset=5, count=7)
    assert from_stream == from_path


@pytest.mark.parametrize(
    ("offset", "count"), [(-1, None), (None, -1), (-3, 2), (0, -5), (2, -1)]
)
def test_a_negative_offset_or_count_is_a_value_error(offset, count):
    raw = archive(float_channels(1, 10))
    with pytest.raises(ValueError):
        decode(io.BytesIO(raw), offset=offset, count=count)


@pytest.mark.parametrize(("offset", "count"), [(0, None), (None, 1), (1, 1)])
def test_a_window_of_a_multichannel_file_is_a_value_error(offset, count):
    raw = archive(float_channels(2, 10))
    with pytest.raises(ValueError):
        decode(io.BytesIO(raw), offset=offset, count=count)


def test_a_window_of_the_multichannel_reference_file_is_a_value_error():
    with pytest.raises(ValueError):
        decode_quiet(DATA_DIR / "dummy_multi_channel.iq.tar", offset=0, count=1)


# --------------------------------------------------------------------------- #
# read_meta
# --------------------------------------------------------------------------- #


def test_read_meta_equals_the_meta_of_a_decode(reference):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IqTarSpecWarning)
        meta = read_meta(reference)
    decoded = decode_quiet(reference)
    # ``read_meta`` also returns the clock, which ``decode`` returns as a field.
    assert meta == {**decoded.meta, "clock": decoded.parts[0].clock}
    assert meta == expected_reference_meta(reference)


def test_read_meta_returns_a_plain_dict_that_is_new_on_every_call():
    first = read_meta(DATA_DIR / "dummy.iq.tar")
    first["comment"] = "changed"
    first["extra"] = 1
    second = read_meta(DATA_DIR / "dummy.iq.tar")
    assert type(second) is dict
    assert second == expected_reference_meta(DATA_DIR / "dummy.iq.tar")


def test_read_meta_never_returns_the_keys_that_are_not_kept(reference):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IqTarSpecWarning)
        meta = read_meta(reference)
    assert not NEVER_KEPT_KEYS & set(meta)


def test_read_meta_of_an_own_archive_has_every_typed_key_and_reads_a_stream():
    raw = archive(
        float_channels(2),
        name="named",
        comment="c",
        date="2020-01-02T03:04:05",
        clock="2e6",
        scaling="2",
        center_frequency="5e8",
    )
    meta = read_meta(io.BytesIO(raw), strict=True)
    assert meta == {
        "name": "named",
        "comment": "c",
        "date": datetime.datetime(2020, 1, 2, 3, 4, 5),
        "samples": 4,
        "clock": 2e6,
        "format": "complex",
        "datatype": "float32",
        "full_scale_volts": 2.0,
        "center_frequency": 5e8,
    }


def test_read_meta_returns_the_meta_of_a_file_whose_data_member_is_missing():
    raw = _missing_data_member()
    meta = read_meta(io.BytesIO(raw))
    assert meta == {
        "name": "test",
        "samples": 2,
        "clock": 1000.0,
        "format": "complex",
        "datatype": "float32",
        "full_scale_volts": 1.0,
    }
    with pytest.raises(IqTarParseError):
        decode(io.BytesIO(raw))


def test_read_meta_returns_the_meta_of_a_file_whose_data_member_is_corrupt():
    raw = build_tar(
        [
            (binary_name(1, "float32"), bytes(3)),
            ("d.xml", render_xml(xml_elements(samples=2, comment="kept"))),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IqTarSpecWarning)
        meta = read_meta(io.BytesIO(raw))
    assert meta["comment"] == "kept"
    assert meta["samples"] == 2


READ_META_DEVIATIONS: dict[str, tuple[Callable[[], bytes], str]] = {
    key: DEVIATIONS[key] for key in ("element-order", "unparsable-datetime")
}


@pytest.mark.parametrize("case", sorted(READ_META_DEVIATIONS))
def test_read_meta_warns_about_an_xml_deviation(case):
    make, match = READ_META_DEVIATIONS[case]
    with pytest.warns(IqTarSpecWarning, match=match):
        read_meta(io.BytesIO(make()))


@pytest.mark.parametrize("case", sorted(READ_META_DEVIATIONS))
def test_read_meta_raises_about_an_xml_deviation_in_strict_mode(case):
    make, match = READ_META_DEVIATIONS[case]
    with pytest.raises(IqTarParseError, match=match):
        read_meta(io.BytesIO(make()), strict=True)


def test_read_meta_accepts_the_element_order_of_the_legacy_writer_silently():
    raw = archive(
        float_channels(1),
        name="Python iq.tar Writer",
        edit=name_moved_last,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        meta = read_meta(io.BytesIO(raw), strict=True)
    assert meta["name"] == "Python iq.tar Writer"


@pytest.mark.parametrize("variant", sorted(_doctype_documents()))
def test_read_meta_rejects_a_doctype_or_entity_declaration(variant):
    raw = build_tar([("d.xml", _doctype_documents()[variant])])
    with pytest.raises(IqTarParseError):
        read_meta(io.BytesIO(raw))


def test_read_meta_of_an_archive_without_xml_is_a_parse_error():
    with pytest.raises(IqTarParseError):
        read_meta(io.BytesIO(_no_xml()))


def test_read_meta_rejects_an_oversized_xml_member():
    with pytest.raises(IqTarParseError):
        read_meta(io.BytesIO(_oversized_xml()))


# --------------------------------------------------------------------------- #
# encode: arguments and refusals
# --------------------------------------------------------------------------- #

NOT_A_WAVEFORM: dict[str, Callable[[], Any]] = {
    "multi-segment": lambda: MultiSegmentWaveform(
        [Waveform(np.zeros(2, np.complex64), 1e6)]
    ),
    "numpy-array": lambda: np.zeros(4, dtype=np.complex64),
    "none": lambda: None,
    "list-of-waveforms": lambda: [Waveform(np.zeros(2, np.complex64), 1e6)],
    "legacy-parent-storage": lambda: ParentStorage(1),
}


@pytest.mark.parametrize("case", sorted(NOT_A_WAVEFORM))
def test_an_object_of_another_type_is_a_type_error_naming_the_accepted_types(
    case, sink
):
    with pytest.raises(TypeError) as excinfo:
        encode(sink.target, NOT_A_WAVEFORM[case]())
    message = str(excinfo.value)
    assert "MultiChannelWaveform" in message
    assert re.search(r"(?<![A-Za-z])Waveform\b", message)
    assert sink.untouched()


def test_encode_returns_none(sink):
    assert encode(sink.target, model_of(random_channels(1))) is None


@pytest.mark.parametrize("subclass", [_SubWaveform, _SubMultiChannel])
def test_a_subclass_instance_is_written_like_its_base_class(subclass):
    chans = random_channels(1 if subclass is _SubWaveform else 2)
    meta = {"date": FIXED_DATE, "comment": "sub"}
    base = model_of(chans, meta=meta)
    if isinstance(base, Waveform):
        derived = _SubWaveform(base.iq, base.clock, cast(Any, dict(base.meta)))
    else:
        derived = _SubMultiChannel(list(base.parts), cast(Any, dict(base.meta)))
    plain, other = io.BytesIO(), io.BytesIO()
    encode(plain, base)
    encode(other, derived)
    assert other.getvalue() == plain.getvalue()


def test_channels_of_unequal_length_are_a_value_error_and_write_nothing(sink):
    chans = random_channels(2)
    multi = MultiChannelWaveform([Waveform(c, 1e6) for c in chans])
    multi.parts[1].iq = np.zeros(len(chans[0]) + 1, dtype=np.complex64)
    with pytest.raises(ValueError):
        encode(sink.target, multi)
    assert sink.untouched()


@pytest.mark.parametrize(
    "scale", [0, 0.0, -1, -0.001, float("nan"), float("inf"), -np.inf]
)
def test_an_invalid_scale_is_a_value_error_and_writes_nothing(scale, sink):
    with pytest.raises(ValueError):
        encode(sink.target, model_of(random_channels(1)), scale=scale)
    assert sink.untouched()


@pytest.mark.parametrize("value", [0, -2.5, float("nan"), float("inf")])
def test_an_invalid_full_scale_volts_is_a_value_error_and_writes_nothing(value, sink):
    waveform = model_of(random_channels(1), meta={"full_scale_volts": value})
    with pytest.raises(ValueError):
        encode(sink.target, waveform)
    assert sink.untouched()


@pytest.mark.parametrize("value", [0, -2.5, float("nan"), float("inf")])
def test_an_invalid_full_scale_volts_of_a_multichannel_file_is_a_value_error(
    value, sink
):
    waveform = model_of(random_channels(2), meta={"full_scale_volts": value})
    with pytest.raises(ValueError):
        encode(sink.target, waveform)
    assert sink.untouched()


def test_encode_does_not_modify_a_waveform():
    chans = random_channels(1)
    waveform = Waveform(
        chans[0], 1e6, {"date": FIXED_DATE, "comment": "c", "full_scale_volts": 2.0}
    )
    before = copy.deepcopy(waveform)
    encode(io.BytesIO(), waveform)
    encode(io.BytesIO(), waveform, scale=4.0, legacy_block_layout=True)
    assert waveform == before
    assert waveform.iq.dtype == before.iq.dtype
    assert list(waveform.meta) == list(before.meta)


def test_encode_does_not_modify_a_multichannel_waveform():
    multi = model_of(random_channels(3), meta={"date": FIXED_DATE, "comment": "c"})
    before = copy.deepcopy(multi)
    encode(io.BytesIO(), multi)
    encode(io.BytesIO(), multi, scale=4.0, legacy_block_layout=True)
    assert multi == before
    assert list(multi.meta) == list(before.meta)
    assert [list(part.meta) for part in multi.parts] == [[], [], []]


# --------------------------------------------------------------------------- #
# encode: bytes of the legacy saver
# --------------------------------------------------------------------------- #

BYTE_CASES: dict[str, dict[str, Any]] = {
    "single-channel": {},
    "two-channels-interleaved": {"count": 2},
    "two-channels-block": {"count": 2, "block": True},
    "three-channels-interleaved": {"count": 3},
    "three-channels-block": {"count": 3, "block": True},
    "scale-1": {"scale": 1},
    "scale-2.5": {"scale": 2.5},
    "scale-0.001": {"scale": 0.001},
    "scale-with-three-channels-block": {"count": 3, "block": True, "scale": 2.5},
    "datatype-float32": {"meta": {"datatype": "float32"}},
    "datatype-float64": {"meta": {"datatype": "float64"}},
    "datatype-float64-complex128-samples": {
        "meta": {"datatype": "float64"},
        "dtype": np.complex128,
    },
    "datatype-float64-three-channels-block": {
        "count": 3,
        "block": True,
        "meta": {"datatype": "float64"},
    },
    "complex128-samples-with-float32-datatype": {"dtype": np.complex128},
    "comment-with-xml-special-characters": {
        "meta": {"comment": "<a href=\"x\">Tom & 'Jerry' ]]> &amp;</a>"}
    },
    "center-frequency": {"meta": {"center_frequency": 2.4e9}},
    "center-frequency-zero": {"meta": {"center_frequency": 0.0}},
    "center-frequency-with-two-channels": {
        "count": 2,
        "meta": {"center_frequency": 1.5e9},
    },
    "custom-name": {"meta": {"name": "my <waveform>"}},
    "name-of-the-legacy-writer": {"meta": {"name": "Python iq.tar Writer (old)"}},
    "empty-comment": {"meta": {"comment": ""}},
    "empty-waveform": {"length": 0},
    "empty-waveform-complex128": {"length": 0, "dtype": np.complex128},
    "date-before-1970": {"date": datetime.datetime(1960, 6, 1, 12)},
    "date-1900": {"date": datetime.datetime(1900, 1, 1)},
    "date-without-microseconds": {"date": datetime.datetime(2030, 12, 31, 23, 59, 59)},
    "stale-samples-and-clock-in-the-meta": {
        "meta": {"samples": 999, "clock": 123.0},
        "clock": 2e6,
    },
    "all-keys": {
        "count": 2,
        "block": True,
        "scale": 2.5,
        "meta": {
            "comment": "all & everything",
            "name": "complete",
            "datatype": "float64",
            "center_frequency": 3e9,
        },
        "dtype": np.complex128,
    },
}


def _bytes_case(case: dict[str, Any]) -> tuple[list[np.ndarray], dict[str, Any]]:
    chans = random_channels(
        case.get("count", 1),
        length=case.get("length", 16),
        dtype=case.get("dtype", np.complex64),
    )
    meta = {"date": case.get("date", FIXED_DATE), **case.get("meta", {})}
    return chans, meta


@pytest.mark.parametrize("case", BYTE_CASES.values(), ids=list(BYTE_CASES))
def test_encode_writes_the_bytes_of_the_legacy_saver(case):
    chans, meta = _bytes_case(case)
    scale = case.get("scale")
    block = case.get("block", False)
    clock = case.get("clock", 1e6)
    expected = legacy_bytes(
        chans,
        meta,
        clock=clock,
        scale=1.0 if scale is None else scale,
        legacy_block_layout=block,
    )
    actual = adapter_bytes(
        chans, meta, clock=clock, scale=scale, legacy_block_layout=block
    )
    assert actual == expected


@pytest.mark.parametrize("scale", [None, 1, 2.5])
def test_the_meta_value_gives_the_bytes_of_the_argument_for_divided_samples(scale):
    chans = random_channels(2)
    value = 1.0 if scale is None else scale
    stored = [divided(c, value) for c in chans]
    by_argument = adapter_bytes(stored, {"date": FIXED_DATE}, scale=scale)
    by_meta = adapter_bytes(
        chans, {"date": FIXED_DATE, "full_scale_volts": value}, scale=None
    )
    assert by_meta == by_argument


@pytest.mark.parametrize("block", [False, True])
def test_the_written_samples_are_the_channels_as_float32_pairs(block):
    chans = random_channels(3)
    content = adapter_bytes(chans, {"date": FIXED_DATE}, legacy_block_layout=block)
    members = members_of(content)
    ((name, payload), _xml) = members.items()
    assert name == "data.complex.3ch.float32"
    stacked = np.concatenate(chans) if block else np.stack(chans, axis=1).reshape(-1)
    assert payload == stacked.astype("<c8").view("<f4").tobytes()


def test_float64_datatype_writes_float64_pairs():
    chans = random_channels(1)
    content = adapter_bytes(chans, {"date": FIXED_DATE, "datatype": "float64"})
    members = members_of(content)
    assert list(members) == ["data.complex.1ch.float64", "data.xml"]
    assert members["data.complex.1ch.float64"] == (
        chans[0].astype("<c16").view("<f8").tobytes()
    )


@pytest.mark.parametrize(
    "date", [datetime.datetime(1960, 6, 1, 12), datetime.datetime(1900, 1, 1)]
)
def test_a_date_before_1970_gives_a_zero_modification_time(date):
    content = adapter_bytes(random_channels(1), {"date": date})
    with tarfile.open(fileobj=io.BytesIO(content)) as tar:
        assert [member.mtime for member in tar.getmembers()] == [0, 0]


def test_the_date_is_the_modification_time_of_both_members():
    content = adapter_bytes(random_channels(1), {"date": FIXED_DATE})
    with tarfile.open(fileobj=io.BytesIO(content)) as tar:
        times = [member.mtime for member in tar.getmembers()]
    assert times == [int(FIXED_DATE.timestamp())] * 2


def test_the_default_clock_warns_like_the_legacy_saver():
    chans = random_channels(1)
    meta = {"date": FIXED_DATE}
    clock = DefaultClock(1e9)
    legacy = warnings_of(lambda: legacy_bytes(chans, meta, clock=clock))
    adapter = warnings_of(lambda: adapter_bytes(chans, meta, clock=clock))
    assert adapter == legacy
    assert len(adapter) == 1
    category, message = adapter[0]
    assert category is UserWarning
    assert "GHz" in message


def test_the_default_clock_gives_the_bytes_of_the_legacy_saver():
    chans = random_channels(2)
    meta = {"date": FIXED_DATE}
    clock = DefaultClock(1e9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        expected = legacy_bytes(chans, meta, clock=clock)
        actual = adapter_bytes(chans, meta, clock=clock)
    assert actual == expected


def test_a_chosen_clock_gives_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        adapter_bytes(random_channels(2), {"date": FIXED_DATE}, clock=1e9)


# --------------------------------------------------------------------------- #
# encode: ScalingFactor
# --------------------------------------------------------------------------- #


def _scaling_text(content: bytes) -> str:
    xml = xml_of(content)
    found = re.search(r'<ScalingFactor unit="V">([^<]*)</ScalingFactor>', xml)
    assert found is not None
    return found.group(1)


@pytest.mark.parametrize(
    ("scale", "meta_value", "text"),
    [
        (None, "absent", "1"),
        (None, None, "1"),
        (None, 2.5, "2.5"),
        (None, 2, "2"),
        (None, 2.0, "2"),
        (None, 1.0, "1"),
        (2.5, "absent", "2.5"),
        (1, "absent", "1"),
        (1.0, "absent", "1"),
        (2, "absent", "2"),
        (4, 2.5, "4"),
        (1, 2.5, "1"),
    ],
)
def test_the_written_scaling_factor(scale, meta_value, text):
    meta: dict[str, Any] = {"date": FIXED_DATE}
    if meta_value != "absent":
        meta["full_scale_volts"] = meta_value
    content = adapter_bytes(random_channels(1), meta, scale=scale)
    assert _scaling_text(content) == text


@pytest.mark.parametrize(
    ("file_value", "first_value", "second_value", "text"),
    [
        (3, "absent", "absent", "3"),
        (3, 5, "absent", "5"),
        ("absent", 5, "absent", "5"),
        ("absent", "absent", "absent", "1"),
        ("absent", "absent", 7, "1"),
        (3, "absent", 7, "3"),
    ],
)
def test_the_scaling_factor_of_a_multichannel_file_merges_file_and_first_channel(
    file_value, first_value, second_value, text
):
    def meta(value: Any) -> Any:
        return {} if value == "absent" else {"full_scale_volts": value}

    chans = random_channels(2)
    multi = MultiChannelWaveform(
        [
            Waveform(chans[0], 1e6, meta(first_value)),
            Waveform(chans[1], 1e6, meta(second_value)),
        ],
        {"date": FIXED_DATE, **meta(file_value)},
    )
    buf = io.BytesIO()
    encode(buf, multi)
    assert _scaling_text(buf.getvalue()) == text


def test_an_explicit_scale_wins_over_the_meta_of_a_multichannel_file():
    buf = io.BytesIO()
    encode(
        buf,
        model_of(random_channels(2), meta={"full_scale_volts": 3.0}),
        scale=0.5,
    )
    assert _scaling_text(buf.getvalue()) == "0.5"


@pytest.mark.parametrize("scale", [1, 2.5, 4])
def test_the_samples_are_written_unchanged_whatever_the_scale(scale):
    chans = random_channels(1)
    content = adapter_bytes(
        chans, {"date": FIXED_DATE, "full_scale_volts": 2.0}, scale=scale
    )
    payload = members_of(content)["data.complex.1ch.float32"]
    assert payload == chans[0].astype("<c8").view("<f4").tobytes()


def test_full_scale_volts_divides_the_written_samples_and_decode_restores_them():
    chans = [np.array([1 + 1j, 0.5 - 2j, -3 + 0.25j], dtype=np.complex64)]
    content = adapter_bytes(chans, {"date": FIXED_DATE, "full_scale_volts": 2})
    assert members_of(content)["data.complex.1ch.float32"] == (
        divided(chans[0], 2).view("<f4").tobytes()
    )
    result = decode_without_warnings(io.BytesIO(content))
    np.testing.assert_array_equal(result.iq, chans[0])
    assert result.meta["full_scale_volts"] == 2.0


def test_encoding_with_a_scale_makes_decoding_multiply_by_it():
    chans = [np.array([1 + 1j, 0.5 - 2j], dtype=np.complex64)]
    content = adapter_bytes(chans, {"date": FIXED_DATE}, scale=2.5)
    result = decode_without_warnings(io.BytesIO(content))
    np.testing.assert_array_equal(result.iq, chans[0] * np.float32(2.5))
    assert result.meta["full_scale_volts"] == 2.5


# --------------------------------------------------------------------------- #
# encode: metadata, clock and archive layout
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "meta",
    [
        {},
        {"name": "Python iq.tar Writer"},
        {"name": "Python iq.tar Writer (iqdata.py)"},
    ],
)
def test_the_writer_name_is_rsw_version_unless_a_name_is_given(meta):
    content = adapter_bytes(random_channels(1), {"date": FIXED_DATE, **meta})
    assert (
        element_text(xml_of(content), "Name") == f"RsWaveform {RsWaveform.__version__}"
    )


def test_a_given_name_is_written():
    content = adapter_bytes(random_channels(1), {"date": FIXED_DATE, "name": "mine"})
    assert element_text(xml_of(content), "Name") == "mine"


def test_the_clock_of_the_waveform_wins_over_the_meta_clock():
    waveform = Waveform(
        random_channels(1)[0], 2e6, {"date": FIXED_DATE, "clock": 123.0}
    )
    buf = io.BytesIO()
    encode(buf, waveform)
    result = decode_without_warnings(io.BytesIO(buf.getvalue()))
    assert result.clock == 2e6
    assert "clock" not in result.meta


def test_the_samples_element_is_the_length_of_the_data():
    chans = random_channels(1, length=7)
    content = adapter_bytes(chans, {"date": FIXED_DATE, "samples": 999})
    assert element_text(xml_of(content), "Samples") == "7"


def test_a_comment_with_xml_special_characters_round_trips():
    comment = "<a href=\"x\">Tom & 'Jerry'</a>"
    content = adapter_bytes(
        random_channels(1), {"date": FIXED_DATE, "comment": comment}
    )
    assert "&lt;a href" in xml_of(content)
    assert decode_without_warnings(io.BytesIO(content)).meta["comment"] == comment


@pytest.mark.parametrize("as_text", [False, True])
@pytest.mark.parametrize(
    ("file_name", "stem"),
    [
        ("out.iq.tar", "out"),
        ("OUT.IQ.TAR", "OUT"),
        ("Mixed.Iq.Tar", "Mixed"),
        ("a.b.iq.tar", "a.b"),
    ],
)
def test_the_members_of_a_written_file_are_named_after_the_file(
    tmp_path, file_name, stem, as_text
):
    target = tmp_path / file_name
    encode(
        str(target) if as_text else target,
        model_of(random_channels(2), meta={"date": FIXED_DATE}),
    )
    assert list(members_of(target.read_bytes())) == [
        f"{stem}.complex.2ch.float32",
        f"{stem}.xml",
    ]
    assert os.listdir(tmp_path) == [file_name]


def test_the_members_of_a_written_stream_are_named_data():
    content = adapter_bytes(random_channels(3), {"date": FIXED_DATE})
    assert list(members_of(content)) == ["data.complex.3ch.float32", "data.xml"]


def test_the_members_carry_the_datatype():
    content = adapter_bytes(
        random_channels(1), {"date": FIXED_DATE, "datatype": "float64"}
    )
    assert list(members_of(content)) == ["data.complex.1ch.float64", "data.xml"]


def test_a_path_and_a_text_path_give_the_same_file(tmp_path):
    waveform = model_of(random_channels(2), meta={"date": FIXED_DATE})
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    as_path, as_text = tmp_path / "a" / "same.iq.tar", tmp_path / "b" / "same.iq.tar"
    encode(as_path, waveform)
    encode(str(as_text), waveform)
    assert as_path.read_bytes() == as_text.read_bytes()


# --------------------------------------------------------------------------- #
# encode and decode together
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("block", [False, True])
def test_a_round_trip_returns_the_samples_the_clock_and_the_type(count, block, sink):
    chans = random_channels(count)
    waveform = model_of(chans, clock=4e6, meta={"date": FIXED_DATE})
    encode(sink.target, waveform, legacy_block_layout=block)
    result = decode_without_warnings(sink.source(), legacy_block_layout=block)
    assert type(result) is type(waveform)
    assert len(result.parts) == count
    for part, chan in zip(result.parts, chans, strict=True):
        assert part.iq.dtype == np.complex64
        np.testing.assert_array_equal(part.iq, chan)
        assert part.clock == 4e6


@pytest.mark.parametrize("block", [False, True])
def test_reading_with_the_other_layout_does_not_return_the_channels(block):
    chans = random_channels(3)
    content = adapter_bytes(chans, {"date": FIXED_DATE}, legacy_block_layout=block)
    result = decode_quiet(io.BytesIO(content), legacy_block_layout=not block)
    assert not np.array_equal(result.parts[0].iq, chans[0])


def test_a_round_trip_of_complex128_samples_with_float64_data_is_exact():
    chans = random_channels(2, dtype=np.complex128)
    content = adapter_bytes(chans, {"date": FIXED_DATE, "datatype": "float64"})
    result = decode_without_warnings(io.BytesIO(content), dtype=np.complex128)
    for part, chan in zip(result.parts, chans, strict=True):
        assert part.iq.dtype == np.complex128
        np.testing.assert_array_equal(part.iq, chan)
    assert result.meta["datatype"] == "float64"


def test_the_meta_of_a_round_trip_holds_the_keys_the_writer_used():
    meta = {
        "date": FIXED_DATE,
        "comment": "kept",
        "name": "round trip",
        "center_frequency": 2.4e9,
    }
    content = adapter_bytes(random_channels(1, length=5), meta, clock=2e6)
    assert decode_without_warnings(io.BytesIO(content)).meta == {
        "name": "round trip",
        "comment": "kept",
        "date": FIXED_DATE,
        "samples": 5,
        "format": "complex",
        "datatype": "float32",
        "full_scale_volts": 1.0,
        "center_frequency": 2.4e9,
    }


def test_a_center_frequency_of_zero_or_none_is_not_written_and_not_read_back():
    for meta in ({"date": FIXED_DATE}, {"date": FIXED_DATE, "center_frequency": 0.0}):
        content = adapter_bytes(random_channels(1), meta)
        assert "CenterFrequency" not in xml_of(content)
        decoded = decode_without_warnings(io.BytesIO(content)).meta
        assert "center_frequency" not in decoded


def test_full_scale_volts_round_trips_in_the_meta_with_the_default_scale():
    content = adapter_bytes(
        random_channels(2), {"date": FIXED_DATE, "full_scale_volts": 0.5}
    )
    assert decode_without_warnings(io.BytesIO(content)).meta["full_scale_volts"] == 0.5


def test_the_meta_of_a_multichannel_round_trip_is_file_level():
    content = adapter_bytes(
        random_channels(2), {"date": FIXED_DATE, "comment": "pair"}, clock=1e6
    )
    result = decode_without_warnings(io.BytesIO(content))
    assert result.meta["comment"] == "pair"
    assert [part.meta for part in result.parts] == [{}, {}]


# --------------------------------------------------------------------------- #
# Reference files through the adapter and the legacy saver
# --------------------------------------------------------------------------- #


def _legacy_bytes_of_decoded(
    path: Path, adapter_meta: dict[str, Any], clock: float, *, block: bool
) -> bytes:
    """Save the legacy channels with the keys the adapter decoded, nothing more."""
    channels = legacy_channels(path, legacy_block_layout=block)
    return legacy_bytes(
        channels, adapter_meta, clock=clock, scale=1.0, legacy_block_layout=block
    )


@pytest.mark.parametrize("block", [False, True])
def test_encoding_a_decoded_reference_file_equals_the_legacy_saver(reference, block):
    waveform = decode_quiet(reference, legacy_block_layout=block)
    meta = dict(waveform.meta)
    expected = _legacy_bytes_of_decoded(
        reference, meta, waveform.parts[0].clock, block=block
    )
    actual = io.BytesIO()
    encode(actual, waveform, scale=1, legacy_block_layout=block)
    assert actual.getvalue() == expected


def test_encoding_a_decoded_reference_file_without_scale_uses_its_scaling_factor(
    reference,
):
    waveform = decode_quiet(reference)
    implicit, explicit = io.BytesIO(), io.BytesIO()
    encode(implicit, waveform)
    encode(explicit, waveform, scale=1)
    assert implicit.getvalue() == explicit.getvalue()
    assert _scaling_text(implicit.getvalue()) == "1"


def test_a_decoded_reference_file_survives_a_second_round_trip(reference):
    first = decode_quiet(reference)
    buf = io.BytesIO()
    encode(buf, first)
    second = decode_without_warnings(io.BytesIO(buf.getvalue()))
    assert type(second) is type(first)
    for before, after in zip(first.parts, second.parts, strict=True):
        np.testing.assert_array_equal(after.iq, before.iq)
        assert after.clock == before.clock
