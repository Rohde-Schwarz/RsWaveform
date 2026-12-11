"""A typed save of a loaded iq.tar file gives the samples of the load back.

A load multiplies the stored samples by the ``ScalingFactor`` of the file and keeps the
factor as ``full_scale_volts``. A typed save without ``scale`` writes that factor and
stores the samples divided by it, so the next load returns the same clock, the same
``full_scale_volts`` and the same samples within the precision of the stored samples
(float32 for float32 and integer payloads): the division and the multiplication of the
load each round once, so a value can come back one unit in the last place off. A
``full_scale_volts`` that the samples cannot hold, or that makes finite samples
overflow, raises ``ValueError`` before anything is written; finite nonzero samples that
it makes too small for the stored type are stored as 0 with one
``ZeroedSamplesWarning`` (a ``UserWarning``) before anything is written.

An explicit ``scale`` keeps its meaning: the samples are written unchanged and
``scale`` is the factor. The legacy savers (``iqtar.Save``, ``IqTar``, ``convert`` and
``write_many`` of legacy items) always write their ``scale``, 1 by default, with the
samples unchanged; their files do not change.

The input files are built in memory with a known ``ScalingFactor``.
"""

from __future__ import annotations

import io
import re
import sys
import tarfile
import warnings
import zlib
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import RsWaveform
from RsWaveform import MultiChannelWaveform, Waveform, iqtar
from RsWaveform.legacy import IqTar

FACTORS = [0.5, 2.0, 0.3, 1.7, 1e-3, 123.456, 0.7071067811865476]
PAYLOADS = ["float32", "float64", "int8", "int16", "int32"]
FIXED_DATE = datetime(2024, 5, 6, 7, 8, 9)
THIS_FILE = Path(__file__).resolve()
_WIRE = {
    "float32": "<f4",
    "float64": "<f8",
    "int8": "<i1",
    "int16": "<i2",
    "int32": "<i4",
}


def _seed(*parts: object) -> int:
    return zlib.crc32(repr(parts).encode())


def _raw(data_type: str, size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    wire = np.dtype(_WIRE[data_type])
    if wire.kind == "f":
        return rng.uniform(-1.0, 1.0, size).astype(wire)
    info = np.iinfo(_WIRE[data_type])
    return rng.integers(info.min, info.max, size, endpoint=True).astype(wire)


def _archive(
    factor: float,
    data_type: str = "float32",
    channels: int = 1,
    length: int = 64,
    fmt: str = "complex",
    seed: int = 0,
    raw: np.ndarray | None = None,
) -> bytes:
    """Return an iq.tar archive with random samples, or ``raw``, and the factor."""
    if raw is None and fmt == "polar":
        rng = np.random.default_rng(seed)
        pairs = np.stack(
            [rng.uniform(0.0, 1.0, length), rng.uniform(-np.pi, np.pi, length)], 1
        )
        raw = pairs.astype(_WIRE[data_type]).reshape(-1)
    elif raw is None:
        raw = _raw(data_type, 2 * length * channels, seed)
    member = f"src.{fmt}.{channels}ch.{data_type}"
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<RS_IQ_TAR_FileFormat fileFormatVersion="2">\n'
        "<Name>Instrument</Name>\n"
        "<Comment>resave</Comment>\n"
        f"<DateTime>{FIXED_DATE.isoformat()}</DateTime>\n"
        f"<Samples>{length}</Samples>\n"
        '<Clock unit="Hz">2500000.0</Clock>\n'
        f"<Format>{fmt}</Format>\n"
        f"<DataType>{data_type}</DataType>\n"
        f'<ScalingFactor unit="V">{factor!r}</ScalingFactor>\n'
        f"<NumberOfChannels>{channels}</NumberOfChannels>\n"
        f"<DataFilename>{member}</DataFilename>\n"
        "<UserData><RohdeSchwarz><SpectrumAnalyzer>"
        '<CenterFrequency unit="Hz">1500000000.0</CenterFrequency>'
        "</SpectrumAnalyzer></RohdeSchwarz></UserData>\n"
        "</RS_IQ_TAR_FileFormat>\n"
    ).encode()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, payload in ((member, raw.tobytes()), ("src.xml", xml)):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


def _source(tmp_path: Path, name: str, factor: float, **options: Any) -> Path:
    path = tmp_path / f"{name}.iq.tar"
    path.write_bytes(_archive(factor, **options))
    return path


def _members(content: bytes) -> tuple[bytes, str]:
    """Return the data member and the XML of an archive."""
    with tarfile.open(fileobj=io.BytesIO(content)) as tar:
        names = tar.getnames()
        data = tar.extractfile(next(n for n in names if not n.endswith(".xml")))
        xml = tar.extractfile(next(n for n in names if n.endswith(".xml")))
        assert data is not None and xml is not None
        return data.read(), xml.read().decode()


def _scaling_text(content: bytes) -> str:
    xml = _members(content)[1]
    start = xml.index("<ScalingFactor")
    return xml[xml.index(">", start) + 1 : xml.index("</ScalingFactor>")]


def _saved(waveform: Any, how: str = "function", **options: Any) -> bytes:
    buffer = io.BytesIO()
    if how == "function":
        RsWaveform.save(waveform, buffer, format="iqtar", **options)
    else:
        waveform.save(buffer, format="iqtar", **options)
    return buffer.getvalue()


def _loaded(content: bytes, **options: Any) -> Any:
    return RsWaveform.load(io.BytesIO(content), format="iqtar", **options)


FLOAT32 = 2**-23
FLOAT64 = 2**-52


def _precision(data_type: str, dtype: Any) -> float:
    """Return the relative precision of the samples a re-saved file stores."""
    return FLOAT64 if data_type == "float64" and dtype is np.complex128 else FLOAT32


def _assert_same_waveform(second: Any, first: Any, rtol: float = FLOAT32) -> None:
    """Assert equal clocks and samples equal within ``rtol`` (0 means exact)."""
    assert type(second) is type(first)
    assert len(second.parts) == len(first.parts)
    for again, part in zip(second.parts, first.parts, strict=True):
        assert again.iq.dtype == part.iq.dtype
        np.testing.assert_allclose(again.iq, part.iq, rtol=rtol, atol=0)
        assert again.clock == part.clock


def _divided(iq: np.ndarray, factor: float) -> np.ndarray:
    """Return ``iq`` divided by ``factor`` part by part, at the precision of ``iq``."""
    real = iq.real.dtype.type(factor)
    result = np.empty_like(iq)
    result.real, result.imag = iq.real / real, iq.imag / real
    return result


def _expected_meta(first: Any) -> dict[str, Any]:
    """Return the metadata a re-saved file holds: the saver writes float samples."""
    data_type = first.meta["datatype"]
    written = data_type if data_type in ("float32", "float64") else "float32"
    return {**first.meta, "datatype": written, "format": "complex"}


# --------------------------------------------------------------------------- #
# typed load -> save -> load
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("factor", FACTORS)
@pytest.mark.parametrize("data_type", PAYLOADS)
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_a_typed_save_of_a_loaded_file_gives_the_same_samples_back(
    factor, data_type, channels, dtype
):
    source = _archive(
        factor, data_type, channels, seed=_seed(factor, data_type, channels)
    )
    first = _loaded(source, dtype=dtype)

    content = _saved(first)
    second = _loaded(content, dtype=dtype)

    # The saver writes integer payloads as float32, which cannot hold the 31 bits of
    # an int32 sample that was read at complex128.
    rtol = _precision(data_type, dtype)
    _assert_same_waveform(second, first, rtol)
    _assert_same_waveform(_loaded(_saved(second), dtype=dtype), second, rtol)
    assert second.meta == _expected_meta(first)
    assert second.meta["full_scale_volts"] == factor
    assert float(_scaling_text(content)) == factor


@pytest.mark.parametrize("data_type", ["float32", "float64", "int16"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_random_factors_round_trip_within_the_stored_precision(data_type, dtype):
    rng = np.random.default_rng(_seed("random factors", data_type))
    for factor in 10.0 ** rng.uniform(-6, 6, 25):
        source = _archive(float(factor), data_type, length=4096, seed=int(factor * 1e6))
        first = _loaded(source, dtype=dtype)

        second = _loaded(_saved(first), dtype=dtype)

        _assert_same_waveform(second, first, _precision(data_type, dtype))
        assert second.meta["full_scale_volts"] == float(factor)


def test_a_value_that_does_not_divide_back_stays_within_one_unit():
    # 0.12862353 * 15.549255730703987 rounds to 2.0 in float32, and 2.0 divided by
    # the factor rounds to a value whose product is 1.9999999.
    factor = 15.549255730703987
    stored = np.full(2, np.float32(0.12862353))
    first = _loaded(_archive(factor, length=1, raw=stored))
    assert first.iq[0] == np.complex64(2 + 2j)

    second = _loaded(_saved(first))

    _assert_same_waveform(second, first, FLOAT32)
    assert second.meta["full_scale_volts"] == factor


@pytest.mark.parametrize("factor", FACTORS)
@pytest.mark.parametrize("channels", [1, 2])
def test_the_method_save_round_trips_like_the_function(factor, channels):
    first = _loaded(_archive(factor, channels=channels, seed=_seed(factor, channels)))

    content = _saved(first, how="method")

    assert content == _saved(first)
    _assert_same_waveform(_loaded(content), first)


@pytest.mark.parametrize("factor", FACTORS)
@pytest.mark.parametrize("channels", [1, 2])
def test_repeated_round_trips_keep_the_samples_and_the_factor(factor, channels):
    first = _loaded(_archive(factor, channels=channels, seed=_seed(factor)))

    again = first
    for _ in range(3):
        content = _saved(again)
        again = _loaded(content)

    _assert_same_waveform(again, first, FLOAT32)
    assert float(_scaling_text(content)) == factor
    assert again.meta["full_scale_volts"] == factor


@pytest.mark.parametrize("factor", FACTORS)
def test_the_saved_samples_are_the_stored_values_of_the_load(factor):
    first = _loaded(_archive(factor, seed=_seed(factor)))

    payload, _xml = _members(_saved(first))

    expected = _divided(first.iq, factor)
    assert expected.dtype == np.complex64
    assert payload == expected.astype("<c8").tobytes()


@pytest.mark.parametrize("factor", [0.5, 2.0, 0.3, 1.7])
def test_a_polar_file_round_trips_as_a_complex_file(factor):
    first = _loaded(_archive(factor, fmt="polar", seed=_seed("polar", factor)))

    content = _saved(first)
    second = _loaded(content)

    _assert_same_waveform(second, first, FLOAT32)
    _assert_same_waveform(_loaded(_saved(second)), second, FLOAT32)
    assert second.meta["full_scale_volts"] == factor
    assert second.meta["format"] == "complex"


@pytest.mark.parametrize("factor", [1.0, 0.5, 2.0, 1.7])
@pytest.mark.parametrize(("offset", "count"), [(0, 10), (7, 20), (50, None)])
def test_a_window_round_trips_with_its_samples(tmp_path, factor, offset, count):
    path = _source(tmp_path, "w", factor, seed=_seed("window", factor))
    whole = Waveform.load(path)
    window = Waveform.load(path, offset=offset, count=count)
    target = tmp_path / "window.iq.tar"

    window.save(target)
    again = Waveform.load(target)

    stop = None if count is None else offset + count
    np.testing.assert_allclose(again.iq, whole.iq[offset:stop], rtol=FLOAT32, atol=0)
    assert again.clock == window.clock
    assert again.meta["full_scale_volts"] == factor
    assert again.meta["samples"] == len(again.iq)


def test_write_many_and_read_many_round_trip_iqtar_items(tmp_path):
    cases = [(f, c) for f in (1.0, 0.5, 2.0, 0.3) for c in (1, 2)]
    sources = [
        _source(tmp_path, f"s{i}", f, channels=c, seed=_seed("bulk", i))
        for i, (f, c) in enumerate(cases)
    ]
    first = RsWaveform.read_many(sources, as_type="auto")
    targets = [tmp_path / f"t{i}.iq.tar" for i in range(len(cases))]

    RsWaveform.write_many(list(zip(targets, first, strict=True)))
    second = RsWaveform.read_many(targets, as_type="auto")

    for again, loaded, (factor, _channels) in zip(second, first, cases, strict=True):
        _assert_same_waveform(again, loaded)
        assert again.meta["full_scale_volts"] == factor


def test_write_many_writes_the_bytes_of_save(tmp_path):
    (loaded,) = RsWaveform.read_many(
        [_source(tmp_path, "s", 0.3, channels=2, seed=1)], as_type="auto"
    )
    by_bulk = tmp_path / "bulk.iq.tar"
    by_save = tmp_path / "single" / "bulk.iq.tar"
    by_save.parent.mkdir()

    RsWaveform.write_many([(by_bulk, loaded)])
    RsWaveform.save(loaded, by_save)

    assert by_bulk.read_bytes() == by_save.read_bytes()


# --------------------------------------------------------------------------- #
# waveforms built in code, and the explicit scale
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("factor", FACTORS)
@pytest.mark.parametrize("channels", [1, 2])
def test_a_built_waveform_with_full_scale_volts_loads_back_as_built(factor, channels):
    rng = np.random.default_rng(_seed("built", factor, channels))
    arrays = [
        (rng.uniform(-3, 3, 32) + 1j * rng.uniform(-3, 3, 32)).astype(np.complex64)
        for _ in range(channels)
    ]
    meta: Any = {"date": FIXED_DATE, "full_scale_volts": factor}
    if channels == 1:
        built: Any = Waveform(arrays[0], 1e6, meta)
    else:
        built = MultiChannelWaveform([Waveform(a, 1e6) for a in arrays], meta)

    content = _saved(built)
    loaded = _loaded(content)

    assert float(_scaling_text(content)) == factor
    assert loaded.meta["full_scale_volts"] == factor
    for again, array in zip(loaded.parts, arrays, strict=True):
        np.testing.assert_allclose(again.iq, array, rtol=FLOAT32, atol=0)
    _assert_same_waveform(_loaded(_saved(loaded)), loaded, FLOAT32)


@pytest.mark.parametrize("factor", [0.5, 2.0, 0.3])
@pytest.mark.parametrize("scale", [1, 2.5])
def test_an_explicit_scale_writes_the_loaded_samples_unchanged(factor, scale):
    first = _loaded(_archive(factor, seed=_seed("scale", factor)))

    content = _saved(first, scale=scale)
    second = _loaded(content)

    payload, _xml = _members(content)
    assert payload == first.iq.astype("<c8").tobytes()
    assert float(_scaling_text(content)) == scale
    assert second.meta["full_scale_volts"] == scale
    np.testing.assert_array_equal(second.iq, first.iq * np.float32(scale))


def test_an_explicit_scale_of_one_gives_the_loaded_samples_back():
    first = _loaded(_archive(0.3, channels=2, seed=3))

    second = _loaded(_saved(first, scale=1))

    _assert_same_waveform(second, first, rtol=0)
    assert second.meta["full_scale_volts"] == 1.0


# --------------------------------------------------------------------------- #
# a full_scale_volts the samples cannot be divided by
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("value", [0, -1.0, float("nan"), float("inf"), "abc"])
def test_an_invalid_full_scale_volts_raises_with_its_value_before_writing(value):
    meta: Any = {"date": FIXED_DATE, "full_scale_volts": value}
    buffer = io.BytesIO()

    message = f"full_scale_volts must be a positive, finite number, got {value!r}"
    with pytest.raises(ValueError, match=re.escape(message)):
        RsWaveform.save(
            Waveform(np.ones(4, np.complex64), 1e6, meta), buffer, format="iqtar"
        )
    assert buffer.getvalue() == b""


@pytest.mark.parametrize("value", [0, -1.0, float("nan"), float("inf")])
def test_an_invalid_scale_keeps_its_message(value):
    waveform = Waveform(np.ones(4, np.complex64), 1e6, {"full_scale_volts": 2.0})

    with pytest.raises(ValueError, match="^scale must be a positive, finite number$"):
        RsWaveform.save(waveform, io.BytesIO(), format="iqtar", scale=value)


F32_MAX = float(np.finfo(np.float32).max)
# The smallest double that is infinite as a float32, and the largest that is 0.
F32_INFINITE = F32_MAX + 2.0**103
F32_ZERO = 2.0**-150


def _waveform(
    dtype: Any,
    factor: Any,
    samples: Any = (0.5 + 0.25j, 0, -1j),
    channels: int = 1,
    datatype: str | None = None,
) -> Any:
    meta: Any = {"date": FIXED_DATE, "full_scale_volts": factor}
    if datatype is not None:
        meta["datatype"] = datatype
    array = np.array(samples, dtype)
    if channels == 1:
        return Waveform(array, 1e6, meta)
    return MultiChannelWaveform([Waveform(array, 1e6)] * channels, meta)


def _save_quietly(waveform: Any, target: Any) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        RsWaveform.save(waveform, target, format="iqtar")


# (sample dtype, full_scale_volts, datatype, type in the message, value there)
OUT_OF_RANGE = [
    (np.complex64, F32_INFINITE, None, "float32", "infinite"),
    (np.complex64, 1e39, "float64", "float32", "infinite"),
    (np.complex64, F32_ZERO, None, "float32", "0"),
    (np.complex64, 1e-50, None, "float32", "0"),
]


def _out_of_range_message(factor: float, name: str, value: str) -> str:
    message = (
        f"full_scale_volts {factor!r} does not fit {name}, the type of the samples: "
        f"it would be {value}"
    )
    return re.escape(message) + "$"


@pytest.mark.parametrize(("dtype", "factor", "datatype", "name", "value"), OUT_OF_RANGE)
@pytest.mark.parametrize("samples", ["signal", "zeros"])
@pytest.mark.parametrize("channels", [1, 2])
def test_a_full_scale_volts_out_of_the_range_of_the_samples_raises_before_writing(
    dtype, factor, datatype, name, value, samples, channels
):
    values = (0.5 + 0.25j, 0, -1j) if samples == "signal" else (0, 0)
    waveform = _waveform(dtype, factor, values, channels, datatype)
    buffer = io.BytesIO()

    with pytest.raises(ValueError, match=_out_of_range_message(factor, name, value)):
        _save_quietly(waveform, buffer)
    assert buffer.getvalue() == b""


# complex128 samples, a float32 payload and a factor that is 0 or infinite as a
# float32: the stored values fit float32, so the file holds them.
BEYOND_FLOAT32 = [
    (1e300, (1e290 + 1e289j, 0)),
    (F32_INFINITE, (1e30, -2e31j)),
    (1e-300, (1e-305 - 1e-306j, 0)),
    (5e-324, (1e-320, 0)),
]


@pytest.mark.parametrize(("factor", "samples"), BEYOND_FLOAT32)
def test_complex128_samples_with_a_factor_beyond_float32_round_trip(factor, samples):
    waveform = _waveform(np.complex128, factor, samples)
    buffer = io.BytesIO()

    _save_quietly(waveform, buffer)
    loaded = _loaded(buffer.getvalue(), dtype=np.complex128)

    assert float(_scaling_text(buffer.getvalue())) == factor
    assert loaded.meta["full_scale_volts"] == factor
    np.testing.assert_allclose(loaded.iq, waveform.iq, rtol=FLOAT32, atol=0)


# (sample dtype, full_scale_volts, datatype, samples, type the values overflow in)
OVERFLOWING = [
    (np.complex64, 1e-39, None, (0.5 + 0.25j, 0, -1j), "float32"),
    (np.complex64, 1e-39, "float64", (0.5 + 0.25j, 0, -1j), "float32"),
    (np.complex128, 1e-40, None, (0.5 + 0.25j, 0, -1j), "float32"),
    (np.complex128, 0.5, None, (3e38, 1), "float32"),
    (np.complex128, 1e-310, "float64", (0.5 + 0.25j, 0, -1j), "float64"),
    # A value that is not finite before the division does not hide one that overflows.
    (np.complex64, 1e-39, None, (np.inf, 0.5), "float32"),
    (np.complex128, 0.5, None, (np.inf, 3e38), "float32"),
]


def _overflow_message(factor: float, name: str = "float32") -> str:
    message = f"samples divided by full_scale_volts {factor!r} do not fit {name}:"
    return re.escape(message)


@pytest.mark.parametrize(
    ("dtype", "factor", "datatype", "samples", "name"), OVERFLOWING
)
@pytest.mark.parametrize("channels", [1, 2])
def test_samples_that_overflow_name_the_type_they_overflow_in(
    dtype, factor, datatype, samples, name, channels
):
    buffer = io.BytesIO()

    with pytest.raises(ValueError, match=_overflow_message(factor, name)):
        _save_quietly(_waveform(dtype, factor, samples, channels, datatype), buffer)
    assert buffer.getvalue() == b""


@pytest.mark.parametrize(
    ("dtype", "factor", "datatype"),
    [
        (np.complex64, F32_MAX, None),
        (np.complex64, float(np.nextafter(F32_INFINITE, 0)), None),
        (np.complex64, 2.0**-149, None),
        (np.complex64, float(np.nextafter(F32_ZERO, 1)), None),
        (np.complex128, F32_MAX, None),
        (np.complex128, 2.0**-149, None),
        (np.complex128, 1e300, "float64"),
        (np.complex128, 5e-324, "float64"),
    ],
)
def test_a_full_scale_volts_at_the_edge_of_the_range_round_trips(
    dtype, factor, datatype
):
    real = np.dtype(dtype).type(0).real.dtype.type(factor)
    waveform = _waveform(dtype, factor, (0, real, -1j * real), datatype=datatype)
    buffer = io.BytesIO()

    _save_quietly(waveform, buffer)
    loaded = _loaded(buffer.getvalue(), dtype=dtype)

    np.testing.assert_array_equal(loaded.iq, waveform.iq)
    assert loaded.meta["full_scale_volts"] == factor


@pytest.mark.parametrize(
    "value", [[1], 1 + 0j, object(), np.complex64(1), np.array(1j)]
)
def test_a_full_scale_volts_that_is_not_a_real_number_raises_type_error(value):
    meta: Any = {"date": FIXED_DATE, "full_scale_volts": value}
    buffer = io.BytesIO()

    message = (
        "full_scale_volts must be a real number or a numeric text, "
        f"not {type(value).__name__}"
    )
    with pytest.raises(TypeError, match=f"^{re.escape(message)}$"):
        _save_quietly(Waveform(np.ones(4, np.complex64), 1e6, meta), buffer)
    assert buffer.getvalue() == b""


@pytest.mark.parametrize("value", ["0.5", np.float32(0.5), np.array(0.5), 0.5])
def test_a_real_number_or_a_numeric_text_is_a_full_scale_volts(value):
    meta: Any = {"date": FIXED_DATE, "full_scale_volts": value}
    buffer = io.BytesIO()

    _save_quietly(Waveform(np.ones(4, np.complex64), 1e6, meta), buffer)

    assert _scaling_text(buffer.getvalue()) == "0.5"
    np.testing.assert_array_equal(_loaded(buffer.getvalue()).iq, np.ones(4))


@pytest.mark.parametrize("value", [np.complex64(2), np.complex128(2), np.array(2 + 0j)])
def test_a_complex_full_scale_volts_is_refused_by_the_method_and_write_many(
    tmp_path, value
):
    meta: Any = {"date": FIXED_DATE, "full_scale_volts": value}
    waveform = Waveform(np.ones(4, np.complex64), 1e6, meta)
    message = (
        "full_scale_volts must be a real number or a numeric text, "
        f"not {type(value).__name__}"
    )

    with pytest.raises(TypeError, match=f"^{re.escape(message)}$"):
        waveform.save(tmp_path / "method.iq.tar")
    with pytest.raises(RsWaveform.WriteManyError) as raised:
        RsWaveform.write_many([(tmp_path / "bulk.iq.tar", waveform)])

    ((_index, _target, error),) = raised.value.errors
    assert isinstance(error, TypeError)
    assert str(error) == message
    assert list(tmp_path.iterdir()) == []


def test_an_array_complex_full_scale_volts_is_refused_with_a_named_type_error(tmp_path):
    # Pinned on its own (the scalar cases above share one test): an array
    # complex factor must be refused with a TypeError that names
    # ``full_scale_volts``, and without a ComplexWarning from a conversion
    # that discards the imaginary part, whatever path refuses it.
    value = np.array(2 + 0j)
    waveform = Waveform(
        np.ones(4, np.complex64),
        1e6,
        {"date": FIXED_DATE, "full_scale_volts": value},
    )
    message = (
        "full_scale_volts must be a real number or a numeric text, "
        f"not {type(value).__name__}"
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(TypeError) as raised:
            waveform.save(tmp_path / "array.iq.tar")

    assert [w for w in caught if w.category.__name__ == "ComplexWarning"] == []
    assert isinstance(raised.value, TypeError)
    assert "full_scale_volts" in str(raised.value)
    assert str(raised.value) == message
    assert list(tmp_path.iterdir()) == []


def _zeroed_message(count: int, factor: float, name: str) -> str:
    if count == 1:
        return (
            "1 finite nonzero sample value divided by "
            f"full_scale_volts {factor!r} is too small for {name} "
            "and is stored as 0; it loads back as 0. "
            "Use a smaller full_scale_volts to keep it."
        )
    return (
        f"{count} finite nonzero sample values divided by full_scale_volts {factor!r} "
        f"are too small for {name} and are stored as 0; they load back as 0. Use a "
        "smaller full_scale_volts to keep them."
    )


def _zero_warnings(caught: list[warnings.WarningMessage]) -> list[Any]:
    return [w for w in caught if "stored as 0" in str(w.message)]


# (sample dtype, full_scale_volts, datatype, samples, values stored as 0, type)
ZEROING = [
    (np.complex64, 1e30, None, (1e-20 + 1e-10j, 0, 1), 1, "float32"),
    (np.complex64, 1e30, None, (1e-20 + 1j, 1j), 1, "float32"),
    (np.complex64, 2.0, None, (2.0**-149, 3 * 2.0**-149), 1, "float32"),
    (np.complex64, 1e30, "float64", (1e-20 + 1e-20j, 1), 2, "float32"),
    (np.complex128, 1e300, None, (0.5 + 0.25j, 1e290), 2, "float32"),
    (np.complex128, 1e39, "float64", (1e-300 + 1j,), 1, "float64"),
]


@pytest.mark.parametrize(
    ("dtype", "factor", "datatype", "samples", "count", "name"), ZEROING
)
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("how", ["function", "method"])
def test_values_stored_as_0_warn_once_at_the_caller(
    dtype, factor, datatype, samples, count, name, channels, how
):
    waveform = _waveform(dtype, factor, samples, channels, datatype)
    buffer = io.BytesIO()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        line = sys._getframe().f_lineno + 2  # noqa: SLF001
        if how == "function":
            RsWaveform.save(waveform, buffer, format="iqtar")
        else:
            waveform.save(buffer, format="iqtar")
    if how == "method":
        line += 2

    (warning,) = caught
    assert warning.category is RsWaveform.ZeroedSamplesWarning
    assert str(warning.message) == _zeroed_message(count * channels, factor, name)
    assert (Path(warning.filename).resolve(), warning.lineno) == (THIS_FILE, line)
    loaded = _loaded(buffer.getvalue(), dtype=dtype)
    assert _zeros(loaded) - _zeros(waveform) == count * channels


def _zeros(waveform: Any) -> int:
    channels = [waveform] if isinstance(waveform, Waveform) else list(waveform)
    return sum(
        int(np.count_nonzero(c.iq.real == 0) + np.count_nonzero(c.iq.imag == 0))
        for c in channels
    )


def test_a_zero_warning_as_an_error_writes_nothing(tmp_path):
    waveform = _waveform(np.complex64, 1e30, (1e-20, 1))
    target = tmp_path / "kept.iq.tar"
    target.write_bytes(b"before")
    buffer = io.BytesIO()

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(UserWarning, match="stored as 0"):
            RsWaveform.save(waveform, buffer, format="iqtar")
        with pytest.raises(UserWarning, match="stored as 0"):
            RsWaveform.save(waveform, target)

    assert buffer.getvalue() == b""
    assert target.read_bytes() == b"before"
    assert [p.name for p in tmp_path.iterdir()] == ["kept.iq.tar"]


def test_report_zeroed_with_a_count_of_zero_does_not_warn():
    from RsWaveform.utility.save_notices import (
        SaveNotices,
        deferred_notices,
        report_zeroed,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report_zeroed(1e30, "float32", 0, 1)
    assert caught == []

    held = SaveNotices()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with deferred_notices(held):
            report_zeroed(1e30, "float32", 0, 1)
    assert caught == []
    assert held.zeroed == {}


def test_zeroed_samples_warning_is_exported_and_a_user_warning():
    from RsWaveform.errors import ZeroedSamplesWarning

    assert issubclass(RsWaveform.ZeroedSamplesWarning, UserWarning)
    assert RsWaveform.ZeroedSamplesWarning is ZeroedSamplesWarning
    assert "ZeroedSamplesWarning" in RsWaveform.__all__


def test_filterwarnings_by_zeroed_samples_warning_silences_it():
    waveform = _waveform(np.complex64, 1e30, (1e-20, 1))
    buffer = io.BytesIO()

    with warnings.catch_warnings(record=True) as caught:
        warnings.filterwarnings("ignore", category=RsWaveform.ZeroedSamplesWarning)
        RsWaveform.save(waveform, buffer, format="iqtar")

    assert caught == []
    assert _loaded(buffer.getvalue()).iq[0] == 0


def test_one_value_stored_as_0_uses_the_singular_in_the_message():
    waveform = _waveform(np.complex64, 1e30, (1e-20 + 1j,))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        RsWaveform.save(waveform, io.BytesIO(), format="iqtar")

    (warning,) = _zero_warnings(caught)
    assert str(warning.message) == _zeroed_message(1, 1e30, "float32")
    assert str(warning.message).startswith("1 finite nonzero sample value divided by ")


def _unwritable_waveform() -> Waveform:
    meta: Any = {
        "date": FIXED_DATE,
        "full_scale_volts": 1e30,
        "comment": "a\x00b",
    }
    return Waveform(np.array([1e-20, 1], np.complex64), 1e6, meta)


def test_a_save_that_fails_in_the_xml_does_not_warn_about_values_stored_as_0(tmp_path):
    waveform = _unwritable_waveform()
    target = tmp_path / "failed.iq.tar"
    target.write_bytes(b"before")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="XML 1.0"):
            RsWaveform.save(waveform, target)

    assert _zero_warnings(caught) == []
    assert target.read_bytes() == b"before"

    # The false warning must not hide the real error as an exception either.
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(ValueError, match="XML 1.0"):
            RsWaveform.save(waveform, io.BytesIO(), format="iqtar")


def test_write_many_drops_the_zero_notice_of_a_failed_item(tmp_path):
    good_target = tmp_path / "good.iq.tar"
    bad_target = tmp_path / "bad.iq.tar"
    bad_target.write_bytes(b"before")
    items = [
        (good_target, _waveform(np.complex64, 0.5, (0.25, 1))),
        (bad_target, _unwritable_waveform()),
    ]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(RsWaveform.WriteManyError) as raised:
            RsWaveform.write_many(items)

    ((_index, _target, error),) = raised.value.errors
    assert isinstance(error, ValueError)
    assert "XML 1.0" in str(error)
    assert _zero_warnings(caught) == []
    assert bad_target.read_bytes() == b"before"
    assert good_target.exists()


@pytest.mark.parametrize(
    ("dtype", "factor", "samples"),
    [
        (np.complex64, 0.3, (2.0**-149, 1)),
        (np.complex64, 1.0, (2.0**-149, 1)),
        (np.complex64, 2.0, (0, 2.0**-148, 1)),
        # 1e-50 is 0 as a float32 even without a factor.
        (np.complex128, 2.0, (1e-50 + 0j, 1)),
    ],
)
def test_values_that_stay_nonzero_or_were_0_anyway_do_not_warn(dtype, factor, samples):
    _save_quietly(_waveform(dtype, factor, samples), io.BytesIO())


@pytest.mark.parametrize("factor", [1.5, 2.0, 15.549255730703987, 123.456, 1e30])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_a_loaded_file_with_tiny_values_saves_again_without_a_zero_warning(
    factor, dtype
):
    tiny = np.array([2.0**-149, -(2.0**-149), 3 * 2.0**-149, 2.0**-126], np.float32)
    raw = np.concatenate([tiny, _raw("float32", 4092, 7)])
    first = _loaded(_archive(factor, length=2048, raw=raw), dtype=dtype)

    _save_quietly(first, io.BytesIO())


@pytest.mark.parametrize("workers", [1, 2])
def test_write_many_warns_once_for_all_values_stored_as_0(tmp_path, workers):
    items = [
        (tmp_path / "a.iq.tar", _waveform(np.complex64, 1e30, (1e-20, 1))),
        (tmp_path / "b.iq.tar", _waveform(np.complex128, 1e300, (0.5, 1e290))),
        (tmp_path / "c.iq.tar", _waveform(np.complex64, 0.5, (1e-20, 1))),
        (tmp_path / "d.iq.tar", _waveform(np.complex64, 1e30, (2e-20j, 1))),
    ]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        line = sys._getframe().f_lineno + 1  # noqa: SLF001
        RsWaveform.write_many(items, workers=workers)

    (warning,) = _zero_warnings(caught)
    assert str(warning.message) == (
        "3 finite nonzero sample values divided by full_scale_volts are too small for "
        "the stored type (2 by 1e+30 for float32, 1 by 1e+300 for float32) and are "
        "stored as 0; they load back as 0. Use a smaller full_scale_volts to keep them."
    )
    assert (Path(warning.filename).resolve(), warning.lineno) == (THIS_FILE, line)
    for path, waveform in items:
        loaded = Waveform.load(path, dtype=waveform.iq.dtype).iq
        assert loaded[0] == (0 if path.name != "c.iq.tar" else waveform.iq[0])
        np.testing.assert_allclose(loaded[1], waveform.iq[1], rtol=FLOAT32)


@pytest.mark.parametrize("workers", [1, 2])
def test_write_many_moves_no_target_when_the_zero_warning_is_an_error(
    tmp_path, workers
):
    targets = [tmp_path / "zeroed.iq.tar", tmp_path / "good.iq.tar"]
    for target in targets:
        target.write_bytes(b"before")
    items = [
        (targets[0], _waveform(np.complex64, 1e30, (1e-20, 1))),
        (targets[1], _waveform(np.complex64, 0.5, (0.25, 1))),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(UserWarning, match="stored as 0"):
            RsWaveform.write_many(items, workers=workers)

    assert [t.read_bytes() for t in targets] == [b"before", b"before"]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "good.iq.tar",
        "zeroed.iq.tar",
    ]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (2.0, True),
        ("2", True),
        (np.float32(1.5), True),
        (1.0, False),
        (0.5, False),
        (None, False),
        (True, False),
        (np.complex64(2), False),
        ("abc", False),
        ([2.0], False),
    ],
)
def test_only_a_division_by_more_than_one_can_store_values_as_0(value, expected):
    from RsWaveform.iqtar._model import divides_by_more_than_one

    meta: Any = {} if value is None else {"full_scale_volts": value}
    waveform = Waveform(np.ones(2, np.complex64), 1e6, meta)

    assert divides_by_more_than_one(waveform) is expected


@pytest.mark.parametrize("factor", [1e-39, F32_INFINITE])
def test_a_refused_save_keeps_the_existing_target(tmp_path, factor):
    target = tmp_path / "kept.iq.tar"
    target.write_bytes(b"before")

    with pytest.raises(ValueError, match="full_scale_volts"):
        RsWaveform.save(_waveform(np.complex64, factor), target)

    assert target.read_bytes() == b"before"
    assert [p.name for p in tmp_path.iterdir()] == ["kept.iq.tar"]


@pytest.mark.parametrize(
    ("factor", "message"),
    [
        (1e-39, _overflow_message(1e-39)),
        (
            F32_INFINITE,
            _out_of_range_message(F32_INFINITE, "float32", "infinite"),
        ),
    ],
)
def test_write_many_moves_no_file_of_a_refused_item(tmp_path, factor, message):
    good = _loaded(_archive(0.5, seed=4))
    targets = [tmp_path / "good.iq.tar", tmp_path / "bad.iq.tar"]
    targets[1].write_bytes(b"before")

    with pytest.raises(RsWaveform.WriteManyError) as raised:
        RsWaveform.write_many(
            [
                (targets[0], good),
                (targets[1], _waveform(np.complex64, factor, channels=2)),
            ]
        )

    ((index, target, error),) = raised.value.errors
    assert (index, target) == (1, targets[1])
    assert isinstance(error, ValueError)
    assert re.match(message, str(error))
    assert targets[1].read_bytes() == b"before"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bad.iq.tar", "good.iq.tar"]
    _assert_same_waveform(Waveform.load(targets[0]), good, FLOAT32)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_samples_that_are_not_finite_save_with_a_factor(dtype):
    samples = np.array([np.inf, -np.inf + 1j, np.nan, 1 + np.nan * 1j, 0.5], dtype)
    waveform = Waveform(samples, 1e6, {"date": FIXED_DATE, "full_scale_volts": 2.0})

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded = _loaded(_saved(waveform), dtype=dtype)

    np.testing.assert_array_equal(loaded.iq, samples)


def test_samples_too_large_for_float32_overflow_as_without_a_factor():
    samples = np.array([1e300, 1 + 1j], np.complex128)
    loads = []
    for factor in (1.0, 2.0):
        meta: Any = {"date": FIXED_DATE, "full_scale_volts": factor}
        with pytest.warns(RuntimeWarning, match="overflow"):
            content = _saved(Waveform(samples, 1e6, meta))
        loads.append(_loaded(content, dtype=np.complex128).iq)

    for iq in loads:
        np.testing.assert_array_equal(iq, np.array([np.inf, 1 + 1j]))


@pytest.mark.parametrize("scale", [1e-39, 1e-300, 1e39, 1e300])
def test_a_legacy_save_with_an_extreme_scale_writes_the_samples_unchanged(
    tmp_path, scale
):
    source = _source(tmp_path, "s", 0.5, seed=5)
    target = tmp_path / "t.iq.tar"
    loaded = _legacy_samples(source)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        iqtar.Save().save(str(target), iqtar.Load().load(str(source)), scale=scale)

    payload, _xml = _members(target.read_bytes())
    assert payload == loaded.astype("<c8").tobytes()
    assert float(_scaling_text(target.read_bytes())) == scale


# --------------------------------------------------------------------------- #
# the legacy savers are unchanged
# --------------------------------------------------------------------------- #


def _legacy_samples(path: Path) -> np.ndarray:
    parent = iqtar.Load().load(str(path))
    return np.concatenate([np.asarray(s.data) for s in parent.storages])


def _save_legacy(route: str, source: Path, target: Path, scale: float | None) -> None:
    options: dict[str, Any] = {} if scale is None else {"scale": scale}
    if route == "Save":
        iqtar.Save().save(str(target), iqtar.Load().load(str(source)), **options)
    elif route == "IqTar":
        IqTar(file=str(source)).save(str(target), **options)
    elif route == "convert":
        RsWaveform.convert(str(source), str(target), save_options=options or None)
    else:
        (item,) = RsWaveform.read_many([str(source)])
        RsWaveform.write_many([(str(target), item)], **options)


@pytest.mark.parametrize("route", ["Save", "IqTar", "convert", "write_many"])
@pytest.mark.parametrize("factor", [0.5, 2.0, 0.3])
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("scale", [None, "loaded"])
def test_a_legacy_save_writes_the_loaded_samples_unchanged_with_its_scale(
    tmp_path, route, factor, channels, scale
):
    source = _source(tmp_path, "s", factor, channels=channels, seed=_seed(route))
    target = tmp_path / "t.iq.tar"
    loaded = _legacy_samples(source)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _save_legacy(route, source, target, None if scale is None else factor)

    written = 1.0 if scale is None else factor
    content = target.read_bytes()
    payload, _xml = _members(content)
    stored = np.frombuffer(payload, "<f4").reshape(-1, channels, 2)
    expected = loaded.view(np.float32).reshape(channels, -1, 2).transpose(1, 0, 2)
    np.testing.assert_array_equal(stored, expected)
    assert float(_scaling_text(content)) == written
    np.testing.assert_array_equal(_legacy_samples(target), loaded * np.float32(written))
