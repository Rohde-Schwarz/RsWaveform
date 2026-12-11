"""A typed save of a loaded iq.tar file gives the samples of the load back.

A load multiplies the stored samples by the ``ScalingFactor`` of the file and keeps the
factor as ``full_scale_volts``. A typed save without ``scale`` writes that factor and
stores the samples divided by it, so the next load returns the same clock, the same
``full_scale_volts`` and the same samples within the precision of the stored samples
(float32 for float32 and integer payloads): the division and the multiplication of the
load each round once, so a value can come back one unit in the last place off. A
``full_scale_volts`` that turns finite samples into values the stored type cannot hold
raises ``ValueError`` before anything is written.

An explicit ``scale`` keeps its meaning: the samples are written unchanged and
``scale`` is the factor. The legacy savers (``iqtar.Save``, ``IqTar``, ``convert`` and
``write_many`` of legacy items) always write their ``scale``, 1 by default, with the
samples unchanged; their files do not change.

The input files are built in memory with a known ``ScalingFactor``.
"""

from __future__ import annotations

import io
import re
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


TINY = [(np.complex64, 1e-39), (np.complex64, 1e-50), (np.complex128, 1e-300)]


def _tiny(dtype: Any, factor: float, channels: int) -> Any:
    meta: Any = {"date": FIXED_DATE, "full_scale_volts": factor}
    samples = np.array([0.5 + 0.25j, 0, -1j], dtype)
    if channels == 1:
        return Waveform(samples, 1e6, meta)
    return MultiChannelWaveform([Waveform(samples, 1e6)] * channels, meta)


def _overflow_message(factor: float) -> str:
    message = f"samples divided by full_scale_volts {factor!r} do not fit float32"
    return re.escape(message)


@pytest.mark.parametrize(("dtype", "factor"), TINY)
@pytest.mark.parametrize("channels", [1, 2])
def test_a_full_scale_volts_that_overflows_the_samples_raises_before_writing(
    dtype, factor, channels
):
    buffer = io.BytesIO()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=_overflow_message(factor)):
            RsWaveform.save(_tiny(dtype, factor, channels), buffer, format="iqtar")
    assert buffer.getvalue() == b""


def test_zero_samples_and_a_factor_that_is_zero_at_their_precision_raise():
    # 1e-50 is 0 as a float32, and 0 / 0 is NaN.
    meta: Any = {"date": FIXED_DATE, "full_scale_volts": 1e-50}
    buffer = io.BytesIO()

    with pytest.raises(ValueError, match="4 finite values would become infinite"):
        RsWaveform.save(
            Waveform(np.zeros(2, np.complex64), 1e6, meta), buffer, format="iqtar"
        )
    assert buffer.getvalue() == b""


@pytest.mark.parametrize(("dtype", "factor"), TINY)
def test_an_overflowing_save_keeps_the_existing_target(tmp_path, dtype, factor):
    target = tmp_path / "kept.iq.tar"
    target.write_bytes(b"before")

    with pytest.raises(ValueError, match=_overflow_message(factor)):
        RsWaveform.save(_tiny(dtype, factor, 1), target)

    assert target.read_bytes() == b"before"
    assert [p.name for p in tmp_path.iterdir()] == ["kept.iq.tar"]


def test_write_many_moves_no_file_of_an_overflowing_item(tmp_path):
    good = _loaded(_archive(0.5, seed=4))
    targets = [tmp_path / "good.iq.tar", tmp_path / "bad.iq.tar"]
    targets[1].write_bytes(b"before")

    with pytest.raises(RsWaveform.WriteManyError) as raised:
        RsWaveform.write_many(
            [(targets[0], good), (targets[1], _tiny(np.complex64, 1e-39, 2))]
        )

    ((index, target, error),) = raised.value.errors
    assert (index, target) == (1, targets[1])
    assert isinstance(error, ValueError)
    assert re.match(_overflow_message(1e-39), str(error))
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


@pytest.mark.parametrize("scale", [1e-39, 1e-300])
def test_a_legacy_save_with_a_tiny_scale_writes_the_samples_unchanged(tmp_path, scale):
    source = _source(tmp_path, "s", 0.5, seed=5)
    target = tmp_path / "t.iq.tar"
    loaded = _legacy_samples(source)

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
