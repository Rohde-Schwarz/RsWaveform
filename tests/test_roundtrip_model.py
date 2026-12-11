"""Seeded round trips of the model types through every format that can hold them.

A seed builds the object: the number of parts, their lengths, clocks, samples and
metadata. The object is saved to a stream or a path and loaded again, and the result is
compared with what the format promises:

- npz stores everything: the type, the samples with their dtype, the clocks and all
  metadata, also the metadata of the file of a collection.
- wv stores int16 codes: the samples are within one code of the original, the clocks
  are exact, and the metadata keys that the format has come back.
- iq.tar stores float32 samples and the metadata of the file; channels have no
  metadata of their own.
- iqw stores float32 samples and nothing else: the clock is the default one.

The seeds are fixed, so a failure names the seed that reproduces it.
"""

from __future__ import annotations

import io
import warnings
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from RsWaveform import (
    MultiChannelWaveform,
    MultiSegmentWaveform,
    Waveform,
    load,
    save,
)
from RsWaveform.errors import ClockNotStoredWarning
from RsWaveform.legacy.meta.defaults import DefaultClock

SEEDS = range(6)
ONE_CODE = 1 / 32767  # the step of the int16 codes of a wv file
SUFFIXES = {"wv": ".wv", "iqw": ".iqw", "iqtar": ".iq.tar", "npz": ".npz"}
CLOCKS = (1e3, 12_345.678, 1e6, 30.72e6, 61.44e6, 2.4e9)
WORDS = ("alpha", "beta", "gamma", "delta", "ünï", "a b c")
BASE_DATE = datetime(2021, 6, 7, 8, 9, 10)

Model = Waveform | MultiSegmentWaveform | MultiChannelWaveform


def meta_of(values: dict[str, Any]) -> Any:
    """Return ``values`` as the typed metadata; the keys are checked by the format."""
    return cast("Any", values)


def samples(rng: np.random.Generator, length: int, dtype: Any = np.complex64) -> Any:
    """Return ``length`` seeded samples inside +-0.9, so a wv file does not clip."""
    pairs = rng.uniform(-0.9, 0.9, (length, 2))
    return (pairs[:, 0] + 1j * pairs[:, 1]).astype(dtype)


def date(rng: np.random.Generator, *, micro: bool = False) -> datetime:
    offset = timedelta(
        seconds=int(rng.integers(0, 10**6)),
        microseconds=int(rng.integers(1, 10**6)) if micro else 0,
    )
    return BASE_DATE + offset


def word(rng: np.random.Generator) -> str:
    return str(rng.choice(WORDS))


def level(rng: np.random.Generator) -> float:
    return round(float(rng.uniform(-30, 0)), 3)


def clock(rng: np.random.Generator) -> float:
    return float(rng.choice(CLOCKS))


def length(rng: np.random.Generator) -> int:
    return int(rng.integers(1, 300))


def count(rng: np.random.Generator) -> int:
    return int(rng.integers(2, 5))


def maybe(rng: np.random.Generator, **candidates: Any) -> dict[str, Any]:
    """Return the candidates that a seeded coin flip keeps (at least one)."""
    kept = {k: v for k, v in candidates.items() if rng.random() < 0.6}
    return kept or dict([next(iter(candidates.items()))])


# -- builders: one seeded object of each type for each format --------------------


def wv_part_meta(rng: np.random.Generator) -> dict[str, Any]:
    return maybe(rng, comment=word(rng), rms=level(rng), peak=level(rng))


def wv_waveform(rng: np.random.Generator) -> Waveform:
    meta = {
        **wv_part_meta(rng),
        **maybe(
            rng,
            copyright=word(rng),
            reflevel=level(rng),
            date=date(rng),
            marker={"marker_list_1": [[0, 1], [int(rng.integers(1, 9)), 0]]},
        ),
    }
    return Waveform(samples(rng, length(rng)), clock(rng), meta_of(meta))


def wv_segments(rng: np.random.Generator) -> MultiSegmentWaveform:
    parts = [
        Waveform(samples(rng, length(rng)), clock(rng), meta_of(wv_part_meta(rng)))
        for _ in range(count(rng))
    ]
    file_meta = maybe(rng, copyright=word(rng), reflevel=level(rng), date=date(rng))
    return MultiSegmentWaveform(parts, meta_of(file_meta))


def iqtar_file_meta(rng: np.random.Generator) -> dict[str, Any]:
    return maybe(
        rng,
        comment=word(rng),
        name=word(rng),
        date=date(rng, micro=True),
        center_frequency=float(rng.choice(CLOCKS)),
    )


def iqtar_waveform(rng: np.random.Generator) -> Waveform:
    iq = samples(rng, length(rng))
    return Waveform(iq, clock(rng), meta_of(iqtar_file_meta(rng)))


def iqtar_channels(rng: np.random.Generator) -> MultiChannelWaveform:
    size, rate = length(rng), clock(rng)
    parts = [Waveform(samples(rng, size), rate) for _ in range(count(rng))]
    return MultiChannelWaveform(parts, meta_of(iqtar_file_meta(rng)))


def iqw_waveform(rng: np.random.Generator) -> Waveform:
    return Waveform(samples(rng, length(rng)), DefaultClock(1e9))


def npz_value(rng: np.random.Generator, depth: int = 0) -> Any:
    """Return a seeded metadata value of a kind that an npz file stores."""
    kinds = ["str", "int", "float", "none", "bool", "datetime", "bytes", "tuple"]
    kinds += ["list", "dict", "array", "complex", "np_float32", "np_int16"]
    kind = str(rng.choice(kinds if depth < 2 else kinds[:7]))
    match kind:
        case "str":
            return word(rng)
        case "int":
            return int(rng.integers(-(2**40), 2**40))
        case "float":
            return float(rng.normal())
        case "none":
            return None
        case "bool":
            return bool(rng.integers(0, 2))
        case "datetime":
            return date(rng, micro=True)
        case "bytes":
            return bytes(rng.integers(0, 256, 5, dtype=np.uint8))
        case "tuple":
            return tuple(npz_value(rng, depth + 1) for _ in range(2))
        case "list":
            return [npz_value(rng, depth + 1) for _ in range(2)]
        case "dict":
            return {word(rng): npz_value(rng, depth + 1)}
        case "array":
            return rng.normal(size=(2, 3))
        case "complex":
            return complex(rng.normal(), rng.normal())
        case "np_float32":
            return np.float32(rng.normal())
        case _:
            return np.int16(rng.integers(-100, 100))


def npz_meta(rng: np.random.Generator, size: int = 3) -> dict[str, Any]:
    return {f"key_{index}": npz_value(rng) for index in range(size)}


def npz_waveform(rng: np.random.Generator) -> Waveform:
    dtype = rng.choice([np.complex64, np.complex128])
    return Waveform(
        samples(rng, length(rng), dtype), clock(rng), meta_of(npz_meta(rng))
    )


def npz_parts(rng: np.random.Generator, *, same_shape: bool) -> list[Waveform]:
    size, rate = length(rng), clock(rng)
    return [
        Waveform(
            samples(rng, size if same_shape else length(rng)),
            rate if same_shape else clock(rng),
            meta_of(npz_meta(rng)),
        )
        for _ in range(count(rng))
    ]


def npz_segments(rng: np.random.Generator) -> MultiSegmentWaveform:
    return MultiSegmentWaveform(
        npz_parts(rng, same_shape=False), meta_of(npz_meta(rng, 2))
    )


def npz_channels(rng: np.random.Generator) -> MultiChannelWaveform:
    return MultiChannelWaveform(
        npz_parts(rng, same_shape=True), meta_of(npz_meta(rng, 2))
    )


# -- the checks of each format ---------------------------------------------------


def assert_samples_within(original: Waveform, loaded: Waveform, tolerance: float):
    assert loaded.iq.shape == original.iq.shape
    assert loaded.iq.dtype == np.complex64
    np.testing.assert_allclose(loaded.iq.real, original.iq.real, rtol=0, atol=tolerance)
    np.testing.assert_allclose(loaded.iq.imag, original.iq.imag, rtol=0, atol=tolerance)


def assert_subset(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> None:
    """Every key of ``expected`` is in ``actual`` with an equal value."""
    for key, value in expected.items():
        assert key in actual, f"{key} is missing from {sorted(actual)}"
        assert Waveform(
            np.empty(0, np.complex64), 1.0, meta_of({key: value})
        ) == Waveform(np.empty(0, np.complex64), 1.0, meta_of({key: actual[key]})), key


def check_npz(original: Model, loaded: Model) -> None:
    assert type(loaded) is type(original)
    assert loaded == original
    for part, back in zip(original.parts, loaded.parts, strict=True):
        assert back.iq.dtype == part.iq.dtype
        assert float(back.clock) == float(part.clock)


def check_wv(original: Model, loaded: Model) -> None:
    assert type(loaded) is type(original)
    for part, back in zip(original.parts, loaded.parts, strict=True):
        assert float(back.clock) == float(part.clock)
        assert_samples_within(part, back, ONE_CODE)
        assert_subset(part.meta, back.meta)
    if not isinstance(original, Waveform):
        assert_subset(original.meta, loaded.meta)


def check_iqtar(original: Model, loaded: Model) -> None:
    assert type(loaded) is type(original)
    for part, back in zip(original.parts, loaded.parts, strict=True):
        assert float(back.clock) == float(part.clock)
        assert_samples_within(part, back, 0)
        if not isinstance(original, Waveform):
            assert back.meta == {}  # all metadata of an iq.tar file is the file's
    assert_subset(original.meta, loaded.meta)
    # The clock is the field of each part; it is not a key of any metadata.
    assert "clock" not in loaded.meta
    assert all("clock" not in part.meta for part in loaded.parts)
    assert loaded.meta["samples"] == len(original.parts[0].iq)


def check_iqw(original: Model, loaded: Model) -> None:
    assert isinstance(original, Waveform) and isinstance(loaded, Waveform)
    assert_samples_within(original, loaded, 0)
    assert type(loaded.clock) is DefaultClock and loaded.clock == 1e9
    assert loaded.meta == {}


@dataclass(frozen=True)
class Scenario:
    """A model type that a format holds: how to build it and what to expect back."""

    format: str
    kind: str
    build: Callable[[np.random.Generator], Model]
    check: Callable[[Model, Model], None]

    def __str__(self) -> str:
        return f"{self.kind}-{self.format}"


SCENARIOS = [
    Scenario("wv", "waveform", wv_waveform, check_wv),
    Scenario("wv", "segments", wv_segments, check_wv),
    Scenario("iqw", "waveform", iqw_waveform, check_iqw),
    Scenario("iqtar", "waveform", iqtar_waveform, check_iqtar),
    Scenario("iqtar", "channels", iqtar_channels, check_iqtar),
    Scenario("npz", "waveform", npz_waveform, check_npz),
    Scenario("npz", "segments", npz_segments, check_npz),
    Scenario("npz", "channels", npz_channels, check_npz),
]


def round_trip(scenario: Scenario, original: Model, tmp_path: Path, target: str):
    """Save ``original`` to a stream or a path and load the result."""
    if target == "stream":
        buffer = io.BytesIO()
        save(original, buffer, format=scenario.format)
        buffer.seek(0)
        return load(buffer, format=scenario.format)
    path = tmp_path / f"round{SUFFIXES[scenario.format]}"
    save(original, path)
    return load(path)


@pytest.mark.parametrize("target", ["stream", "path"])
@pytest.mark.parametrize("seed", SEEDS, ids=lambda seed: f"seed{seed}")
@pytest.mark.parametrize("scenario", SCENARIOS, ids=str)
def test_round_trip_gives_back_what_the_format_stores(scenario, seed, target, tmp_path):
    original = scenario.build(np.random.default_rng(seed))

    loaded = round_trip(scenario, original, tmp_path, target)

    scenario.check(original, loaded)


@pytest.mark.parametrize("seed", SEEDS, ids=lambda seed: f"seed{seed}")
@pytest.mark.parametrize("scenario", SCENARIOS, ids=str)
def test_the_object_that_was_saved_is_not_changed(scenario, seed, tmp_path):
    rng = np.random.default_rng(seed)
    original = scenario.build(rng)
    twin = scenario.build(np.random.default_rng(seed))

    round_trip(scenario, original, tmp_path, "stream")

    assert original == twin
    for part, other in zip(original.parts, twin.parts, strict=True):
        np.testing.assert_array_equal(part.iq, other.iq)
        assert part.iq.dtype == other.iq.dtype


# -- npz: layout and file metadata -----------------------------------------------


def npz_members(model: Model) -> dict[str, Any]:
    buffer = io.BytesIO()
    save(model, buffer, format="npz")
    buffer.seek(0)
    with np.load(buffer, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


@pytest.mark.parametrize("seed", SEEDS, ids=lambda seed: f"seed{seed}")
def test_npz_of_a_collection_names_its_layout_and_keeps_the_file_metadata(seed):
    rng = np.random.default_rng(seed)
    segments = npz_segments(rng)
    channels = npz_channels(rng)

    segment_members = npz_members(segments)
    channel_members = npz_members(channels)

    assert str(segment_members["layout"]) == "segments"
    assert str(channel_members["layout"]) == "channels"
    assert int(segment_members["count"]) == len(segments)
    assert int(channel_members["count"]) == len(channels)
    assert "file_meta" in segment_members and "file_meta" in channel_members
    assert isinstance(
        load(_stream(segments, "npz"), format="npz"), MultiSegmentWaveform
    )
    assert isinstance(
        load(_stream(channels, "npz"), format="npz"), MultiChannelWaveform
    )


@pytest.mark.parametrize("seed", SEEDS, ids=lambda seed: f"seed{seed}")
def test_npz_of_a_waveform_has_neither_layout_nor_file_metadata(seed):
    members = npz_members(npz_waveform(np.random.default_rng(seed)))

    assert sorted(members) == ["count", "format", "iq_0", "meta_0"]
    assert int(members["count"]) == 1


@pytest.mark.parametrize("seed", SEEDS, ids=lambda seed: f"seed{seed}")
def test_npz_keeps_a_collection_of_one_part_a_collection(seed):
    rng = np.random.default_rng(seed)
    part = npz_parts(rng, same_shape=True)[0]
    for kind in (MultiSegmentWaveform, MultiChannelWaveform):
        original = kind([part], meta_of(npz_meta(rng, 2)))

        loaded = load(_stream(original, "npz"), format="npz")

        assert type(loaded) is kind
        assert loaded == original


@pytest.mark.parametrize("seed", SEEDS, ids=lambda seed: f"seed{seed}")
def test_an_explicit_type_wins_over_the_layout_of_an_npz_file(seed):
    channels = npz_channels(np.random.default_rng(seed))

    as_segments = load(
        _stream(channels, "npz"), format="npz", as_type=MultiSegmentWaveform
    )

    assert type(as_segments) is MultiSegmentWaveform
    assert as_segments.parts == channels.parts
    assert as_segments.meta == channels.meta


# -- one-part collections in the other formats -----------------------------------


@pytest.mark.parametrize("seed", SEEDS, ids=lambda seed: f"seed{seed}")
def test_one_segment_and_one_channel_load_as_collections_on_request(seed):
    rng = np.random.default_rng(seed)
    segment = wv_segments(rng)
    segment = MultiSegmentWaveform(segment.parts[:1], segment.meta)
    channel = iqtar_channels(rng)
    channel = MultiChannelWaveform(channel.parts[:1], channel.meta)

    wv_loaded = load(_stream(segment, "wv"), format="wv", as_type=MultiSegmentWaveform)
    tar_loaded = load(
        _stream(channel, "iqtar"), format="iqtar", as_type=MultiChannelWaveform
    )

    assert type(wv_loaded) is MultiSegmentWaveform and len(wv_loaded) == 1
    assert type(tar_loaded) is MultiChannelWaveform and len(tar_loaded) == 1
    check_wv(segment, wv_loaded)
    check_iqtar(channel, tar_loaded)


def _stream(model: Model, format: str) -> io.BytesIO:
    buffer = io.BytesIO()
    save(model, buffer, format=format)
    buffer.seek(0)
    return buffer


# -- documented limits -----------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS, ids=lambda seed: f"seed{seed}")
def test_a_float32_clock_comes_back_equal_through_npz_and_iqtar(seed):
    rng = np.random.default_rng(seed)
    rate = np.float32(1e6 + float(rng.uniform(0.01, 0.99)))
    original = Waveform(samples(rng, 12), rate)

    for format in ("npz", "iqtar"):
        loaded = load(_stream(original, format), format=format)

        assert isinstance(loaded, Waveform)
        assert float(loaded.clock) == float(rate)
        assert loaded.clock == original.clock


@pytest.mark.parametrize("seed", SEEDS, ids=lambda seed: f"seed{seed}")
def test_the_full_scale_of_an_iqtar_file_comes_back_with_the_samples(seed):
    rng = np.random.default_rng(seed)
    factor = float(rng.choice([0.25, 0.5, 2.0]))
    original = Waveform(samples(rng, 20), 1e6, meta_of({"full_scale_volts": factor}))

    unity = io.BytesIO()
    save(original, unity, format="iqtar", scale=1)
    unity.seek(0)
    kept = load(_stream(original, "iqtar"), format="iqtar")
    unscaled = load(unity, format="iqtar")

    assert isinstance(kept, Waveform) and isinstance(unscaled, Waveform)
    assert kept.meta["full_scale_volts"] == factor
    np.testing.assert_array_equal(kept.iq, original.iq)
    assert unscaled.meta["full_scale_volts"] == 1.0
    np.testing.assert_array_equal(unscaled.iq, original.iq)


@pytest.mark.parametrize("seed", SEEDS, ids=lambda seed: f"seed{seed}")
def test_an_iqw_file_takes_the_clock_that_the_loader_is_given(seed):
    rng = np.random.default_rng(seed)
    original = iqw_waveform(rng)
    rate = clock(rng)

    loaded = load(_stream(original, "iqw"), format="iqw", clock=rate)

    assert isinstance(loaded, Waveform)
    assert type(loaded.clock) is float and loaded.clock == rate
    np.testing.assert_array_equal(loaded.iq, original.iq)


@pytest.mark.parametrize("format", ["wv", "iqw", "iqtar", "npz"])
def test_an_empty_waveform_round_trips_through_every_format(format):
    original = Waveform(np.empty(0, dtype=np.complex64), 1e9)

    loaded = load(_stream(original, format), format=format)

    assert isinstance(loaded, Waveform)
    assert loaded.iq.shape == (0,) and loaded.iq.dtype == np.complex64
    assert float(loaded.clock) == 1e9


def test_the_members_of_an_npz_file_are_the_documented_ones():
    original = npz_segments(np.random.default_rng(0))
    buffer = io.BytesIO()
    save(original, buffer, format="npz")

    with zipfile.ZipFile(buffer) as archive:
        names = set(archive.namelist())

    expected = {"format.npy", "count.npy", "layout.npy", "file_meta.npy"}
    for index in range(len(original)):
        expected |= {f"iq_{index}.npy", f"meta_{index}.npy"}
    assert names == expected


def test_an_iqw_save_warns_when_the_clock_is_not_stored():
    waveform = Waveform(np.ones(4, dtype=np.complex64), 2e6)

    with pytest.warns(ClockNotStoredWarning):
        save(waveform, io.BytesIO(), format="iqw")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save(Waveform(waveform.iq, DefaultClock(1e9)), io.BytesIO(), format="iqw")


def test_an_npz_file_with_an_unknown_layout_warns_and_loads_without_one():
    original = npz_segments(np.random.default_rng(0))
    buffer = io.BytesIO()
    save(original, buffer, format="npz")
    buffer.seek(0)
    with np.load(buffer, allow_pickle=False) as archive:
        members = {name: archive[name] for name in archive.files}
    members["layout"] = np.array("stripes")
    altered = io.BytesIO()
    np.savez_compressed(altered, **members)
    altered.seek(0)

    with pytest.warns(UserWarning, match="stripes"):
        loaded = load(altered, format="npz")

    assert isinstance(loaded, MultiSegmentWaveform)
    assert len(loaded) == len(original)
