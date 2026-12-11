"""Seeded mutation tests: damaged input raises ValueError or loads, nothing else."""

from __future__ import annotations

import io
import random
import tarfile
import time
import warnings

import numpy as np
import pytest

import RsWaveform
from RsWaveform.errors import WvParseError

from ._wvhelp import make_wv_from_codes
from .test_iqtar_io import make_tar

SEEDS = range(100)
HANG_GUARD_SECONDS = 10.0  # coarse bound; the linear-time test checks growth


def _wv_seed() -> bytes:
    codes = np.arange(64, dtype="<i2").reshape(-1, 2)
    return make_wv_from_codes(codes).replace(
        b"{CLOCK", b"{DATE: 2020-01-01;00:00:00}{MARKER LIST 1: 0:1;4:0}{CLOCK"
    )


def _wv_control_seed() -> bytes:
    """Single-segment seed with a CONTROL LIST WIDTH4 block and its length tag."""
    control = bytes(range(1, 9))
    return _wv_seed().replace(
        b"{CLOCK",
        b"{CONTROL LENGTH: 64}{CONTROL LIST WIDTH4-9:#" + control + b"}{CLOCK",
    )


def _mwv_seed() -> bytes:
    """Two-segment wv file: reaches the MWV_SEGMENT_* branches of the loader."""
    header = (
        b"{TYPE: SMU-MWV}{DATE: 2020-01-01;00:00:00}{CLOCK: 1e6}{SAMPLES: 4}"
        b"{MWV_SEGMENT_COUNT: 2}{MWV_SEGMENT_LENGTH: 2,2}"
        b"{MWV_SEGMENT_CLOCK: 1e6,2e6}{MWV_SEGMENT_LEVEL_OFFS: 0,0,0,0}"
        b"{MWV_SEGMENT0_COMMENT: a}{MWV_SEGMENT1_COMMENT: b}"
    )
    body = np.arange(8, dtype="<i2").tobytes()
    return header + f"{{WAVEFORM-{len(body) + 1}:#".encode() + body + b"}"


WV_SEEDS = [_wv_seed, _mwv_seed, _wv_control_seed]
WV_SEED_IDS = ["single", "multi", "control-list"]


@pytest.mark.parametrize("make_seed", WV_SEEDS, ids=WV_SEED_IDS)
@pytest.mark.parametrize("strict", [False, True])
def test_wv_seeds_load_unmutated(make_seed, strict):
    """A broken seed would make every mutant fail for the wrong reason."""
    wf = RsWaveform.legacy.RsWaveform()
    wf.load(io.BytesIO(make_seed()), strict=strict)


def test_multi_segment_seed_loads_unmutated():
    wf = RsWaveform.legacy.RsWaveform()
    wf.frombytes(_mwv_seed())
    assert [len(s.data) for s in wf.parent_storage.storages] == [2, 2]


def _mutate(data: bytes, rng: random.Random) -> bytes:
    buf = bytearray(data)
    for _ in range(rng.randint(1, 4)):
        kind = rng.randrange(4)
        pos = rng.randrange(len(buf)) if buf else 0
        if kind == 0 and buf:
            buf[pos] = rng.randrange(256)
        elif kind == 1 and buf:
            del buf[pos : pos + rng.randint(1, 8)]
        elif kind == 2:
            buf[pos:pos] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 8)))
        else:
            buf = buf[: rng.randrange(len(buf) + 1)]
    return bytes(buf)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("make_seed", WV_SEEDS, ids=WV_SEED_IDS)
def test_mutated_wv_never_crashes_unexpectedly(seed, make_seed, strict):
    data = _mutate(make_seed(), random.Random(seed))
    started = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            RsWaveform.legacy.RsWaveform().load(io.BytesIO(data), strict=strict)
        except ValueError:
            pass
    assert time.perf_counter() - started < HANG_GUARD_SECONDS


@pytest.mark.parametrize("count", ["99999999999", "30000"])
def test_huge_segment_count_never_exhausts_memory(count):
    data = _mwv_seed().replace(
        b"MWV_SEGMENT_COUNT: 2", f"MWV_SEGMENT_COUNT: {count}".encode()
    )
    with pytest.raises(ValueError):
        RsWaveform.legacy.RsWaveform().frombytes(data)


def _tar_seed() -> bytes:
    wf = RsWaveform.legacy.IqTar()
    wf.data[0] = np.ones(8, dtype=np.complex64)
    wf.meta[0]["clock"] = 1e3
    buf = io.BytesIO()
    wf.save(buf)
    return buf.getvalue()


def _tar_multichannel_seed() -> bytes:
    """Two channels of four samples, stored time-interleaved (the default layout)."""
    raw = np.arange(16, dtype="<f4").tobytes()
    return make_tar(raw, 4, dtype="float32", channels=2, binary="d.f").getvalue()


@pytest.mark.parametrize("legacy", [False, True])
def test_multichannel_iqtar_seed_loads_unmutated(legacy):
    wf = RsWaveform.legacy.IqTar()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wf.load(io.BytesIO(_tar_multichannel_seed()), legacy_block_layout=legacy)
    assert len(wf.data[1]) == 4


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("seed", SEEDS)
def test_mutated_multichannel_iqtar_never_crashes_unexpectedly(seed, legacy):
    data = _mutate(_tar_multichannel_seed(), random.Random(seed))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            RsWaveform.legacy.IqTar().load(io.BytesIO(data), legacy_block_layout=legacy)
        except (ValueError, tarfile.TarError, EOFError):
            pass


@pytest.mark.parametrize("seed", range(150))
def test_mutated_iqtar_never_crashes_unexpectedly(seed):
    data = _mutate(_tar_seed(), random.Random(seed))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            RsWaveform.legacy.IqTar(file=io.BytesIO(data))
        except (ValueError, tarfile.TarError, EOFError):
            pass


def test_huge_announced_payload_raises_truncated_error():
    """The payload size is checked against the file before anything is allocated."""
    wv = b"{TYPE: SMU-WV,0}{WAVEFORM-99999999999999:#}"
    with pytest.raises(WvParseError, match="announces"):
        RsWaveform.legacy.RsWaveform().frombytes(wv)


def _parse_seconds(tag_count: int) -> float:
    wv = b"{TYPE: SMU-WV,0}" + b"{X: 1}" * tag_count + b"{WAVEFORM-5:#\0\0\0\0}"
    best = float("inf")
    for _ in range(3):
        started = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            RsWaveform.legacy.RsWaveform().frombytes(wv)
        best = min(best, time.perf_counter() - started)
    return best


def test_many_tags_parse_in_linear_time():
    """Eight times the tags must cost far less than 64 times the time (quadratic).

    Linear parsing gives a ratio near 8; the threshold of 24 separates it from
    the quadratic ratio of 64 with room for timing noise.
    """
    small = _parse_seconds(25_000)
    large = _parse_seconds(200_000)
    assert large < 24 * small
