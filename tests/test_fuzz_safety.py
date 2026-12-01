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

from ._wvhelp import make_wv_from_codes

SEEDS = range(400)


def _wv_seed() -> bytes:
    codes = np.arange(64, dtype="<i2").reshape(-1, 2)
    return make_wv_from_codes(codes).replace(
        b"{CLOCK", b"{DATE: 2020-01-01;00:00:00}{MARKER LIST 1: 0:1;4:0}{CLOCK"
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


def test_multi_segment_seed_loads_unmutated():
    wf = RsWaveform.RsWaveform()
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
@pytest.mark.parametrize("make_seed", [_wv_seed, _mwv_seed], ids=["single", "multi"])
def test_mutated_wv_never_crashes_unexpectedly(seed, make_seed):
    data = _mutate(make_seed(), random.Random(seed))
    started = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            RsWaveform.RsWaveform().frombytes(data)
        except ValueError:
            pass
    assert time.perf_counter() - started < 2.0


@pytest.mark.parametrize("count", ["99999999999", "30000"])
def test_huge_segment_count_never_exhausts_memory(count):
    data = _mwv_seed().replace(
        b"MWV_SEGMENT_COUNT: 2", f"MWV_SEGMENT_COUNT: {count}".encode()
    )
    with pytest.raises(ValueError):
        RsWaveform.RsWaveform().frombytes(data)


def _tar_seed() -> bytes:
    wf = RsWaveform.IqTar()
    wf.data[0] = np.ones(8, dtype=np.complex64)
    wf.meta[0]["clock"] = 1e3
    buf = io.BytesIO()
    wf.save(buf)
    return buf.getvalue()


@pytest.mark.parametrize("seed", range(150))
def test_mutated_iqtar_never_crashes_unexpectedly(seed):
    data = _mutate(_tar_seed(), random.Random(seed))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            RsWaveform.IqTar(file=io.BytesIO(data))
        except (ValueError, tarfile.TarError, EOFError):
            pass


def test_huge_announced_payload_does_not_allocate():
    wv = b"{TYPE: SMU-WV,0}{WAVEFORM-99999999999999:#}"
    with pytest.raises(ValueError):
        RsWaveform.RsWaveform().frombytes(wv)


def _parse_seconds(tag_count: int) -> float:
    wv = b"{TYPE: SMU-WV,0}" + b"{X: 1}" * tag_count + b"{WAVEFORM-5:#\0\0\0\0}"
    best = float("inf")
    for _ in range(3):
        started = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            RsWaveform.RsWaveform().frombytes(wv)
        best = min(best, time.perf_counter() - started)
    return best


def test_many_tags_parse_in_linear_time():
    """Four times the tags must cost well under 16 times the time (quadratic)."""
    small = _parse_seconds(50_000)
    large = _parse_seconds(200_000)
    assert large < 10 * small
