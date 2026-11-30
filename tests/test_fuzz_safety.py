"""Seeded mutation tests: damaged input must raise ValueError (or load), nothing else."""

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
def test_mutated_wv_never_crashes_unexpectedly(seed):
    data = _mutate(_wv_seed(), random.Random(seed))
    started = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            RsWaveform.RsWaveform().frombytes(data)
        except ValueError:
            pass
    assert time.perf_counter() - started < 2.0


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


def test_many_tags_parse_in_linear_time():
    wv = b"{TYPE: SMU-WV,0}" + b"{X: 1}" * 200_000 + b"{WAVEFORM-5:#\0\0\0\0}"
    started = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        RsWaveform.RsWaveform().frombytes(wv)
    assert time.perf_counter() - started < 5.0
