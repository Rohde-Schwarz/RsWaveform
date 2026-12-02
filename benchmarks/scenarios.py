"""Benchmark scenarios: each returns a callable taking no arguments."""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import time
from typing import Callable, Dict, Iterator

import numpy as np
from _gen import make_iq

import RsWaveform

SIZES = {"1M": 1_000_000}


def _wv_bytes(iq: np.ndarray) -> bytes:
    wf = RsWaveform.RsWaveform()
    wf.data[0] = iq
    wf.meta[0]["clock"] = 1e6
    return wf.tobytes()


@contextlib.contextmanager
def workspace() -> Iterator[str]:
    """Yield a temporary folder that is the working directory while it exists.

    0.5.0 extracts iq.tar members into the current directory, so the scenarios
    run with this folder as the cwd. The previous cwd is restored and the folder
    is removed on exit, also when a scenario fails.
    """
    previous = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="rswf_bench_") as work:
        os.chdir(work)
        try:
            yield work
        finally:
            os.chdir(previous)


def build(samples: int, work: str) -> Dict[str, Callable[[], object]]:
    iq = make_iq(samples)
    wv = _wv_bytes(iq)

    def wv_load():
        wf = RsWaveform.RsWaveform()
        wf.frombytes(wv)
        return wf

    def wv_save():
        wf = RsWaveform.RsWaveform()
        wf.data[0] = iq
        wf.meta[0]["clock"] = 1e6
        return wf.tobytes()

    def wv_meta():
        wf = RsWaveform.RsWaveform()
        wf.loader.load_meta(io.BytesIO(wv))

    iqw = np.empty(samples * 2, dtype="<f4")
    iqw[0::2], iqw[1::2] = iq.real, iq.imag
    iqw_bytes = iqw.tobytes()

    def iqw_load():
        wf = RsWaveform.Iqw()
        wf.load(io.BytesIO(iqw_bytes))
        return wf

    def iqw_save():
        wf = RsWaveform.Iqw()
        wf.data[0] = iq
        buf = io.BytesIO()
        wf.save(buf)
        return buf

    def _tar_waveform(channels: int):
        wf = RsWaveform.IqTar()
        wf.parent_storage.storages = []
        for channel in range(channels):
            storage = RsWaveform.storage.Storage()
            storage.data = iq * (1.0 - 0.1 * channel)
            storage.meta["clock"] = 1e6
            wf.parent_storage.add_storage(storage)
        return wf

    tar_files = {}
    for channels in (1, 2):
        path = os.path.join(work, f"bench{channels}.iq.tar")
        _tar_waveform(channels).save(path)
        tar_files[channels] = path

    def iqtar_load():
        return RsWaveform.IqTar(file=tar_files[1])

    def iqtar_save():
        _tar_waveform(1).save(os.path.join(work, "out1.iq.tar"))

    def iqtar_load_2ch():
        return RsWaveform.IqTar(file=tar_files[2])

    def iqtar_save_2ch():
        _tar_waveform(2).save(os.path.join(work, "out2.iq.tar"))

    return {
        "wv_load": wv_load,
        "wv_save": wv_save,
        "wv_meta": wv_meta,
        "iqw_load": iqw_load,
        "iqw_save": iqw_save,
        "iqtar_load": iqtar_load,
        "iqtar_save": iqtar_save,
        "iqtar_load_2ch": iqtar_load_2ch,
        "iqtar_save_2ch": iqtar_save_2ch,
    }


def timeit(fn: Callable[[], object], repeat: int = 3) -> float:
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best
