"""Benchmark scenarios: each returns a callable taking no arguments."""

from __future__ import annotations

import io
import time
from typing import Callable, Dict

import numpy as np
from _gen import make_iq

import RsWaveform

SIZES = {"1M": 1_000_000}


def _wv_bytes(iq: np.ndarray) -> bytes:
    wf = RsWaveform.RsWaveform()
    wf.data[0] = iq
    wf.meta[0]["clock"] = 1e6
    return wf.tobytes()


def build(samples: int) -> Dict[str, Callable[[], object]]:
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

    return {
        "wv_load": wv_load,
        "wv_save": wv_save,
        "wv_meta": wv_meta,
        "iqw_load": iqw_load,
        "iqw_save": iqw_save,
    }


def timeit(fn: Callable[[], object], repeat: int = 3) -> float:
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best
