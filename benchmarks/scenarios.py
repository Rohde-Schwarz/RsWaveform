"""Benchmark scenarios: each returns a callable taking no arguments."""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import time
from collections.abc import Callable, Iterator

import numpy as np
from _gen import make_iq

import RsWaveform
from RsWaveform import npz

try:
    from RsWaveform.legacy import IqTar, Iqw, Storage
    from RsWaveform.legacy import RsWaveform as LegacyRsWaveform
except ImportError:  # 0.6.0 and older keep the classes at the package root
    from RsWaveform import IqTar, Iqw
    from RsWaveform import RsWaveform as LegacyRsWaveform
    from RsWaveform.storage import Storage

SIZES = {"1M": 1_000_000}


def _wv_bytes(iq: np.ndarray) -> bytes:
    wf = LegacyRsWaveform()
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


def build(samples: int, work: str) -> dict[str, Callable[[], object]]:
    """Return the scenarios for ``samples`` samples; ``work`` is a scratch folder."""
    iq = make_iq(samples)
    wv = _wv_bytes(iq)

    def wv_load():
        wf = LegacyRsWaveform()
        wf.frombytes(wv)
        return wf

    def wv_save():
        wf = LegacyRsWaveform()
        wf.data[0] = iq
        wf.meta[0]["clock"] = 1e6
        return wf.tobytes()

    def wv_meta():
        wf = LegacyRsWaveform()
        wf.loader.load_meta(io.BytesIO(wv))

    iqw = np.empty(samples * 2, dtype="<f4")
    iqw[0::2], iqw[1::2] = iq.real, iq.imag
    iqw_bytes = iqw.tobytes()

    def iqw_load():
        wf = Iqw()
        wf.load(io.BytesIO(iqw_bytes))
        return wf

    def iqw_save():
        wf = Iqw()
        wf.data[0] = iq
        buf = io.BytesIO()
        wf.save(buf)
        return buf

    def _tar_waveform(channels: int):
        wf = IqTar()
        wf.parent_storage.storages = []
        for channel in range(channels):
            storage = Storage()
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
        return IqTar(file=tar_files[1])

    def iqtar_save():
        _tar_waveform(1).save(os.path.join(work, "out1.iq.tar"))

    def iqtar_load_2ch():
        return IqTar(file=tar_files[2])

    def iqtar_save_2ch():
        _tar_waveform(2).save(os.path.join(work, "out2.iq.tar"))

    npz_bytes = _npz_bytes(iq)

    def npz_load():
        wf = LegacyRsWaveform(load=npz.Load, save=npz.Save)
        wf.load(io.BytesIO(npz_bytes))
        return wf

    def npz_save():
        wf = LegacyRsWaveform(load=npz.Load, save=npz.Save)
        wf.data[0] = iq
        wf.meta[0]["clock"] = 1e6
        buf = io.BytesIO()
        wf.save(buf)
        return buf

    scenarios = {
        "wv_load": wv_load,
        "wv_save": wv_save,
        "wv_meta": wv_meta,
        "iqw_load": iqw_load,
        "iqw_save": iqw_save,
        "iqtar_load": iqtar_load,
        "iqtar_save": iqtar_save,
        "iqtar_load_2ch": iqtar_load_2ch,
        "iqtar_save_2ch": iqtar_save_2ch,
        "npz_load": npz_load,
        "npz_save": npz_save,
    }
    scenarios.update(_model_scenarios(iq, wv, iqw_bytes, npz_bytes, work))
    return scenarios


def _npz_bytes(iq: np.ndarray) -> bytes:
    wf = LegacyRsWaveform(load=npz.Load, save=npz.Save)
    wf.data[0] = iq
    wf.meta[0]["clock"] = 1e6
    return wf.tobytes()


def _model_scenarios(
    iq: np.ndarray, wv: bytes, iqw_bytes: bytes, npz_bytes: bytes, work: str
) -> dict[str, Callable[[], object]]:
    """Return the scenarios of the typed API; empty for a release that lacks it.

    The names start with ``model_``. They have no counterpart in 0.6.0, so a
    comparison with that release skips them.
    """
    if not hasattr(RsWaveform, "Waveform"):
        return {}
    from RsWaveform.legacy.meta.defaults import DefaultClock

    waveform = RsWaveform.Waveform(iq, 1e6)
    # An iqw file stores no clock, so the default clock saves without a warning.
    iqw_waveform = RsWaveform.Waveform(iq, DefaultClock(1e9))
    tar = os.path.join(work, "model.iq.tar")
    waveform.save(tar)

    def load(data: bytes, format: str):
        return lambda: RsWaveform.load(io.BytesIO(data), format=format)

    def save(format: str, model=waveform):
        return lambda: model.save(io.BytesIO(), format=format)

    return {
        "model_wv_load": load(wv, "wv"),
        "model_wv_save": save("wv"),
        "model_iqw_load": load(iqw_bytes, "iqw"),
        "model_iqw_save": save("iqw", iqw_waveform),
        "model_iqtar_load": lambda: RsWaveform.load(tar),
        "model_iqtar_save": lambda: waveform.save(os.path.join(work, "out_m.iq.tar")),
        "model_npz_load": load(npz_bytes, "npz"),
        "model_npz_save": save("npz"),
    }


def timings(fn: Callable[[], object], repeat: int = 3) -> list[float]:
    """Return the duration in seconds of ``repeat`` calls of ``fn``."""
    durations = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        durations.append(time.perf_counter() - t0)
    return durations


def timeit(fn: Callable[[], object], repeat: int = 3) -> float:
    """Return the best duration in seconds of ``repeat`` calls of ``fn``."""
    return min(timings(fn, repeat))
