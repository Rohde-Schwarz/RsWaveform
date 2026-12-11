"""Static check: the Waveform fields reject wrong value types.

``tox -e types`` runs ty over this file. Each ``ty: ignore`` comment must suppress an
error. If a declared type becomes looser, the comment is unused, ty reports it, and the
check fails. The wrong constructions sit under ``TYPE_CHECKING``, which ty treats as
true and pytest does not execute, so the module imports at runtime.

The clock is declared as ``float | np.floating | np.integer``. ty accepts a Python
``bool`` there because ``bool`` is an ``int``; the runtime check rejects it.
"""

import typing
from decimal import Decimal

import numpy as np

from RsWaveform.legacy.meta.defaults import DefaultClock
from RsWaveform.model.meta_types import WaveformMeta
from RsWaveform.model.waveform import Waveform

samples = np.zeros(4, dtype=np.complex64)

# Declared types that accept these values.
ok: Waveform = Waveform(samples, 1e9)
ok_int_clock: Waveform = Waveform(samples, 1)
ok_int64_clock: Waveform = Waveform(samples, np.int64(1_000_000))
ok_float32_clock: Waveform = Waveform(samples, np.float32(2e6))
ok_float64_clock: Waveform = Waveform(samples, np.float64(1e6))
ok_default_clock: Waveform = Waveform(samples, DefaultClock(1e9))
ok_meta: Waveform = Waveform(samples, 1e9, {"comment": "x"})
iq_view: np.ndarray = ok.iq
clock_view: float | np.floating[typing.Any] | np.integer[typing.Any] = ok.clock
meta_view: WaveformMeta = ok.meta
ok.meta = {"copyright": "x"}
ok.iq = np.zeros(2, dtype=np.complex128)

if typing.TYPE_CHECKING:
    wrong_clock = Waveform(samples, "fast")  # ty: ignore[invalid-argument-type]
    wrong_clock_decimal = Waveform(samples, Decimal("1e9"))  # ty: ignore[invalid-argument-type]
    wrong_iq = Waveform([1 + 0j], 1e9)  # ty: ignore[invalid-argument-type]
    wrong_meta = Waveform(samples, 1e9, [])  # ty: ignore[invalid-argument-type]
    wrong_iq_assignment = ok.iq = [1 + 0j]  # ty: ignore[invalid-assignment]
    wrong_clock_assignment = ok.clock = "fast"  # ty: ignore[invalid-assignment]
    wrong_attribute = ok.data  # ty: ignore[missing-attribute]
