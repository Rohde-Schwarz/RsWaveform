"""Seeded synthetic test data for the benchmarks."""

from __future__ import annotations

import numpy as np


def make_iq(samples: int, seed: int = 0) -> np.ndarray:
    """Return reproducible complex64 IQ data within +-0.5 full scale."""
    rng = np.random.default_rng(seed)
    iq = rng.uniform(-0.5, 0.5, size=(samples, 2)).astype(np.float32)
    return (iq[:, 0] + 1j * iq[:, 1]).astype(np.complex64)
