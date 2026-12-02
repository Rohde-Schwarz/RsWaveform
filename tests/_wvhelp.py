"""Independent helpers for wv tests (no RsWaveform decoder involved)."""

from __future__ import annotations

import re

import numpy as np


def payload_codes(wv_bytes: bytes) -> np.ndarray:
    """Return the int16 (N, 2) codes of the first {WAVEFORM-n:#...} block."""
    match = re.search(rb"\{WAVEFORM-(\d+):#", wv_bytes)
    assert match, "no WAVEFORM tag"
    count = int(match.group(1)) - 1
    raw = wv_bytes[match.end() : match.end() + count]
    return np.frombuffer(raw, dtype="<i2").reshape(-1, 2)


def make_wv_from_codes(codes: np.ndarray, clock: float = 1e6) -> bytes:
    """Build a minimal spec-conform wv file around int16 codes."""
    codes = np.ascontiguousarray(codes, dtype="<i2")
    header = (
        f"{{TYPE: SMU-WV,0}}{{COPYRIGHT: test}}{{LEVEL OFFS: 0.000000,0.000000}}"
        f"{{CLOCK: {clock}}}{{SAMPLES: {len(codes)}}}"
    ).encode()
    body = codes.tobytes()
    return header + f"{{WAVEFORM-{len(body) + 1}: #".encode() + body + b"}"
