"""Generate the golden .wv files (run once against RsWaveform 0.5.0).

The expected int16 codes are stored next to each file in ``<name>.codes.npy`` as an
(N, 2) int16 array so tests do not depend on any RsWaveform decoder. The script
refuses to run against any build other than 0.5.x unless ``--allow-version`` is
given, and checks the written payload against the codes before it writes a file.

Usage: python tools/make_goldens.py [--allow-version]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

import RsWaveform

try:
    from RsWaveform.legacy import RsWaveform as LegacyRsWaveform
except ModuleNotFoundError as exc:
    if exc.name != "RsWaveform.legacy":
        raise
    # 0.5.x and 0.6.0 keep the class at the package root
    from RsWaveform import RsWaveform as LegacyRsWaveform

OUT = Path(__file__).resolve().parent.parent / "tests" / "goldens"
RELEASE_05 = re.compile(r"0\.5\.\d+")


def check_version(version: str, allow_other: bool) -> None:
    """Exit unless ``version`` is a 0.5.x release or ``allow_other`` is set."""
    if RELEASE_05.fullmatch(version) or allow_other:
        return
    raise SystemExit(
        f"RsWaveform {version} is not a 0.5.x release; the goldens must be "
        "generated with 0.5.0 (pass --allow-version to override)"
    )


def payload_codes(wv_bytes: bytes) -> np.ndarray:
    """Read the int16 (N, 2) codes of the first WAVEFORM block, without a decoder."""
    match = re.search(rb"\{WAVEFORM-(\d+):#", wv_bytes)
    if not match:
        raise ValueError("no WAVEFORM tag in the written file")
    count = int(match.group(1)) - 1
    raw = wv_bytes[match.end() : match.end() + count]
    return np.frombuffer(raw, dtype="<i2").reshape(-1, 2)


def check_payload(name: str, codes: np.ndarray, wv_bytes: bytes) -> None:
    """Raise if the written file does not contain exactly ``codes``."""
    if not np.array_equal(payload_codes(wv_bytes), codes):
        raise RuntimeError(f"{name}: written samples differ from the expected codes")


def _codes(samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(-32767, 32768, size=(samples, 2), dtype=np.int16)


def _write(name: str, codes: np.ndarray, **meta) -> None:
    wf = LegacyRsWaveform()
    data = (codes[:, 0].astype(np.float64) + 1j * codes[:, 1]) / 32768.0
    wf.data[0] = data
    wf.meta[0]["clock"] = meta.get("clock", 1e6)
    for key, value in meta.items():
        wf.meta[0][key] = value
    wv_bytes = wf.tobytes()
    check_payload(name, codes, wv_bytes)
    (OUT / f"{name}.wv").write_bytes(wv_bytes)
    np.save(OUT / f"{name}.codes.npy", codes)


def main(argv: list | None = None) -> None:
    """Write or check the golden files; ``argv`` defaults to the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--allow-version",
        action="store_true",
        help="generate even if the installed RsWaveform is not 0.5.x",
    )
    args = parser.parse_args(argv)
    check_version(RsWaveform.__version__, args.allow_version)
    OUT.mkdir(parents=True, exist_ok=True)
    _write("single", _codes(2048, 1))
    _write("single_odd", _codes(1001, 2), clock=61.44e6)


if __name__ == "__main__":
    main()
