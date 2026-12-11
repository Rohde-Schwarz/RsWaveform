"""Write small reference files that RsWaveform 0.6.0 makes of fixed synthetic input.

The tests in ``tests/test_written_by_060.py`` compare what the current legacy
classes and the current ``RsWaveform.save`` write for the same input with these files.
They are the output of a release that does not contain the typed API, so a change of
a shared codec or of a metadata default cannot hide behind a comparison of the two
current paths.

Run it with an interpreter that has RsWaveform 0.6.0 installed, for example::

    python -m venv .venv060
    .venv060/bin/python -m pip install "RsWaveform==0.6.0"
    .venv060/bin/python tools/make_060_fixtures.py tests/data/from_060

The script uses only the 0.6.0 API (``RsWaveform.RsWaveform``, ``Iqw``, ``IqTar``,
``Storage`` and the ``npz`` and ``wv`` modules), so it refuses to run on another
version. The input of every file is defined in ``CASES`` below; the test module repeats
the same literal values on purpose, so that neither side reads them from the other.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np

import RsWaveform
from RsWaveform import npz
from RsWaveform.storage import Storage

EXPECTED_VERSION = "0.6.0"
DATE = datetime(2024, 5, 6, 7, 8, 9)

# Six samples. The +-0.5 entries are exact rounding ties at the wv full scale of 32767
# (16383.5), and +-1.0 reach full scale.
SAMPLES_A = np.array(
    [0.5 + 0.5j, -0.5 - 0.5j, 0.25 + 0.125j, -0.75 + 0.0j, 1.0 - 1.0j, 0.0 + 0.0j],
    dtype=np.complex64,
)
SAMPLES_B = np.array([0.125 - 0.5j, -0.25 + 0.75j, 0.5 + 0.0j], dtype=np.complex64)
# Twelve exact rounding ties at the wv full scale: every value times 32767 ends in .5,
# and for most of them the neighbors differ between the rounding modes.
TIES = (
    np.array([2.5, -2.5, 3.5, -3.5, 4.5, -4.5]) / 32767
    + 1j * np.array([0.5, -0.5, 1.5, -1.5, 2.5, -2.5]) / 32767
)


def _storage(samples: np.ndarray, clock: float, **meta: object) -> Storage:
    storage = Storage()
    storage.data = samples
    storage.meta.update(clock=clock, **meta)
    return storage


def _waveform(
    wf: RsWaveform.RsWaveform, storages: list[Storage]
) -> RsWaveform.RsWaveform:
    wf.parent_storage.storages = []
    for storage in storages:
        wf.parent_storage.add_storage(storage)
    return wf


def _iqtar_meta() -> dict[str, object]:
    return {
        "name": "fixture",
        "comment": "made by 0.6.0",
        "date": DATE,
        "center_frequency": 1e9,
    }


# name -> (how to build the legacy object, options of save)
CASES: dict[str, tuple[object, dict[str, object]]] = {}


def _case(name: str, build: object, **options: object) -> None:
    CASES[name] = (build, options)


def _wv() -> RsWaveform.RsWaveform:
    meta = {"comment": "made by 0.6.0", "date": DATE}
    return _waveform(RsWaveform.RsWaveform(), [_storage(SAMPLES_A, 1e6, **meta)])


def _wv_ties() -> RsWaveform.RsWaveform:
    meta = {"comment": "made by 0.6.0", "date": DATE}
    return _waveform(RsWaveform.RsWaveform(), [_storage(TIES, 1e6, **meta)])


def _wv_segments() -> RsWaveform.RsWaveform:
    meta = {"comment": "made by 0.6.0", "date": DATE}
    return _waveform(
        RsWaveform.RsWaveform(),
        [_storage(SAMPLES_A, 1e6, **meta), _storage(SAMPLES_B, 2e6, **meta)],
    )


def _iqw() -> RsWaveform.Iqw:
    return _waveform(RsWaveform.Iqw(), [_storage(SAMPLES_A, 1e9)])


def _iqtar() -> RsWaveform.IqTar:
    return _waveform(RsWaveform.IqTar(), [_storage(SAMPLES_A, 1e6, **_iqtar_meta())])


def _iqtar_channels() -> RsWaveform.IqTar:
    other = SAMPLES_A[::-1].copy()
    return _waveform(
        RsWaveform.IqTar(),
        [
            _storage(SAMPLES_A, 1e6, **_iqtar_meta()),
            _storage(other, 1e6, **_iqtar_meta()),
        ],
    )


def _npz() -> RsWaveform.RsWaveform:
    meta = {"comment": "made by 0.6.0", "date": DATE}
    return _waveform(
        RsWaveform.RsWaveform(load=npz.Load, save=npz.Save),
        [_storage(SAMPLES_A, 1e6, **meta)],
    )


def _npz_two() -> RsWaveform.RsWaveform:
    meta = {"comment": "made by 0.6.0", "date": DATE}
    return _waveform(
        RsWaveform.RsWaveform(load=npz.Load, save=npz.Save),
        [_storage(SAMPLES_A, 1e6, **meta), _storage(SAMPLES_B, 2e6, **meta)],
    )


_case("wv_single.wv", _wv)
_case("wv_half_even.wv", _wv, rounding="half_even")
_case("wv_half_up.wv", _wv, rounding="half_up")
_case("wv_gain_half.wv", _wv, gain=0.5)
_case("wv_ties.wv", _wv_ties)
_case("wv_ties_half_even.wv", _wv_ties, rounding="half_even")
_case("wv_ties_half_up.wv", _wv_ties, rounding="half_up")
_case("wv_segments.wv", _wv_segments)
_case("iqw_single.iqw", _iqw)
_case("iqtar_single.iq.tar", _iqtar)
_case("iqtar_scale_half.iq.tar", _iqtar, scale=0.5)
_case("iqtar_two_channels.iq.tar", _iqtar_channels)
_case("npz_single.npz", _npz)
_case("npz_two_entries.npz", _npz_two)


def main() -> int:
    """Write every fixture into the folder named on the command line."""
    if RsWaveform.__version__ != EXPECTED_VERSION:
        print(f"needs RsWaveform {EXPECTED_VERSION}, found {RsWaveform.__version__}")
        return 2
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/data/from_060")
    target.mkdir(parents=True, exist_ok=True)
    for name, (build, options) in CASES.items():
        wf = build()  # type: ignore[operator]
        wf.save(str(target / name), **options)
        print("wrote", target / name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
