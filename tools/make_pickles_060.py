"""Generate the pickle fixtures in ``tests/data/pickles_060`` (run against 0.6.0).

The fixtures are pickles of the legacy classes as RsWaveform 0.6.0 writes them, so
they name the old module paths (``RsWaveform.storage`` and so on). The tests load them
with the current code to check that the moved classes still unpickle. The script
builds every object with ``build_objects``, which uses only the public API of 0.6.0
and later; the tests build the expected objects with the same function.

Run it from a checkout of the 0.6.0 release, for example::

    uv run python tools/make_pickles_060.py

It refuses to run against a build that already has ``RsWaveform.legacy``, because the
pickles would then name the new module paths.
"""

from __future__ import annotations

import importlib.util
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np

import RsWaveform

try:
    # Later releases: the classes live in ``RsWaveform.legacy``, and reading them from
    # their old paths would warn.
    from RsWaveform import legacy as classes
    from RsWaveform.legacy import Meta, ParentStorage, Storage
except ImportError:
    # 0.6.0: the old paths are the only ones.
    from RsWaveform.meta import Meta
    from RsWaveform.parent_storage import ParentStorage
    from RsWaveform.storage import Storage

    classes = RsWaveform

OUT = Path(__file__).resolve().parent.parent / "tests" / "data" / "pickles_060"
TIMESTAMP = datetime(2026, 1, 2, 3, 4, 5)


def _samples(count: int = 16) -> np.ndarray:
    rng = np.random.default_rng(60)
    return rng.standard_normal(count) + 1j * rng.standard_normal(count)


def _storage(*, clock: float | None) -> Storage:
    storage = Storage()
    storage.data = _samples()
    if clock is not None:
        storage.meta["clock"] = clock
        storage.meta["comment"] = "pickle fixture"
    return storage


def _parent_storage() -> ParentStorage:
    parent = ParentStorage(2)
    for index, storage in enumerate(parent.storages):
        storage.data = _samples(8 + index)
        storage.meta["clock"] = 1e6 * (index + 1)
    parent.filename = "fixture.wv"
    parent._timestamp = TIMESTAMP
    return parent


def _waveform(cls: type) -> object:
    waveform = cls()
    waveform.data[0] = _samples()
    waveform.meta[0]["clock"] = 4e6
    waveform.parent_storage._timestamp = TIMESTAMP
    return waveform


def build_objects() -> dict[str, object]:
    """Return the fixture objects by name, built from fixed values."""
    return {
        "storage": _storage(clock=2e6),
        "storage_default_clock": _storage(clock=None),
        "meta": Meta(),
        "meta_no_defaults": Meta(no_defaults=True, clock=3e6, comment="no defaults"),
        "parent_storage": _parent_storage(),
        "rswaveform": _waveform(classes.RsWaveform),
        "iqw": _waveform(classes.Iqw),
        "iqtar": _waveform(classes.IqTar),
    }


def main() -> None:
    """Write the pickles, and one protocol 2 variant."""
    if importlib.util.find_spec("RsWaveform.legacy") is not None:
        raise SystemExit(
            "RsWaveform.legacy exists: run this script against the 0.6.0 release"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    objects = build_objects()
    for name, obj in objects.items():
        (OUT / f"{name}.pkl").write_bytes(pickle.dumps(obj, protocol=5))
    (OUT / "parent_storage_protocol2.pkl").write_bytes(
        pickle.dumps(objects["parent_storage"], protocol=2)
    )


if __name__ == "__main__":
    main()
