"""The meta of a legacy iq.tar or npz load keeps its key order, repr and pickle bytes.

``tests/data/legacy_load_meta_order.json`` holds the digests that the legacy classes
produced before the typed model dropped the ``clock`` key from the ``meta`` of an
iq.tar or npz load. The legacy ``Load`` keeps that key, at the position it has in the
file, and the legacy ``Save`` writes the same bytes as before. The pickle and the repr
of a ``Meta`` follow the order of its keys, so a changed order is visible to everybody
who stores or compares metadata.
"""

from __future__ import annotations

import hashlib
import io
import json
import pickle
import tarfile
import typing
import warnings
from datetime import datetime
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

import RsWaveform
from RsWaveform import iqtar, npz
from RsWaveform.legacy import ParentStorage, Storage

ROOT = Path(__file__).resolve().parent
PIN_FILE = ROOT / "data" / "legacy_load_meta_order.json"
IQTAR_FILES = (
    "dummy.iq.tar",
    "dummy_huge.iq.tar",
    "dummy_iso_time.iq.tar",
    "dummy_multi_channel.iq.tar",
)
FIXED = datetime(2022, 2, 3, 4, 5, 6, 7)

# The entries of the npz files that the tests write: a clock key at every position,
# no clock key, and a file with several entries.
NPZ_CASES: dict[str, list[dict[str, typing.Any]]] = {
    "clock_first": [{"clock": 1e6, "comment": "a", "samples": 8}],
    "clock_middle": [{"comment": "a", "clock": 2e6, "samples": 8}],
    "clock_last": [{"comment": "a", "samples": 8, "clock": 3e6}],
    "no_clock": [{"comment": "a", "samples": 8}],
    "two_entries": [
        {"clock": 1e6, "comment": "a", "samples": 8},
        {"comment": "b", "samples": 8},
    ],
}


def sha1_of(data: bytes) -> str:
    return hashlib.sha1(data, usedforsecurity=False).hexdigest()


def digest(meta: typing.Any) -> dict[str, typing.Any]:
    """Digest the keys, the repr and the pickle of a legacy ``Meta`` and its items."""
    plain = dict(meta.items())
    return {
        "keys": list(meta),
        "repr": sha1_of(repr(plain).encode()),
        "pickle": sha1_of(pickle.dumps(plain, protocol=4)),
        "object_pickle": sha1_of(pickle.dumps(meta, protocol=4)),
    }


def parent_of(entries: list[dict[str, typing.Any]]) -> ParentStorage:
    parent = ParentStorage()
    parent.storages = []
    for index, meta in enumerate(entries):
        storage = Storage(no_defaults=True)
        rng = np.random.default_rng(index)
        storage.data = (rng.standard_normal(8) + 1j * rng.standard_normal(8)).astype(
            np.complex64
        )
        storage.meta.update(meta)
        parent.storages.append(storage)
    parent._timestamp = FIXED
    return parent


def write_npz(directory: Path, name: str) -> Path:
    path = directory / f"{name}.npz"
    npz.Save().save(str(path), parent_of(NPZ_CASES[name]))
    return path


def stored_meta_digests(path: Path | io.BytesIO) -> list[str]:
    """Return the digest of the JSON text of every ``meta_<n>`` entry of an npz file."""
    with np.load(path) as archive:
        count = int(archive["count"])
        return [sha1_of(str(archive[f"meta_{i}"]).encode()) for i in range(count)]


def resaved_npz(parent: ParentStorage) -> list[str]:
    buffer = io.BytesIO()
    npz.Save().save(buffer, parent)
    buffer.seek(0)
    return stored_meta_digests(buffer)


def resaved_iqtar(parent: ParentStorage) -> dict[str, str]:
    """Return the digest of every member of the archive that the saver writes."""
    buffer = io.BytesIO()
    with mock.patch.object(RsWaveform, "__version__", "0+test"):
        iqtar.Save().save(buffer, parent)
    with tarfile.open(fileobj=io.BytesIO(buffer.getvalue())) as archive:
        members = {}
        for member in archive.getmembers():
            handle = archive.extractfile(member)
            assert handle is not None
            members[member.name] = sha1_of(handle.read())
        return members


def iqtar_case(name: str) -> dict[str, typing.Any]:
    parent = iqtar.Load().load(str(ROOT / "data" / name))
    return {
        "load": [digest(storage.meta) for storage in parent.storages],
        "resave": resaved_iqtar(parent),
    }


def iqtar_meta_case(name: str) -> dict[str, typing.Any]:
    parent = iqtar.Load().load_meta(str(ROOT / "data" / name))
    return digest(parent.storages[0].meta)


def npz_case(path: Path, **options: typing.Any) -> dict[str, typing.Any]:
    parent = npz.Load().load(str(path), **options)
    return {
        "load": [digest(storage.meta) for storage in parent.storages],
        "resave": resaved_npz(parent),
    }


def compute_all(directory: Path) -> dict[str, typing.Any]:
    """Return every digest that the pin file holds, for the installed package."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result: dict[str, typing.Any] = {}
        for name in IQTAR_FILES:
            result[f"iqtar/{name}"] = {
                **iqtar_case(name),
                "load_meta": iqtar_meta_case(name),
            }
        for name in NPZ_CASES:
            path = write_npz(directory, name)
            result[f"npz/{name}"] = {
                **npz_case(path),
                "written": stored_meta_digests(path),
            }
        result["npz/dummy.npz"] = npz_case(
            ROOT / "data" / "dummy.npz", allow_pickle=True
        )
    return result


def pins() -> dict[str, typing.Any]:
    return json.loads(PIN_FILE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def current(tmp_path_factory: pytest.TempPathFactory) -> dict[str, typing.Any]:
    return compute_all(tmp_path_factory.mktemp("legacy_load_meta"))


@pytest.mark.parametrize("name", IQTAR_FILES)
def test_an_iqtar_load_keeps_the_meta_of_every_storage(current, name):
    assert current[f"iqtar/{name}"]["load"] == pins()[f"iqtar/{name}"]["load"]


@pytest.mark.parametrize("name", IQTAR_FILES)
def test_an_iqtar_load_meta_keeps_the_meta(current, name):
    assert current[f"iqtar/{name}"]["load_meta"] == pins()[f"iqtar/{name}"]["load_meta"]


@pytest.mark.parametrize("name", IQTAR_FILES)
def test_a_loaded_iqtar_file_is_saved_with_the_same_bytes(current, name):
    assert current[f"iqtar/{name}"]["resave"] == pins()[f"iqtar/{name}"]["resave"]


@pytest.mark.parametrize("name", IQTAR_FILES)
def test_an_iqtar_load_holds_the_clock_key_in_the_meta_of_every_storage(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parent = iqtar.Load().load(str(ROOT / "data" / name))
    for storage in parent.storages:
        assert "clock" in storage.meta


@pytest.mark.parametrize("name", [*NPZ_CASES, "dummy.npz"])
def test_an_npz_load_keeps_the_meta_of_every_entry(current, name):
    key = f"npz/{name}"
    assert current[key]["load"] == pins()[key]["load"]


@pytest.mark.parametrize("name", [*NPZ_CASES, "dummy.npz"])
def test_a_loaded_npz_file_is_saved_with_the_same_meta_text(current, name):
    key = f"npz/{name}"
    assert current[key]["resave"] == pins()[key]["resave"]


@pytest.mark.parametrize("name", NPZ_CASES)
def test_the_legacy_saver_writes_the_same_meta_text(current, name):
    key = f"npz/{name}"
    assert current[key]["written"] == pins()[key]["written"]


@pytest.mark.parametrize("name", NPZ_CASES)
def test_an_npz_load_has_a_clock_key_only_where_the_file_has_one(tmp_path, name):
    path = write_npz(tmp_path, name)
    parent = npz.Load().load(str(path))
    for storage, entry in zip(parent.storages, NPZ_CASES[name], strict=True):
        assert ("clock" in storage.meta) == ("clock" in entry)
        assert list(storage.meta) == list(entry)
