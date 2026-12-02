"""Round trips for the keys that the audit added to the typed metadata.

The wv saver does not write VECTOR MAX or MARKER MODE, so those keys are checked
after loading, not after a save. The npz round trip covers the default keys that a
``Storage`` holds.
"""

import os

import pytest

from RsWaveform import npz, wv
from RsWaveform.meta.defaults import META_IQTAR_DEFAULTS, META_WV_DEFAULTS
from RsWaveform.model.meta_mapping import meta_from_legacy, meta_to_legacy
from RsWaveform.parent_storage import ParentStorage

DATA_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "data")
SINGLE_SEGMENT_FILE = os.path.join(DATA_DIR, "dummy.wv")


def _wv_with_inserted_tag(tmp_path, tag: bytes) -> str:
    """Return a copy of dummy.wv with ``tag`` inserted after the TYPE tag."""
    with open(SINGLE_SEGMENT_FILE, "rb") as file:
        raw = file.read()
    type_tag = b"{TYPE:SMU-WV}"
    assert raw.startswith(type_tag)
    path = tmp_path / "with_tag.wv"
    path.write_bytes(raw.replace(type_tag, type_tag + tag, 1))
    return str(path)


def _loaded_meta(path: str):
    return wv.Load().load(path).storages[0].meta


def test_vector_max_is_stored_by_the_loader_and_mapped_to_wv_meta(tmp_path):
    meta = _loaded_meta(_wv_with_inserted_tag(tmp_path, b"{VECTOR MAX:1.5}"))
    typed = meta_from_legacy(meta, "wv")
    assert typed["vector_max"] == 1.5
    assert meta_to_legacy(typed) == meta


@pytest.mark.parametrize("index", [1, 2, 3, 4])
def test_marker_mode_is_stored_by_the_loader_and_mapped_to_wv_meta(tmp_path, index):
    key = f"marker_mode_{index}"
    tag = f"{{MARKER MODE {index}:TRIGGERED}}".encode()
    meta = _loaded_meta(_wv_with_inserted_tag(tmp_path, tag))
    assert meta[key] == "TRIGGERED"
    typed = meta_from_legacy(meta, "wv")
    assert key in typed
    assert meta_to_legacy(typed) == meta


def test_default_keys_survive_an_npz_round_trip(tmp_path):
    parent = ParentStorage()
    path = str(tmp_path / "defaults.npz")
    npz.Save().save(path, parent)

    loaded = npz.Load().load(path).storages[0].meta
    default_keys = set(META_WV_DEFAULTS) | set(META_IQTAR_DEFAULTS)
    assert set(loaded.keys()) == default_keys
    for key in default_keys:
        assert loaded[key] == parent.storages[0].meta[key]
    assert meta_to_legacy(meta_from_legacy(loaded, "npz")) == loaded
