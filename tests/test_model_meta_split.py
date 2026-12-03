"""WvMeta names one wv segment; WvsMeta adds the keys of multi-segment files."""

import os
import typing

from RsWaveform import wv
from RsWaveform.model.meta_mapping import meta_from_legacy, meta_to_legacy
from RsWaveform.model.meta_types import WvMeta, WvsMeta
from tests.model_meta_helpers import LEAKED_DEFAULT_KEYS

MULTI_SEGMENT_KEYS = {"mwv_segment_clock_mode", "mwv_segment_level_mode", "filename"}
DATA_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "data")
MULTI_SEGMENT_FILE = os.path.join(DATA_DIR, "dummy_mwv.wv")


def _names(typed: type) -> set[str]:
    return set(typing.get_type_hints(typed))


def _multi_segment_with_modes(tmp_path) -> str:
    """Return a copy of the multi-segment reference file with non-default modes."""
    with open(MULTI_SEGMENT_FILE, "rb") as file:
        raw = file.read()
    replaced = raw.replace(
        b"{MWV_SEGMENT_CLOCK_MODE:UNCHANGED}", b"{MWV_SEGMENT_CLOCK_MODE:HIGHEST}"
    ).replace(
        b"{MWV_SEGMENT_LEVEL_MODE:UNCHANGED}", b"{MWV_SEGMENT_LEVEL_MODE:HIGHEST}"
    )
    assert replaced.count(b"HIGHEST") == 2
    path = tmp_path / "multi_modes.wv"
    path.write_bytes(replaced)
    return str(path)


def test_wv_meta_names_no_multi_segment_key():
    assert not any(name.startswith("mwv_") for name in _names(WvMeta))


def test_wvs_meta_adds_exactly_the_multi_segment_keys_to_wv_meta():
    assert _names(WvsMeta) - _names(WvMeta) == MULTI_SEGMENT_KEYS


def test_multi_segment_file_maps_its_mode_keys_to_wvs_meta(tmp_path):
    parent = wv.Load().load(_multi_segment_with_modes(tmp_path))
    assert parent.number_of_storages() > 1
    for storage in parent.storages:
        typed = meta_from_legacy(storage.meta, "wvs")
        assert typed["mwv_segment_clock_mode"] == "HIGHEST"
        assert typed["mwv_segment_level_mode"] == "HIGHEST"
        # The leaked iq.tar defaults are not named (see LEAKED_DEFAULT_KEYS).
        assert set(typed) - _names(WvsMeta) <= LEAKED_DEFAULT_KEYS["wvs"]
        assert meta_to_legacy(typed) == storage.meta


def test_wvs_mapping_applies_the_same_level_offs_rule_as_wv(tmp_path):
    parent = wv.Load().load(_multi_segment_with_modes(tmp_path))
    for storage in parent.storages:
        typed = meta_from_legacy(storage.meta, "wvs")
        assert typed == meta_from_legacy(storage.meta, "wv")
        assert "level_offs" not in typed
        assert typed["rms"] == storage.meta["rms"]
        assert typed["peak"] == storage.meta["peak"]


def test_default_multi_segment_file_has_no_multi_segment_keys():
    parent = wv.Load().load(MULTI_SEGMENT_FILE)
    for storage in parent.storages:
        assert not MULTI_SEGMENT_KEYS & set(meta_from_legacy(storage.meta, "wvs"))


def test_meta_to_legacy_accepts_wvs_meta_and_keeps_its_mode_keys():
    typed: WvsMeta = {
        "clock": 1e6,
        "mwv_segment_clock_mode": "HIGHEST",
        "mwv_segment_level_mode": "UNCHANGED",
    }
    legacy = meta_to_legacy(typed)
    assert legacy["mwv_segment_clock_mode"] == "HIGHEST"
    assert legacy["mwv_segment_level_mode"] == "UNCHANGED"
    assert meta_from_legacy(legacy, "wvs") == typed
