"""Round trips and loader checks for the keys the metadata audit added.

The wv saver does not write VECTOR MAX or MARKER MODE, so those keys are checked
after loading, not after a save. The npz round trip covers the default keys that a
``Storage`` holds. The SMW200A and iq.tar tests compare the keys named in
``meta_types`` with what the savers write and the loaders keep.
"""

import io
import os
import tarfile
import typing

import numpy as np
import pytest

from RsWaveform import npz, wv
from RsWaveform.iqtar import Load as IqTarLoad
from RsWaveform.iqtar import Save as IqTarSave
from RsWaveform.legacy.meta.defaults import META_IQTAR_DEFAULTS, META_WV_DEFAULTS
from RsWaveform.legacy.parent_storage import ParentStorage
from RsWaveform.legacy.storage import Storage
from RsWaveform.model.meta_mapping import meta_from_legacy, meta_to_legacy
from RsWaveform.model.meta_types import IqTarMeta, WvsMeta

DATA_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "data")
SINGLE_SEGMENT_FILE = os.path.join(DATA_DIR, "dummy.wv")
MULTI_SEGMENT_FILE = os.path.join(DATA_DIR, "dummy_mwv.wv")

# The iq.tar keys that the saver writes and the loader keeps, as typed names.
IQTAR_STORED_TYPED_KEYS = {
    "name",
    "comment",
    "date",
    "samples",
    "clock",
    "datatype",
    "format",
    "full_scale_volts",
    "center_frequency",
}

OPTIONAL_KEYS_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<RS_IQ_TAR_FileFormat fileFormatVersion="2">
<Name>optional keys</Name>
<Comment>optional</Comment>
<DateTime>2025-01-01T00:00:00</DateTime>
<Samples>2</Samples>
<Clock unit="Hz">1000000</Clock>
<Format>complex</Format>
<DataType>float32</DataType>
<ScalingFactor unit="V">1</ScalingFactor>
<NumberOfChannels>1</NumberOfChannels>
<DataFilename>data.complex.1ch.float32</DataFilename>
<UserData>
<RohdeSchwarz>
<SpectrumAnalyzer>
<CenterFrequency unit="Hz">2000000000</CenterFrequency>
<Ch1_RefLevel unit="dBm">-10</Ch1_RefLevel>
<Ch1_RefLevelOffset unit="dB">0</Ch1_RefLevelOffset>
</SpectrumAnalyzer>
</RohdeSchwarz>
<FirmwareVersion>4.80</FirmwareVersion>
</UserData>
</RS_IQ_TAR_FileFormat>
"""


def _names(typed: type) -> set[str]:
    return set(typing.get_type_hints(typed))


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


def _two_segment_parent() -> ParentStorage:
    parent = ParentStorage()
    parent.storages = []
    for index in range(2):
        storage = Storage()
        storage.data = np.full(4, 0.5, dtype=np.complex64)
        storage.meta["clock"] = 1e6
        storage.meta["comment"] = f"segment {index}"
        storage.meta["filename"] = f"seg{index}.wv"
        parent.storages.append(storage)
    return parent


def _two_channel_parent() -> ParentStorage:
    parent = ParentStorage()
    parent.storages = []
    for _ in range(2):
        storage = Storage()
        storage.data = np.ones(3, dtype=np.complex64)
        storage.meta["clock"] = 1e4
        parent.storages.append(storage)
    return parent


def _write_tar(path, members: dict[str, bytes]) -> None:
    with tarfile.open(str(path), "w") as archive:
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))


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
    assert typed["marker_mode"] == {index: "TRIGGERED"}
    assert key not in typed
    assert meta_to_legacy(typed) == meta


def test_list_tags_are_kept_verbatim_in_unknown_tags(tmp_path):
    meta = _loaded_meta(_wv_with_inserted_tag(tmp_path, b"{BURST LIST 1:0:1;10:0}"))
    assert ("BURST LIST 1", b"0:1;10:0") in meta["unknown_tags"]


def test_filename_is_written_as_mwv_segment_files_and_not_loaded(tmp_path):
    path = tmp_path / "segments.wv"
    wv.Save().save(str(path), _two_segment_parent())
    assert b"{MWV_SEGMENT_FILES:seg0.wv,seg1.wv}" in path.read_bytes()
    assert "filename" in _names(WvsMeta)
    for storage in wv.Load().load(str(path)).storages:
        assert "filename" not in storage.meta


def test_manual_tags_that_wvs_meta_does_not_store_are_dropped_on_load(tmp_path):
    with open(MULTI_SEGMENT_FILE, "rb") as file:
        raw = file.read()
    tags = (
        b"{MWV_SEGMENT_DURATION:1,0.5}"
        b"{MWV_SEGMENT_SETTINGS_FILE:/var/user/Settings.inf_mswv}"
    )
    path = tmp_path / "with_tags.wv"
    path.write_bytes(raw.replace(b"{TYPE:SMU-MWV}", b"{TYPE:SMU-MWV}" + tags, 1))
    parent = wv.Load().load(str(path))
    for storage in parent.storages:
        leaked = [key for key in storage.meta if "duration" in key or "settings" in key]
        assert leaked == []
        names = [name for name, _ in storage.meta.get("unknown_tags", [])]
        assert "MWV_SEGMENT_DURATION" not in names
        assert "MWV_SEGMENT_SETTINGS_FILE" not in names


def test_iqtar_saver_writes_the_named_keys_and_loader_drops_channel_and_file_keys(
    tmp_path,
):
    path = tmp_path / "channels.iq.tar"
    IqTarSave().save(str(path), _two_channel_parent())
    loaded = IqTarLoad().load(str(path))
    assert loaded.number_of_storages() == 2
    assert IQTAR_STORED_TYPED_KEYS <= _names(IqTarMeta)
    for storage in loaded.storages:
        typed = meta_from_legacy(storage.meta, "iqtar")
        assert IQTAR_STORED_TYPED_KEYS <= set(typed)
        assert "numberofchannels" not in storage.meta.keys()
        assert "datafilename" not in storage.meta.keys()


def test_iqtar_drops_optional_ch_keys_and_firmware_version_on_load(tmp_path):
    path = tmp_path / "optional.iq.tar"
    _write_tar(
        path,
        {
            "data.xml": OPTIONAL_KEYS_XML,
            "data.complex.1ch.float32": np.ones(4, dtype="<f4").tobytes(),
        },
    )
    meta = IqTarLoad().load(str(path)).storages[0].meta
    assert meta["center_frequency"] == 2e9
    leaked = [key for key in meta.keys() if "ch1" in key or "firmware" in key]
    assert leaked == []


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
