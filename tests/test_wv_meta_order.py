"""The meta of a legacy wv load keeps the key order, repr and pickle bytes.

``tests/data/wv_meta_order.json`` holds the digests that the classes produced before
they ran on the adapter. The pickle and the repr of a ``Meta`` follow the order of its
keys, so a changed order is visible to everybody who stores or compares metadata.
"""

from __future__ import annotations

import hashlib
import io
import json
import pickle
import typing
import warnings
from pathlib import Path

import numpy as np
import pytest

import RsWaveform
from RsWaveform import codecs, wv
from RsWaveform.legacy import ParentStorage

from ._wvhelp import make_wv_from_codes

ROOT = Path(__file__).resolve().parent
PINS = json.loads((ROOT / "data" / "wv_meta_order.json").read_text(encoding="utf-8"))
CODES = np.arange(40, dtype="<i2").reshape(-1, 2) * 37

# The control list of one reference file is an array, and the repr and the pickle of an
# array differ between numpy versions. Its content is hashed instead.
REFERENCE_FILES = sorted(PINS)


def normalized(meta: typing.Mapping[str, typing.Any]) -> dict[str, typing.Any]:
    """Return ``meta`` in the same order, with arrays replaced by their content hash."""
    result: dict[str, typing.Any] = {}
    for key, value in meta.items():
        if isinstance(value, np.ndarray):
            digest = hashlib.sha1(value.tobytes()).hexdigest()  # noqa: S324
            value = ("ndarray", value.dtype.str, value.shape, digest)
        result[key] = value
    return result


def digest(meta: typing.Mapping[str, typing.Any]) -> dict[str, typing.Any]:
    assert type(meta).__name__ == "Meta"
    plain = normalized(meta)
    return {
        "keys": list(meta),
        "repr": hashlib.sha1(repr(plain).encode()).hexdigest(),  # noqa: S324
        "pickle": hashlib.sha1(pickle.dumps(plain, protocol=4)).hexdigest(),  # noqa: S324
    }


@pytest.fixture(autouse=True)
def quiet_loads():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def path_of(name: str) -> Path:
    return ROOT / name


@pytest.mark.parametrize("name", REFERENCE_FILES)
def test_load_keeps_the_meta_of_every_segment(name):
    parent = wv.Load().load(str(path_of(name)))
    assert [digest(s.meta) for s in parent.storages] == PINS[name]["load"]


@pytest.mark.parametrize("name", REFERENCE_FILES)
def test_load_meta_keeps_the_meta(name):
    meta = wv.Load().load_meta(str(path_of(name))).storages[0].meta
    assert digest(meta) == PINS[name]["load_meta"]


@pytest.mark.parametrize("name", [n for n in REFERENCE_FILES if "chunks" in PINS[n]])
def test_load_in_chunks_keeps_the_meta(name):
    meta = wv.Load().load_in_chunks(str(path_of(name)), 5, 2).storages[0].meta
    assert digest(meta) == PINS[name]["chunks"]


@pytest.mark.parametrize("name", REFERENCE_FILES)
def test_a_conversion_to_npz_stores_the_meta_in_the_same_order(name, tmp_path):
    destination = tmp_path / "converted.npz"
    RsWaveform.convert(path_of(name), destination)
    with np.load(destination) as archive:
        stored = [
            hashlib.sha1(str(archive[f"meta_{i}"]).encode()).hexdigest()  # noqa: S324
            for i in range(len(PINS[name]["npz_meta_json"]))
        ]
    assert stored == PINS[name]["npz_meta_json"]


@pytest.mark.parametrize("name", REFERENCE_FILES)
def test_the_meta_of_a_segment_has_no_key_twice_and_loads_in_the_same_order_again(name):
    first = wv.Load().load(str(path_of(name)))
    second = wv.Load().load(str(path_of(name)))
    for left, right in zip(first.storages, second.storages, strict=True):
        assert list(left.meta) == list(right.meta)
        assert len(set(left.meta)) == len(left.meta)


def multi_segment_file() -> bytes:
    raw = np.ascontiguousarray(CODES, dtype="<i2").tobytes()
    header = (
        b"{TYPE: SMU-MWV}{COPYRIGHT: X}{DATE: 2020-01-02;03:04:05}{SAMPLES: 20}"
        b"{CLOCK: 2000000.0}{MWV_SEGMENT_COUNT: 2}{MWV_SEGMENT_LENGTH: 12,8}"
        b"{MWV_SEGMENT_CLOCK: 1000000.0,2000000.0}"
        b"{MWV_SEGMENT_LEVEL_OFFS: -1.0,-2.0,-3.0,-4.0}"
        b"{MWV_SEGMENT0_COMMENT: first}{MWV_SEGMENT1_COMMENT: second}"
    )
    return header + f"{{WAVEFORM-{len(raw) + 1}:#".encode() + raw + b"}"


def test_the_segments_of_one_file_share_the_order_of_their_keys():
    parent = wv.Load().load(io.BytesIO(multi_segment_file()))
    orders = [list(s.meta) for s in parent.storages]
    assert orders[0] == orders[1]
    assert orders[0][:3] == ["type", "copyright", "comment"]


def test_the_comment_of_a_segment_keeps_its_position():
    parent = wv.Load().load(io.BytesIO(multi_segment_file()))
    keys = list(parent.storages[0].meta)
    assert keys.index("comment") == 2
    assert [s.meta["comment"] for s in parent.storages] == ["first", "second"]


def test_the_segments_do_not_share_their_meta_objects():
    parent = wv.Load().load(io.BytesIO(multi_segment_file()))
    first, second = (s.meta for s in parent.storages)
    assert first is not second
    first["comment"] = "changed"
    assert second["comment"] == "second"


class RecordingCodec:
    tags = ("WWAVEFORM",)
    api_version = 1

    def __init__(self) -> None:
        self.received: list[list[str]] = []

    def decode(self, payload, tags):
        return bytes(payload)

    def encode(self, payload, meta):
        self.received.append(list(meta))
        return bytes(payload)


def test_a_payload_codec_receives_the_meta_in_the_order_of_the_load():
    codec = RecordingCodec()
    codecs.register_codec(codec)
    try:
        content = make_wv_from_codes(CODES, 1e6).replace(b"{WAVEFORM-", b"{WWAVEFORM-")
        parent: ParentStorage = wv.Load().load(io.BytesIO(content))
        loaded = list(parent.storages[0].meta)
        assert parent.storages[0].meta["encryption_flag"] is True
        wv.Save().save(io.BytesIO(), parent)
    finally:
        codecs.unregister_codec("WWAVEFORM")
    assert codec.received == [loaded]
