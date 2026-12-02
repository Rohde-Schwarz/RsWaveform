"""Pin the legacy plugin contract that downstream code depends on.

Downstream plugins written against 0.6 subclass the wv load and save classes,
subclass ``RsWaveform``, and register payload codecs through the
``rswaveform.codecs`` entry-point group. These tests keep that surface working
through later refactors. The plugin classes below are a generic fixture.
"""

from __future__ import annotations

import importlib.metadata
import io
from datetime import datetime

import numpy as np
import pytest

import RsWaveform
from RsWaveform import codecs
from RsWaveform.load_interface import LoadInterface
from RsWaveform.save_interface import SaveInterface
from RsWaveform.storage import Storage
from RsWaveform.wv.load import Load
from RsWaveform.wv.save import Save

from ._wvhelp import make_wv_from_codes

CODES = np.arange(8, dtype="<i2").reshape(-1, 2)
EXPECTED = (CODES[:, 0] + 1j * CODES[:, 1]) / 32767
CLOCK = 1e6
FIXED_DATE = datetime(2026, 1, 1, 12, 0, 0)
FULL_SCALE = 32767


def _mask(payload: bytes) -> bytes:
    """XOR every byte with a fixed key; applying it twice restores the input."""
    return bytes(byte ^ 0x5A for byte in payload)


class ThirdPartyCodec:
    """Payload codec of a downstream plugin: the stored bytes are masked."""

    tags = ("WWAVEFORM",)
    api_version = 1

    def decode(self, payload, tags):
        return _mask(payload)

    def encode(self, payload, meta):
        return _mask(payload)


class ThirdPartyLoad(Load):
    """Load class of a downstream plugin: its ``_extract_iq`` halves the samples."""

    @staticmethod
    def _extract_iq(tags: dict, dtype: type = np.complex64) -> np.ndarray:
        return Load._extract_iq(tags, dtype) * 0.5


class ThirdPartySave(Save):
    """Save class written against 0.6: ``_prepare_data`` has no rounding parameter."""

    @staticmethod
    def _prepare_data(data: Storage, scale: float = FULL_SCALE) -> np.ndarray:  # ty: ignore[incompatible-method-override]
        return Save._prepare_data(data, scale)


class ZeroingSave(Save):
    """Save class whose ``_prepare_data`` output replaces every sample."""

    @staticmethod
    def _prepare_data(
        data: Storage, scale: float = FULL_SCALE, rounding: str = "half_away"
    ) -> np.ndarray:
        return np.zeros(2 * len(data.data), dtype="<i2")


class EncryptingSave(Save):
    """Save class that encrypts its own payload and sets the flag while preparing."""

    @staticmethod
    def _prepare_data(
        data: Storage, scale: float = FULL_SCALE, rounding: str = "half_away"
    ) -> np.ndarray:
        plain = Save._prepare_data(data, scale, rounding).tobytes()
        data.meta["encryption_flag"] = True
        encoded = ThirdPartyCodec().encode(plain, data.meta)
        return np.frombuffer(encoded, dtype="<i2")


class ThirdPartyWaveform(RsWaveform.RsWaveform):
    """Downstream wrapper class that adds nothing to RsWaveform."""


def _encrypted_wv(codes: np.ndarray) -> bytes:
    """Return a wv file whose waveform tag is WWAVEFORM with a masked payload."""
    header = make_wv_from_codes(codes).split(b"{WAVEFORM-", 1)[0]
    masked = _mask(np.ascontiguousarray(codes, dtype="<i2").tobytes())
    return header + f"{{WWAVEFORM-{len(masked) + 1}: #".encode() + masked + b"}"


def _saved_bytes(save_cls) -> bytes:
    wf = RsWaveform.RsWaveform(save=save_cls)
    wf.data[0] = EXPECTED
    wf.meta[0]["clock"] = CLOCK
    wf.meta[0]["date"] = FIXED_DATE
    return wf.tobytes()


@pytest.fixture
def plain_wv_file(tmp_path):
    path = tmp_path / "plain.wv"
    path.write_bytes(make_wv_from_codes(CODES))
    return path


@pytest.fixture
def codec_entry_point(monkeypatch):
    """Expose ThirdPartyCodec as an installed ``rswaveform.codecs`` entry point."""
    entry = importlib.metadata.EntryPoint(
        name="third-party-codec",
        value=f"{__name__}:ThirdPartyCodec",
        group=codecs.ENTRY_POINT_GROUP,
    )
    entries = importlib.metadata.EntryPoints([entry])
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: entries)
    codecs.clear_codec_cache()
    yield entry
    codecs.clear_codec_cache()


# Legacy wv.Load subclass hooks


def test_load_subclass_override_supplies_the_samples():
    wf = RsWaveform.RsWaveform(load=ThirdPartyLoad)
    wf.frombytes(make_wv_from_codes(CODES))
    np.testing.assert_allclose(wf.data[0], 0.5 * EXPECTED, atol=1e-6)


def test_load_subclass_override_receives_the_requested_dtype():
    wf = RsWaveform.RsWaveform(load=ThirdPartyLoad)
    wf.frombytes(make_wv_from_codes(CODES), dtype=np.complex128)
    assert wf.data[0].dtype == np.complex128


# Legacy wv.Save subclass hooks


def test_save_subclass_with_legacy_prepare_signature_matches_stock_bytes():
    assert _saved_bytes(ThirdPartySave) == _saved_bytes(Save)


def test_save_subclass_prepare_output_replaces_the_payload():
    wf = RsWaveform.RsWaveform(save=ZeroingSave)
    wf.data[0] = EXPECTED
    wf.meta[0]["clock"] = CLOCK
    loaded = RsWaveform.RsWaveform()
    loaded.frombytes(wf.tobytes())
    np.testing.assert_array_equal(loaded.data[0], np.zeros_like(EXPECTED))


def test_save_subclass_without_rounding_parameter_rejects_other_rounding():
    wf = RsWaveform.RsWaveform(save=ThirdPartySave)
    wf.data[0] = EXPECTED
    wf.meta[0]["clock"] = CLOCK
    with pytest.raises(TypeError, match="rounding"):
        wf.save(io.BytesIO(), rounding="half_even")


def test_save_subclass_can_mark_its_payload_encrypted_in_prepare_data():
    wf = RsWaveform.RsWaveform(save=EncryptingSave)
    wf.data[0] = EXPECTED
    wf.meta[0]["clock"] = CLOCK
    assert b"{WWAVEFORM-" in wf.tobytes()


def test_save_subclass_encrypted_payload_round_trips_through_the_codec(
    codec_entry_point,
):
    wf = RsWaveform.RsWaveform(save=EncryptingSave)
    wf.data[0] = EXPECTED
    wf.meta[0]["clock"] = CLOCK
    loaded = RsWaveform.RsWaveform()
    loaded.frombytes(wf.tobytes())
    np.testing.assert_allclose(loaded.data[0], EXPECTED, atol=1e-6)


# RsWaveform subclass


def test_rswaveform_subclass_accepts_load_save_and_file_keywords(plain_wv_file):
    wf = ThirdPartyWaveform(
        load=ThirdPartyLoad, save=ThirdPartySave, file=str(plain_wv_file)
    )
    np.testing.assert_allclose(wf.data[0], 0.5 * EXPECTED, atol=1e-6)


def test_rswaveform_subclass_saves_through_its_save_class(tmp_path):
    wf = ThirdPartyWaveform(save=ZeroingSave)
    wf.data[0] = EXPECTED
    wf.meta[0]["clock"] = CLOCK
    path = tmp_path / "saved.wv"
    wf.save(str(path))
    loaded = RsWaveform.RsWaveform(file=str(path))
    np.testing.assert_array_equal(loaded.data[0], np.zeros_like(EXPECTED))


# Codec entry point


def test_codec_entry_point_group_name_is_frozen():
    assert codecs.ENTRY_POINT_GROUP == "rswaveform.codecs"


def test_codec_entry_point_is_discovered(codec_entry_point):
    assert isinstance(codecs.get_codec("WWAVEFORM"), ThirdPartyCodec)


def test_encrypted_file_loads_through_the_entry_point_codec(codec_entry_point):
    wf = RsWaveform.RsWaveform()
    wf.frombytes(_encrypted_wv(CODES))
    np.testing.assert_allclose(wf.data[0], EXPECTED, atol=1e-6)


def test_default_save_encrypts_a_flagged_payload_and_the_file_reloads(
    codec_entry_point,
):
    wf = RsWaveform.RsWaveform()
    wf.data[0] = EXPECTED
    wf.meta[0]["clock"] = CLOCK
    wf.meta[0]["encryption_flag"] = True
    saved = wf.tobytes()
    assert b"{WWAVEFORM-" in saved
    loaded = RsWaveform.RsWaveform()
    loaded.frombytes(saved)
    np.testing.assert_allclose(loaded.data[0], EXPECTED, atol=1e-6)


# Import paths


def test_storage_import_path_is_the_class_of_loaded_storages():
    wf = RsWaveform.RsWaveform()
    assert isinstance(wf.parent_storage.storages[0], Storage)


def test_load_interface_import_path_is_the_base_of_wv_load():
    assert issubclass(Load, LoadInterface)


def test_save_interface_import_path_is_the_base_of_wv_save():
    assert issubclass(Save, SaveInterface)
