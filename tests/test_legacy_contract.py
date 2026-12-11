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
from RsWaveform.legacy.load_interface import LoadInterface
from RsWaveform.legacy.save_interface import SaveInterface
from RsWaveform.legacy.storage import Storage
from RsWaveform.wv.load import Load
from RsWaveform.wv.save import Save

from ._wvhelp import make_wv_from_codes

CODES = np.arange(8, dtype="<i2").reshape(-1, 2)
RAW = CODES.astype("<i2").tobytes()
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


class TagsOnlyLoad(Load):
    """Load class whose ``_extract_iq`` takes the tags only, as 0.6 code may."""

    def _extract_iq(self, tags: dict) -> np.ndarray:  # ty: ignore[incompatible-method-override]
        return Load._extract_iq(tags) * 0.5


class RecordingLoad(Load):
    """Load class that keeps the payload it receives in ``_extract_iq``."""

    seen: bytes = b""

    def _extract_iq(self, tags: dict) -> np.ndarray:  # ty: ignore[incompatible-method-override]
        self.seen = bytes(tags["waveform"])
        return Load._extract_iq(tags)


class ThirdPartySave(Save):
    """Save class written against 0.6: ``_prepare_data`` has no rounding parameter."""

    @staticmethod
    def _prepare_data(data: Storage, scale: float = FULL_SCALE) -> np.ndarray:  # ty: ignore[incompatible-method-override]
        return Save._prepare_data(data, scale)


class KwargsSave(Save):
    """Save class whose ``_prepare_data`` forwards any keyword, including rounding."""

    @staticmethod
    def _prepare_data(  # ty: ignore[incompatible-method-override]
        data: Storage, scale: float = FULL_SCALE, **kwargs
    ) -> np.ndarray:
        return Save._prepare_data(data, scale, **kwargs)


class RoundingSave(Save):
    """Save class whose ``_prepare_data`` names the rounding parameter."""

    @staticmethod
    def _prepare_data(
        data: Storage, scale: float = FULL_SCALE, rounding: str = "half_away"
    ) -> np.ndarray:
        return Save._prepare_data(data, scale, rounding)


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


class ThirdPartyWaveform(RsWaveform.legacy.RsWaveform):
    """Downstream wrapper class that adds nothing to RsWaveform."""


def _encrypted_wv(codes: np.ndarray) -> bytes:
    """Return a wv file whose waveform tag is WWAVEFORM with a masked payload."""
    header = make_wv_from_codes(codes).split(b"{WAVEFORM-", 1)[0]
    masked = _mask(np.ascontiguousarray(codes, dtype="<i2").tobytes())
    return header + f"{{WWAVEFORM-{len(masked) + 1}: #".encode() + masked + b"}"


def _waveform(save_cls=Save) -> RsWaveform.legacy.RsWaveform:
    """Return an RsWaveform holding EXPECTED with a fixed clock and date."""
    wf = RsWaveform.legacy.RsWaveform(save=save_cls)
    wf.data[0] = EXPECTED
    wf.meta[0]["clock"] = CLOCK
    wf.meta[0]["date"] = FIXED_DATE
    return wf


def _saved_bytes(save_cls, **options) -> bytes:
    buffer = io.BytesIO()
    _waveform(save_cls).save(buffer, **options)
    return buffer.getvalue()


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
    wf = RsWaveform.legacy.RsWaveform(load=ThirdPartyLoad)
    wf.frombytes(make_wv_from_codes(CODES))
    np.testing.assert_allclose(wf.data[0], 0.5 * EXPECTED, atol=1e-6)


def test_load_subclass_override_receives_the_requested_dtype():
    wf = RsWaveform.legacy.RsWaveform(load=ThirdPartyLoad)
    wf.frombytes(make_wv_from_codes(CODES), dtype=np.complex128)
    assert wf.data[0].dtype == np.complex128


def test_tags_only_override_is_called_at_the_default_dtype():
    wf = RsWaveform.legacy.RsWaveform(load=TagsOnlyLoad)
    wf.frombytes(make_wv_from_codes(CODES))
    np.testing.assert_allclose(wf.data[0], 0.5 * EXPECTED, atol=1e-6)


def test_tags_only_override_rejects_a_requested_dtype():
    wf = RsWaveform.legacy.RsWaveform(load=TagsOnlyLoad)
    with pytest.raises(TypeError, match="dtype"):
        wf.frombytes(make_wv_from_codes(CODES), dtype=np.complex128)


def test_overridden_load_hook_gets_the_payload_before_decryption(codec_entry_point):
    loader = RecordingLoad()
    loader.load(io.BytesIO(_encrypted_wv(CODES)))
    assert loader.seen == _mask(RAW)
    assert loader.seen != RAW


# Legacy wv.Save subclass hooks


def test_save_subclass_with_legacy_prepare_signature_matches_stock_bytes():
    assert _saved_bytes(ThirdPartySave) == _saved_bytes(Save)


def test_save_subclass_prepare_output_replaces_the_payload():
    wf = _waveform(ZeroingSave)
    loaded = RsWaveform.legacy.RsWaveform()
    loaded.frombytes(wf.tobytes())
    np.testing.assert_array_equal(loaded.data[0], np.zeros_like(EXPECTED))


def test_save_subclass_without_rounding_parameter_rejects_other_rounding():
    with pytest.raises(TypeError, match="rounding"):
        _waveform(ThirdPartySave).save(io.BytesIO(), rounding="half_even")


def test_save_subclass_with_kwargs_accepts_a_non_default_rounding():
    assert _saved_bytes(KwargsSave, rounding="half_even") == _saved_bytes(
        Save, rounding="half_even"
    )


def test_save_subclass_with_explicit_rounding_accepts_a_non_default_rounding():
    assert _saved_bytes(RoundingSave, rounding="half_even") == _saved_bytes(
        Save, rounding="half_even"
    )


def test_save_subclass_can_mark_its_payload_encrypted_in_prepare_data():
    assert b"{WWAVEFORM-" in _waveform(EncryptingSave).tobytes()


def test_overridden_save_hook_skips_the_core_codec(codec_entry_point):
    saved = _waveform(EncryptingSave).tobytes()
    assert _mask(RAW) in saved  # masked exactly once, by the subclass
    assert RAW not in saved  # the core did not encode the payload again
    loaded = RsWaveform.legacy.RsWaveform()
    loaded.frombytes(saved)
    np.testing.assert_allclose(loaded.data[0], EXPECTED, atol=1e-6)


# RsWaveform subclass


def test_rswaveform_subclass_accepts_load_and_file_keywords(plain_wv_file):
    wf = ThirdPartyWaveform(load=ThirdPartyLoad, file=str(plain_wv_file))
    np.testing.assert_allclose(wf.data[0], 0.5 * EXPECTED, atol=1e-6)


def test_rswaveform_subclass_saves_through_its_save_keyword(plain_wv_file, tmp_path):
    wf = ThirdPartyWaveform(
        load=ThirdPartyLoad, save=ThirdPartySave, file=str(plain_wv_file)
    )
    out = tmp_path / "saved.wv"
    wf.save(str(out))
    reloaded = RsWaveform.legacy.RsWaveform(file=str(out))
    np.testing.assert_allclose(reloaded.data[0], wf.data[0], atol=1e-4)


def test_rswaveform_subclass_saves_through_its_save_class(tmp_path):
    wf = ThirdPartyWaveform(save=ZeroingSave)
    wf.data[0] = EXPECTED
    wf.meta[0]["clock"] = CLOCK
    path = tmp_path / "saved.wv"
    wf.save(str(path))
    loaded = RsWaveform.legacy.RsWaveform(file=str(path))
    np.testing.assert_array_equal(loaded.data[0], np.zeros_like(EXPECTED))


# Codec entry point


def test_codec_entry_point_group_name_is_frozen():
    """The entry-point group name is public API; renaming it breaks plugins."""
    assert codecs.ENTRY_POINT_GROUP == "rswaveform.codecs"


def test_codec_entry_point_is_discovered(codec_entry_point):
    assert isinstance(codecs.get_codec("WWAVEFORM"), ThirdPartyCodec)


def test_encrypted_file_loads_through_the_entry_point_codec(codec_entry_point):
    wf = RsWaveform.legacy.RsWaveform()
    wf.frombytes(_encrypted_wv(CODES))
    np.testing.assert_allclose(wf.data[0], EXPECTED, atol=1e-6)


def test_default_save_encrypts_a_flagged_payload_and_the_file_reloads(
    codec_entry_point,
):
    wf = _waveform()
    wf.meta[0]["encryption_flag"] = True
    saved = wf.tobytes()
    assert b"{WWAVEFORM-" in saved
    loaded = RsWaveform.legacy.RsWaveform()
    loaded.frombytes(saved)
    np.testing.assert_allclose(loaded.data[0], EXPECTED, atol=1e-6)


# Import paths


def test_storage_import_path_is_the_class_of_loaded_storages():
    wf = RsWaveform.legacy.RsWaveform()
    assert isinstance(wf.parent_storage.storages[0], Storage)


def test_load_interface_import_path_is_the_base_of_wv_load():
    assert issubclass(Load, LoadInterface)


def test_save_interface_import_path_is_the_base_of_wv_save():
    assert issubclass(Save, SaveInterface)
