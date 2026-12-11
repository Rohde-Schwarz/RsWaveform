"""A ``wv.Load`` subclass that decrypts itself must not trigger a false warning."""

from __future__ import annotations

import logging

import numpy as np
import pytest

import RsWaveform
from RsWaveform import codecs
from RsWaveform.wv.load import Load

from ._wvhelp import make_wv_from_codes

CODES = np.arange(8, dtype="<i2").reshape(-1, 2)


class _Reverse:
    """Test codec: the payload is stored reversed."""

    tags = ("WWAVEFORM",)
    api_version = 1

    def decode(self, payload, tags):
        return bytes(payload)[::-1]

    def encode(self, payload, meta):
        return bytes(payload)[::-1]


class _DecryptingLoad(Load):
    """Third-party style subclass that decrypts inside its own ``_extract_iq``."""

    @staticmethod
    def _extract_iq(tags, dtype=np.complex64):
        tags["waveform"] = _Reverse().decode(tags["waveform"], tags)
        return Load._extract_iq(tags, dtype)


class _PassThroughLoad(Load):
    """Subclass that overrides ``_extract_iq`` but does not decrypt."""

    @staticmethod
    def _extract_iq(tags, dtype=np.complex64):
        return Load._extract_iq(tags, dtype)


@pytest.fixture
def encrypted_file():
    payload = CODES.tobytes()[::-1]
    content = make_wv_from_codes(CODES).replace(b"WAVEFORM-17", b"WWAVEFORM-17")
    return content.replace(CODES.tobytes(), payload)


@pytest.fixture
def reverse_codec():
    codecs.register_codec(_Reverse())
    yield
    codecs.unregister_codec("WWAVEFORM")


def _load(load_cls, content):
    wf = RsWaveform.legacy.RsWaveform(load=load_cls)
    wf.frombytes(content)
    return wf


def test_decrypting_override_loads_correct_data_without_a_warning(
    encrypted_file, reverse_codec, caplog
):
    with caplog.at_level(logging.DEBUG, logger="RsWaveform"):
        wf = _load(_DecryptingLoad, encrypted_file)
    expected = (CODES[:, 0] + 1j * CODES[:, 1]) / 32767
    np.testing.assert_allclose(wf.data[0], expected, atol=1e-6)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_override_is_still_reported_at_debug_level(
    encrypted_file, reverse_codec, caplog
):
    with caplog.at_level(logging.DEBUG, logger="RsWaveform"):
        _load(_DecryptingLoad, encrypted_file)
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert any("_extract_iq is overridden" in m for m in messages)


def test_override_that_does_not_decrypt_keeps_the_payload_undecrypted(
    encrypted_file, reverse_codec
):
    wf = _load(_PassThroughLoad, encrypted_file)
    expected = (CODES[:, 0] + 1j * CODES[:, 1]) / 32767
    assert not np.allclose(wf.data[0], expected, atol=1e-6)
