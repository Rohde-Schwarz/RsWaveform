"""Payload codec registry: validation, precedence and plugin discovery."""

from __future__ import annotations

import pytest

from RsWaveform import codecs
from RsWaveform.errors import CodecError, CodecNotFoundError


class _Plain:
    """Minimal codec that serves the encrypted waveform tag."""

    tags = ("WWAVEFORM",)
    api_version = 1

    def decode(self, payload, tags):
        return bytes(payload)

    def encode(self, payload, meta):
        return bytes(payload)


class _StringTags(_Plain):
    tags = "WWAVEFORM"  # a common mistake for a one-element tuple


def test_plain_string_tags_are_rejected():
    with pytest.raises(CodecError, match="tuple of strings"):
        codecs.register_codec(_StringTags())


class _Entry:
    """Stand-in for an ``importlib.metadata`` entry point."""

    def __init__(self, name, target=None, error=None):
        self.name = name
        self._target = target
        self._error = error

    def load(self):
        if self._error is not None:
            raise self._error
        return self._target


@pytest.fixture
def fresh_discovery(monkeypatch):
    codecs.clear_codec_cache()
    yield monkeypatch
    codecs.clear_codec_cache()


def test_failed_plugin_import_is_named_in_the_lookup_error(fresh_discovery):
    broken = _Entry("broken-plugin", error=ImportError("No module named 'crypto'"))
    fresh_discovery.setattr(codecs, "_entry_points", lambda: [broken])
    with pytest.warns(RuntimeWarning, match="broken-plugin"):
        with pytest.raises(CodecNotFoundError, match="broken-plugin"):
            codecs.get_codec("WWAVEFORM")
    with pytest.raises(CodecNotFoundError, match="No module named 'crypto'"):
        codecs.get_codec("WWAVEFORM")
