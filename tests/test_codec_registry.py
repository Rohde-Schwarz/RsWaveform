"""Payload codec registry: validation, precedence and plugin discovery."""

from __future__ import annotations

import pytest

from RsWaveform import codecs
from RsWaveform.errors import CodecError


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
