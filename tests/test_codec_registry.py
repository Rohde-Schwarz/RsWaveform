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
    # a common mistake for a one-element tuple
    tags = "WWAVEFORM"  # type: ignore[assignment]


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


class _Builtin(_Plain):
    tags = ("WAVEFORM",)


def test_overriding_builtin_tag_requires_replace():
    try:
        with pytest.raises(CodecError, match="WAVEFORM"):
            codecs.register_codec(_Builtin())
        codecs.register_codec(_Builtin(), replace=True)
        assert isinstance(codecs.get_codec("WAVEFORM"), _Builtin)
    finally:
        codecs.unregister_codec("WAVEFORM")


def test_overriding_installed_plugin_tag_requires_replace(fresh_discovery):
    plugin = _Entry("plugin", target=_Plain)
    fresh_discovery.setattr(codecs, "_entry_points", lambda: [plugin])
    try:
        with pytest.raises(CodecError, match="WWAVEFORM"):
            codecs.register_codec(_Plain())
    finally:
        codecs.unregister_codec("WWAVEFORM")


class _Recording(_Entry):
    """Entry point that records which entry points were imported."""

    loaded: list = []

    def load(self):
        _Recording.loaded.append(self.name)
        return super().load()


def test_entry_point_named_after_the_tag_is_loaded_alone(fresh_discovery):
    _Recording.loaded = []
    unrelated = _Recording("unrelated", target=_Plain)
    named = _Recording("WWAVEFORM", target=_Plain)
    fresh_discovery.setattr(codecs, "_entry_points", lambda: [unrelated, named])
    assert isinstance(codecs.get_codec("WWAVEFORM"), _Plain)
    assert _Recording.loaded == ["WWAVEFORM"]


def test_other_entry_points_are_searched_when_the_named_one_does_not_serve_the_tag(
    fresh_discovery,
):
    class _Unrelated(_Plain):
        tags = ("OTHERTAG",)

    named = _Entry("WWAVEFORM", target=_Unrelated)
    provider = _Entry("provider", target=_Plain)
    fresh_discovery.setattr(codecs, "_entry_points", lambda: [named, provider])
    assert isinstance(codecs.get_codec("WWAVEFORM"), _Plain)


def test_two_plugins_claiming_one_tag_warn_and_name_both(fresh_discovery):
    first = _Entry("first", target=_Plain)
    second = _Entry("second", target=_Plain)
    fresh_discovery.setattr(codecs, "_entry_points", lambda: [first, second])
    with pytest.warns(RuntimeWarning, match="'first'.*'second'"):
        codecs.get_codec("WWAVEFORM")


def test_failed_plugin_import_is_named_in_the_lookup_error(fresh_discovery):
    broken = _Entry("broken-plugin", error=ImportError("No module named 'crypto'"))
    fresh_discovery.setattr(codecs, "_entry_points", lambda: [broken])
    with pytest.warns(RuntimeWarning, match="broken-plugin"):
        with pytest.raises(CodecNotFoundError, match="broken-plugin"):
            codecs.get_codec("WWAVEFORM")
    with pytest.raises(CodecNotFoundError, match="No module named 'crypto'"):
        codecs.get_codec("WWAVEFORM")
