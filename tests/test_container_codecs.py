"""Tests for the wv container tokenizer and the codec registry."""

from __future__ import annotations

import io
import re
import warnings

import numpy as np
import pytest

import RsWaveform
from RsWaveform import codecs
from RsWaveform.errors import (
    CodecError,
    CodecNotFoundError,
    WvParseError,
    WvSpecWarning,
)
from RsWaveform.wv import _container
from RsWaveform.wv._container import parse

from ._wvhelp import make_wv_from_codes

CODES = np.arange(8, dtype="<i2").reshape(-1, 2)


def test_tokenizer_yields_tags_in_order_and_skips_payload():
    tags = parse(make_wv_from_codes(CODES))
    assert [t.name for t in tags] == [
        "TYPE", "COPYRIGHT", "LEVEL OFFS", "CLOCK", "SAMPLES", "WAVEFORM"]  # fmt: skip
    assert tags[0].value == b"SMU-WV,0"
    assert tags[-1].binary and tags[-1].end - tags[-1].start == 16


def test_payload_may_contain_braces_and_tag_lookalikes():
    codes = np.frombuffer(b"{WAVEFORM-9:#}{TYPE:x}" + b"\0\0", dtype="<i2")
    wv = make_wv_from_codes(codes.reshape(-1, 2))
    tags = parse(wv)
    assert [t.name for t in tags] == [
        "TYPE", "COPYRIGHT", "LEVEL OFFS", "CLOCK", "SAMPLES", "WAVEFORM"]  # fmt: skip
    assert tags[-1].end - tags[-1].start == codes.nbytes


def test_comment_with_punctuation_is_not_truncated():
    wv = b"{TYPE: SMU-WV,0}{COMMENT: a, b; c-d (e)}{WAVEFORM-1:#}"
    meta = RsWaveform.wv.Load()._tags_from(parse(wv), wv)
    assert meta["comment"] == b"a, b; c-d (e)"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: b[:-1],  # missing closing brace
        lambda b: b[:-20],  # truncated payload
        lambda b: b.replace(b"WAVEFORM-17", b"WAVEFORM-9999"),
        lambda b: b.replace(b"{WAVEFORM-17: #", b"{WAVEFORM-17: x"),
        lambda b: b"{TYPE",
    ],
)
def test_damaged_files_raise_parse_error(mutate):
    wv = mutate(make_wv_from_codes(CODES))
    with pytest.raises(WvParseError):
        RsWaveform.legacy.RsWaveform().frombytes(wv)


def test_missing_waveform_tag_is_a_parse_error_and_value_error():
    with pytest.raises(WvParseError, match="waveform tag") as info:
        RsWaveform.legacy.RsWaveform().frombytes(b"{TYPE: SMU-WV,0}")
    assert isinstance(info.value, ValueError)


def test_unknown_tags_are_preserved_raw():
    wv = make_wv_from_codes(CODES).replace(b"{CLOCK", b"{OWNER: R&S}{CLOCK")
    wf = RsWaveform.legacy.RsWaveform()
    wf.frombytes(wv)
    assert ("OWNER", b"R&S") in wf.meta[0]["unknown_tags"]


def test_missing_mandatory_tag_warns_and_strict_raises():
    wv = make_wv_from_codes(CODES).replace(b"{CLOCK: 1000000.0}", b"")
    with pytest.warns(WvSpecWarning, match="CLOCK"):
        RsWaveform.legacy.RsWaveform().frombytes(wv)
    with pytest.raises(WvParseError):
        RsWaveform.legacy.RsWaveform().load(io.BytesIO(wv), strict=True)


def test_clean_file_loads_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", DeprecationWarning)  # the old root name
        RsWaveform.legacy.RsWaveform().frombytes(make_wv_from_codes(CODES))


def test_empty_file_is_a_parse_error(tmp_path):
    path = tmp_path / "empty.wv"
    path.write_bytes(b"")
    with pytest.raises(WvParseError):
        RsWaveform.legacy.RsWaveform(file=str(path))


class _Rot:
    tags = ("WWAVEFORM",)
    api_version = 1

    def decode(self, payload, tags):
        return bytes(payload)[::-1]

    def encode(self, payload, meta):
        return bytes(payload)[::-1]


@pytest.fixture
def rot_codec():
    codecs.register_codec(_Rot())
    yield
    codecs.unregister_codec("WWAVEFORM")


def test_encrypted_tag_without_codec_names_the_missing_entry_point(monkeypatch):
    monkeypatch.setattr(codecs, "_discover", lambda: {})
    wv = make_wv_from_codes(CODES).replace(b"WAVEFORM", b"WWAVEFORM")
    with pytest.raises(CodecNotFoundError) as info:
        RsWaveform.legacy.RsWaveform().frombytes(wv)
    message = str(info.value)
    assert "no payload codec is installed for tag 'WWAVEFORM'" in message
    assert codecs.ENTRY_POINT_GROUP in message


def test_saving_encryption_flag_without_codec_raises_and_writes_nothing(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(codecs, "_discover", lambda: {})
    wf = RsWaveform.legacy.RsWaveform()
    wf.data[0] = np.zeros(2, dtype=np.complex64)
    wf.meta[0]["clock"] = 1e6
    wf.meta[0]["encryption_flag"] = True
    path = tmp_path / "encrypted.wv"
    with pytest.raises(CodecNotFoundError, match="WWAVEFORM"):
        wf.save(str(path))
    assert not path.exists()


def test_registered_codec_is_used_for_load_and_save(rot_codec):
    wv = make_wv_from_codes(CODES).replace(b"WAVEFORM-17", b"WWAVEFORM-17")
    raw = bytes(CODES.astype("<i2").tobytes())[::-1]
    wv = wv.replace(CODES.tobytes(), raw)
    wf = RsWaveform.legacy.RsWaveform()
    wf.frombytes(wv)
    expected = (CODES[:, 0] + 1j * CODES[:, 1]) / 32767
    np.testing.assert_allclose(wf.data[0], expected, atol=1e-6)
    wf.meta[0]["encryption_flag"] = True
    saved = wf.tobytes()
    match = re.search(rb"\{WWAVEFORM-(\d+):#", saved)
    assert match, "no WWAVEFORM tag written"
    payload = saved[match.end() : match.end() + int(match.group(1)) - 1]
    assert payload == raw  # the codec reversed the plain int16 codes
    assert payload != CODES.tobytes()
    again = RsWaveform.legacy.RsWaveform()
    again.frombytes(saved)
    np.testing.assert_allclose(again.data[0], expected, atol=1e-6)


def test_register_validates_and_rejects_duplicates(rot_codec):
    with pytest.raises(CodecError):
        codecs.register_codec(_Rot())
    codecs.register_codec(_Rot(), replace=True)

    class Bad:
        tags = ("X",)
        api_version = 99

    with pytest.raises(CodecError):
        codecs.register_codec(Bad())


def test_builtin_plain_codec_and_tag_listing():
    assert "WAVEFORM" in codecs.available_tags()
    assert codecs.get_codec("waveform").decode(b"ab", {}) == b"ab"


def test_tag_names_may_contain_slashes_and_other_punctuation():
    """Real instrument files write tags such as FW/SW VERSION."""
    data = b"{TYPE:SMU-WV,0}{FW/SW VERSION:5.50.072 beta}{WAVEFORM-5:#\x01\x00\x02\x00}"
    names = [tag.name for tag in _container.iter_tags(data)]
    assert "FW/SW VERSION" in names


def test_chunked_load_of_encrypted_file_raises_the_shared_encryption_error():
    from RsWaveform import wv
    from RsWaveform.errors import EncryptionNotSupportedError

    content = make_wv_from_codes(CODES).replace(b"WAVEFORM-17", b"WWAVEFORM-17")
    with pytest.raises(EncryptionNotSupportedError, match="encrypted"):
        wv.Load().load_in_chunks(io.BytesIO(content), 2, 0)


def test_byte_count_with_thousands_of_digits_is_a_parse_error():
    wv = b"{TYPE: SMU-WV,0}{WAVEFORM-" + b"9" * 5000 + b":#\x00\x00}"
    with pytest.raises(WvParseError):
        parse(wv)


def test_long_blank_run_before_hash_is_skipped():
    wv = b"{WAVEFORM-3:" + b" " * 100_000 + b"#ab}"
    tags = parse(wv)
    assert tags[-1].name == "WAVEFORM"
    assert tags[-1].end - tags[-1].start == 2


def test_blank_gaps_between_tags_are_not_stray_bytes():
    unparsed: list = []
    list(
        _container.iter_tags(
            b" \t{TYPE:x}\r\n\x00 {WAVEFORM-1:#}  \n", unparsed=unparsed
        )
    )
    assert unparsed == []


def test_stray_bytes_are_reported_at_their_offset():
    unparsed: list = []
    list(_container.iter_tags(b"{TYPE:x}junk{WAVEFORM-1:#}", unparsed=unparsed))
    assert unparsed == [8]
    unparsed = []
    list(_container.iter_tags(b"{TYPE:x}{WAVEFORM-1:#}tail", unparsed=unparsed))
    assert unparsed == [len(b"{TYPE:x}{WAVEFORM-1:#}")]


class _Broken(_Rot):
    def decode(self, payload, tags):
        raise RuntimeError("wrong key")


def test_codec_decode_failure_is_a_parse_error():
    codecs.register_codec(_Broken())
    try:
        wv = make_wv_from_codes(CODES).replace(b"WAVEFORM-17", b"WWAVEFORM-17")
        with pytest.raises(WvParseError, match="WWAVEFORM.*wrong key"):
            RsWaveform.legacy.RsWaveform().frombytes(wv)
    finally:
        codecs.unregister_codec("WWAVEFORM")


def test_overridden_extract_iq_is_reported_at_debug_level_only(caplog):
    import logging

    from RsWaveform.wv import Load as WvLoad

    class Wrapper(WvLoad):
        @staticmethod
        def _extract_iq(tags, dtype=np.complex64):
            return WvLoad._extract_iq(tags, dtype=dtype)

    wv = make_wv_from_codes(CODES).replace(b"WAVEFORM-17", b"WWAVEFORM-17")
    with caplog.at_level(logging.DEBUG, logger="RsWaveform.wv.load"):
        Wrapper().load(io.BytesIO(wv))
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any(
        "_extract_iq is overridden" in record.getMessage() for record in caplog.records
    )


def test_unsupported_load_dtype_is_rejected():
    wv = make_wv_from_codes(CODES)
    with pytest.raises(ValueError, match="complex64"):
        RsWaveform.wv.Load().load(io.BytesIO(wv), dtype=np.float32)


def test_encrypted_payload_may_have_odd_length():
    class _Pad:
        tags = ("WWAVEFORM",)
        api_version = 1

        def decode(self, payload, tags):
            return bytes(payload)[:-1]

        def encode(self, payload, meta):
            return bytes(payload) + b"\x00"

    codecs.register_codec(_Pad())
    try:
        wf = RsWaveform.legacy.RsWaveform()
        wf.frombytes(make_wv_from_codes(CODES))
        wf.meta[0]["encryption_flag"] = True
        saved = wf.tobytes()
        match = re.search(rb"\{WWAVEFORM-(\d+):#", saved)
        assert match and int(match.group(1)) - 1 == 17
        again = RsWaveform.legacy.RsWaveform()
        again.frombytes(saved)
        np.testing.assert_array_equal(again.data[0], wf.data[0])
    finally:
        codecs.unregister_codec("WWAVEFORM")
