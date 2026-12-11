"""Tests for the in-memory iq.tar reader and writer."""

from __future__ import annotations

import io
import os
import re
import tarfile
import warnings

import numpy as np
import pytest

import RsWaveform
from RsWaveform.errors import IqTarParseError, IqTarSpecWarning
from RsWaveform.legacy.storage import Storage

XML = """<?xml version="1.0" encoding="UTF-8"?>
<RS_IQ_TAR_FileFormat fileFormatVersion="2">
<Name>test</Name>
<Samples>{samples}</Samples>
<Clock unit="Hz">1000</Clock>
<Format>{fmt}</Format>
<DataType>{dtype}</DataType>
<ScalingFactor unit="V">{scaling}</ScalingFactor>
<NumberOfChannels>{channels}</NumberOfChannels>
<DataFilename>{binary}</DataFilename>
</RS_IQ_TAR_FileFormat>
"""


def make_tar(
    raw: bytes,
    samples: int,
    fmt="complex",
    dtype="int16",
    channels=1,
    scaling=1,
    binary="d.complex.1ch.int16",
    xml=None,
) -> io.BytesIO:
    xml = xml or XML.format(**{**locals(), "samples": samples})
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, payload in (
            (binary, raw),
            ("d.xml", xml if isinstance(xml, bytes) else xml.encode()),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    buf.seek(0)
    return buf


def test_int16_data_are_scaled_by_two_to_the_fifteen():
    raw = np.array([16384, -16384, 0, 32767], dtype="<i2").tobytes()
    wf = RsWaveform.legacy.IqTar(file=make_tar(raw, 2))
    np.testing.assert_allclose(wf.data[0], [0.5 - 0.5j, 32767 / 32768 * 1j], atol=1e-7)


def test_scaling_factor_is_applied():
    raw = np.array([1.0, 2.0], dtype="<f4").tobytes()
    wf = RsWaveform.legacy.IqTar(file=make_tar(raw, 1, dtype="float32", scaling=2.5))
    assert wf.data[0][0] == 2.5 + 5j


def test_real_and_polar_formats():
    real = RsWaveform.legacy.IqTar(
        file=make_tar(np.array([1, 2], "<f4").tobytes(), 2, "real", "float32")
    )
    np.testing.assert_array_equal(real.data[0], [1 + 0j, 2 + 0j])
    polar = RsWaveform.legacy.IqTar(
        file=make_tar(np.array([2, np.pi / 2], "<f4").tobytes(), 1, "polar", "float32")
    )
    np.testing.assert_allclose(polar.data[0], [2j], atol=1e-6)


def _tar_of(*members: tuple) -> io.BytesIO:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, payload in members:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    buf.seek(0)
    return buf


def test_duplicate_member_names_are_a_parse_error():
    xml = _xml(binary="d.bin", dtype="int16")
    tar = _tar_of(("d.xml", xml.encode()), ("d.bin", bytes(8)), ("d.bin", bytes(8)))
    with pytest.raises(IqTarParseError, match="d.bin"):
        RsWaveform.legacy.IqTar(file=tar)


def test_multiple_xml_members_are_a_parse_error():
    xml = _xml(binary="d.bin", dtype="int16").encode()
    tar = _tar_of(("a.xml", xml), ("b.xml", xml), ("d.bin", bytes(8)))
    with pytest.raises(IqTarParseError, match="more than one XML"):
        RsWaveform.legacy.IqTar(file=tar)


def test_zero_scaling_factor_is_not_replaced_by_one():
    raw = np.array([1.0, 2.0], "<f4").tobytes()
    tar = make_tar(raw, 1, dtype="float32", scaling=0)
    with pytest.warns(IqTarSpecWarning, match="ScalingFactor"):
        wf = RsWaveform.legacy.IqTar(file=tar)
    np.testing.assert_array_equal(wf.data[0], [0j])


def test_zero_scaling_factor_is_refused_in_strict_mode():
    raw = np.array([1.0, 2.0], "<f4").tobytes()
    tar = make_tar(raw, 1, dtype="float32", scaling=0)
    with pytest.raises(IqTarParseError, match="ScalingFactor"):
        RsWaveform.legacy.IqTar().load(tar, strict=True)


def test_polar_scaling_factor_scales_only_the_magnitude():
    raw = np.array([2, np.pi / 2], "<f4").tobytes()
    wf = RsWaveform.legacy.IqTar(file=make_tar(raw, 1, "polar", "float32", scaling=2.5))
    np.testing.assert_allclose(wf.data[0], [5j], atol=1e-6)


_LAYOUT_TYPES = [("float32", "<f4"), ("int16", "<i2")]
# Channel 0 holds 0.5 and 0.25, channel 1 holds 0.125 and 0.0625 (exact in int16).
_CHANNEL_0 = [0.5, 0.25]
_CHANNEL_1 = [0.125, 0.0625]


def _wire_payload(values, wire: str, dtype: str) -> bytes:
    scale = 32768 if dtype == "int16" else 1
    return (np.array(values, dtype=float) * scale).astype(wire).tobytes()


@pytest.mark.parametrize(("dtype", "wire"), _LAYOUT_TYPES)
def test_multichannel_is_interleaved_by_time_by_default(dtype, wire):
    # time-major: (c0 t0, c1 t0), (c0 t1, c1 t1), each as (I, Q)
    raw = _wire_payload([0.5, 0, 0.125, 0, 0.25, 0, 0.0625, 0], wire, dtype)
    wf = RsWaveform.legacy.IqTar(
        file=make_tar(raw, 2, dtype=dtype, channels=2, binary="d.f")
    )
    np.testing.assert_array_equal(wf.data[0].real, _CHANNEL_0)
    np.testing.assert_array_equal(wf.data[1].real, _CHANNEL_1)


@pytest.mark.parametrize(("dtype", "wire"), _LAYOUT_TYPES)
def test_legacy_block_layout_option(dtype, wire):
    # channel after channel: all of channel 0, then all of channel 1
    raw = _wire_payload([0.5, 0, 0.25, 0, 0.125, 0, 0.0625, 0], wire, dtype)
    tar = make_tar(raw, 2, dtype=dtype, channels=2, binary="d.f")
    wf = RsWaveform.legacy.IqTar()
    wf.load(tar, legacy_block_layout=True)
    np.testing.assert_array_equal(wf.data[0].real, _CHANNEL_0)
    np.testing.assert_array_equal(wf.data[1].real, _CHANNEL_1)


def test_legacy_writer_multichannel_file_warns(reference_iqtar_file_name_multi_channel):
    with pytest.warns(IqTarSpecWarning, match="legacy_block_layout"):
        RsWaveform.legacy.IqTar(file=reference_iqtar_file_name_multi_channel)


def test_writer_roundtrip_multichannel_and_stream(tmp_path):
    rng = np.random.default_rng(1)
    chans = [
        (rng.standard_normal(64) + 1j * rng.standard_normal(64)).astype(np.complex64)
        for _ in range(3)
    ]
    wf = RsWaveform.legacy.IqTar()
    wf.parent_storage.storages = []
    for chan in chans:
        storage = Storage()
        storage.data = chan
        storage.meta["clock"] = 1e6
        wf.parent_storage.add_storage(storage)
    buf = io.BytesIO()
    wf.save(buf)
    buf.seek(0)
    back = RsWaveform.legacy.IqTar(file=buf)
    for original, loaded in zip(chans, back.parent_storage.storages, strict=True):
        np.testing.assert_array_equal(loaded.data, original)
    with tarfile.open(fileobj=io.BytesIO(buf.getvalue())) as tar:
        assert [m.name for m in tar.getmembers()] == [
            "data.complex.3ch.float32",
            "data.xml",
        ]
        payload = _member_bytes(tar, "data.complex.3ch.float32")
    time_interleaved = np.stack(chans, axis=1).reshape(-1)
    assert payload == time_interleaved.astype("<c8").view("<f4").tobytes()


def _member_bytes(tar: tarfile.TarFile, name: str) -> bytes:
    handle = tar.extractfile(name)
    assert handle is not None, f"{name} is not a regular file"
    return handle.read()


def _iqtar_with_channels(chans) -> RsWaveform.legacy.IqTar:
    wf = RsWaveform.legacy.IqTar()
    wf.parent_storage.storages = []
    for chan in chans:
        storage = Storage()
        storage.data = chan
        storage.meta["clock"] = 1e6
        wf.parent_storage.add_storage(storage)
    return wf


def _three_channels():
    rng = np.random.default_rng(2)
    return [
        (rng.standard_normal(16) + 1j * rng.standard_normal(16)).astype(np.complex64)
        for _ in range(3)
    ]


def test_legacy_block_layout_writer_stores_channels_one_after_another():
    chans = _three_channels()
    buf = io.BytesIO()
    _iqtar_with_channels(chans).save(buf, legacy_block_layout=True)
    with tarfile.open(fileobj=io.BytesIO(buf.getvalue())) as tar:
        payload = _member_bytes(tar, "data.complex.3ch.float32")
    assert payload == np.concatenate(chans).astype("<c8").view("<f4").tobytes()
    buf.seek(0)
    back = RsWaveform.legacy.IqTar(
        file=buf, load_options={"legacy_block_layout": True}
    ).parent_storage
    for original, loaded in zip(chans, back.storages, strict=True):
        np.testing.assert_array_equal(loaded.data, original)


def test_comment_with_characters_xml_cannot_hold_is_refused():
    wf = _iqtar_with_channels([np.ones(4, np.complex64)])
    wf.parent_storage.storages[0].meta["comment"] = "bad\x0btext"
    with pytest.raises(ValueError, match="XML"):
        wf.save(io.BytesIO())


def test_none_comment_is_written_as_empty_text():
    wf = _iqtar_with_channels([np.ones(4, np.complex64)])
    wf.parent_storage.storages[0].meta["comment"] = None
    buf = io.BytesIO()
    wf.save(buf)
    buf.seek(0)
    assert RsWaveform.legacy.IqTar(file=buf).meta[0]["comment"] == ""


def test_writer_leaves_no_temporary_files(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HOME", str(home))
    wf = RsWaveform.legacy.IqTar()
    wf.data[0] = np.ones(4, dtype=np.complex64)
    wf.meta[0]["clock"] = 1e3
    target = tmp_path / "out.iq.tar"
    wf.save(str(target))
    assert sorted(os.listdir(tmp_path)) == ["home", "out.iq.tar"]
    assert os.listdir(home) == []


def test_reader_never_extracts_to_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = np.zeros(4, dtype="<i2").tobytes()
    RsWaveform.legacy.IqTar(file=make_tar(raw, 2, binary="../evil.bin"))
    assert os.listdir(tmp_path) == []
    assert not (tmp_path.parent / "evil.bin").exists()


def test_doctype_and_garbage_are_rejected():
    bomb = '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><x>&a;</x>'
    with pytest.raises(IqTarParseError):
        RsWaveform.legacy.IqTar(file=make_tar(b"\0\0\0\0", 1, xml=bomb))
    with pytest.raises(IqTarParseError):
        RsWaveform.legacy.IqTar(file=make_tar(b"\0\0\0\0", 1, xml="<not xml"))


def test_missing_binary_entry_is_a_parse_error():
    xml = XML.format(
        samples=1, fmt="complex", dtype="int16", scaling=1, channels=1,
        binary="nothere.bin",
    )  # fmt: skip
    tar = make_tar(b"\0\0\0\0", 1, binary="other.bin", xml=xml)
    with pytest.raises(IqTarParseError):
        RsWaveform.legacy.IqTar(file=tar)


def test_element_order_deviation_warns_and_strict_raises():
    swapped = XML.replace("<Name>test</Name>\n", "").replace(
        "</RS_IQ_TAR_FileFormat>", "<Name>late</Name>\n</RS_IQ_TAR_FileFormat>"
    )
    xml = swapped.format(
        samples=1, fmt="complex", dtype="int16", scaling=1, channels=1,
        binary="d.complex.1ch.int16",
    )  # fmt: skip
    raw = np.zeros(2, dtype="<i2").tobytes()
    with pytest.warns(IqTarSpecWarning, match="order"):
        RsWaveform.legacy.IqTar(file=make_tar(raw, 1, xml=xml))
    wf = RsWaveform.legacy.IqTar()
    with pytest.raises(IqTarParseError):
        wf.load(make_tar(raw, 1, xml=xml), strict=True)


def test_legacy_writer_element_order_is_accepted_silently():
    legacy = XML.replace(
        "<Name>test</Name>", "<Name>Python iq.tar Writer (iqdata.py)</Name>"
    ).replace(
        "</RS_IQ_TAR_FileFormat>",
        "<DateTime>2023-03-01T10:19:37</DateTime>\n<Comment>old</Comment>\n"
        "</RS_IQ_TAR_FileFormat>",
    )
    xml = legacy.format(
        samples=1, fmt="complex", dtype="int16", scaling=1, channels=1,
        binary="d.complex.1ch.int16",
    )  # fmt: skip
    raw = np.zeros(2, dtype="<i2").tobytes()
    with warnings.catch_warnings():
        warnings.simplefilter("error", IqTarSpecWarning)
        RsWaveform.legacy.IqTar(file=make_tar(raw, 1, xml=xml))
        RsWaveform.legacy.IqTar().load(make_tar(raw, 1, xml=xml), strict=True)


def test_chunks_read_only_the_requested_window(reference_iqtar_file_name_huge):
    wf = RsWaveform.legacy.IqTar(
        file=reference_iqtar_file_name_huge, nr_samples=3, samples_offset=2
    )
    assert len(wf.data[0]) == 3


_ENTITY_DOC = '<x xmlns:q="u">&a;</x>'


def _doctype_variants():
    bomb = '<!DOCTYPE x [<!ENTITY a "aaaa">]>' + _ENTITY_DOC
    doctype_only = "<!DOCTYPE x>" + _ENTITY_DOC.replace("&a;", "")
    late = "<!--" + "a" * 5000 + "-->" + doctype_only
    prolog = '<?xml version="1.0" encoding="{enc}"?>'
    return {
        "utf8": (prolog.format(enc="UTF-8") + bomb).encode("utf-8"),
        "utf16-bom": (prolog.format(enc="UTF-16") + bomb).encode("utf-16"),
        "utf16le-nobom": (prolog.format(enc="UTF-16LE") + bomb).encode("utf-16-le"),
        "utf16be-nobom": (prolog.format(enc="UTF-16BE") + bomb).encode("utf-16-be"),
        "utf16-doctype-only": (prolog.format(enc="UTF-16") + doctype_only).encode(
            "utf-16"
        ),
        "doctype-only": doctype_only.encode(),
        "doctype-after-4096-bytes": late.encode(),
        "lowercase": bomb.replace("DOCTYPE", "doctype").encode(),
        "utf16-late-doctype": (prolog.format(enc="UTF-16") + late).encode("utf-16"),
    }


@pytest.mark.parametrize("variant", sorted(_doctype_variants()))
def test_doctype_and_entity_are_rejected_in_any_encoding(variant):
    xml = _doctype_variants()[variant]
    with pytest.raises(IqTarParseError, match="DOCTYPE|well-formed"):
        RsWaveform.legacy.IqTar(file=make_tar(b"\0\0\0\0", 1, xml=xml))


def test_utf16_document_without_doctype_still_loads():
    xml = XML.format(
        samples=1, fmt="complex", dtype="int16", scaling=1, channels=1,
        binary="d.complex.1ch.int16",
    ).replace("UTF-8", "UTF-16").encode("utf-16")  # fmt: skip
    wf = RsWaveform.legacy.IqTar(file=make_tar(bytes(4), 1, xml=xml))
    assert len(wf.data[0]) == 1


def test_scaling_factor_round_trip_is_idempotent():
    raw = np.array([1.0, 2.0, -3.0, 0.5], dtype="<f4").tobytes()
    first = RsWaveform.legacy.IqTar(file=make_tar(raw, 2, dtype="float32", scaling=2.5))
    saved = io.BytesIO()
    first.save(saved)
    saved.seek(0)
    second = RsWaveform.legacy.IqTar(file=saved)
    np.testing.assert_array_equal(second.data[0], first.data[0])
    again = io.BytesIO()
    second.save(again)
    again.seek(0)
    third = RsWaveform.legacy.IqTar(file=again)
    np.testing.assert_array_equal(third.data[0], first.data[0])
    assert third.meta[0]["scalingfactor"] == 1.0


def _xml(**overrides) -> str:
    values = dict(
        samples=2, fmt="complex", dtype="int16", scaling=1, channels=1,
        binary="d.complex.1ch.int16",
    )  # fmt: skip
    values.update(overrides)
    return XML.format(**values)


def _tar_without_xml(raw: bytes) -> io.BytesIO:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        info = tarfile.TarInfo("d.bin")
        info.size = len(raw)
        tar.addfile(info, io.BytesIO(raw))
    buf.seek(0)
    return buf


_BAD_ARCHIVES = {
    "truncated-binary": lambda: make_tar(bytes(6), 2, xml=_xml()),
    "channel-layout-mismatch": lambda: make_tar(bytes(8), 2, xml=_xml(channels=3)),
    "unsupported-datatype": lambda: make_tar(bytes(8), 2, xml=_xml(dtype="int24")),
    "unsupported-format": lambda: make_tar(bytes(8), 2, xml=_xml(fmt="quaternion")),
    "unsupported-scaling-unit": lambda: make_tar(
        bytes(8), 2, xml=_xml().replace('unit="V"', 'unit="A"')
    ),
    "no-xml": lambda: _tar_without_xml(bytes(8)),
    "no-datafilename": lambda: make_tar(
        bytes(8),
        2,
        xml=_xml().replace("<DataFilename>d.complex.1ch.int16</DataFilename>", ""),
    ),
}


@pytest.mark.parametrize("case", sorted(_BAD_ARCHIVES))
def test_crafted_archives_raise_iqtar_parse_error(case):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IqTarSpecWarning)
        with pytest.raises(IqTarParseError):
            RsWaveform.legacy.IqTar(file=_BAD_ARCHIVES[case]())


def _replace_element(xml: str, tag: str, value: str) -> str:
    return re.sub(rf"(<{tag}[^>]*>)[^<]*(</{tag}>)", rf"\g<1>{value}\g<2>", xml)


@pytest.mark.parametrize(
    ("tag", "value"),
    [
        ("Clock", "abc"),
        ("Clock", ""),
        ("Clock", "nan"),
        ("Clock", "inf"),
        ("ScalingFactor", "nan"),
        ("ScalingFactor", "1e"),
        ("Samples", "abc"),
        ("Samples", "-1"),
        ("NumberOfChannels", "0"),
        ("NumberOfChannels", "-2"),
        ("NumberOfChannels", "two"),
    ],
)
def test_malformed_numeric_element_is_a_parse_error(tag, value):
    xml = _replace_element(_xml(), tag, value)
    with pytest.raises(IqTarParseError):
        RsWaveform.legacy.IqTar(file=make_tar(bytes(8), 2, xml=xml))


def test_missing_mandatory_element_warns_and_strict_raises():
    xml = _xml().replace('<Clock unit="Hz">1000</Clock>\n', "")
    with pytest.warns(IqTarSpecWarning, match="Clock"):
        RsWaveform.legacy.IqTar(file=make_tar(bytes(8), 2, xml=xml))
    with pytest.raises(IqTarParseError, match="Clock"):
        RsWaveform.legacy.IqTar().load(make_tar(bytes(8), 2, xml=xml), strict=True)


def test_samples_element_must_match_the_binary_size():
    xml = _xml(samples=3)
    with pytest.warns(IqTarSpecWarning, match="Samples"):
        RsWaveform.legacy.IqTar(file=make_tar(bytes(8), 2, xml=xml))
    with pytest.raises(IqTarParseError, match="Samples"):
        RsWaveform.legacy.IqTar().load(make_tar(bytes(8), 2, xml=xml), strict=True)


def test_unparsable_datetime_warns_and_is_dropped():
    xml = _xml().replace("<Name>", "<DateTime>not a date</DateTime>\n<Name>")
    with pytest.warns(IqTarSpecWarning, match="DateTime"):
        wf = RsWaveform.legacy.IqTar(file=make_tar(bytes(8), 2, xml=xml))
    assert len(wf.data[0]) == 2


def test_unparsable_datetime_is_refused_in_strict_mode():
    xml = _xml().replace("<Samples>", "<DateTime>not a date</DateTime>\n<Samples>")
    with pytest.raises(IqTarParseError, match="DateTime"):
        RsWaveform.legacy.IqTar().load(make_tar(bytes(8), 2, xml=xml), strict=True)


@pytest.mark.parametrize("data_type", ["Int16", " int16 "])
def test_chunked_and_full_load_agree_on_datatype_spelling(data_type):
    raw = np.arange(8, dtype="<i2").tobytes()
    full = RsWaveform.legacy.IqTar(file=make_tar(raw, 4, dtype=data_type))
    chunk = RsWaveform.legacy.IqTar(
        file=make_tar(raw, 4, dtype=data_type), nr_samples=2, samples_offset=1
    )
    np.testing.assert_array_equal(chunk.data[0], full.data[0][1:3])


def test_chunked_read_rejects_unknown_datatype():
    tar = make_tar(bytes(16), 4, dtype="int24")
    with pytest.raises(IqTarParseError, match="int24"):
        RsWaveform.legacy.IqTar(file=tar, nr_samples=2, samples_offset=0)


def test_chunked_read_of_multichannel_file_is_refused():
    xml = _xml(channels=2, binary="d.f", dtype="float32")
    tar = make_tar(bytes(16), 2, xml=xml, binary="d.f")
    with pytest.raises(ValueError, match="single channel"):
        RsWaveform.legacy.IqTar(file=tar, nr_samples=1, samples_offset=0)
