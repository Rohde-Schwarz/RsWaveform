"""iq.tar archives from untrusted sources must not exhaust memory."""

from __future__ import annotations

import io
import tarfile

import pytest

import RsWaveform
from RsWaveform.errors import IqTarParseError

from .test_iqtar_io import XML, make_tar

_XML = XML.format(
    samples=1, fmt="complex", dtype="int16", scaling=1, channels=1,
    binary="d.complex.1ch.int16",
)  # fmt: skip


def _tar(members) -> io.BytesIO:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for info, payload in members:
            tar.addfile(info, io.BytesIO(payload) if payload is not None else None)
    buf.seek(0)
    return buf


def _info(name: str, size: int, **fields) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size = size
    for key, value in fields.items():
        setattr(info, key, value)
    return info


def test_member_larger_than_the_archive_is_rejected():
    good = make_tar(bytes(4), 1, xml=_XML).getvalue()
    # Rewrite the data header so that it announces 10 GiB but keep the payload.
    info = _info("d.complex.1ch.int16", 10 * 2**30)
    header = info.tobuf(tarfile.GNU_FORMAT)
    forged = header + good[512:]
    with pytest.raises(IqTarParseError, match="archive"):
        RsWaveform.legacy.IqTar(file=io.BytesIO(forged))


def test_sparse_member_is_rejected():
    sparse_map = b"1\n0\n4\n".ljust(512, b"\0") + b"abcd"
    info = _info("d.complex.1ch.int16", len(sparse_map))
    info.pax_headers = {
        "GNU.sparse.major": "1",
        "GNU.sparse.minor": "0",
        "GNU.sparse.realsize": str(10 * 2**30),
        "GNU.sparse.name": "d.complex.1ch.int16",
    }
    archive = _tar([(info, sparse_map), (_info("d.xml", len(_XML)), _XML.encode())])
    with pytest.raises(IqTarParseError, match="sparse|regular|archive"):
        RsWaveform.legacy.IqTar(file=archive)


def test_oversized_xml_member_is_rejected():
    xml = _XML.replace("<Name>test</Name>", "<Name>" + "a" * (2 * 2**20) + "</Name>")
    with pytest.raises(IqTarParseError, match="d.xml.*larger"):
        RsWaveform.legacy.IqTar(file=make_tar(bytes(4), 1, xml=xml))


def test_too_many_members_are_rejected():
    members = [(_info(f"m{i}", 0), b"") for i in range(5000)]
    members.append((_info("d.xml", len(_XML)), _XML.encode()))
    with pytest.raises(IqTarParseError, match="members"):
        RsWaveform.legacy.IqTar(file=_tar(members))


def test_non_regular_data_member_is_rejected():
    link = _info("d.complex.1ch.int16", 0, type=tarfile.SYMTYPE, linkname="/etc/passwd")
    archive = _tar([(link, None), (_info("d.xml", len(_XML)), _XML.encode())])
    with pytest.raises(IqTarParseError, match="regular"):
        RsWaveform.legacy.IqTar(file=archive)


def test_normal_archive_still_loads():
    wf = RsWaveform.legacy.IqTar(file=make_tar(bytes(4), 1, xml=_XML))
    assert len(wf.data[0]) == 1
