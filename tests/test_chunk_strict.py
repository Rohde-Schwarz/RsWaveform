"""Chunked loads accept ``strict`` and check the header like a full load."""

from __future__ import annotations

import io
import re
import tarfile
import warnings

import numpy as np
import pytest

from RsWaveform import iqtar, wv
from RsWaveform.errors import (
    IqTarParseError,
    IqTarSpecWarning,
    WvParseError,
    WvSpecWarning,
)
from RsWaveform.legacy import RsWaveform
from RsWaveform.legacy.parent_storage import ParentStorage
from RsWaveform.legacy.storage import Storage


def _save(saver, clock: float = 1e6) -> bytes:
    storage = Storage()
    storage.data = np.arange(8, dtype=np.complex64) / 8
    storage.meta.update({"clock": clock})
    parent = ParentStorage()
    parent.storages = [storage]
    buf = io.BytesIO()
    saver.save(buf, parent)
    return buf.getvalue()


def _without_clock_element(content: bytes) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(content)) as src:
        with tarfile.open(fileobj=out, mode="w") as dst:
            for member in src.getmembers():
                handle = src.extractfile(member)
                assert handle is not None
                payload = handle.read()
                if member.name.endswith(".xml"):
                    text = re.sub(r"<Clock[^>]*>[^<]*</Clock>\n?", "", payload.decode())
                    assert "<Clock" not in text
                    payload = text.encode()
                info = tarfile.TarInfo(member.name)
                info.size = len(payload)
                dst.addfile(info, io.BytesIO(payload))
    return out.getvalue()


def _wv_without_clock_tag(content: bytes) -> bytes:
    stripped = re.sub(rb"\{CLOCK:[^}]*\}", b"", content)
    assert stripped != content
    return stripped


def _chunk(loader, content: bytes, **options):
    return RsWaveform(
        load=loader,
        file=io.BytesIO(content),
        nr_samples=2,
        samples_offset=3,
        load_options=options,
    )


def test_iqtar_chunk_warns_by_default_and_strict_raises():
    damaged = _without_clock_element(_save(iqtar.Save()))
    with pytest.warns(IqTarSpecWarning, match="Clock"):
        _chunk(iqtar.Load, damaged)
    with pytest.raises(IqTarParseError, match="Clock"):
        _chunk(iqtar.Load, damaged, strict=True)


def test_wv_chunk_warns_by_default_and_strict_raises():
    damaged = _wv_without_clock_tag(_save(wv.Save()))
    with pytest.warns(WvSpecWarning, match="CLOCK"):
        _chunk(wv.Load, damaged)
    with pytest.raises(WvParseError, match="CLOCK"):
        _chunk(wv.Load, damaged, strict=True)


@pytest.mark.parametrize(
    ("loader", "saver"),
    [(iqtar.Load, iqtar.Save()), (wv.Load, wv.Save())],
    ids=["iqtar", "wv"],
)
def test_clean_file_loads_in_strict_chunk_mode_without_warnings(loader, saver):
    content = _save(saver)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wf = _chunk(loader, content, strict=True)
    np.testing.assert_allclose(wf.data[0], np.arange(3, 5) / 8, atol=1e-4)
