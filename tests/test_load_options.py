"""Load options reach the loader from every RsWaveform entry point."""

from __future__ import annotations

import pytest

import RsWaveform
from RsWaveform import npz

LEGACY = {"allow_pickle": True}


def _wf(**kwargs):
    return RsWaveform.legacy.RsWaveform(npz.Load, npz.Save, **kwargs)


def test_constructor_forwards_load_options(reference_npz_file_name):
    with pytest.raises(ValueError, match="allow_pickle"):
        _wf(file=reference_npz_file_name)
    wf = _wf(file=reference_npz_file_name, load_options=LEGACY)
    assert len(wf.data[0]) > 0


def test_constructor_forwards_options_to_chunked_load(reference_npz_file_name):
    wf = _wf(
        file=reference_npz_file_name,
        nr_samples=1,
        samples_offset=0,
        load_options=LEGACY,
    )
    assert len(wf.data[0]) == 1


def test_constructor_forwards_options_to_meta_load(reference_npz_file_name):
    wf = _wf(file=reference_npz_file_name, only_meta_data=True, load_options=LEGACY)
    assert wf.meta[0]["clock"]


def test_methods_forward_options(reference_npz_file_name):
    wf = _wf()
    wf.load_in_chunks(reference_npz_file_name, 1, 0, **LEGACY)
    assert len(wf.data[0]) == 1
    wf.load_meta(reference_npz_file_name, **LEGACY)
    assert wf.meta[0]["clock"]


def test_frombytes_forwards_options(reference_npz_file_name):
    with open(reference_npz_file_name, "rb") as handle:
        content = handle.read()
    wf = _wf()
    with pytest.raises(ValueError, match="allow_pickle"):
        wf.frombytes(content)
    wf.frombytes(content, **LEGACY)
    assert len(wf.data[0]) > 0


def test_subclasses_accept_load_options(reference_iqtar_file_name):
    wf = RsWaveform.legacy.IqTar(
        file=reference_iqtar_file_name, load_options={"strict": False}
    )
    assert len(wf.data[0]) > 0
