"""Tests against a local corpus of real files (never committed).

Set ``RSWAVEFORM_TESTDATA`` to a folder with ``.wv``, ``.iqw`` and ``.iq.tar``
files. If the folder has a ``manifest.sha256`` (lines ``<sha256>  <name>``), every
listed file is verified before use. Without the variable all tests are skipped
and nothing is collected from the working tree.
"""

from __future__ import annotations

import hashlib
import os
import warnings
from pathlib import Path

import numpy as np
import pytest

import RsWaveform

from ._wvhelp import payload_codes

CORPUS = os.environ.get("RSWAVEFORM_TESTDATA")

pytestmark = pytest.mark.skipif(
    not CORPUS or not Path(CORPUS).is_dir(),
    reason="RSWAVEFORM_TESTDATA is not set",
)


def _files(pattern: str):
    if not CORPUS:
        return []
    return sorted(Path(CORPUS).glob(pattern))


def test_manifest_matches_files():
    manifest = Path(CORPUS or ".") / "manifest.sha256"
    if not manifest.exists():
        pytest.skip("no manifest.sha256 in the corpus")
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        digest, _, name = line.partition("  ")
        path = manifest.parent / name
        assert path.is_file(), f"manifest lists a missing file: {name}"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == digest, f"checksum mismatch: {name}"


@pytest.mark.parametrize("path", _files("**/*.wv"), ids=lambda p: p.name)
def test_real_wv_loads_and_requantizes_losslessly(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wf = RsWaveform.legacy.RsWaveform(file=str(path))
    if len(wf.parent_storage.storages) != 1 or wf.meta[0].get("encryption_flag"):
        pytest.skip("only plain single-segment files are re-encoded")
    original = payload_codes(path.read_bytes())
    np.testing.assert_array_equal(payload_codes(wf.tobytes()), original)


@pytest.mark.parametrize("path", _files("**/*.iq.tar"), ids=lambda p: p.name)
def test_real_iqtar_loads_with_finite_samples_and_round_trips(path):
    wf = RsWaveform.legacy.IqTar(file=str(path))
    samples = wf.data[0]
    assert len(samples) > 0
    assert np.all(np.isfinite(samples)), "loaded samples contain NaN or inf"
    again = RsWaveform.legacy.IqTar()
    again.frombytes(wf.tobytes())
    np.testing.assert_array_equal(again.data[0], samples)
