"""The wv ``scale`` keyword is removed in 1.0: every path raises ``TypeError``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import RsWaveform
from RsWaveform import Waveform, WvWriter, convert, write_many
from RsWaveform.legacy import RsWaveform as LegacyWaveform

SAMPLES = np.array([1, -1, 0.5 - 0.5j, 0], dtype=np.complex64)


def _legacy_wv() -> LegacyWaveform:
    wf = LegacyWaveform()
    wf.data[0] = SAMPLES
    wf.meta[0]["clock"] = 1e6
    return wf


def _save_legacy(path: Path) -> None:
    _legacy_wv().save(str(path), scale=32767)


def _save_typed(path: Path) -> None:
    RsWaveform.save(Waveform(SAMPLES, 1e6), path, scale=32767)


def _write_with_writer(path: Path) -> None:
    with WvWriter(str(path), clock=1e6, scale=32767) as writer:
        writer.write(SAMPLES)


def _write_many(path: Path) -> None:
    write_many([(path, {"data": SAMPLES, "meta": {"clock": 1e6}})], scale=32767)


def _convert(path: Path) -> None:
    source = path.with_name("source.wv")
    Waveform(SAMPLES, 1e6).save(source)
    convert(source, path, save_options={"scale": 32767})


@pytest.mark.parametrize(
    "save",
    [_save_legacy, _save_typed, _write_with_writer, _write_many, _convert],
    ids=["legacy-save", "typed-save", "wv-writer", "write-many", "convert"],
)
def test_the_wv_scale_keyword_raises_type_error_on_every_path(tmp_path, save):
    path = tmp_path / "out.wv"
    with pytest.raises(TypeError):
        save(path)
    assert not path.exists()
