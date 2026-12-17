"""The wv ``scale`` keyword is removed in 1.0: every path raises ``TypeError``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import RsWaveform
from RsWaveform import Waveform, WvWriter, convert, write_many
from RsWaveform.legacy import RsWaveform as LegacyWaveform
from RsWaveform.legacy.parent_storage import ParentStorage
from RsWaveform.wv import Save

SAMPLES = np.array([1, -1, 0.5 - 0.5j, 0], dtype=np.complex64)
HINT = r"(?s)(?=.*scale)(?=.*gain)"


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
    with pytest.raises(TypeError, match=HINT):
        save(path)
    assert not path.exists()


def _datas() -> ParentStorage:
    return _legacy_wv()._parent_storage


def test_wv_save_scale_given_by_position_raises_type_error(tmp_path):
    path = tmp_path / "out.wv"
    with pytest.raises(TypeError, match=HINT):
        Save().save(str(path), _datas(), 32768)
    assert not path.exists()


def test_wv_save_scale_given_by_keyword_raises_type_error(tmp_path):
    path = tmp_path / "out.wv"
    with pytest.raises(TypeError, match=HINT):
        Save().save(str(path), _datas(), scale=32768)
    assert not path.exists()


def test_wv_save_without_scale_still_writes(tmp_path):
    path = tmp_path / "out.wv"
    Save().save(str(path), _datas())
    assert path.stat().st_size > 0


def test_a_batch_with_wv_and_iqtar_targets_cannot_pass_an_iqtar_scale(tmp_path):
    wave = Waveform(SAMPLES, 1e6)
    items = [(tmp_path / "a.wv", wave), (tmp_path / "b.iq.tar", wave)]
    with pytest.raises(TypeError, match=HINT):
        write_many(items, scale=2.0)
    assert not list(tmp_path.iterdir())


def test_splitting_the_batch_writes_the_iqtar_scale_and_the_wv_gain(tmp_path):
    wave = Waveform(SAMPLES, 1e6)
    write_many([(tmp_path / "a.wv", wave)], gain=0.5)
    write_many([(tmp_path / "b.iq.tar", wave)], scale=2.0)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["a.wv", "b.iq.tar"]


def test_wv_save_keeps_rounding_and_gain_keyword_only(tmp_path):
    path = tmp_path / "out.wv"
    with pytest.raises(TypeError):
        Save().save(str(path), _datas(), None, "half_even")  # ty: ignore[too-many-positional-arguments]
