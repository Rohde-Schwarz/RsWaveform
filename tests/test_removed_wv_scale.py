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


SCALE_MESSAGE = "scale is removed for wv files; use gain instead"


def _write_wv(path: Path, **options) -> None:
    write_many([(path, {"data": SAMPLES, "meta": {"clock": 1e6}})], **options)


def test_every_wv_path_gives_the_same_scale_message(tmp_path):
    path = tmp_path / "out.wv"
    calls = [
        lambda: Save().save(str(path), _datas(), 32768),
        lambda: Save().save(str(path), _datas(), scale=32768),
        lambda: WvWriter(str(path), clock=1e6, scale=32768),
        lambda: write_many([(path, Waveform(SAMPLES, 1e6))], scale=32768),
        lambda: _write_wv(path, scale=32768),
        lambda: convert(_source_wv(tmp_path), path, save_options={"scale": 32768}),
    ]
    for call in calls:
        with pytest.raises(TypeError) as info:
            call()
        assert str(info.value) == SCALE_MESSAGE
    assert not path.exists()


def _save_with_none_scale(path: Path) -> None:
    Save().save(str(path), _datas(), scale=None)


def _write_with_none_scale(path: Path) -> None:
    with WvWriter(str(path), clock=1e6, scale=None) as writer:
        writer.write(SAMPLES)


def _convert_with_none_scale(path: Path) -> None:
    convert(_source_wv(path.parent), path, save_options={"scale": None})


@pytest.mark.parametrize(
    "write",
    [
        _save_with_none_scale,
        _write_with_none_scale,
        lambda path: _write_wv(path, scale=None),
        _convert_with_none_scale,
    ],
    ids=["save", "writer", "write-many", "convert"],
)
def test_scale_none_means_not_given_on_every_wv_path(tmp_path, write):
    path = tmp_path / "out.wv"
    write(path)
    assert path.stat().st_size > 0


def test_writer_scale_none_is_not_stored_as_metadata(tmp_path):
    path = tmp_path / "out.wv"
    _write_with_none_scale(path)
    assert "scale" not in RsWaveform.load(path).meta


def test_convert_refuses_a_wv_scale_before_it_loads_the_source(tmp_path):
    with pytest.raises(TypeError) as info:
        convert(tmp_path / "missing.wv", tmp_path / "out.wv", save_options={"scale": 1})
    assert str(info.value) == SCALE_MESSAGE


def _source_wv(folder: Path) -> Path:
    source = folder / "source.wv"
    if not source.exists():
        Waveform(SAMPLES, 1e6).save(source)
    return source


def test_wv_save_keeps_rounding_and_gain_keyword_only(tmp_path):
    path = tmp_path / "out.wv"
    with pytest.raises(TypeError):
        Save().save(str(path), _datas(), None, "half_even")  # ty: ignore[too-many-positional-arguments]
