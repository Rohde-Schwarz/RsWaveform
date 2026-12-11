"""convert() stages its target like write_many: a failed save keeps the old file."""

from __future__ import annotations

import numpy as np
import pytest

import RsWaveform
from RsWaveform import conversion, iqw


class _PartialSaver(iqw.Save):
    """Writes a few bytes to the staged file, then fails like a full disk."""

    def save(self, file, datas, *args, **options):
        with open(file, "wb") as fp:
            fp.write(b"partial")
        raise OSError("disk full")


@pytest.fixture
def source(tmp_path):
    wf = RsWaveform.legacy.RsWaveform()
    wf.data[0] = np.array([0.5 + 0.25j, -0.1j], dtype=np.complex64)
    wf.meta[0]["clock"] = 1e6
    path = tmp_path / "source.wv"
    wf.save(str(path))
    return path


@pytest.fixture
def failing_iqw_saver(monkeypatch):
    formats: dict[str, tuple[type, type]] = dict(conversion._FORMATS)
    formats["iqw"] = (iqw.Load, _PartialSaver)
    monkeypatch.setattr(conversion, "_FORMATS", formats)


def test_failed_convert_leaves_no_target_file(tmp_path, source, failing_iqw_saver):
    target = tmp_path / "out.iqw"
    with pytest.raises(OSError, match="disk full"):
        conversion.convert(source, target)
    assert not target.exists()


def test_failed_convert_keeps_the_previous_target_content(
    tmp_path, source, failing_iqw_saver
):
    target = tmp_path / "out.iqw"
    target.write_bytes(b"old content")
    with pytest.raises(OSError, match="disk full"):
        conversion.convert(source, target)
    assert target.read_bytes() == b"old content"


def test_failed_convert_removes_the_staging_directory(
    tmp_path, source, failing_iqw_saver
):
    with pytest.raises(OSError):
        conversion.convert(source, tmp_path / "out.iqw")
    assert sorted(tmp_path.glob(".rswaveform-*")) == []


def test_convert_with_invalid_save_option_writes_nothing(tmp_path, source):
    target = tmp_path / "out.wv"
    with pytest.raises(ValueError, match="gain"):
        conversion.convert(source, target, save_options={"gain": 0.0})
    assert not target.exists()
    assert sorted(tmp_path.glob(".rswaveform-*")) == []


def test_successful_convert_replaces_the_target_and_keeps_its_name(tmp_path, source):
    target = tmp_path / "copy.npz"
    target.write_bytes(b"old")
    conversion.convert(source, target)
    assert target.stat().st_size > 3
    assert not (tmp_path / "copy.npz.npz").exists()
    assert sorted(tmp_path.glob(".rswaveform-*")) == []
