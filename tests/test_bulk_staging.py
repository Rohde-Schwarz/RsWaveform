"""Bulk writes stage the file in a temporary directory beside the target."""

from __future__ import annotations

import numpy as np
import pytest

import RsWaveform
from RsWaveform import bulk, iqtar
from RsWaveform.errors import WriteManyError


def _iq(seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.uniform(-0.8, 0.8, 32) + 1j * rng.uniform(-0.8, 0.8, 32)).astype(
        np.complex64
    )


def _leftover_staging_dirs(folder) -> list:
    return sorted(folder.glob(".rswaveform-*"))


@pytest.fixture
def staged_paths(monkeypatch):
    """Record the staged path of every file, while still writing it."""
    staged = []
    real_save_staged = bulk._save_staged

    def spy(name, path, parent, options):
        staged.append(path)
        real_save_staged(name, path, parent, options)

    monkeypatch.setattr(bulk, "_save_staged", spy)
    return staged


@pytest.mark.parametrize("name", ["a.iqw", "a.npz", "a.wv", "a.iq.tar"])
def test_staging_directory_is_beside_the_target(tmp_path, staged_paths, name):
    target = tmp_path / name
    RsWaveform.write_many([(target, _iq())], clock=1e6)
    [staged] = staged_paths
    assert staged.parent.parent == tmp_path
    assert staged.parent.name.startswith(".rswaveform-")
    assert staged.name == name


def test_staging_directory_exists_while_the_file_is_written(tmp_path, monkeypatch):
    seen = []
    real_save_staged = bulk._save_staged

    def spy(name, path, parent, options):
        seen.append(_leftover_staging_dirs(tmp_path))
        real_save_staged(name, path, parent, options)

    monkeypatch.setattr(bulk, "_save_staged", spy)
    RsWaveform.write_many([(tmp_path / "a.iqw", _iq())], clock=1e6)
    [dirs_during_write] = seen
    assert len(dirs_during_write) == 1


def test_no_staging_directory_remains_after_success(tmp_path):
    RsWaveform.write_many(
        [(tmp_path / "a.npz", _iq()), (tmp_path / "b.iqw", _iq())], clock=1e6
    )
    assert _leftover_staging_dirs(tmp_path) == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.npz", "b.iqw"]


def test_no_staging_directory_remains_after_a_failed_npz_write(tmp_path, monkeypatch):
    def broken_savez(file, **arrays):
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez_compressed", broken_savez)
    with pytest.raises(WriteManyError):
        RsWaveform.write_many([(tmp_path / "half.npz", _iq())], clock=1e6)
    assert list(tmp_path.iterdir()) == []


def test_no_staging_directory_remains_after_a_failed_iqtar_write(tmp_path, monkeypatch):
    def broken_xml(self, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(iqtar.save.Save, "_build_xml", broken_xml)
    with pytest.raises(WriteManyError):
        RsWaveform.write_many([(tmp_path / "bad.iq.tar", _iq())], clock=1e6)
    assert list(tmp_path.iterdir()) == []


def test_failed_write_keeps_the_old_target_and_no_staging_directory(
    tmp_path, monkeypatch
):
    target = tmp_path / "keep.npz"
    RsWaveform.write_many([(target, _iq(1))], clock=1e6)
    before = target.read_bytes()

    def broken_savez(file, **arrays):
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez_compressed", broken_savez)
    with pytest.raises(WriteManyError):
        RsWaveform.write_many([(target, _iq(2))], clock=1e6)
    assert target.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["keep.npz"]
