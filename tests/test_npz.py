from datetime import datetime
from unittest.mock import patch

import numpy as np
import pytest

from RsWaveform.meta import Meta
from RsWaveform.npz import Load, Save
from RsWaveform.parent_storage import ParentStorage
from RsWaveform.storage import Storage


@pytest.fixture
def reference() -> np.ndarray:  # type: ignore
    return np.array([0.2, 0.6]) + 1j * np.array([0.4, 0.8])


@pytest.fixture
def meta() -> Meta:
    return Meta(
        **{  # type: ignore[arg-type]
            "type": "SMU-WV",
            "copyright": "Rohde & Schwarz",
            "comment": "Test waveform file",
            "control_length": 2,
            "date": datetime(2023, 1, 5, 10, 3, 52),
            "clock": 100000000.0,
            "rms": 2.220459,
            "peak": 0.0,
            "samples": 2,
            "reflevel": -20.0,
        }
    )


def _parent(reference, meta) -> ParentStorage:
    storage = Storage()
    storage.data = reference
    storage.meta = meta
    parent = ParentStorage()
    parent.storages[0] = storage
    return parent


def test_save_writes_plain_arrays_without_pickle(reference, meta, tmp_path):
    path = tmp_path / "x.npz"
    saver = Save()
    saver.dtype = np.float16
    saver.save(str(path), _parent(reference, meta))
    with np.load(path, allow_pickle=False) as content:
        assert all(content[name].dtype != object for name in content.files)
        assert np.array_equal(content["i_0"], np.real(reference).astype(np.float16))
        assert np.array_equal(content["q_0"], np.imag(reference).astype(np.float16))


def test_saved_file_loads_without_opt_in(reference, meta, tmp_path):
    path = str(tmp_path / "x.npz")
    Save().save(path, _parent(reference, meta))
    loaded = Load().load(path)
    assert loaded.storages[0].meta == meta
    assert np.allclose(loaded.storages[0].data, reference, atol=1e-3)


def test_meta_with_bytes_tuples_and_datetime_round_trips(reference, tmp_path):
    meta = Meta(no_defaults=True)
    meta["unknown_tags"] = [("FOO", b"\x00\xff")]
    meta["date"] = datetime(2024, 5, 6, 7, 8, 9)
    meta["clock"] = np.float64(1e6)
    path = str(tmp_path / "x.npz")
    Save().save(path, _parent(reference, meta))
    loaded = Load().load(path).storages[0].meta
    assert loaded["unknown_tags"] == [("FOO", b"\x00\xff")]
    assert loaded["date"] == datetime(2024, 5, 6, 7, 8, 9)
    assert loaded["clock"] == 1e6


def test_unstorable_meta_value_is_rejected(reference, tmp_path):
    meta = Meta(no_defaults=True)
    meta["bad"] = object()
    with pytest.raises(TypeError):
        Save().save(str(tmp_path / "x.npz"), _parent(reference, meta))


def test_file_with_object_array_is_refused_by_default(tmp_path):
    path = str(tmp_path / "evil.npz")
    np.savez(
        path,
        format=np.array("rswaveform-npz-2"),
        count=np.array(1),
        i_0=np.array([{"x": 1}], dtype=object),
    )
    with pytest.raises(ValueError, match="allow_pickle"):
        Load().load(path)
    with pytest.raises(TypeError):  # the flag is the only difference
        Load().load(path, allow_pickle=True)


def test_load(reference, meta, reference_npz_file_name):
    loader = Load()
    loader.dtype = np.float16
    parent_storage = loader.load(reference_npz_file_name, allow_pickle=True)
    storage = parent_storage.storages[0]
    assert np.array_equal(
        np.real(storage.data).astype(np.float16), np.real(reference).astype(np.float16)
    )
    assert np.array_equal(
        np.imag(storage.data).astype(np.float16), np.imag(reference).astype(np.float16)
    )
    assert storage.meta == meta


@patch("RsWaveform.npz.load.np")
def test_load_not_schema(mock_np, reference_npz_file_name):
    mock_np.load.return_value.get.return_value = None
    loader = Load()
    loader.dtype = np.float16
    with pytest.raises(ValueError):
        loader.load(reference_npz_file_name)


@patch("RsWaveform.npz.load.np")
def test_load_skip_i_is_none(mock_np, reference_npz_file_name, caplog):
    mock_np.zeros = np.zeros
    mock_np.load.return_value.get.return_value = [{"i": None}]
    loader = Load()
    loader.dtype = np.float16
    loader.load(reference_npz_file_name, allow_pickle=True)
    assert caplog.record_tuples[0] == (
        "RsWaveform.npz.load",
        30,
        (
            f"Skipping index 0 of file {reference_npz_file_name}"
            " content because no i values are in it."
        ),
    )


@patch("RsWaveform.npz.load.np")
def test_load_q_is_none(mock_np, reference_npz_file_name):
    mock_np.zeros = np.zeros
    real_values = np.array([1, 2])
    mock_np.load.return_value.get.return_value = [{"i": real_values, "q": None}]
    loader = Load()
    loader.dtype = np.float16
    parent_storage = loader.load(reference_npz_file_name, allow_pickle=True)
    storage = parent_storage.storages[0]
    assert np.array_equal(real_values, storage.data)


@patch("RsWaveform.npz.load.np")
def test_load_skip_i_and_q_not_equal(mock_np, reference_npz_file_name, caplog):
    mock_np.zeros = np.zeros
    mock_np.load.return_value.get.return_value = [
        {"i": np.array([1, 2]), "q": np.array([3, 4, 5])}
    ]
    loader = Load()
    loader.dtype = np.float16
    loader.load(reference_npz_file_name, allow_pickle=True)
    assert caplog.record_tuples[0] == (
        "RsWaveform.npz.load",
        30,
        (
            f"Skipping index 0 of file {reference_npz_file_name}"
            " content because i value and q value lengths are not identical."
        ),
    )


def test_load_in_chunks(reference, meta, reference_npz_file_name):
    loader = Load()
    loader.dtype = np.float16
    parent_storage = loader.load_in_chunks(
        reference_npz_file_name, 1, 0, allow_pickle=True
    )
    storage = parent_storage.storages[0]
    assert np.array_equal(
        np.real(storage.data[:1]).astype(np.float16),
        np.real(reference[:1]).astype(np.float16),
    )
    assert np.array_equal(
        np.imag(storage.data[:1]).astype(np.float16),
        np.imag(reference[:1]).astype(np.float16),
    )
    assert storage.meta == meta
    with pytest.raises(ValueError):
        loader.load_in_chunks(reference_npz_file_name, 10, 0)


def test_load_meta(meta, reference_npz_file_name):
    loader = Load()
    loader.dtype = np.float16
    parent_storage = loader.load_meta(reference_npz_file_name, allow_pickle=True)
    storage = parent_storage.storages[0]
    assert storage.meta == meta


@pytest.fixture
def opened_archives(monkeypatch):
    archives = []
    real_load = np.load

    def spy(*args, **kwargs):
        content = real_load(*args, **kwargs)
        archives.append(content)
        return content

    monkeypatch.setattr(np, "load", spy)
    return archives


def test_load_closes_the_archive(reference, meta, tmp_path, opened_archives):
    path = str(tmp_path / "x.npz")
    Save().save(path, _parent(reference, meta))
    Load().load(path)
    assert opened_archives[0].fid is None


def test_load_closes_the_archive_when_refusing_the_file(tmp_path, opened_archives):
    path = str(tmp_path / "evil.npz")
    np.savez(
        path,
        format=np.array("rswaveform-npz-2"),
        count=np.array(1),
        i_0=np.array([{"x": 1}], dtype=object),
    )
    with pytest.raises(ValueError):
        Load().load(path)
    assert opened_archives[0].fid is None


def test_load_refuses_pickled_file_by_default(reference_npz_file_name):
    with pytest.raises(ValueError, match="allow_pickle=True"):
        Load().load(reference_npz_file_name)


def test_unknown_format_id_is_refused(tmp_path):
    path = str(tmp_path / "x.npz")
    np.savez(path, format=np.array("rswaveform-npz-9"), count=np.array(0))
    with pytest.raises(ValueError, match="unknown npz format"):
        Load().load(path)


@pytest.mark.parametrize(
    "meta_text",
    ["{not json", "[1, 2]", '{"a": {"__ndarray__": [{"x": 1}], "dtype": "O"}}'],
)
def test_malformed_meta_is_refused(tmp_path, meta_text):
    path = str(tmp_path / "x.npz")
    np.savez(
        path,
        format=np.array("rswaveform-npz-2"),
        count=np.array(1),
        i_0=np.array([0.0]),
        meta_0=np.array(meta_text),
    )
    with pytest.raises(ValueError):
        Load().load(path)


def test_entry_without_i_values_is_skipped_with_a_warning(tmp_path, caplog):
    path = str(tmp_path / "x.npz")
    np.savez(
        path,
        format=np.array("rswaveform-npz-2"),
        count=np.array(1),
        meta_0=np.array("{}"),
    )
    Load().load(path)
    assert "no i values" in caplog.text


def test_load_meta_refuses_pickled_file_by_default(reference_npz_file_name):
    with pytest.raises(ValueError, match="allow_pickle=True"):
        Load().load_meta(reference_npz_file_name)


def test_load_in_chunks_refuses_pickled_file_by_default(reference_npz_file_name):
    with pytest.raises(ValueError, match="allow_pickle=True"):
        Load().load_in_chunks(reference_npz_file_name, 1, 0)
