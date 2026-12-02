from datetime import datetime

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
    np.testing.assert_array_equal(loaded.storages[0].data, reference)


def _random_samples(dtype, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.standard_normal(64) + 1j * rng.standard_normal(64)
    return values.astype(dtype)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_default_round_trip_is_bit_exact(tmp_path, meta, dtype):
    samples = _random_samples(dtype)
    path = str(tmp_path / "x.npz")
    Save().save(path, _parent(samples, meta))
    loaded = Load().load(path).storages[0].data
    assert loaded.dtype == dtype
    np.testing.assert_array_equal(loaded, samples)


def test_default_save_stores_one_complex_array_in_format_3(tmp_path, reference, meta):
    path = tmp_path / "x.npz"
    Save().save(str(path), _parent(reference, meta))
    with np.load(path, allow_pickle=False) as content:
        assert str(content["format"]) == "rswaveform-npz-3"
        assert content["iq_0"].dtype == np.complex128
        assert "i_0" not in content.files and "q_0" not in content.files


def test_real_input_is_stored_as_complex64(tmp_path, meta):
    path = str(tmp_path / "x.npz")
    Save().save(path, _parent(np.array([0.5, -0.25]), meta))
    loaded = Load().load(path).storages[0].data
    assert loaded.dtype == np.complex64
    np.testing.assert_array_equal(loaded, np.array([0.5, -0.25]))


def test_explicit_complex_dtype_casts_the_samples(tmp_path, reference, meta):
    path = tmp_path / "x.npz"
    saver = Save()
    saver.dtype = np.complex64
    saver.save(str(path), _parent(reference, meta))
    with np.load(path, allow_pickle=False) as content:
        assert content["iq_0"].dtype == np.complex64
    assert Load().load(str(path)).storages[0].data.dtype == np.complex64


def test_explicit_float_dtype_still_writes_split_layout_format_2(
    tmp_path, reference, meta
):
    path = tmp_path / "x.npz"
    saver = Save()
    saver.dtype = np.float16
    saver.save(str(path), _parent(reference, meta))
    with np.load(path, allow_pickle=False) as content:
        assert str(content["format"]) == "rswaveform-npz-2"
        assert "iq_0" not in content.files
        assert content["i_0"].dtype == np.float16


@pytest.mark.parametrize("dtype", [np.int16, np.bool_, object])
def test_unsupported_save_dtype_is_rejected(dtype):
    with pytest.raises(ValueError, match="dtype"):
        Save().dtype = dtype


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        (np.float16, np.complex64),
        (np.float32, np.complex64),
        (np.float64, np.complex128),
    ],
)
def test_split_layout_file_loads_with_stored_precision(
    tmp_path, reference, meta, dtype, expected
):
    path = str(tmp_path / "x.npz")
    saver = Save()
    saver.dtype = dtype
    saver.save(path, _parent(reference, meta))
    assert Load().load(path).storages[0].data.dtype == expected


def test_format_2_file_written_before_loads_without_opt_in(tmp_path):
    path = str(tmp_path / "x.npz")
    np.savez(
        path,
        format=np.array("rswaveform-npz-2"),
        count=np.array(1),
        i_0=np.array([0.25, 0.5], dtype=np.float32),
        q_0=np.array([-0.75, 1.0], dtype=np.float32),
        meta_0=np.array("{}"),
    )
    loaded = Load().load(path).storages[0].data
    assert loaded.dtype == np.complex64
    np.testing.assert_array_equal(loaded, np.array([0.25 - 0.75j, 0.5 + 1j]))


def test_explicit_loader_dtype_is_honored(tmp_path, reference, meta):
    path = str(tmp_path / "x.npz")
    Save().save(path, _parent(reference, meta))
    loader = Load()
    loader.dtype = np.complex64
    assert loader.load(path).storages[0].data.dtype == np.complex64


def test_complex_layout_entry_must_hold_complex_values(tmp_path):
    path = str(tmp_path / "x.npz")
    np.savez(
        path,
        format=np.array("rswaveform-npz-3"),
        count=np.array(1),
        iq_0=np.array([1.0, 2.0]),
        meta_0=np.array("{}"),
    )
    with pytest.raises(ValueError, match="complex"):
        Load().load(path)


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


def test_load_not_schema(tmp_path):
    path = str(tmp_path / "unrelated.npz")
    np.savez(path, unrelated=np.array(1))
    with pytest.raises(ValueError, match="not compliant"):
        Load().load(path)


def test_load_skip_i_is_none(tmp_path, caplog):
    path = str(tmp_path / "legacy.npz")
    np.savez(path, storages=np.array([{"i": None}], dtype=object))
    Load().load(path, allow_pickle=True)
    assert caplog.record_tuples[0] == (
        "RsWaveform.npz.load",
        30,
        f"Skipping index 0 of file {path} content because no i values are in it.",
    )


def test_load_q_is_none(tmp_path):
    path = str(tmp_path / "legacy.npz")
    real_values = np.array([1, 2])
    np.savez(path, storages=np.array([{"i": real_values, "q": None}], dtype=object))
    loader = Load()
    loader.dtype = np.float16
    parent_storage = loader.load(path, allow_pickle=True)
    storage = parent_storage.storages[0]
    assert np.array_equal(real_values, storage.data)


def test_load_skip_i_and_q_not_equal(tmp_path, caplog):
    path = str(tmp_path / "legacy.npz")
    entry = {"i": np.array([1, 2]), "q": np.array([3, 4, 5])}
    np.savez(path, storages=np.array([entry], dtype=object))
    Load().load(path, allow_pickle=True)
    assert caplog.record_tuples[0] == (
        "RsWaveform.npz.load",
        30,
        (
            f"Skipping index 0 of file {path}"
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


def test_scalar_meta_round_trips_through_a_file_without_pickle(tmp_path):
    meta = Meta(no_defaults=True)
    meta["clock"] = 1e6
    meta["phase"] = 0.5 - 0.25j
    meta["gain_c64"] = np.complex64(0.25 + 0.5j)
    meta["mark"] = np.datetime64("2024-01-02T03:04:05.000000001", "ns")
    meta["span"] = np.timedelta64(-7, "ms")
    meta["gap"] = np.timedelta64("NaT", "s")
    storage = Storage()
    storage.data = np.array([1 + 1j], dtype=np.complex64)
    storage.meta = meta
    parent = ParentStorage()
    parent.storages = [storage]
    path = str(tmp_path / "scalars.npz")
    Save().save(path, parent)

    loaded = Load().load(path).storages[0].meta
    assert type(loaded["phase"]) is complex
    assert type(loaded["gain_c64"]) is np.complex64
    assert loaded["gain_c64"] == meta["gain_c64"]
    assert loaded["mark"].dtype == np.dtype("M8[ns]")
    assert loaded["mark"] == meta["mark"]
    assert loaded["span"].dtype == np.dtype("m8[ms]")
    assert loaded["span"] == meta["span"]
    assert np.isnat(loaded["gap"]) and loaded["gap"].dtype == np.dtype("m8[s]")


NUMERIC_META = {
    "flag": np.bool_(True),
    "count8": np.int8(-128),
    "count16": np.int16(32767),
    "count64": np.int64(-(2**63)),
    "small_u8": np.uint8(255),
    "big_u64": np.uint64(2**64 - 1),
    "half": np.float16(0.1),
    "single": np.float32(0.1),
    "double": np.float64(1 / 3),
    "plain_int": 7,
    "plain_float": 0.1,
    "plain_bool": False,
}


def test_numeric_scalar_meta_round_trips_through_a_file_with_its_type(tmp_path):
    meta = Meta(no_defaults=True)
    meta.update(NUMERIC_META)
    storage = Storage()
    storage.data = np.array([1 + 1j], dtype=np.complex64)
    storage.meta = meta
    parent = ParentStorage()
    parent.storages = [storage]
    path = str(tmp_path / "numeric.npz")
    Save().save(path, parent)

    loaded = Load().load(path).storages[0].meta
    for key, value in NUMERIC_META.items():
        assert type(loaded[key]) is type(value), key
        assert loaded[key] == value, key
        if isinstance(value, np.generic):
            assert loaded[key].tobytes() == value.tobytes(), key
