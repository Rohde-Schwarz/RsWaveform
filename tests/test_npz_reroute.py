"""The legacy npz loader and saver run on the adapter and keep their behavior.

Two groups: tests that the legacy classes call the adapter, and tests that pin what a
legacy caller sees. The second group was written against the loader and saver before
they were rerouted. Its expectations are built from the file layout alone (plain
arrays, JSON text for the metadata), so a wrong adapter call fails them.
"""

from __future__ import annotations

import ast
import io
import logging
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from RsWaveform.legacy import Meta, ParentStorage, Storage
from RsWaveform.legacy.meta.defaults import DefaultClock
from RsWaveform.npz import Load, Save, meta_json
from RsWaveform.npz import _model as npz_model
from RsWaveform.npz.save import FORMAT_ID, FORMAT_ID_SPLIT

SOURCE = Path(__file__).resolve().parents[1] / "src" / "RsWaveform" / "npz"
SAMPLES = (np.arange(6) + 1j * (np.arange(6) + 100)).astype(np.complex64)


def _parent(*entries: tuple[Any, dict[str, Any] | Meta]) -> ParentStorage:
    """Return a parent storage with one storage per ``(data, meta)`` entry."""
    parent = ParentStorage()
    parent.storages = []
    for data, meta in entries:
        storage = Storage()
        storage.data = data
        storage.meta = (
            meta if isinstance(meta, Meta) else Meta(no_defaults=True, **meta)
        )
        parent.storages.append(storage)
    return parent


def _written(parent: ParentStorage, saver: Save | None = None, **options: Any):
    """Save ``parent`` and return the arrays of the file, read without pickle."""
    buffer = io.BytesIO()
    (saver or Save()).save(buffer, parent, **options)
    buffer.seek(0)
    with np.load(buffer, allow_pickle=False) as content:
        return {name: content[name] for name in content.files}


def _text(meta: dict[str, Any]) -> str:
    """Return the text that the file stores for ``meta``."""
    return meta_json.dumps(meta)


def _file(tmp_path: Path, entries: list[dict[str, Any]], name: str = "f.npz") -> str:
    """Write a file of the current layout. A key of an entry is an array name."""
    arrays: dict[str, Any] = {
        "format": np.array(FORMAT_ID),
        "count": np.array(len(entries)),
    }
    for index, entry in enumerate(entries):
        for key, value in entry.items():
            arrays[f"{key}_{index}"] = (
                np.array(_text(value)) if key == "meta" else value
            )
    path = str(tmp_path / name)
    np.savez(path, **arrays)
    return path


def _pickled(tmp_path: Path, entries: list[dict[str, Any]], name: str = "p.npz") -> str:
    """Write a file of the 0.5 layout: a pickled list of dicts."""
    path = str(tmp_path / name)
    np.savez(path, storages=np.array(entries, dtype=object))
    return path


class _Spy:
    """Record the calls of an adapter function and pass them on."""

    def __init__(self, monkeypatch, name: str) -> None:
        self.calls: list[tuple[tuple, dict]] = []
        self.results: list[Any] = []
        original = getattr(npz_model, name)

        def spy(*args, **kwargs):
            self.calls.append((args, kwargs))
            result = original(*args, **kwargs)
            self.results.append(result)
            return result

        monkeypatch.setattr(npz_model, name, spy)


# --- the legacy classes run on the adapter --------------------------------------------


def test_load_reads_the_entries_through_the_adapter(monkeypatch, tmp_path):
    path = _file(tmp_path, [{"iq": SAMPLES, "meta": {"clock": 1e6}}])
    spy = _Spy(monkeypatch, "decode_entries")
    loader = Load()
    loader.dtype = np.complex128
    Load.load(loader, path, allow_pickle=False)
    assert len(spy.calls) == 1
    args, kwargs = spy.calls[0]
    assert args == (path,)
    assert kwargs == {"allow_pickle": False, "dtype": np.dtype(np.complex128)}


def test_load_gives_the_stored_array_of_the_adapter_without_a_copy(
    monkeypatch, tmp_path
):
    path = _file(tmp_path, [{"iq": SAMPLES, "meta": {"clock": 1e6}}])
    spy = _Spy(monkeypatch, "decode_entries")
    parent = Load().load(path)
    assert parent.storages[0].data is spy.results[0][0].stored.iq
    assert parent.storages[0].data is spy.results[0][0].waveform.iq


def test_load_in_chunks_and_load_meta_read_through_the_adapter(monkeypatch, tmp_path):
    path = _file(tmp_path, [{"iq": SAMPLES, "meta": {"clock": 1e6}}])
    spy = _Spy(monkeypatch, "decode_entries")
    Load().load_in_chunks(path, 2, 1)
    Load().load_meta(path)
    assert len(spy.calls) == 2


def test_save_encodes_through_the_adapter(monkeypatch):
    spy = _Spy(monkeypatch, "encode")
    parent = _parent((SAMPLES, {"clock": 1e6}), (SAMPLES[:2], {"clock": 2e6}))
    saver = Save()
    saver.dtype = np.complex128
    buffer = io.BytesIO()
    saver.save(buffer, parent)
    assert len(spy.calls) == 1
    args, kwargs = spy.calls[0]
    assert args[0] is buffer
    parts = args[1].split()
    assert parts[0].iq is SAMPLES and parts[1].iq is parent.storages[1].data
    assert len(parts) == 2
    assert kwargs == {"dtype": np.dtype(np.complex128), "_without_layout": True}


# --- what a legacy caller of load sees ------------------------------------------------


def test_load_returns_the_entries_with_their_meta_data(tmp_path):
    meta = {"clock": 2e6, "comment": "c", "samples": 6}
    path = _file(tmp_path, [{"iq": SAMPLES, "meta": meta}, {"iq": SAMPLES[:2]}])
    parent = Load().load(path)
    assert parent.number_of_storages() == 2
    np.testing.assert_array_equal(parent.storages[0].data, SAMPLES)
    assert dict(parent.storages[0].meta.items()) == meta
    np.testing.assert_array_equal(parent.storages[1].data, SAMPLES[:2])
    assert isinstance(parent.storages[0].meta, Meta)
    assert parent.filename == ""


def test_load_accepts_a_stream():
    buffer = io.BytesIO()
    Save().save(buffer, _parent((SAMPLES, {"clock": 1e6})))
    buffer.seek(0)
    np.testing.assert_array_equal(Load().load(buffer).storages[0].data, SAMPLES)


def test_load_gives_a_file_without_a_clock_no_clock(tmp_path):
    path = _file(tmp_path, [{"iq": SAMPLES, "meta": {"comment": "none"}}])
    meta = Load().load(path).storages[0].meta
    assert dict(meta.items()) == {"comment": "none"}
    assert "clock" not in meta


def test_load_gives_a_file_without_any_meta_no_keys_at_all(tmp_path):
    path = _file(tmp_path, [{"iq": SAMPLES}])
    assert dict(Load().load(path).storages[0].meta.items()) == {}


def test_a_clock_free_file_that_was_saved_by_the_legacy_saver_stays_clock_free():
    buffer = io.BytesIO()
    Save().save(buffer, _parent((SAMPLES, {"comment": "x"})))
    buffer.seek(0)
    assert "clock" not in Load().load(buffer).storages[0].meta


def test_load_keeps_the_clock_that_the_file_holds_as_it_is(tmp_path):
    path = _file(tmp_path, [{"iq": SAMPLES, "meta": {"clock": 1e9}}])
    clock = Load().load(path).storages[0].meta["clock"]
    assert clock == 1e9
    assert not isinstance(clock, DefaultClock)


def test_load_does_not_rename_or_fold_a_meta_key(tmp_path):
    meta = {
        "level_offs": "1.0,2.0",
        "scalingfactor": 0.5,
        "full_scale_volts": 0.25,
        "marker_mode_1": "ON",
        "marker_mode": {"1": "OFF"},
        "clock": 1e6,
    }
    path = _file(tmp_path, [{"iq": SAMPLES, "meta": meta}])
    assert dict(Load().load(path).storages[0].meta.items()) == meta


def test_load_keeps_the_stored_precision_without_a_dtype(tmp_path):
    path = _file(
        tmp_path,
        [
            {"iq": SAMPLES, "meta": {}},
            {"iq": SAMPLES.astype(np.complex128), "meta": {}},
            {
                "i": np.array([1, 2], dtype=np.float16),
                "q": np.array([3, 4], np.float16),
            },
            {"i": np.array([1.0, 2.0]), "q": np.array([3.0, 4.0])},
        ],
    )
    dtypes = [s.data.dtype for s in Load().load(path).storages]
    assert dtypes == [np.complex64, np.complex128, np.complex64, np.complex128]


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        (np.complex64, np.complex64),
        (np.complex128, np.complex128),
        (np.float16, np.complex64),
        (np.float32, np.complex64),
        (np.float64, np.complex128),
        ("c8", np.complex64),
    ],
)
def test_load_casts_to_the_requested_dtype(tmp_path, dtype, expected):
    path = _file(tmp_path, [{"iq": SAMPLES, "meta": {}}])
    assert Load().load(path, dtype=dtype).storages[0].data.dtype == expected
    loader = Load()
    loader.dtype = dtype
    assert loader.load(path).storages[0].data.dtype == expected


def test_a_dtype_of_the_call_wins_over_the_dtype_of_the_loader(tmp_path):
    path = _file(tmp_path, [{"iq": SAMPLES, "meta": {}}])
    loader = Load()
    loader.dtype = np.complex128
    assert loader.load(path, dtype=np.complex64).storages[0].data.dtype == np.complex64


@pytest.mark.parametrize("dtype", [np.int32, bool, "U4"])
def test_load_refuses_a_dtype_that_is_neither_complex_nor_float(tmp_path, dtype):
    path = _file(tmp_path, [{"iq": SAMPLES, "meta": {}}])
    with pytest.raises(ValueError, match="complex or float"):
        Load().load(path, dtype=dtype)


def test_the_dtype_is_checked_before_the_file_is_opened(tmp_path):
    with pytest.raises(ValueError, match="complex or float"):
        Load().load(str(tmp_path / "missing.npz"), dtype=np.int32)


def test_load_of_a_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        Load().load(str(tmp_path / "missing.npz"))


def test_load_refuses_a_file_without_entries(tmp_path):
    path = str(tmp_path / "other.npz")
    np.savez(path, other=np.arange(3))
    with pytest.raises(ValueError, match="not compliant to data schema"):
        Load().load(path)


def test_load_refuses_a_file_that_announces_more_entries_than_it_holds(tmp_path):
    path = str(tmp_path / "count.npz")
    np.savez(
        path, format=np.array(FORMAT_ID), count=np.array(5), iq_0=SAMPLES, meta_0="{}"
    )
    with pytest.raises(ValueError, match="announces 5 entries but holds 1"):
        Load().load(path)


def test_load_refuses_a_pickled_file_unless_it_is_allowed(tmp_path):
    path = _pickled(tmp_path, [{"iq": SAMPLES, "meta": {"clock": 1e6}}])
    with pytest.raises(ValueError, match="allow_pickle=True"):
        Load().load(path)
    parent = Load().load(path, allow_pickle=True)
    np.testing.assert_array_equal(parent.storages[0].data, SAMPLES)
    assert dict(parent.storages[0].meta.items()) == {"clock": 1e6}


def test_load_keeps_real_samples_of_a_pickled_file_real_without_a_dtype(tmp_path):
    values = np.array([1.0, 2.0], dtype=np.float32)
    path = _pickled(tmp_path, [{"iq": values, "meta": {"clock": 1e6}}])
    stored = Load().load(path, allow_pickle=True).storages[0].data
    assert stored.dtype == np.float32
    loader = Load()
    loader.dtype = np.complex64
    assert loader.load(path, allow_pickle=True).storages[0].data.dtype == np.complex64


def test_a_pickled_file_with_several_entries_loads(tmp_path):
    path = _pickled(
        tmp_path,
        [{"iq": SAMPLES, "meta": {"clock": 1e6}}, {"iq": SAMPLES[:2], "meta": {}}],
    )
    parent = Load().load(path, allow_pickle=True)
    assert [s.samples for s in parent.storages] == [6, 2]


def test_load_joins_split_i_and_q_values_of_a_pickled_file(tmp_path):
    path = _pickled(
        tmp_path, [{"i": np.array([1.0, 2.0]), "q": np.array([3.0, 4.0]), "meta": {}}]
    )
    data = Load().load(path, allow_pickle=True).storages[0].data
    np.testing.assert_array_equal(data, [1 + 3j, 2 + 4j])
    assert data.dtype == np.complex128


def test_a_pickled_entry_without_q_values_has_zero_q_values(tmp_path):
    path = _pickled(tmp_path, [{"i": np.array([1, 2], dtype=np.int16)}])
    data = Load().load(path, allow_pickle=True).storages[0].data
    np.testing.assert_array_equal(data, [1 + 0j, 2 + 0j])
    assert data.dtype == np.complex64


# --- the entries that the legacy loader skips -----------------------------------------


def _is_placeholder(storage: Storage) -> bool:
    return (
        storage.data.shape == (1024,)
        and storage.data.dtype == np.complex128
        and not storage.data.any()
        and storage.meta == Meta()
    )


@pytest.mark.parametrize(
    ("entry", "text"),
    [
        ({"meta": {}}, "no i values are in it"),
        (
            {"i": np.zeros(2), "q": np.zeros(3), "meta": {}},
            "i value and q value lengths are not identical",
        ),
    ],
    ids=["no-i", "length-mismatch"],
)
def test_a_skipped_entry_keeps_its_place_as_a_placeholder_and_logs_a_warning(
    tmp_path, caplog, entry, text
):
    path = _file(tmp_path, [{"iq": SAMPLES, "meta": {"clock": 1e6}}, entry])
    with caplog.at_level(logging.WARNING, logger="RsWaveform.npz.load"):
        parent = Load().load(path)
    assert parent.number_of_storages() == 2
    np.testing.assert_array_equal(parent.storages[0].data, SAMPLES)
    assert _is_placeholder(parent.storages[1])
    assert caplog.record_tuples == [
        (
            "RsWaveform.npz.load",
            logging.WARNING,
            f"Skipping index 1 of file {path} content because {text}.",
        )
    ]


def test_a_skipped_first_entry_does_not_shift_the_later_entries(tmp_path):
    path = _file(tmp_path, [{"meta": {}}, {"iq": SAMPLES, "meta": {"clock": 3e6}}])
    parent = Load().load(path)
    assert _is_placeholder(parent.storages[0])
    np.testing.assert_array_equal(parent.storages[1].data, SAMPLES)
    assert parent.storages[1].meta["clock"] == 3e6


def test_the_placeholders_do_not_share_their_arrays(tmp_path):
    path = _file(tmp_path, [{"meta": {}}, {"meta": {}}])
    first, second = Load().load(path).storages
    assert first.data is not second.data
    assert first.meta is not second.meta


@pytest.mark.parametrize(
    "bad",
    [
        np.array(["a", "b"]),
        np.array([{"x": 1}, {"x": 2}], dtype=object),
        np.array(["2020-01-01", "2020-01-02"], dtype="M8[D]"),
    ],
    ids=["text", "object", "datetime"],
)
def test_an_entry_of_non_numbers_raises_a_type_error(tmp_path, bad):
    path = _pickled(tmp_path, [{"i": bad, "meta": {}}])
    with pytest.raises(TypeError):
        Load().load(path, allow_pickle=True)


def test_an_entry_of_non_numbers_raises_even_when_the_q_values_are_numbers(tmp_path):
    path = _pickled(
        tmp_path, [{"i": np.array(["a", "b"]), "q": np.array([1.0, 2.0]), "meta": {}}]
    )
    with pytest.raises(TypeError):
        Load().load(path, allow_pickle=True)


def test_the_type_error_of_a_non_numeric_entry_names_the_file_and_the_entry(tmp_path):
    path = _pickled(tmp_path, [{"i": np.array(["a", "b"]), "meta": {}}])
    with pytest.raises(TypeError, match=r"entry 0"):
        Load().load(path, allow_pickle=True)


def test_the_names_that_the_loader_module_always_had_stay_importable():
    from RsWaveform import npz
    from RsWaveform.npz import load as load_module

    assert vars(npz)["meta_json"] is meta_json
    assert load_module.meta_json is meta_json
    assert load_module.FORMAT_IDS == (FORMAT_ID, FORMAT_ID_SPLIT)


def test_a_loaded_storage_keeps_the_attribute_order_of_a_storage(tmp_path):
    # Storage.serialize() pickles the attributes in this order.
    path = _file(tmp_path, [{"iq": SAMPLES, "meta": {"clock": 1e6}}])
    assert list(vars(Load().load(path).storages[0])) == ["data", "meta"]


def test_the_module_logger_of_the_loader_is_the_logger_of_the_warnings(
    tmp_path, caplog
):
    from RsWaveform.npz import load as load_module

    assert load_module.LOGGER is logging.getLogger("RsWaveform.npz.load")
    path = _file(tmp_path, [{"q": SAMPLES.imag}])
    with caplog.at_level(logging.WARNING, logger=load_module.LOGGER.name):
        Load().load(path)
    assert [record.name for record in caplog.records] == [load_module.LOGGER.name]


def test_a_warning_that_precedes_the_type_error_is_logged(tmp_path, caplog):
    path = _file(tmp_path, [{"meta": {}}, {"i": np.array(["a"]), "meta": {}}])
    with caplog.at_level(logging.WARNING, logger="RsWaveform.npz.load"):
        with pytest.raises(TypeError):
            Load().load(path)
    assert [r.getMessage() for r in caplog.records][0] == (
        f"Skipping index 0 of file {path} content because no i values are in it."
    )


def test_a_length_mismatch_wins_over_non_numbers(tmp_path, caplog):
    path = _pickled(
        tmp_path, [{"i": np.array(["a", "b"]), "q": np.array(["c"]), "meta": {}}]
    )
    with caplog.at_level(logging.WARNING, logger="RsWaveform.npz.load"):
        parent = Load().load(path, allow_pickle=True)
    assert _is_placeholder(parent.storages[0])
    assert "lengths are not identical" in caplog.records[0].getMessage()


# --- entries that the model refuses, but the legacy loader keeps ----------------------


@pytest.mark.parametrize("clock", ["0", "null", '"fast"', "-1", "true"])
def test_load_keeps_an_entry_whose_clock_the_model_refuses(tmp_path, clock):
    path = str(tmp_path / "clock.npz")
    np.savez(
        path,
        format=np.array(FORMAT_ID),
        count=np.array(1),
        iq_0=SAMPLES,
        meta_0=np.array('{"clock": ' + clock + ', "comment": "kept"}'),
    )
    storage = Load().load(path).storages[0]
    np.testing.assert_array_equal(storage.data, SAMPLES)
    assert storage.meta["comment"] == "kept"
    assert storage.meta["clock"] == meta_json.loads('{"clock": ' + clock + "}")["clock"]


def test_load_keeps_an_entry_with_two_dimensional_samples(tmp_path):
    grid = np.ones((2, 3), dtype=np.complex64)
    path = _file(tmp_path, [{"iq": grid, "meta": {"clock": 1e6}}])
    data = Load().load(path).storages[0].data
    assert data.shape == (2, 3)
    np.testing.assert_array_equal(data, grid)


def test_load_keeps_the_entries_around_a_refused_one(tmp_path):
    path = _file(
        tmp_path,
        [
            {"iq": SAMPLES, "meta": {"clock": 1e6}},
            {"iq": SAMPLES, "meta": {"clock": None}},
            {"iq": SAMPLES[:2], "meta": {"clock": 3e6}},
        ],
    )
    parent = Load().load(path)
    assert [s.samples for s in parent.storages] == [6, 6, 2]
    assert [s.meta["clock"] for s in parent.storages] == [1e6, None, 3e6]


# --- load_in_chunks -------------------------------------------------------------------


def test_load_in_chunks_returns_the_window_of_every_entry(tmp_path):
    path = _file(
        tmp_path,
        [
            {"iq": SAMPLES, "meta": {"clock": 1e6}},
            {"iq": SAMPLES[::-1], "meta": {"clock": 2e6}},
        ],
    )
    parent = Load().load_in_chunks(path, 3, 1)
    np.testing.assert_array_equal(parent.storages[0].data, SAMPLES[1:4])
    np.testing.assert_array_equal(parent.storages[1].data, SAMPLES[::-1][1:4])
    assert parent.storages[1].meta["clock"] == 2e6


def test_load_in_chunks_takes_a_view_of_the_loaded_samples(tmp_path):
    path = _file(tmp_path, [{"iq": SAMPLES, "meta": {}}])
    data = Load().load_in_chunks(path, 3, 1).storages[0].data
    assert data.base is not None


def test_load_in_chunks_cuts_the_placeholder_of_a_skipped_entry_too(tmp_path):
    path = _file(tmp_path, [{"meta": {}}, {"iq": np.arange(2000, dtype=np.complex64)}])
    parent = Load().load_in_chunks(path, 10, 20)
    assert [s.data.shape for s in parent.storages] == [(10,), (10,)]
    assert not parent.storages[0].data.any()
    np.testing.assert_array_equal(
        parent.storages[1].data, np.arange(20, 30, dtype=np.complex64)
    )


def test_load_in_chunks_refuses_a_window_that_leaves_a_placeholder(tmp_path):
    path = _file(tmp_path, [{"iq": np.arange(2000, dtype=np.complex64)}, {"meta": {}}])
    with pytest.raises(ValueError, match="index 1 .*is greater than length") as raised:
        Load().load_in_chunks(path, 30, 1000)
    assert "1024" in str(raised.value)


def test_load_in_chunks_refuses_a_window_past_the_end_of_an_entry(tmp_path):
    path = _file(tmp_path, [{"iq": SAMPLES, "meta": {}}])
    with pytest.raises(ValueError, match=r"offset 4 and sample count 3 is greater"):
        Load().load_in_chunks(path, 3, 4)


def test_load_in_chunks_accepts_a_window_that_ends_at_the_end(tmp_path):
    path = _file(tmp_path, [{"iq": SAMPLES, "meta": {}}])
    data = Load().load_in_chunks(path, 2, 4).storages[0].data
    np.testing.assert_array_equal(data, SAMPLES[4:])


def test_load_in_chunks_keeps_the_legacy_slicing_of_odd_window_values(tmp_path):
    path = _file(tmp_path, [{"iq": SAMPLES, "meta": {}}])
    zero = Load().load_in_chunks(path, 0, 0).storages[0].data
    assert zero.shape == (0,)
    bools = Load().load_in_chunks(path, True, True).storages[0].data
    np.testing.assert_array_equal(bools, SAMPLES[1:2])
    with pytest.raises(TypeError):
        Load().load_in_chunks(path, 1.0, 0)  # ty: ignore[invalid-argument-type]


def test_load_in_chunks_passes_the_pickle_option_on(tmp_path):
    path = _pickled(tmp_path, [{"iq": SAMPLES, "meta": {}}])
    with pytest.raises(ValueError, match="allow_pickle=True"):
        Load().load_in_chunks(path, 2, 0)
    data = Load().load_in_chunks(path, 2, 0, allow_pickle=True).storages[0].data
    np.testing.assert_array_equal(data, SAMPLES[:2])


def test_load_in_chunks_uses_the_dtype_of_the_loader(tmp_path):
    path = _file(tmp_path, [{"iq": SAMPLES, "meta": {}}])
    loader = Load()
    loader.dtype = np.complex128
    assert loader.load_in_chunks(path, 2, 0).storages[0].data.dtype == np.complex128


def test_load_in_chunks_goes_through_an_overridden_load(tmp_path):
    path = _file(tmp_path, [{"iq": SAMPLES, "meta": {}}])
    calls = []

    class Recording(Load):
        def load(self, file, allow_pickle=False, *, dtype=None):
            calls.append((file, allow_pickle))
            return super().load(file, allow_pickle, dtype=dtype)

    Recording().load_in_chunks(path, 2, 0, allow_pickle=True)
    assert calls == [(path, True)]


# --- load_meta ------------------------------------------------------------------------


def test_load_meta_returns_the_meta_data_and_empty_samples(tmp_path):
    path = _file(
        tmp_path, [{"iq": SAMPLES, "meta": {"clock": 1e6}}, {"iq": SAMPLES, "meta": {}}]
    )
    parent = Load().load_meta(path)
    assert [dict(s.meta.items()) for s in parent.storages] == [{"clock": 1e6}, {}]
    assert [s.data.shape for s in parent.storages] == [(0, 0), (0, 0)]


# --- what a legacy caller of save sees ------------------------------------------------


def test_save_writes_the_default_layout():
    arrays = _written(_parent((SAMPLES, {"clock": 1e6, "comment": "c"})))
    assert sorted(arrays) == ["count", "format", "iq_0", "meta_0"]
    assert str(arrays["format"]) == FORMAT_ID
    assert int(arrays["count"]) == 1
    np.testing.assert_array_equal(arrays["iq_0"], SAMPLES)
    assert str(arrays["meta_0"]) == _text({"clock": 1e6, "comment": "c"})


def test_save_writes_one_entry_per_storage_in_order():
    parent = _parent(
        (SAMPLES, {"clock": 1e6}),
        (SAMPLES[:2].astype(np.complex128), {"clock": 2e6, "comment": "second"}),
        (SAMPLES[:3], {}),
    )
    arrays = _written(parent)
    assert int(arrays["count"]) == 3
    assert arrays["iq_1"].dtype == np.complex128
    assert [arrays[f"iq_{n}"].shape for n in range(3)] == [(6,), (2,), (3,)]
    assert [str(arrays[f"meta_{n}"]) for n in range(3)] == [
        _text({"clock": 1e6}),
        _text({"clock": 2e6, "comment": "second"}),
        _text({}),
    ]


def test_save_of_no_storage_writes_a_file_with_no_entry():
    parent = ParentStorage()
    parent.storages = []
    arrays = _written(parent)
    assert sorted(arrays) == ["count", "format"]
    assert int(arrays["count"]) == 0


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        pytest.param(SAMPLES, SAMPLES, id="complex64"),
        pytest.param(
            SAMPLES.astype(np.complex128),
            SAMPLES.astype(np.complex128),
            id="complex128",
        ),
        pytest.param(
            np.array([0.1, 0.2]), np.array([0.1, 0.2], dtype=np.complex64), id="float64"
        ),
        pytest.param(
            np.array([1, 2], dtype=np.int16),
            np.array([1, 2], dtype=np.complex64),
            id="int16",
        ),
        pytest.param(
            np.array([True, False]), np.array([1, 0], dtype=np.complex64), id="bool"
        ),
        pytest.param([1 + 2j, 3 - 4j], np.array([1 + 2j, 3 - 4j]), id="list-complex"),
        pytest.param(
            [0.5, 1.5], np.array([0.5, 1.5], dtype=np.complex64), id="list-real"
        ),
        pytest.param(
            np.ones((2, 3), dtype=np.complex64),
            np.ones((2, 3), dtype=np.complex64),
            id="two-dimensional",
        ),
        pytest.param(
            np.zeros(0, dtype=np.complex64),
            np.zeros(0, dtype=np.complex64),
            id="empty",
        ),
    ],
)
def test_save_stores_the_data_it_always_accepted_at_its_precision(data, expected):
    stored = _written(_parent((data, {})))["iq_0"]
    assert stored.dtype == expected.dtype
    assert stored.shape == expected.shape
    np.testing.assert_array_equal(stored, expected)


def test_save_does_not_round_complex128_samples():
    samples = np.array([0.1 + 0.2j, 1 / 3 + 0j])
    stored = _written(_parent((samples, {})))["iq_0"]
    assert stored.dtype == np.complex128
    assert stored.tobytes() == samples.tobytes()


@pytest.mark.parametrize(
    ("dtype", "data", "expected"),
    [
        (np.complex128, np.array([0.1]), np.array([0.1 + 0j])),
        (np.complex64, np.array([0.1 + 0.2j]), np.array([0.1 + 0.2j], np.complex64)),
        (np.complex128, SAMPLES, SAMPLES.astype(np.complex128)),
        (np.complex64, [1 + 2j], np.array([1 + 2j], dtype=np.complex64)),
    ],
    ids=["real-to-complex128", "complex-to-complex64", "complex64-up", "list"],
)
def test_save_casts_to_a_complex_dtype(dtype, data, expected):
    saver = Save()
    saver.dtype = dtype
    stored = _written(_parent((data, {})), saver)["iq_0"]
    assert stored.dtype == expected.dtype
    np.testing.assert_array_equal(stored, expected)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_save_writes_the_split_layout_for_a_real_dtype(dtype):
    samples = np.array([0.1 + 0.2j, 1 / 3 - 0.7j])
    saver = Save()
    saver.dtype = dtype
    arrays = _written(_parent((samples, {"clock": 1e6})), saver)
    assert sorted(arrays) == ["count", "format", "i_0", "meta_0", "q_0"]
    assert str(arrays["format"]) == FORMAT_ID_SPLIT
    assert arrays["i_0"].dtype == dtype and arrays["q_0"].dtype == dtype
    np.testing.assert_array_equal(arrays["i_0"], samples.real.astype(dtype))
    np.testing.assert_array_equal(arrays["q_0"], samples.imag.astype(dtype))


def test_save_splits_real_input_without_going_through_a_smaller_precision():
    saver = Save()
    saver.dtype = np.float64
    arrays = _written(_parent((np.array([0.1, 1 / 3]), {})), saver)
    assert arrays["i_0"].tobytes() == np.array([0.1, 1 / 3]).tobytes()
    assert not arrays["q_0"].any()


def test_save_splits_a_list():
    saver = Save()
    saver.dtype = np.float32
    arrays = _written(_parent(([1 + 2j, 3 + 4j], {})), saver)
    np.testing.assert_array_equal(arrays["i_0"], np.array([1, 3], dtype=np.float32))
    np.testing.assert_array_equal(arrays["q_0"], np.array([2, 4], dtype=np.float32))


def test_the_dtype_of_the_saver_applies_to_every_entry():
    saver = Save()
    saver.dtype = np.float32
    arrays = _written(_parent((SAMPLES, {}), (SAMPLES, {})), saver)
    assert sorted(arrays) == sorted(
        ["count", "format", "i_0", "q_0", "meta_0", "i_1", "q_1", "meta_1"]
    )


META = {
    "type": "SMU-WV",
    "comment": "Test",
    "clock": 1e6,
    "rms": 0.5,
    "samples": 6,
    "raw": b"\x00\x01",
    "pair": (1, 2),
    "array": np.arange(3),
    "scalar": np.float32(1.5),
    "nested": {"a": [1, 2.5, "x"]},
}


def test_save_stores_the_meta_data_as_the_text_of_the_json_encoder():
    arrays = _written(_parent((SAMPLES, META)))
    assert str(arrays["meta_0"]) == _text(META)


def test_save_does_not_rename_or_fold_a_meta_key():
    meta = {
        "level_offs": "1.0,2.0",
        "scalingfactor": 0.5,
        "full_scale_volts": 0.25,
        "marker_mode_1": "ON",
        "clock": 1e6,
    }
    stored = meta_json.loads(str(_written(_parent((SAMPLES, meta)))["meta_0"]))
    assert stored == meta


def test_save_writes_no_clock_for_storages_that_have_none():
    arrays = _written(_parent((SAMPLES, {"comment": "x"})))
    assert str(arrays["meta_0"]) == _text({"comment": "x"})


def test_save_writes_the_default_clock_that_the_default_meta_holds():
    parent = ParentStorage()
    parent.storages[0].data = SAMPLES
    expected = _text(dict(Meta().items()))
    assert str(_written(parent)["meta_0"]) == expected
    assert '"clock": 1000000000.0' in expected


@pytest.mark.parametrize("clock", [None, 0, -1.0, "fast", True, 5])
def test_save_stores_any_clock_value_the_meta_holds(clock):
    arrays = _written(_parent((SAMPLES, {"clock": clock, "comment": "k"})))
    assert str(arrays["meta_0"]) == _text({"clock": clock, "comment": "k"})


def test_save_keeps_the_key_order_of_the_meta_data():
    meta = {"comment": "a", "clock": 1e6, "type": "t"}
    text = str(_written(_parent((SAMPLES, meta)))["meta_0"])
    assert list(meta_json.loads(text)) == ["comment", "clock", "type"]
    assert text == _text(meta)


def test_save_refuses_a_meta_value_that_cannot_be_stored_and_writes_nothing(tmp_path):
    path = tmp_path / "bad.npz"
    parent = _parent((SAMPLES, {"clock": 1e6, "bad": object()}))
    with pytest.raises(TypeError):
        Save().save(str(path), parent)
    assert not path.exists()


def test_save_adds_the_suffix_to_a_bare_path_and_keeps_a_stream_open(tmp_path):
    base = tmp_path / "out"
    Save().save(str(base), _parent((SAMPLES, {})))
    assert (tmp_path / "out.npz").exists()
    buffer = io.BytesIO()
    Save().save(buffer, _parent((SAMPLES, {})))
    assert not buffer.closed


@pytest.mark.parametrize("dtype", [np.int32, "U4"])
def test_save_refuses_a_dtype_that_is_neither_complex_nor_float(dtype):
    saver = Save()
    with pytest.raises(ValueError, match="complex or float"):
        saver.dtype = dtype


def test_save_does_not_change_the_storages():
    parent = _parent((SAMPLES.copy(), {"clock": 1e6, "nested": {"a": [1]}}))
    before = (parent.storages[0].data.copy(), dict(parent.storages[0].meta.items()))
    _written(parent)
    np.testing.assert_array_equal(parent.storages[0].data, before[0])
    assert dict(parent.storages[0].meta.items()) == before[1]


@pytest.mark.parametrize(
    "options", [{"scale": 2.0}, {"gain": 0.5}, {"scale": 3, "gain": 2}]
)
def test_save_warns_that_scale_and_gain_are_ignored_and_writes_the_samples(options):
    with pytest.warns(UserWarning, match="npz stores no gain"):
        arrays = _written(_parent((SAMPLES, {})), **options)
    np.testing.assert_array_equal(arrays["iq_0"], SAMPLES)


def test_the_scale_warning_points_at_the_caller_of_save():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _written(_parent((SAMPLES, {})), scale=2.0)
    (warning,) = [w for w in caught if "npz stores no gain" in str(w.message)]
    assert Path(warning.filename) == Path(__file__)


@pytest.mark.parametrize("options", [{}, {"scale": 1.0}, {"gain": 1.0}, {"gain": None}])
def test_save_does_not_warn_for_the_neutral_scale_and_gain(options):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _written(_parent((SAMPLES, {})), **options)


def test_a_file_that_was_saved_loads_back_the_same(tmp_path):
    meta = {"clock": 2e6, "comment": "round", "samples": 6}
    path = str(tmp_path / "round.npz")
    Save().save(path, _parent((SAMPLES, meta), (SAMPLES[:3], {"clock": 3e6})))
    parent = Load().load(path)
    np.testing.assert_array_equal(parent.storages[0].data, SAMPLES)
    np.testing.assert_array_equal(parent.storages[1].data, SAMPLES[:3])
    assert dict(parent.storages[0].meta.items()) == meta
    assert parent.storages[1].meta["clock"] == 3e6


# --- the legacy classes hold no decode or encode code ---------------------------------


def _tree(name: str) -> ast.Module:
    return ast.parse((SOURCE / name).read_text(encoding="utf-8"))


def _names_used(name: str) -> set[str]:
    tree = _tree(name)
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    return names | {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }


def _code_strings(name: str) -> list[str]:
    """Return the string constants of the module that are not docstrings."""
    tree = _tree(name)
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)):
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                docstrings.add(id(first.value))
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    ]


@pytest.mark.parametrize("name", ["load.py", "save.py"])
def test_the_legacy_modules_do_not_touch_the_archive_or_the_json_text(name):
    used = _names_used(name)
    forbidden = {"savez", "savez_compressed", "dumps", "loads", "meta_json"}
    forbidden |= {"files", "zip", "astype", "result_type", "deepcopy", "frombuffer"}
    forbidden |= {"real", "imag", "NpzFile", "close"}
    assert used & forbidden == set()
    assert "np.load" not in (SOURCE / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ["load.py", "save.py"])
def test_the_entry_layout_is_not_known_to_the_legacy_modules(name):
    layout = [s for s in _code_strings(name) if "iq_" in s or "meta_" in s or "i_" in s]
    assert layout == []
