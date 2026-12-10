"""Behavior of the npz adapter on the typed model.

The adapter reads an npz file into a ``Waveform``, a ``MultiSegmentWaveform`` or a
``MultiChannelWaveform`` and writes any of the three to an npz file. The file holds
one entry per part with its samples and its metadata under the legacy key names. The
legacy ``npz.Load`` and ``npz.Save`` are the reference for the file content and for the
values; the zip container itself carries a wall-clock time stamp, so files are compared
member by member.
"""

from __future__ import annotations

import io
import logging
import subprocess
import sys
import warnings
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from RsWaveform import _registry
from RsWaveform._legacy_view import legacy_view
from RsWaveform.legacy import ParentStorage, Storage
from RsWaveform.legacy.meta import Meta
from RsWaveform.legacy.meta.defaults import DefaultClock
from RsWaveform.model._equality import _same_meta
from RsWaveform.model.meta_mapping import meta_to_legacy
from RsWaveform.model.multi import MultiChannelWaveform, MultiSegmentWaveform
from RsWaveform.model.waveform import Waveform
from RsWaveform.npz import Load as LegacyLoad
from RsWaveform.npz import Save as LegacySave
from RsWaveform.npz import _model as npz_model
from RsWaveform.npz import save as legacy_save_module
from RsWaveform.npz._model import (
    ADAPTER,
    EntryResult,
    SkipReason,
    decode_entries,
    encode,
    read_meta,
)
from RsWaveform.npz._model import decode as _typed_decode


def decode(source: Any, **options: Any) -> Any:
    """Call the adapter with loosely typed arguments, as the tests pass wrong ones."""
    return _typed_decode(source, **options)


def _waveform_of(result: EntryResult) -> Waveform:
    """Return the waveform of a result that must have been read."""
    assert result.waveform is not None, result.error
    return result.waveform


def _loose(value: Any) -> Any:
    """Return ``value`` typed as ``Any``, for metadata dicts and wrong arguments."""
    return dict(value) if isinstance(value, dict) else value


DATA = Path(__file__).parent / "data"
PICKLED_REFERENCE = DATA / "dummy.npz"
ALL_TYPES = (Waveform, MultiSegmentWaveform, MultiChannelWaveform)

NUMERIC_META = {
    "flag": np.bool_(True),
    "count8": np.int8(-128),
    "count64": np.int64(-(2**63)),
    "big_u64": np.uint64(2**64 - 1),
    "half": np.float16(0.1),
    "single": np.float32(0.1),
    "double": np.float64(1 / 3),
    "plain_int": 7,
    "plain_float": 0.1,
    "plain_bool": False,
}


def _samples(count: int = 8, dtype: Any = np.complex128, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.standard_normal(count) + 1j * rng.standard_normal(count)
    return values.astype(dtype)


def _members(content: bytes) -> list[tuple[str, bytes]]:
    """Return the names and the uncompressed bytes of the members of an npz file."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        return [(info.filename, archive.read(info)) for info in archive.infolist()]


def _legacy_parent(*entries: tuple[np.ndarray, dict[str, Any]]) -> ParentStorage:
    parent = ParentStorage()
    storages = []
    for iq, meta in entries:
        storage = Storage()
        storage.data = iq
        storage.meta = Meta(no_defaults=True, **meta)
        storages.append(storage)
    parent.storages = storages
    return parent


def _legacy_npz(parent: ParentStorage, dtype: Any = None, **options: Any) -> bytes:
    saver = LegacySave()
    if dtype is not None:
        saver.dtype = dtype
    out = io.BytesIO()
    saver.save(out, parent, **options)
    return out.getvalue()


def _adapter_npz(waveform: Any, **options: Any) -> bytes:
    out = io.BytesIO()
    encode(out, waveform, **options)
    return out.getvalue()


def _same_file_content(first: bytes, second: bytes) -> None:
    assert _members(first) == _members(second)


def _write(tmp_path: Path, parent: ParentStorage, name: str = "x.npz") -> str:
    path = str(tmp_path / name)
    LegacySave().save(path, parent)
    return path


def _assert_matches_storage(part: Waveform, storage: Storage) -> None:
    assert part.iq.dtype == storage.data.dtype
    np.testing.assert_array_equal(part.iq, storage.data)
    legacy_meta = dict(storage.meta.items())
    if "clock" in legacy_meta:
        # The clock is the field of the part, not a key of its meta.
        assert part.clock == legacy_meta.pop("clock")
    else:
        assert isinstance(part.clock, DefaultClock)
    assert _same_meta(part.meta, legacy_meta)
    assert part.meta.keys() == legacy_meta.keys()


def _save_entries(path: Path, entries: list[dict[str, Any]], **arrays: Any) -> str:
    """Write a file of the 0.5 layout: a pickled list of dicts."""
    np.savez(path, storages=np.array(entries, dtype=object), **arrays)
    return str(path)


def _meta_text(**meta: Any) -> Any:
    from RsWaveform.npz import meta_json

    return np.array(meta_json.dumps(meta))


# --- the adapter object ---------------------------------------------------------------


def test_adapter_is_named_npz_and_accepts_all_three_types():
    assert ADAPTER.name == "npz"
    assert ADAPTER.accepted_types == ALL_TYPES


def test_adapter_holds_the_module_functions():
    assert ADAPTER.decode is _typed_decode
    assert ADAPTER.encode is encode
    assert ADAPTER.read_meta is read_meta


def test_adapter_can_be_registered_and_looked_up():
    _registry.register_adapter(ADAPTER)
    try:
        assert _registry.get_adapter("npz") is ADAPTER
    finally:
        _registry.unregister_adapter("npz")


def test_importing_the_package_does_not_register_the_adapter():
    assert "npz" not in _registry.adapter_names()


def test_format_ids_equal_the_ids_of_the_legacy_saver():
    assert npz_model.FORMAT_ID == legacy_save_module.FORMAT_ID
    assert npz_model.FORMAT_ID_SPLIT == legacy_save_module.FORMAT_ID_SPLIT


def test_importing_the_adapter_module_with_warnings_as_errors_is_silent():
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-W", "error", "-c", "import RsWaveform.npz._model"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


# --- decode: values equal the legacy loader -------------------------------------------


def test_decode_pickled_reference_file_equals_legacy_load():
    legacy = LegacyLoad().load(str(PICKLED_REFERENCE), allow_pickle=True)
    waveform = decode(str(PICKLED_REFERENCE), allow_pickle=True)
    assert type(waveform) is Waveform
    _assert_matches_storage(waveform, legacy.storages[0])
    assert waveform.clock == 100000000.0
    assert type(waveform.clock) is float


def test_decode_pickled_reference_file_with_a_dtype_equals_legacy_load():
    loader = LegacyLoad()
    loader.dtype = np.float16
    legacy = loader.load(str(PICKLED_REFERENCE), allow_pickle=True)
    waveform = decode(str(PICKLED_REFERENCE), allow_pickle=True, dtype=np.float16)
    assert waveform.iq.dtype == np.complex64
    _assert_matches_storage(waveform, legacy.storages[0])


def test_decode_refuses_a_pickled_file_unless_allowed():
    with pytest.raises(ValueError, match="allow_pickle=True") as adapter:
        decode(str(PICKLED_REFERENCE))
    with pytest.raises(ValueError, match="allow_pickle=True") as legacy:
        LegacyLoad().load(str(PICKLED_REFERENCE))
    assert str(adapter.value) == str(legacy.value)


def test_decode_passes_allow_pickle_to_numpy(monkeypatch, tmp_path):
    path = _write(tmp_path, _legacy_parent((_samples(), {"clock": 1e6})))
    seen: list[Any] = []
    real_load = np.load

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("allow_pickle"))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(np, "load", spy)
    decode(path)
    decode(path, allow_pickle=True)
    decode(path, allow_pickle=False)
    assert seen == [False, True, False]


def test_decode_allow_pickle_is_the_only_difference_for_an_object_array(tmp_path):
    path = str(tmp_path / "evil.npz")
    np.savez(
        path,
        format=np.array("rswaveform-npz-2"),
        count=np.array(1),
        i_0=np.array([{"x": 1}], dtype=object),
    )
    with pytest.raises(ValueError, match="allow_pickle"):
        decode(path)
    with pytest.raises(ValueError, match="not numbers"):
        decode(path, allow_pickle=True)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_decode_round_trips_a_legacy_file_bit_exactly(tmp_path, dtype):
    iq = _samples(64, dtype)
    meta = {"clock": 2e6, "comment": "legacy", "samples": 64}
    path = _write(tmp_path, _legacy_parent((iq, meta)))
    waveform = decode(path)
    legacy = LegacyLoad().load(path)
    _assert_matches_storage(waveform, legacy.storages[0])
    assert waveform.iq.dtype == dtype
    np.testing.assert_array_equal(waveform.iq, iq)
    assert waveform.clock == 2e6
    assert waveform.meta == {"comment": "legacy", "samples": 64}


def test_decode_accepts_a_path_object_and_a_stream(tmp_path):
    path = _write(tmp_path, _legacy_parent((_samples(), {"clock": 1e6})))
    by_str = decode(path)
    by_path = decode(Path(path))
    with open(path, "rb") as handle:
        by_stream = decode(handle)
    assert by_str == by_path == by_stream


def test_decode_split_layout_with_every_float_dtype_equals_legacy(tmp_path):
    for dtype, expected in [
        (np.float16, np.complex64),
        (np.float32, np.complex64),
        (np.float64, np.complex128),
    ]:
        path = str(tmp_path / f"{np.dtype(dtype).name}.npz")
        saver = LegacySave()
        saver.dtype = dtype
        saver.save(path, _legacy_parent((_samples(), {"clock": 1e6})))
        waveform = decode(path)
        assert waveform.iq.dtype == expected
        _assert_matches_storage(waveform, LegacyLoad().load(path).storages[0])


@pytest.mark.parametrize(
    "dtype", [np.complex64, np.complex128, np.float16, np.float32, np.float64]
)
def test_decode_explicit_dtype_equals_the_legacy_loader_dtype(tmp_path, dtype):
    path = _write(tmp_path, _legacy_parent((_samples(), {"clock": 1e6})))
    loader = LegacyLoad()
    loader.dtype = dtype
    expected = loader.load(path).storages[0]
    waveform = decode(path, dtype=dtype)
    assert waveform.iq.dtype == expected.data.dtype
    np.testing.assert_array_equal(waveform.iq, expected.data)


@pytest.mark.parametrize("dtype", [np.int16, np.bool_, object, "U3"])
def test_decode_rejects_a_dtype_that_is_neither_complex_nor_float(dtype, tmp_path):
    path = _write(tmp_path, _legacy_parent((_samples(), {"clock": 1e6})))
    with pytest.raises(ValueError, match="dtype"):
        decode(path, dtype=dtype)


def test_decode_split_file_written_by_a_previous_version(tmp_path):
    path = str(tmp_path / "x.npz")
    np.savez(
        path,
        format=np.array("rswaveform-npz-2"),
        count=np.array(1),
        i_0=np.array([0.25, 0.5], dtype=np.float32),
        q_0=np.array([-0.75, 1.0], dtype=np.float32),
        meta_0=np.array("{}"),
    )
    waveform = decode(path)
    assert waveform.iq.dtype == np.complex64
    np.testing.assert_array_equal(waveform.iq, np.array([0.25 - 0.75j, 0.5 + 1j]))


def test_decode_split_entry_without_q_values_has_zero_imaginary_parts(tmp_path):
    path = str(tmp_path / "x.npz")
    np.savez(
        path,
        format=np.array("rswaveform-npz-2"),
        count=np.array(1),
        i_0=np.array([0.25, 0.5], dtype=np.float32),
        meta_0=np.array("{}"),
    )
    np.testing.assert_array_equal(decode(path).iq, np.array([0.25, 0.5], np.complex64))


def test_decode_pickled_entry_with_integer_values_matches_legacy(tmp_path):
    path = _save_entries(
        tmp_path / "ints.npz", [{"i": np.array([1, 2]), "q": None, "meta": {}}]
    )
    legacy = LegacyLoad().load(path, allow_pickle=True).storages[0]
    waveform = decode(path, allow_pickle=True)
    np.testing.assert_array_equal(waveform.iq, legacy.data)
    assert waveform.iq.dtype == legacy.data.dtype


def test_decode_pickled_complex_entry_matches_legacy(tmp_path):
    iq = _samples(3, np.complex64)
    path = _save_entries(tmp_path / "iq.npz", [{"iq": iq, "meta": {"clock": 3e6}}])
    legacy = LegacyLoad().load(path, allow_pickle=True).storages[0]
    waveform = decode(path, allow_pickle=True)
    _assert_matches_storage(waveform, legacy)


def test_decode_pickled_real_iq_entry_becomes_complex(tmp_path):
    path = _save_entries(
        tmp_path / "real.npz",
        [{"iq": np.array([0.5, 1.5], dtype=np.float32), "meta": {"clock": 1e6}}],
    )
    waveform = decode(path, allow_pickle=True)
    assert waveform.iq.dtype == np.complex64
    np.testing.assert_array_equal(waveform.iq, np.array([0.5, 1.5], np.complex64))


def test_decode_closes_the_archive(monkeypatch, tmp_path):
    path = _write(tmp_path, _legacy_parent((_samples(), {"clock": 1e6})))
    archives: list[Any] = []
    real_load = np.load

    def spy(*args: Any, **kwargs: Any) -> Any:
        archives.append(real_load(*args, **kwargs))
        return archives[-1]

    monkeypatch.setattr(np, "load", spy)
    decode(path)
    assert archives[0].fid is None


def test_decode_closes_the_archive_when_the_file_is_refused(monkeypatch, tmp_path):
    path = str(tmp_path / "evil.npz")
    np.savez(
        path,
        format=np.array("rswaveform-npz-2"),
        count=np.array(1),
        i_0=np.array([{"x": 1}], dtype=object),
    )
    archives: list[Any] = []
    real_load = np.load

    def spy(*args: Any, **kwargs: Any) -> Any:
        archives.append(real_load(*args, **kwargs))
        return archives[-1]

    monkeypatch.setattr(np, "load", spy)
    with pytest.raises(ValueError):
        decode(path)
    assert archives[0].fid is None


# --- decode: metadata and clock -------------------------------------------------------


def test_decode_meta_is_a_new_plain_dict_with_the_stored_values(tmp_path):
    meta = {
        "clock": 1e6,
        "date": datetime(2024, 5, 6, 7, 8, 9),
        "tags": [("a", b"\x00")],
    }
    path = _write(tmp_path, _legacy_parent((_samples(), meta)))
    first, second = decode(path), decode(path)
    assert type(first.meta) is dict
    assert first.meta == {key: value for key, value in meta.items() if key != "clock"}
    assert first.meta is not second.meta
    first.meta["comment"] = "changed"
    assert "comment" not in second.meta


def test_decode_numeric_scalar_meta_keeps_its_type(tmp_path):
    meta = {"clock": 1e6, **NUMERIC_META}
    path = _write(tmp_path, _legacy_parent((_samples(), meta)))
    loaded = decode(path).meta
    for key, value in NUMERIC_META.items():
        assert type(loaded[key]) is type(value), key
        assert loaded[key] == value, key


def test_decode_scalar_meta_is_not_equal_to_a_python_float_after_a_round_trip(tmp_path):
    # npz loads a numpy scalar as a numpy scalar and a Python float as a float; equality
    # of the model compares an array only with an array, so the types must be kept.
    meta = {"clock": 1e6, "gain": np.float32(0.5), "level": 0.5}
    path = _write(tmp_path, _legacy_parent((_samples(), meta)))
    loaded = decode(path).meta
    assert type(loaded["gain"]) is np.float32
    assert type(loaded["level"]) is float


def test_decode_clock_is_the_stored_clock_and_is_not_in_the_meta(tmp_path):
    path = _write(tmp_path, _legacy_parent((_samples(), {"clock": np.float32(2e6)})))
    waveform = decode(path)
    assert type(waveform.clock) is np.float32
    assert waveform.clock == np.float32(2e6)
    assert "clock" not in waveform.meta


def test_decode_file_without_a_clock_gets_the_default_clock(tmp_path):
    path = _write(tmp_path, _legacy_parent((_samples(), {"comment": "no clock"})))
    waveform = decode(path)
    assert type(waveform.clock) is DefaultClock
    assert waveform.clock == 1e9
    assert "clock" not in waveform.meta
    assert waveform.meta == {"comment": "no clock"}


def test_decode_file_with_a_stored_clock_never_gets_the_default_clock(tmp_path):
    path = _write(tmp_path, _legacy_parent((_samples(), {"clock": 1e9})))
    assert type(decode(path).clock) is float


@pytest.mark.parametrize("clock", [0.0, -1e6, float("nan"), float("inf"), None, "1e6"])
def test_decode_invalid_stored_clock_raises_value_error_naming_the_entry(
    tmp_path, clock
):
    path = _write(
        tmp_path,
        _legacy_parent((_samples(), {"clock": 1e6}), (_samples(), {"clock": clock})),
    )
    with pytest.raises(ValueError, match=r"entry 1.*clock"):
        decode(path)


# --- decode: entries and the model type ---------------------------------------


def _two_segments(tmp_path: Path) -> tuple[str, list[np.ndarray]]:
    first, second = _samples(8, np.complex64, 1), _samples(5, np.complex128, 2)
    path = _write(
        tmp_path,
        _legacy_parent(
            (first, {"clock": 1e6, "comment": "a"}), (second, {"clock": 2e6})
        ),
    )
    return path, [first, second]


def test_decode_one_entry_gives_a_waveform(tmp_path):
    path = _write(tmp_path, _legacy_parent((_samples(), {"clock": 1e6})))
    assert type(decode(path)) is Waveform


def test_decode_several_entries_give_a_multi_segment_waveform_in_order(tmp_path):
    path, expected = _two_segments(tmp_path)
    loaded = decode(path)
    assert type(loaded) is MultiSegmentWaveform
    assert loaded.meta == {}
    assert [part.iq.dtype for part in loaded.parts] == [np.complex64, np.complex128]
    for part, iq in zip(loaded.parts, expected, strict=True):
        np.testing.assert_array_equal(part.iq, iq)
    assert [part.clock for part in loaded.parts] == [1e6, 2e6]
    assert loaded.parts[0].meta == {"comment": "a"}


def test_decode_as_type_multi_segment_wraps_a_single_entry(tmp_path):
    path = _write(tmp_path, _legacy_parent((_samples(), {"clock": 1e6})))
    loaded = decode(path, as_type=MultiSegmentWaveform)
    assert type(loaded) is MultiSegmentWaveform
    assert len(loaded) == 1


def test_decode_as_type_waveform_of_a_single_entry(tmp_path):
    path = _write(tmp_path, _legacy_parent((_samples(), {"clock": 1e6})))
    assert type(decode(path, as_type=Waveform)) is Waveform


def test_decode_as_type_waveform_of_several_entries_raises_value_error(tmp_path):
    path, _ = _two_segments(tmp_path)
    with pytest.raises(ValueError, match=r"2 entries.*Waveform"):
        decode(path, as_type=Waveform)


def test_decode_as_type_multi_channel_checks_the_channels(tmp_path):
    iq = _samples(6, np.complex64)
    good = _write(
        tmp_path,
        _legacy_parent((iq, {"clock": 1e6}), (iq * 2, {"clock": 1e6})),
        "good.npz",
    )
    channels = decode(good, as_type=MultiChannelWaveform)
    assert type(channels) is MultiChannelWaveform
    assert len(channels) == 2
    bad_length = _write(
        tmp_path,
        _legacy_parent((iq, {"clock": 1e6}), (iq[:3], {"clock": 1e6})),
        "len.npz",
    )
    with pytest.raises(ValueError, match="channel 1"):
        decode(bad_length, as_type=MultiChannelWaveform)
    bad_clock = _write(
        tmp_path,
        _legacy_parent((iq, {"clock": 1e6}), (iq, {"clock": 2e6})),
        "clock.npz",
    )
    with pytest.raises(ValueError, match="clock"):
        decode(bad_clock, as_type=MultiChannelWaveform)


def test_decode_as_type_accepts_a_subclass(tmp_path):
    class Segments(MultiSegmentWaveform):
        pass

    class Single(Waveform):
        pass

    path, _ = _two_segments(tmp_path)
    assert type(decode(path, as_type=Segments)) is Segments
    one = _write(tmp_path, _legacy_parent((_samples(), {"clock": 1e6})), "one.npz")
    assert type(decode(one, as_type=Single)) is Single


@pytest.mark.parametrize("as_type", [int, ParentStorage, "Waveform", np.ndarray, 3])
def test_decode_as_type_must_be_a_model_type(tmp_path, as_type):
    path = _write(tmp_path, _legacy_parent((_samples(), {"clock": 1e6})))
    with pytest.raises(TypeError, match="as_type"):
        decode(path, as_type=as_type)


def test_decode_no_entries_is_not_compliant_like_the_legacy_loader(tmp_path):
    path = str(tmp_path / "unrelated.npz")
    np.savez(path, unrelated=np.array(1))
    with pytest.raises(ValueError, match="not compliant") as adapter:
        decode(path)
    with pytest.raises(ValueError, match="not compliant") as legacy:
        LegacyLoad().load(path)
    assert str(adapter.value) == str(legacy.value)


def test_decode_zero_entries_is_not_compliant(tmp_path):
    path = str(tmp_path / "none.npz")
    np.savez(path, format=np.array("rswaveform-npz-3"), count=np.array(0))
    with pytest.raises(ValueError, match="not compliant"):
        decode(path)


def _malformed_files(tmp_path: Path) -> dict[str, str]:
    files: dict[str, str] = {}

    def add(name: str, **arrays: Any) -> None:
        files[name] = str(tmp_path / f"{name}.npz")
        np.savez(files[name], **arrays)

    add("unknown_format", format=np.array("rswaveform-npz-9"), count=np.array(0))
    add(
        "real_in_complex_entry",
        format=np.array("rswaveform-npz-3"),
        count=np.array(1),
        iq_0=np.array([1.0, 2.0]),
        meta_0=np.array("{}"),
    )
    add(
        "count_too_large",
        format=np.array("rswaveform-npz-3"),
        count=np.array(3),
        iq_0=np.array([1j]),
        meta_0=np.array("{}"),
    )
    add(
        "count_negative",
        format=np.array("rswaveform-npz-3"),
        count=np.array(-1),
        iq_0=np.array([1j]),
    )
    for index, text in enumerate(
        ["{not json", "[1, 2]", '{"a": {"__ndarray__": [{"x": 1}], "dtype": "O"}}']
    ):
        add(
            f"bad_meta_{index}",
            format=np.array("rswaveform-npz-2"),
            count=np.array(1),
            i_0=np.array([0.0]),
            meta_0=np.array(text),
        )
    return files


@pytest.mark.parametrize(
    "name",
    [
        "unknown_format",
        "real_in_complex_entry",
        "count_too_large",
        "count_negative",
        "bad_meta_0",
        "bad_meta_1",
        "bad_meta_2",
    ],
)
def test_decode_malformed_file_raises_the_error_of_the_legacy_loader(tmp_path, name):
    path = _malformed_files(tmp_path)[name]
    with pytest.raises(ValueError) as legacy:
        LegacyLoad().load(path)
    with pytest.raises(ValueError) as adapter:
        decode(path)
    assert type(adapter.value) is type(legacy.value)
    assert str(adapter.value) == str(legacy.value)


# --- decode: entries that cannot be read --------------------------------------


def _file_with_skipped_entries(tmp_path: Path) -> tuple[str, list[np.ndarray]]:
    good_first, good_last = _samples(4, np.complex64, 1), _samples(6, np.complex64, 2)
    path = _save_entries(
        tmp_path / "skip.npz",
        [
            {"iq": good_first, "meta": {"clock": 1e6}},
            {"i": None},
            {"i": np.array([1, 2]), "q": np.array([3, 4, 5])},
            {"iq": good_last, "meta": {"clock": 2e6}},
        ],
    )
    return path, [good_first, good_last]


def test_decode_raises_for_an_unreadable_entry_and_names_its_index(tmp_path):
    path, _ = _file_with_skipped_entries(tmp_path)
    with pytest.raises(ValueError, match=r"entry 1 cannot be read: no i values"):
        decode(path, allow_pickle=True)


def test_decode_names_the_second_kind_of_unreadable_entry(tmp_path):
    path = _save_entries(
        tmp_path / "lengths.npz",
        [
            {"iq": _samples(4), "meta": {"clock": 1e6}},
            {"i": np.array([1, 2]), "q": np.array([3, 4, 5])},
        ],
    )
    with pytest.raises(ValueError, match=r"entry 1 cannot be read: i value and q"):
        decode(path, allow_pickle=True)


def test_decode_does_not_log_for_an_unreadable_entry_it_raises_for(tmp_path, caplog):
    path, _ = _file_with_skipped_entries(tmp_path)
    with caplog.at_level(logging.WARNING), pytest.raises(ValueError):
        decode(path, allow_pickle=True)
    assert caplog.text == ""


def test_decode_loads_a_pickled_file_with_several_entries(tmp_path):
    path = _save_entries(
        tmp_path / "several.npz",
        [
            {"iq": _samples(4, np.complex64, 1), "meta": {"clock": 1e6}},
            {"iq": _samples(6, np.complex64, 2), "meta": {"clock": 2e6}},
        ],
    )
    assert len(decode(path, allow_pickle=True)) == 2


# --- decode_entries: every entry by its index ---------------------------------


def test_decode_entries_keeps_the_index_of_an_unreadable_middle_entry(tmp_path):
    first, last = _samples(4, np.complex64, 1), _samples(6, np.complex64, 2)
    path = _save_entries(
        tmp_path / "middle.npz",
        [
            {"iq": first, "meta": {"clock": 1e6}},
            {"i": None},
            {"iq": last, "meta": {"clock": 3e6}},
        ],
    )
    results = decode_entries(path, allow_pickle=True)
    assert [result.index for result in results] == [0, 1, 2]
    assert [result.waveform is None for result in results] == [False, True, False]
    assert results[1].error == "no i values are in it"
    assert results[0].error is None and results[2].error is None
    np.testing.assert_array_equal(_waveform_of(results[0]).iq, first)
    np.testing.assert_array_equal(_waveform_of(results[2]).iq, last)
    assert _waveform_of(results[2]).clock == 3e6


def test_decode_entries_reports_the_reason_of_each_unreadable_entry(tmp_path):
    path, good = _file_with_skipped_entries(tmp_path)
    results = decode_entries(path, allow_pickle=True)
    assert [result.index for result in results] == [0, 1, 2, 3]
    assert [result.error for result in results] == [
        None,
        "no i values are in it",
        "i value and q value lengths are not identical",
        None,
    ]
    np.testing.assert_array_equal(_waveform_of(results[0]).iq, good[0])
    np.testing.assert_array_equal(_waveform_of(results[3]).iq, good[1])


def test_decode_entries_of_a_file_with_only_unreadable_entries_reports_all(tmp_path):
    path = _save_entries(tmp_path / "all.npz", [{"i": None}, {"i": None}])
    results = decode_entries(path, allow_pickle=True)
    assert [(r.index, r.waveform) for r in results] == [(0, None), (1, None)]
    assert [r.error for r in results] == ["no i values are in it"] * 2


def test_decode_entries_reports_an_entry_that_the_model_rejects(tmp_path):
    good = _samples(4, np.complex64, 1)
    path = _write(
        tmp_path,
        _legacy_parent((good, {"clock": 1e6}), (_samples(), {"clock": 0.0})),
    )
    first, second = decode_entries(path)
    assert first.error is None and second.waveform is None
    assert "clock" in str(second.error)
    assert second.index == 1


def test_decode_entries_logs_the_same_warnings_as_the_legacy_loader(tmp_path, caplog):
    path = _split_file_with_skipped_entries(tmp_path)
    with caplog.at_level(logging.WARNING):
        LegacyLoad().load(path)
    legacy = list(caplog.record_tuples)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        decode_entries(path)
    assert caplog.record_tuples == legacy
    assert len(legacy) == 2


def test_decode_entries_applies_dtype_and_window_to_the_readable_entries(tmp_path):
    iq = _samples(10, np.complex128)
    path = _save_entries(
        tmp_path / "window.npz",
        [{"i": None}, {"iq": iq, "meta": {"clock": 1e6}}],
    )
    results = decode_entries(
        path, allow_pickle=True, dtype=np.complex64, offset=2, count=3
    )
    assert results[0].waveform is None
    window = _waveform_of(results[1]).iq
    assert window.dtype == np.complex64
    np.testing.assert_array_equal(window, iq[2:5].astype(np.complex64))


def test_decode_entries_matches_decode_for_a_file_without_unreadable_entries(
    tmp_path,
):
    path, _ = _two_segments(tmp_path)
    results = decode_entries(path)
    assert [result.error for result in results] == [None, None]
    assert [r.waveform for r in results] == list(decode(path).parts)


def test_decode_entries_refuses_a_pickled_file_without_allow_pickle(tmp_path):
    path, _ = _file_with_skipped_entries(tmp_path)
    with pytest.raises(ValueError, match="allow_pickle"):
        decode_entries(path)


def test_decode_entries_gives_the_legacy_warning_of_a_skipped_entry(tmp_path, caplog):
    path, _ = _file_with_skipped_entries(tmp_path)
    with caplog.at_level(logging.WARNING):
        results = decode_entries(path, allow_pickle=True)
    logged = [record[2] for record in caplog.record_tuples]
    assert [r.warning for r in results] == [None, logged[0], logged[1], None]
    assert [r.stored is None for r in results] == [False, True, True, False]


# --- decode_entries: an entry that the model rejects keeps its data -------------------


def _legacy_result_of(results: list[EntryResult]) -> ParentStorage:
    """Rebuild the legacy result from entry results, as a thin wrapper would."""
    parent = ParentStorage(number_of_storages=len(results))
    for result in results:
        if result.reason is SkipReason.NOT_NUMBERS:
            raise TypeError(result.error)  # the legacy loader crashes here
        if result.stored is None:
            continue  # the placeholder of the parent stays at this index
        storage = Storage()
        storage.data = result.stored.iq
        storage.meta = Meta(no_defaults=True, **result.stored.meta)
        parent.storages[result.index] = storage
    return parent


def _assert_same_legacy_content(first: ParentStorage, second: ParentStorage) -> None:
    assert len(first.storages) == len(second.storages)
    for left, right in zip(first.storages, second.storages, strict=True):
        assert left.data.dtype == right.data.dtype
        assert left.data.shape == right.data.shape
        np.testing.assert_array_equal(left.data, right.data)
        assert dict(left.meta.items()) == dict(right.meta.items())


def _file_with_rejected_entry(tmp_path: Path, kind: str) -> str:
    if kind == "two_dimensional":
        return _two_dimensional_file(tmp_path)
    return _file_with_clock(
        tmp_path,
        kind,
        {
            "clock_zero": "0",
            "clock_null": "null",
            "clock_text": '"fast"',
        }[kind],
    )


REJECTED_KINDS = ["clock_zero", "clock_null", "clock_text", "two_dimensional"]


@pytest.mark.parametrize("kind", REJECTED_KINDS)
def test_decode_entries_reports_a_rejected_entry_with_the_data_the_legacy_loader_keeps(
    tmp_path, kind, caplog
):
    path = _file_with_rejected_entry(tmp_path, kind)
    with caplog.at_level(logging.WARNING):
        (result,) = decode_entries(path)
    assert result.waveform is None
    assert result.error
    assert result.warning is None
    assert caplog.text == ""
    assert result.stored is not None
    legacy = LegacyLoad().load(path).storages[0]
    np.testing.assert_array_equal(result.stored.iq, legacy.data)
    assert result.stored.iq.shape == legacy.data.shape
    assert result.stored.meta == dict(legacy.meta.items())


@pytest.mark.parametrize("kind", REJECTED_KINDS)
@pytest.mark.parametrize("dtype", [None, np.complex128, np.float32])
def test_a_thin_wrapper_over_decode_entries_reproduces_the_legacy_load(
    tmp_path, kind, dtype
):
    path = _file_with_rejected_entry(tmp_path, kind)
    legacy = LegacyLoad().load(path, dtype=dtype)
    _assert_same_legacy_content(
        _legacy_result_of(decode_entries(path, dtype=dtype)), legacy
    )


def test_the_stored_clock_is_the_raw_value_of_the_file(tmp_path):
    clocks = {}
    for kind, expected in (
        ("clock_zero", 0),
        ("clock_null", None),
        ("clock_text", "fast"),
    ):
        path = _file_with_rejected_entry(tmp_path, kind)
        (result,) = decode_entries(path)
        assert result.stored is not None
        clocks[kind] = result.stored.meta["clock"]
        assert clocks[kind] == expected
        assert type(clocks[kind]) is type(expected)


def test_decode_rejects_the_entries_that_decode_entries_keeps_as_stored(tmp_path):
    for kind in REJECTED_KINDS:
        path = _file_with_rejected_entry(tmp_path, kind)
        with pytest.raises(ValueError, match="entry 0 cannot be read"):
            decode(path)


def test_a_thin_wrapper_reproduces_the_legacy_load_of_a_file_with_mixed_entries(
    tmp_path,
):
    path = str(tmp_path / "mixed.npz")
    np.savez(
        path,
        format=np.array("rswaveform-npz-3"),
        count=np.array(5),
        iq_0=_samples(4, np.complex64, 1),
        meta_0=_meta_text(clock=0.0),
        meta_1=_meta_text(clock=1e6),  # no samples: the legacy loader skips it
        i_2=np.array([1.0, 2.0]),
        q_2=np.array([3.0, 4.0]),
        meta_2=_meta_text(x=1),
        iq_3=np.zeros((2, 2), np.complex64),
        meta_3=_meta_text(clock=None),
        i_4=np.array([1, 2]),
        q_4=np.array([3, 4, 5]),  # different lengths: skipped
    )
    results = decode_entries(path)
    assert [r.stored is None for r in results] == [False, True, False, False, True]
    assert [r.waveform is None for r in results] == [True, True, False, True, True]
    wrapped = _legacy_result_of(results)
    legacy = LegacyLoad().load(path)
    assert len(wrapped.storages) == len(legacy.storages) == 5
    for left, right in zip(wrapped.storages, legacy.storages, strict=True):
        assert left.data.dtype == right.data.dtype
        assert left.data.shape == right.data.shape
        np.testing.assert_array_equal(left.data, right.data)
        assert dict(left.meta.items()) == dict(right.meta.items())


def test_a_pickled_entry_with_real_samples_keeps_them_in_stored_and_widens_the_waveform(
    tmp_path,
):
    values = np.array([1.0, 2.0, 3.0])
    path = _save_entries(
        tmp_path / "real.npz", [{"iq": values, "meta": {"clock": 1e6}}]
    )
    (result,) = decode_entries(path, allow_pickle=True)
    assert result.stored is not None and result.waveform is not None
    assert result.stored.iq.dtype == np.float64
    assert result.waveform.iq.dtype == np.complex128
    np.testing.assert_array_equal(
        result.stored.iq, LegacyLoad().load(path, allow_pickle=True).storages[0].data
    )


def test_stored_applies_the_window_like_the_waveform(tmp_path):
    iq = _samples(10)
    path = _write(tmp_path, _legacy_parent((iq, {"clock": 0.0})))
    (result,) = decode_entries(path, offset=2, count=3)
    assert result.waveform is None and result.stored is not None
    np.testing.assert_array_equal(result.stored.iq, iq[2:5])


def test_stored_meta_is_a_copy_of_the_stored_dict(tmp_path):
    path = _write(tmp_path, _legacy_parent((_samples(), {"clock": 1e6, "k": [1]})))
    (result,) = decode_entries(path)
    assert result.stored is not None and result.waveform is not None
    # The stored entry is the file as it is, with the clock key; the waveform
    # holds the clock as its field.
    assert result.stored.meta == {**result.waveform.meta, "clock": 1e6}
    assert result.stored.meta is not result.waveform.meta


def _split_file_with_skipped_entries(tmp_path: Path) -> str:
    path = str(tmp_path / "skip_split.npz")
    np.savez(
        path,
        format=np.array("rswaveform-npz-2"),
        count=np.array(3),
        meta_0=np.array("{}"),
        i_1=np.array([1.0, 2.0]),
        q_1=np.array([3.0, 4.0, 5.0]),
        i_2=np.array([6.0]),
        q_2=np.array([7.0]),
    )
    return path


def test_decode_entries_logs_the_legacy_warnings_of_a_split_file(tmp_path, caplog):
    path = _split_file_with_skipped_entries(tmp_path)
    with caplog.at_level(logging.WARNING):
        decode_entries(path)
    records = caplog.record_tuples
    assert len(records) == 2
    assert "index 0" in records[0][2] and "no i values" in records[0][2]
    assert "index 1" in records[1][2] and "lengths are not identical" in records[1][2]


def test_decode_entries_gives_the_readable_entry_of_a_split_file_at_its_index(
    tmp_path,
):
    results = decode_entries(_split_file_with_skipped_entries(tmp_path))
    assert [result.waveform is None for result in results] == [True, True, False]
    np.testing.assert_array_equal(
        _waveform_of(results[2]).iq, np.array([6 + 7j], np.complex64)
    )


def test_decode_split_file_with_an_unreadable_entry_raises_with_its_index(tmp_path):
    with pytest.raises(ValueError, match=r"entry 0 cannot be read: no i values"):
        decode(_split_file_with_skipped_entries(tmp_path))


def test_decode_file_with_only_unreadable_entries_raises_value_error(tmp_path):
    path = _save_entries(tmp_path / "all.npz", [{"i": None}, {"i": None}])
    with pytest.raises(ValueError, match=r"entry 0 cannot be read"):
        decode(path, allow_pickle=True)


# --- decode: offset and count -------------------------------------------------


def test_decode_offset_and_count_equal_the_legacy_chunk_load(tmp_path):
    iq = (np.arange(10) + 1j * np.arange(10, 20)).astype(np.complex128)
    path = _write(tmp_path, _legacy_parent((iq, {"clock": 1e6})))
    expected = LegacyLoad().load_in_chunks(path, 4, 3).storages[0]
    waveform = decode(path, offset=3, count=4)
    _assert_matches_storage(waveform, expected)
    np.testing.assert_array_equal(waveform.iq, iq[3:7])


def test_decode_offset_and_count_apply_to_every_entry(tmp_path):
    first, second = _samples(9, seed=1), _samples(7, seed=2)
    path = _write(
        tmp_path,
        _legacy_parent((first, {"clock": 1e6}), (second, {"clock": 2e6})),
    )
    loaded = decode(path, offset=2, count=5)
    np.testing.assert_array_equal(loaded.parts[0].iq, first[2:7])
    np.testing.assert_array_equal(loaded.parts[1].iq, second[2:7])


def test_decode_offset_alone_reads_to_the_end_and_count_alone_from_the_start(tmp_path):
    iq = _samples(10)
    path = _write(tmp_path, _legacy_parent((iq, {"clock": 1e6})))
    np.testing.assert_array_equal(decode(path, offset=4).iq, iq[4:])
    np.testing.assert_array_equal(decode(path, count=3).iq, iq[:3])
    assert decode(path, offset=10).iq.shape == (0,)


def test_decode_window_beyond_the_data_raises_the_error_of_the_legacy_loader(tmp_path):
    path = _write(tmp_path, _legacy_parent((_samples(10), {"clock": 1e6})))
    with pytest.raises(ValueError, match="greater than length") as legacy:
        LegacyLoad().load_in_chunks(path, 5, 8)
    with pytest.raises(ValueError, match="greater than length") as adapter:
        decode(path, offset=8, count=5)
    assert str(adapter.value) == str(legacy.value)


def test_decode_window_that_ends_exactly_at_the_end_is_valid(tmp_path):
    iq = _samples(10)
    path = _write(tmp_path, _legacy_parent((iq, {"clock": 1e6})))
    np.testing.assert_array_equal(decode(path, offset=6, count=4).iq, iq[6:])


def test_decode_offset_past_the_end_without_a_count_raises_value_error(tmp_path):
    path = _write(tmp_path, _legacy_parent((_samples(10), {"clock": 1e6})))
    with pytest.raises(ValueError, match="offset 11"):
        decode(path, offset=11)


@pytest.mark.parametrize("option", ["offset", "count"])
def test_decode_accepts_none_for_each_window_value_independently(tmp_path, option):
    iq = _samples(10)
    path = _write(tmp_path, _legacy_parent((iq, {"clock": 1e6})))
    np.testing.assert_array_equal(decode(path, **{option: None}).iq, iq)
    np.testing.assert_array_equal(decode(path, offset=None, count=None).iq, iq)
    np.testing.assert_array_equal(decode(path, offset=None, count=4).iq, iq[:4])


def test_decode_entries_accepts_none_for_the_offset(tmp_path):
    path, _ = _two_segments(tmp_path)
    results = decode_entries(path, offset=None, count=2)
    assert [len(_waveform_of(result).iq) for result in results] == [2, 2]


@pytest.mark.parametrize("option", ["offset", "count"])
def test_decode_rejects_a_negative_window_value(tmp_path, option):
    path = _write(tmp_path, _legacy_parent((_samples(), {"clock": 1e6})))
    with pytest.raises(ValueError, match=option):
        decode(path, **{option: -1})


@pytest.mark.parametrize("value", [1.5, "2", True])
@pytest.mark.parametrize("option", ["offset", "count"])
def test_decode_rejects_a_window_value_that_is_not_an_int(tmp_path, option, value):
    path = _write(tmp_path, _legacy_parent((_samples(), {"clock": 1e6})))
    with pytest.raises(TypeError, match=option):
        decode(path, **{option: value})


def test_decode_accepts_numpy_integers_for_the_window(tmp_path):
    iq = _samples(10)
    path = _write(tmp_path, _legacy_parent((iq, {"clock": 1e6})))
    np.testing.assert_array_equal(
        decode(path, offset=np.int64(2), count=np.int32(3)).iq, iq[2:5]
    )


def test_decode_window_with_a_split_file_and_a_dtype(tmp_path):
    iq = _samples(10)
    path = str(tmp_path / "split.npz")
    saver = LegacySave()
    saver.dtype = np.float32
    saver.save(path, _legacy_parent((iq, {"clock": 1e6})))
    waveform = decode(path, offset=2, count=3, dtype=np.complex128)
    assert waveform.iq.dtype == np.complex128
    np.testing.assert_array_equal(waveform.iq, iq[2:5].astype(np.complex64))


# --- encode: file content equals the legacy saver -----------------------------


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_encode_equals_the_legacy_saver(dtype):
    iq = _samples(33, dtype)
    meta = {"clock": 1e6, "comment": "x", "samples": 33}
    expected = _legacy_npz(_legacy_parent((iq, meta)))
    _same_file_content(_adapter_npz(Waveform(iq, 1e6, _loose(meta))), expected)
    assert [name for name, _ in _members(expected)][:2] == ["format.npy", "count.npy"]


def test_encode_stores_one_complex_array_in_format_3():
    members = dict(_members(_adapter_npz(Waveform(_samples(), 1e6, {"clock": 1e6}))))
    assert set(members) == {"format.npy", "count.npy", "iq_0.npy", "meta_0.npy"}


@pytest.mark.parametrize(
    "dtype",
    [None, np.complex64, np.complex128, np.float16, np.float32, np.float64, "f2"],
)
def test_encode_dtype_option_equals_the_legacy_saver_dtype(dtype):
    iq = _samples(16)
    meta = {"clock": 1e6, "comment": "x"}
    expected = _legacy_npz(_legacy_parent((iq, meta)), dtype)
    _same_file_content(
        _adapter_npz(Waveform(iq, 1e6, _loose(meta)), dtype=dtype), expected
    )


def test_encode_float_dtype_writes_the_split_layout_in_format_2():
    members = dict(
        _members(
            _adapter_npz(Waveform(_samples(), 1e6, {"clock": 1e6}), dtype=np.float16)
        )
    )
    assert set(members) == {
        "format.npy",
        "count.npy",
        "i_0.npy",
        "q_0.npy",
        "meta_0.npy",
    }


def test_encode_complex_dtype_casts_the_samples():
    out = _adapter_npz(Waveform(_samples(), 1e6), dtype=np.complex64)
    with np.load(io.BytesIO(out)) as content:
        assert content["iq_0"].dtype == np.complex64


@pytest.mark.parametrize("dtype", [np.int16, np.bool_, object])
def test_encode_rejects_a_dtype_that_is_neither_complex_nor_float(dtype):
    out = io.BytesIO()
    with pytest.raises(ValueError, match="dtype"):
        encode(out, Waveform(_samples(), 1e6), dtype=dtype)
    assert out.getvalue() == b""


def test_encode_samples_of_an_unusual_complex_dtype_are_stored_as_complex128():
    clong = getattr(np, "clongdouble")  # noqa: B009 - the alias differs by platform
    iq = _samples(4).astype(clong)
    out = _adapter_npz(Waveform(iq, 1e6))
    with np.load(io.BytesIO(out)) as content:
        assert content["iq_0"].dtype == np.complex128


def test_encode_real_samples_assigned_after_construction_are_stored_as_complex64():
    waveform = Waveform(_samples(2), 1e6, {"clock": 1e6})
    real = np.array([0.5, -0.25])
    waveform.iq = real  # the constructor checked the old array only
    expected = _legacy_npz(_legacy_parent((real, {"clock": 1e6})))
    _same_file_content(_adapter_npz(waveform), expected)
    with np.load(io.BytesIO(_adapter_npz(waveform))) as content:
        assert content["iq_0"].dtype == np.complex64


def test_encode_meta_of_every_storable_kind_equals_the_legacy_saver():
    meta: dict[str, Any] = {
        "clock": 1e6,
        "unknown_tags": [("FOO", b"\x00\xff")],
        "date": datetime(2024, 5, 6, 7, 8, 9),
        "phase": 0.5 - 0.25j,
        "gain_c64": np.complex64(0.25 + 0.5j),
        "mark": np.datetime64("2024-01-02T03:04:05.000000001", "ns"),
        "span": np.timedelta64(-7, "ms"),
        "gap": np.timedelta64("NaT", "s"),
        "table": np.arange(6, dtype=np.int16).reshape(2, 3),
        "names": np.array(["a", "bc"]),
        "nested": {"inner": [1, (2, 3)], "none": None},
        **NUMERIC_META,
    }
    iq = _samples(5)
    expected = _legacy_npz(_legacy_parent((iq, meta)))
    _same_file_content(_adapter_npz(Waveform(iq, 1e6, _loose(meta))), expected)


def test_encode_multi_segment_equals_the_legacy_saver_with_merged_meta():
    first, second = _samples(8, np.complex64, 1), _samples(5, np.complex128, 2)
    file_meta = {"comment": "file", "copyright": "r&s", "clock": 5e6}
    segments = MultiSegmentWaveform.join(
        [
            Waveform(first, 1e6, {"clock": 1e6, "comment": "first"}),
            Waveform(second, 2e6, {"clock": 2e6}),
        ],
        _loose(file_meta),
    )
    expected = _legacy_npz(
        _legacy_parent(
            (first, {**file_meta, "clock": 1e6, "comment": "first"}),
            (second, {**file_meta, "clock": 2e6}),
        )
    )
    _same_file_content(_adapter_npz(segments, _without_layout=True), expected)


def test_encode_multi_channel_equals_the_legacy_saver():
    iq = _samples(6, np.complex64)
    channels = MultiChannelWaveform.join(
        [Waveform(iq, 1e6, {"clock": 1e6}), Waveform(iq * 2, 1e6, {"clock": 1e6})],
        {"comment": "two channels"},
    )
    expected = _legacy_npz(
        _legacy_parent(
            (iq, {"comment": "two channels", "clock": 1e6}),
            (iq * 2, {"comment": "two channels", "clock": 1e6}),
        )
    )
    _same_file_content(_adapter_npz(channels, _without_layout=True), expected)
    with np.load(io.BytesIO(_adapter_npz(channels))) as content:
        assert int(content["count"]) == 2


def test_encode_collection_does_not_change_its_meta_or_parts():
    part = Waveform(_samples(4), 1e6, {"comment": "p"})
    segments = MultiSegmentWaveform.join([part], {"copyright": "c"})
    encode(io.BytesIO(), segments)
    assert segments.meta == {"copyright": "c"}
    assert segments.parts[0] is part
    assert part.meta == {"comment": "p"}


def test_encode_waveform_subclass_and_collection_subclasses_are_accepted():
    class Single(Waveform):
        pass

    class Segments(MultiSegmentWaveform):
        pass

    class Channels(MultiChannelWaveform):
        pass

    iq = _samples(3)
    base = _adapter_npz(Waveform(iq, 1e6, {"clock": 1e6}))
    _same_file_content(_adapter_npz(Single(iq, 1e6, {"clock": 1e6})), base)
    _same_file_content(
        _adapter_npz(
            Segments.join([Waveform(iq, 1e6, {"clock": 1e6})]), _without_layout=True
        ),
        base,
    )
    _same_file_content(
        _adapter_npz(
            Channels.join([Waveform(iq, 1e6, {"clock": 1e6})]), _without_layout=True
        ),
        base,
    )


# --- encode: the clock ----------------------------------------------------------------


def _stored_meta(content: bytes, index: int = 0) -> dict[str, Any]:
    from RsWaveform.npz import meta_json

    with np.load(io.BytesIO(content)) as archive:
        return meta_json.loads(str(archive[f"meta_{index}"]))


def test_encode_writes_the_clock_of_the_waveform_over_a_stale_meta_value():
    stored = _stored_meta(_adapter_npz(Waveform(_samples(), 3e6, {"clock": 1e6})))
    assert stored == {"clock": 3e6}


def test_encode_writes_an_explicit_clock_that_is_not_in_the_meta():
    stored = _stored_meta(_adapter_npz(Waveform(_samples(), 3e6, {"comment": "x"})))
    assert stored == {"comment": "x", "clock": 3e6}
    assert list(stored) == ["comment", "clock"]


def test_encode_keeps_the_position_of_the_clock_key():
    meta = {"comment": "x", "clock": 1e6, "samples": 8}
    stored = _stored_meta(_adapter_npz(Waveform(_samples(), 3e6, _loose(meta))))
    assert list(stored) == ["comment", "clock", "samples"]


def test_encode_leaves_out_a_default_clock_that_the_meta_does_not_hold():
    clock = DefaultClock(1e9)
    stored = _stored_meta(_adapter_npz(Waveform(_samples(), clock, {"comment": "x"})))
    assert stored == {"comment": "x"}


def test_encode_writes_a_default_clock_that_the_meta_holds():
    clock = DefaultClock(1e9)
    stored = _stored_meta(_adapter_npz(Waveform(_samples(), clock, {"clock": clock})))
    assert stored == {"clock": 1e9}


def test_encode_of_a_file_without_a_clock_round_trips_without_one(tmp_path):
    path = _write(tmp_path, _legacy_parent((_samples(), {"comment": "none"})))
    again = _adapter_npz(decode(path))
    assert _stored_meta(again) == {"comment": "none"}


def test_encode_clock_of_a_numpy_type_keeps_its_type_in_the_file():
    stored = _stored_meta(_adapter_npz(Waveform(_samples(), np.float32(2e6))))
    assert type(stored["clock"]) is np.float32


# --- encode: the metadata is stored as it is -----------------------------------------


@pytest.mark.parametrize(
    "meta",
    [
        {"comment": "legacy", "rms": -3.0, "peak": 0.0, "samples": 6},
        {"scalingfactor": 0.7, "center_frequency": 1e9},
        {"level offs": "1,2"},
        {"level_offs": (1.0, 2.0)},
        {"level offs": "garbage"},
        {"full_scale_volts": 0.5},
        {"marker_mode_1": "RESTART", "marker_mode_3": "PULSE"},
        {"marker_mode": "RESTART"},
        {"marker_mode": {"a": 1}},
        {"full_scale_volts": 0.7, "scalingfactor": 0.9},
        {"level offs": "1,2", "rms": 5.0},
    ],
    ids=lambda meta: ",".join(meta),
)
def test_encode_equals_the_legacy_saver_for_any_user_keys(meta):
    iq = _samples(6, np.complex64)
    expected = _legacy_npz(_legacy_parent((iq, {**meta, "clock": 1e6})))
    _same_file_content(_adapter_npz(Waveform(iq, 1e6, _loose(meta))), expected)


@pytest.mark.parametrize(
    "meta",
    [
        {"level offs": "1,2"},
        {"full_scale_volts": 0.5},
        {"marker_mode": "RESTART"},
        {"marker_mode": {"1": "RESTART"}},
    ],
    ids=lambda meta: ",".join(meta),
)
def test_encode_keeps_the_user_keys_and_values_unchanged(meta):
    stored = _stored_meta(_adapter_npz(Waveform(_samples(), 1e6, _loose(meta))))
    assert {key: stored[key] for key in meta} == _stored_form(meta)
    assert set(stored) == {*meta, "clock"}


def _stored_form(meta: dict[str, Any]) -> dict[str, Any]:
    """Return ``meta`` as the JSON text of the file gives it back."""
    from RsWaveform.npz import meta_json

    return meta_json.loads(meta_json.dumps(meta))


def test_encode_does_not_change_the_meta_of_the_waveform():
    meta = {"full_scale_volts": 0.7, "marker_mode": {"1": "RESTART"}}
    waveform = Waveform(_samples(), 3e6, _loose(meta))
    encode(io.BytesIO(), waveform)
    assert waveform.meta == {"full_scale_volts": 0.7, "marker_mode": {"1": "RESTART"}}
    assert "clock" not in waveform.meta


def test_encode_marker_mode_string_does_not_raise_attribute_error():
    meta = {"marker_mode": "RESTART"}
    stored = _stored_meta(_adapter_npz(Waveform(_samples(), 1e6, _loose(meta))))
    assert stored["marker_mode"] == "RESTART"


def test_a_file_with_such_keys_decodes_and_encodes_to_the_same_content(tmp_path):
    meta = {"level offs": "1,2", "full_scale_volts": 0.5, "marker_mode": "RESTART"}
    path = _write(tmp_path, _legacy_parent((_samples(), {**meta, "clock": 1e6})))
    again = _adapter_npz(decode(path))
    assert _stored_meta(again) == {**meta, "clock": 1e6}


def test_encode_of_typed_meta_stores_what_the_legacy_view_stores_after_the_mapping():
    iq = _samples(6, np.complex64)
    typed: dict[str, Any] = {"full_scale_volts": 0.7, "marker_mode": {1: "RESTART"}}
    mapped = dict(meta_to_legacy(_loose(typed)).items())
    expected = _legacy_npz(legacy_view(Waveform(iq, 1e6, _loose(typed))))
    stored = _stored_meta(_adapter_npz(Waveform(iq, 1e6, _loose(mapped))))
    assert stored == _stored_meta(expected)
    assert stored["scalingfactor"] == 0.7


def test_encode_of_typed_meta_with_a_dict_marker_mode_raises_type_error(tmp_path):
    path = tmp_path / "typed.npz"
    meta = {"marker_mode": {1: "RESTART"}}
    with pytest.raises(TypeError, match="keys must be strings"):
        encode(str(path), Waveform(_samples(), 1e6, _loose(meta)))
    assert not path.exists()


def test_encode_meta_the_legacy_names_decode_to_the_same_keys(tmp_path):
    waveform = Waveform(_samples(), 1e6, {"scalingfactor": 0.7, "marker_mode_2": "X"})
    path = str(tmp_path / "legacy_names.npz")
    encode(path, waveform)
    loaded = decode(path)
    assert loaded.meta == {"scalingfactor": 0.7, "marker_mode_2": "X"}
    assert loaded.clock == 1e6


# --- encode: targets and failures ---------------------------------------------


def test_encode_to_a_path_with_the_suffix_and_to_a_path_object(tmp_path):
    waveform = Waveform(_samples(), 1e6, {"clock": 1e6})
    by_str, by_path = tmp_path / "a.npz", tmp_path / "b.npz"
    encode(str(by_str), waveform)
    encode(by_path, waveform)
    _same_file_content(by_str.read_bytes(), by_path.read_bytes())
    _same_file_content(by_str.read_bytes(), _adapter_npz(waveform))


def test_encode_appends_the_npz_suffix_to_a_bare_path_like_the_legacy_saver(tmp_path):
    waveform = Waveform(_samples(), 1e6, {"clock": 1e6})
    legacy_bare, adapter_bare = tmp_path / "legacy", tmp_path / "adapter"
    LegacySave().save(str(legacy_bare), _legacy_parent((waveform.iq, waveform.meta)))
    encode(str(adapter_bare), waveform)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["adapter.npz", "legacy.npz"]


def test_encode_to_a_stream_leaves_it_open_and_returns_none():
    out = io.BytesIO()
    assert encode(out, Waveform(_samples(), 1e6)) is None
    assert not out.closed
    assert out.getvalue()


def test_encode_unstorable_meta_raises_type_error_and_writes_no_file(tmp_path):
    path = tmp_path / "bad.npz"
    with pytest.raises(TypeError):
        encode(str(path), Waveform(_samples(), 1e6, {"bad": object()}))
    assert not path.exists()


def test_encode_unstorable_meta_in_a_later_part_writes_no_file(tmp_path):
    path = tmp_path / "bad.npz"
    segments = MultiSegmentWaveform.join(
        [Waveform(_samples(), 1e6), Waveform(_samples(), 1e6, {"bad": object()})]
    )
    with pytest.raises(TypeError):
        encode(str(path), segments)
    assert not path.exists()


@pytest.mark.parametrize(
    "wrong",
    [
        np.zeros(3, dtype=complex),
        _legacy_parent((np.zeros(3, dtype=complex), {})),
        None,
        "waveform",
        [Waveform(np.zeros(3, dtype=complex), 1e6)],
        {"iq": 1},
    ],
    ids=lambda w: type(w).__name__,
)
def test_encode_wrong_type_raises_type_error_naming_the_accepted_types(wrong):
    out = io.BytesIO()
    with pytest.raises(TypeError, match=r"npz.*Waveform.*MultiSegmentWaveform.*Multi"):
        encode(out, wrong)
    assert out.getvalue() == b""


def test_encode_wrong_type_writes_no_file(tmp_path):
    path = tmp_path / "never.npz"
    with pytest.raises(TypeError):
        encode(str(path), _loose(None))
    assert not path.exists()


# --- encode: scale and gain ---------------------------------------------------


def _warnings(call: Any) -> list[str]:
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [str(w.message) for w in caught if issubclass(w.category, UserWarning)]


@pytest.mark.parametrize(
    "options", [{"scale": 0.5}, {"gain": 0.5}, {"scale": 2.0, "gain": 0.25}]
)
def test_encode_warns_like_the_legacy_saver_and_writes_unchanged_samples(options):
    iq = _samples(5)
    meta = {"clock": 1e6}
    legacy = _warnings(lambda: _legacy_npz(_legacy_parent((iq, meta)), **options))
    out: list[bytes] = []
    adapter = _warnings(
        lambda: out.append(_adapter_npz(Waveform(iq, 1e6, _loose(meta)), **options))
    )
    assert adapter == legacy
    assert len(adapter) == 1
    _same_file_content(out[0], _legacy_npz(_legacy_parent((iq, meta))))


@pytest.mark.parametrize("options", [{}, {"scale": 1.0}, {"gain": 1.0}, {"gain": None}])
def test_encode_without_a_gain_or_scale_does_not_warn(options):
    assert _warnings(lambda: _adapter_npz(Waveform(_samples(), 1e6), **options)) == []


def test_encode_warning_points_at_the_caller_of_encode():
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        encode(io.BytesIO(), Waveform(_samples(), 1e6), scale=0.5)
    assert caught[0].filename == __file__


# --- round trips --------------------------------------------------------------


def test_waveform_round_trips_through_a_file_and_a_stream(tmp_path):
    waveform = Waveform(
        _samples(40, np.complex64),
        2.5e6,
        {"comment": "rt", "date": datetime(2024, 1, 2, 3, 4, 5)},
    )
    path = str(tmp_path / "rt.npz")
    encode(path, waveform)
    assert decode(path) == waveform
    assert decode(io.BytesIO(_adapter_npz(waveform))) == waveform
    assert decode(path).iq.dtype == np.complex64


def test_multi_segment_round_trips_with_different_lengths_and_clocks(tmp_path):
    segments = MultiSegmentWaveform.join(
        [
            Waveform(_samples(8, np.complex64, 1), 1e6),
            Waveform(_samples(3, np.complex128, 2), 2e6, {"n": 3}),
        ]
    )
    path = str(tmp_path / "seg.npz")
    encode(path, segments)
    assert decode(path) == segments


def test_multi_channel_round_trips_when_decoded_as_channels(tmp_path):
    iq = _samples(6, np.complex64)
    channels = MultiChannelWaveform.join([Waveform(iq, 1e6), Waveform(iq * 3, 1e6)])
    path = str(tmp_path / "ch.npz")
    encode(path, channels)
    assert decode(path, as_type=MultiChannelWaveform) == channels
    assert decode(path) == channels


def test_every_dtype_option_round_trips_through_the_legacy_loader(tmp_path):
    iq = _samples(12, np.complex64)
    for dtype in (None, np.complex64, np.float32):
        path = str(tmp_path / f"{dtype}.npz".replace("<", "").replace(">", ""))
        encode(path, Waveform(iq, 1e6, {"clock": 1e6}), dtype=dtype)
        np.testing.assert_array_equal(LegacyLoad().load(path).storages[0].data, iq)
        np.testing.assert_array_equal(decode(path).iq, iq)


# --- read_meta ----------------------------------------------------------------


def test_read_meta_returns_the_meta_of_every_entry_in_order(tmp_path):
    metas = [{"clock": 1e6, "comment": "a"}, {"clock": 2e6}, {"comment": "c"}]
    path = _write(
        tmp_path,
        _legacy_parent(*[(_samples(4, seed=i), m) for i, m in enumerate(metas)]),
    )
    assert read_meta(path) == metas


def test_read_meta_equals_the_meta_of_the_decoded_parts(tmp_path):
    path, _ = _two_segments(tmp_path)
    loaded = decode(path)
    # ``read_meta`` also returns the clock, which ``decode`` returns as a field.
    assert read_meta(path) == [
        {**part.meta, "clock": part.clock} for part in loaded.parts
    ]


def test_read_meta_does_not_read_the_samples(monkeypatch, tmp_path):
    path = _write(tmp_path, _legacy_parent((_samples(), {"clock": 1e6})))
    accessed: list[str] = []
    real_getitem = np.lib.npyio.NpzFile.__getitem__

    def spy(self: Any, key: str) -> Any:
        accessed.append(key)
        return real_getitem(self, key)

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", spy)
    assert read_meta(path) == [{"clock": 1e6}]
    assert accessed
    assert not [key for key in accessed if key.startswith(("iq_", "i_", "q_"))]


def test_read_meta_split_file_and_entry_without_meta(tmp_path):
    path = str(tmp_path / "split.npz")
    np.savez(
        path,
        format=np.array("rswaveform-npz-2"),
        count=np.array(2),
        i_0=np.array([1.0]),
        i_1=np.array([2.0]),
        meta_1=_meta_text(clock=1e6),
    )
    assert read_meta(path) == [{}, {"clock": 1e6}]


def test_read_meta_pickled_file_needs_allow_pickle(tmp_path):
    with pytest.raises(ValueError, match="allow_pickle=True"):
        read_meta(str(PICKLED_REFERENCE))
    legacy = LegacyLoad().load(str(PICKLED_REFERENCE), allow_pickle=True)
    assert read_meta(str(PICKLED_REFERENCE), allow_pickle=True) == [
        dict(legacy.storages[0].meta.items())
    ]


def test_read_meta_raises_for_the_entries_that_decode_cannot_read(tmp_path):
    path, _ = _file_with_skipped_entries(tmp_path)
    with pytest.raises(ValueError, match=r"entry 1 cannot be read: no i values"):
        read_meta(path, allow_pickle=True)


def test_read_meta_does_not_log_for_an_unreadable_entry(tmp_path, caplog):
    path, _ = _file_with_skipped_entries(tmp_path)
    with caplog.at_level(logging.WARNING), pytest.raises(ValueError):
        read_meta(path, allow_pickle=True)
    assert caplog.text == ""


def _unequal_split_file(tmp_path: Path) -> str:
    path = str(tmp_path / "unequal.npz")
    np.savez(
        path,
        format=np.array("rswaveform-npz-2"),
        count=np.array(1),
        i_0=np.array([1.0, 2.0]),
        q_0=np.array([1.0, 2.0, 3.0]),
        meta_0=np.array("{}"),
    )
    return path


def _split_file_without_q(tmp_path: Path) -> str:
    path = str(tmp_path / "no_q.npz")
    np.savez(
        path,
        format=np.array("rswaveform-npz-2"),
        count=np.array(1),
        i_0=np.array([1.0, 2.0]),
        meta_0=_meta_text(clock=1e6),
    )
    return path


def _two_dimensional_file(tmp_path: Path) -> str:
    path = str(tmp_path / "two_dim.npz")
    np.savez(
        path,
        format=np.array("rswaveform-npz-3"),
        count=np.array(1),
        iq_0=np.zeros((2, 3), np.complex64),
        meta_0=np.array("{}"),
    )
    return path


def _file_with_header_version(
    tmp_path: Path, version: tuple[int, int], iq: np.ndarray
) -> str:
    """Write a format-3 file whose ``iq_0`` array has a given npy header version."""
    path = tmp_path / f"header_{version[0]}_{version[1]}.npz"
    members = {
        "format": np.array("rswaveform-npz-3"),
        "count": np.array(1),
        "meta_0": np.array('{"clock": 1000000.0}'),
    }
    with zipfile.ZipFile(path, "w") as archive:
        for name, values in members.items():
            with archive.open(f"{name}.npy", "w") as handle:
                np.lib.format.write_array(handle, values)
        with archive.open("iq_0.npy", "w") as handle:
            np.lib.format.write_array(handle, iq, version=version)
    return str(path)


@pytest.mark.parametrize("version", [(1, 0), (2, 0), (3, 0)])
def test_decode_and_read_meta_read_every_npy_header_version(tmp_path, version):
    iq = _samples(5)
    path = _file_with_header_version(tmp_path, version, iq)
    np.testing.assert_array_equal(decode(path).iq, iq)
    assert read_meta(path) == [{"clock": 1e6}]


@pytest.mark.parametrize("version", [(2, 0), (3, 0)])
def test_read_meta_checks_the_dtype_of_every_npy_header_version(tmp_path, version):
    path = _file_with_header_version(tmp_path, version, np.zeros(3))
    with pytest.raises(ValueError, match="not complex values"):
        read_meta(path)


def _file_with_clock(tmp_path: Path, name: str, clock_text: str) -> str:
    path = str(tmp_path / f"{name}.npz")
    np.savez(
        path,
        format=np.array("rswaveform-npz-3"),
        count=np.array(1),
        iq_0=np.zeros(2, np.complex64),
        meta_0=np.array(f'{{"clock": {clock_text}}}'),
    )
    return path


def _files_that_decode_refuses(tmp_path: Path) -> dict[str, str]:
    files = _malformed_files(tmp_path)
    files["unequal_lengths"] = _unequal_split_file(tmp_path)
    files["two_dimensional"] = _two_dimensional_file(tmp_path)
    files["real_in_header_2"] = _file_with_header_version(tmp_path, (2, 0), np.zeros(2))
    files["clock_zero"] = _file_with_clock(tmp_path, "clock_zero", "0")
    files["clock_null"] = _file_with_clock(tmp_path, "clock_null", "null")
    files["clock_text"] = _file_with_clock(tmp_path, "clock_text", '"fast"')
    return files


def test_read_meta_refuses_every_file_that_decode_refuses(tmp_path):
    files = _files_that_decode_refuses(tmp_path)
    for name, path in files.items():
        with pytest.raises((TypeError, ValueError)) as decoded:
            decode(path)
        with pytest.raises((TypeError, ValueError)) as read:
            read_meta(path)
        assert type(read.value) is type(decoded.value), name
        assert str(read.value) == str(decoded.value), name


def test_read_meta_accepts_every_file_that_decode_accepts(tmp_path):
    path, _ = _two_segments(tmp_path)
    split = _split_file_without_q(tmp_path)
    for each in (path, split, str(PICKLED_REFERENCE)):
        assert len(read_meta(each, allow_pickle=True)) == len(
            decode(each, allow_pickle=True).parts
        )


def test_read_meta_reads_only_the_array_headers_of_a_file_with_split_samples(
    tmp_path,
):
    path = _split_file_without_q(tmp_path)
    assert read_meta(path) == [{"clock": 1e6}]


def test_read_meta_refuses_the_files_that_decode_refuses(tmp_path):
    files = _malformed_files(tmp_path)
    for name in ("unknown_format", "count_too_large", "bad_meta_0", "bad_meta_1"):
        with pytest.raises(ValueError) as decoded:
            decode(files[name])
        with pytest.raises(ValueError) as read:
            read_meta(files[name])
        assert str(read.value) == str(decoded.value)


def test_read_meta_not_compliant_file(tmp_path):
    path = str(tmp_path / "unrelated.npz")
    np.savez(path, unrelated=np.array(1))
    with pytest.raises(ValueError, match="not compliant"):
        read_meta(path)


def test_read_meta_of_a_file_with_only_unreadable_entries_raises_value_error(
    tmp_path,
):
    path = _save_entries(tmp_path / "all.npz", [{"i": None}])
    with pytest.raises(ValueError, match=r"entry 0 cannot be read"):
        read_meta(path, allow_pickle=True)


# --- files that are not npz archives --------------------------------------------


def test_decode_and_read_meta_refuse_a_plain_npy_file(tmp_path):
    path = str(tmp_path / "plain.npy")
    np.save(path, np.zeros(3))
    for function in (decode, read_meta):
        with pytest.raises(ValueError, match="not an npz archive"):
            function(path)


def test_decode_passes_on_a_damaged_array_when_pickle_is_allowed(tmp_path):
    import struct

    path = tmp_path / "damaged.npz"
    payload = np.lib.format.magic(1, 0) + struct.pack("<H", 8) + b"notadict"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("storages.npy", payload)
    with pytest.raises(ValueError) as error:
        decode(str(path), allow_pickle=True)
    assert "allow_pickle" not in str(error.value)  # the numpy error, not our refusal
    with pytest.raises(ValueError, match="allow_pickle=True"):
        decode(str(path))


def test_read_meta_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_meta(str(tmp_path / "missing.npz"))


# --- entry rules: lengths, dtypes, clocks and text values ----------------------------


def _split_file(tmp_path: Path, name: str, **arrays: Any) -> str:
    path = str(tmp_path / f"{name}.npz")
    np.savez(
        path,
        format=np.array("rswaveform-npz-2"),
        count=np.array(1),
        meta_0=np.array("{}"),
        **arrays,
    )
    return path


@pytest.mark.parametrize(
    ("i_values", "q_values"),
    [
        pytest.param([1.0, 2.0, 3.0], [4.0], id="i-longer-than-q-by-two"),
        pytest.param([1.0, 2.0, 3.0], [4.0, 5.0], id="i-longer-than-q-by-one"),
        pytest.param([1.0], [4.0, 5.0, 6.0], id="q-longer-than-i"),
    ],
)
def test_split_entry_of_unequal_lengths_is_unreadable_in_every_function(
    tmp_path, i_values, q_values
):
    path = _split_file(
        tmp_path, "unequal", i_0=np.array(i_values), q_0=np.array(q_values)
    )
    (result,) = decode_entries(path)
    assert result.error == "i value and q value lengths are not identical"
    assert result.stored is None
    for function in (decode, read_meta):
        with pytest.raises(ValueError, match="lengths are not identical"):
            function(path)


@pytest.mark.parametrize("dtype", [np.int8, np.int64, np.uint8, np.bool_, np.float32])
def test_iq_array_that_is_not_complex_is_refused_by_decode_and_read_meta(
    tmp_path, dtype
):
    path = str(tmp_path / "not_complex.npz")
    np.savez(
        path,
        format=np.array("rswaveform-npz-3"),
        count=np.array(1),
        iq_0=np.ones(3, dtype),
        meta_0=np.array("{}"),
    )
    for function in (decode, read_meta, decode_entries):
        with pytest.raises(ValueError, match="not complex values"):
            function(path)
    with pytest.raises(ValueError, match="not complex values"):
        LegacyLoad().load(path)


def test_the_clock_of_the_part_wins_over_a_clock_in_the_meta_of_a_default_clock():
    waveform = Waveform(_samples(), DefaultClock(1e9), {"clock": 2e6})
    assert _stored_meta(_adapter_npz(waveform))["clock"] == 1e9


def test_the_default_clock_is_not_written_when_the_meta_holds_no_clock():
    waveform = Waveform(_samples(), DefaultClock(1e9), {"comment": "x"})
    assert "clock" not in _stored_meta(_adapter_npz(waveform))


def test_a_pickled_entry_with_iq_none_reads_its_split_values(tmp_path):
    i_values, q_values = np.array([1.0, 2.0]), np.array([3.0, 4.0])
    path = _save_entries(
        tmp_path / "iq_none.npz",
        [{"iq": None, "i": i_values, "q": q_values, "meta": {"clock": 1e6}}],
    )
    waveform = decode(path, allow_pickle=True)
    np.testing.assert_array_equal(waveform.iq, i_values + 1j * q_values)


def test_a_pickled_entry_with_iq_none_and_no_values_is_skipped(tmp_path):
    path = _save_entries(tmp_path / "iq_none_only.npz", [{"iq": None}])
    (result,) = decode_entries(path, allow_pickle=True)
    assert result.error == "no i values are in it"


def test_an_entry_that_waveform_rejects_with_a_type_error_is_reported(tmp_path):
    path = _save_entries(
        tmp_path / "objects.npz",
        [
            {"iq": np.array([None, None], dtype=object), "meta": {"clock": 1e6}},
            {"iq": _samples(3), "meta": {"clock": 1e6}},
        ],
    )
    first, second = decode_entries(path, allow_pickle=True)
    assert first.waveform is None and first.error
    assert first.stored is not None
    assert second.error is None
    with pytest.raises(ValueError, match="entry 0 cannot be read"):
        decode(path, allow_pickle=True)


@pytest.mark.parametrize("kind", ["U", "S", "O"])
def test_split_entry_that_holds_no_numbers_gives_the_same_error_everywhere(
    tmp_path, kind
):
    values = np.array(["a", "b"], dtype=kind)
    path = _split_file(tmp_path, f"text_{kind}", i_0=values, q_0=values)
    if kind == "O":
        np.savez(
            path,
            format=np.array("rswaveform-npz-2"),
            count=np.array(1),
            meta_0=np.array("{}"),
            i_0=values,
            q_0=values,
        )
    raised = []
    for function in (decode, read_meta):
        with pytest.raises(ValueError, match="not numbers") as error:
            function(path, allow_pickle=True)
        raised.append((type(error.value), str(error.value)))
    assert raised[0] == raised[1]
    (result,) = decode_entries(path, allow_pickle=True)
    assert result.stored is None and "not numbers" in str(result.error)
    assert result.reason is SkipReason.NOT_NUMBERS


def test_split_entry_with_a_text_q_and_no_i_is_reported_as_missing_i(tmp_path):
    path = _split_file(tmp_path, "text_q", q_0=np.array(["a"]))
    with pytest.raises(ValueError, match="no i values"):
        decode(path)
    path = _split_file(
        tmp_path, "text_q_only_i", i_0=np.array([1.0]), q_0=np.array(["a"])
    )
    with pytest.raises(ValueError, match="q values have dtype"):
        read_meta(path)


def _legacy_data(path: str) -> np.ndarray:
    return LegacyLoad().load(path).storages[0].data


@pytest.mark.parametrize(
    ("i_values", "q_values", "precision"),
    [
        pytest.param(
            np.array([1, 2], dtype=np.float32),
            np.array([3, 4], dtype=np.float64),
            np.complex128,
            id="q-wider",
        ),
        pytest.param(
            np.array([1, 2], dtype=np.float64),
            np.array([3, 4], dtype=np.float32),
            np.complex128,
            id="i-wider",
        ),
        pytest.param(
            np.array([1, 2], dtype=np.float16),
            np.array([3, 4], dtype=np.float32),
            np.complex64,
            id="float16-float32",
        ),
    ],
)
def test_split_entry_takes_the_wider_precision_of_i_and_q(
    tmp_path, i_values, q_values, precision
):
    path = _split_file(tmp_path, "mixed", i_0=i_values, q_0=q_values)
    waveform = decode(path)
    assert waveform.iq.dtype == precision
    np.testing.assert_array_equal(waveform.iq, _legacy_data(path))


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(np.array([True, False]), id="bool"),
        pytest.param(np.array([3, 4], dtype=np.int16), id="int"),
        pytest.param(np.array([3 + 1j, 4 - 1j], dtype=np.complex64), id="complex"),
    ],
)
def test_split_entry_accepts_every_numeric_kind(tmp_path, values):
    path = _split_file(tmp_path, "kinds", i_0=values, q_0=values)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
        waveform = decode(path)
        expected = _legacy_data(path)
    np.testing.assert_array_equal(waveform.iq, expected)
    assert read_meta(path) == [{}]


# A stand-in array has the shape of a stored array but only one value. These tests use a
# shape that cannot be allocated, so a function that builds a real array fails.
_HUGE = (2**44,)


def test_the_header_only_split_samples_are_never_allocated():
    stand_in = np.broadcast_to(np.empty((), np.float32), _HUGE)
    combined = npz_model._combine(stand_in, stand_in, with_samples=False)
    assert combined.shape == _HUGE
    assert combined.dtype == np.complex64
    assert not combined.flags.writeable


def test_a_split_entry_without_q_allocates_no_q_values_for_a_header_only_read():
    stand_in = np.broadcast_to(np.empty((), np.float32), _HUGE)
    samples = npz_model._entry_samples({"i": stand_in}, with_samples=False)
    assert isinstance(samples, np.ndarray) and samples.shape == _HUGE


class _ArchiveWithoutData:
    """The part of an ``NpzFile`` that reads a header; reading an array is an error."""

    def __init__(self, version: tuple[int, int], shape: tuple[int, ...]) -> None:
        buffer = io.BytesIO()
        write_header = {
            (1, 0): np.lib.format.write_array_header_1_0,
            (2, 0): np.lib.format.write_array_header_2_0,
        }[version]
        write_header(buffer, {"descr": "<f4", "fortran_order": False, "shape": shape})
        self._content = buffer.getvalue()
        self.zip = self

    def open(self, name: str) -> io.BytesIO:
        assert name == "iq_0.npy"
        return io.BytesIO(self._content)

    def __getitem__(self, key: str) -> np.ndarray:
        raise AssertionError("the data of the array must not be read")


@pytest.mark.parametrize("version", [(1, 0), (2, 0)])
def test_the_array_header_of_version_1_and_2_is_read_without_the_data(version):
    archive = _ArchiveWithoutData(version, (7, 3))
    shape, dtype = npz_model._array_header(archive, "iq_0")
    assert shape == (7, 3)
    assert dtype == np.dtype("<f4")


# --- reason codes, the legacy order of the checks, independent results ----------------


def _non_numeric(kind: str) -> np.ndarray:
    values = {
        "object": np.array([{"x": 1}, {"x": 2}], dtype=object),
        "object-numbers": np.array([1.0, 2.0], dtype=object),
        "text": np.array(["a", "b"]),
        "bytes": np.array([b"a", b"b"]),
        "datetime": np.array(["2020-01-01", "2020-01-02"], dtype="M8[D]"),
        "timedelta": np.array([1, 2], dtype="m8[s]"),
    }
    return values[kind]


NON_NUMERIC = ["object", "object-numbers", "text", "bytes", "datetime", "timedelta"]


@pytest.mark.parametrize("kind", NON_NUMERIC)
@pytest.mark.parametrize(
    "layout", ["i-only", "i-and-q", "numeric-i-bad-q", "bad-i-numeric-q"]
)
def test_non_numeric_arrays_are_skipped_with_a_code_where_the_legacy_loader_raises(
    tmp_path, caplog, kind, layout
):
    bad = _non_numeric(kind)
    arrays = {
        "i-only": {"i_0": bad},
        "i-and-q": {"i_0": bad, "q_0": bad},
        "numeric-i-bad-q": {"i_0": np.array([1.0, 2.0]), "q_0": bad},
        "bad-i-numeric-q": {"i_0": bad, "q_0": np.array([1.0, 2.0])},
    }[layout]
    path = _split_file(tmp_path, f"{kind}_{layout}", **arrays)
    with pytest.raises(TypeError):  # DTypePromotionError is a TypeError
        LegacyLoad().load(path, allow_pickle=True)
    with caplog.at_level(logging.WARNING):
        (result,) = decode_entries(path, allow_pickle=True)
    assert result.reason is SkipReason.NOT_NUMBERS
    assert result.stored is None and result.waveform is None
    assert result.warning is None and "not numbers" in str(result.error)
    name = "q" if layout == "numeric-i-bad-q" else "i"
    assert str(result.error).startswith(f"{name} values have dtype")
    assert caplog.records == []  # the legacy loader logs nothing before it raises
    for function in (decode, read_meta):
        with pytest.raises(ValueError, match="entry 0 cannot be read.*not numbers"):
            function(path, allow_pickle=True)


@pytest.mark.parametrize("kind", NON_NUMERIC)
@pytest.mark.parametrize("which", ["i", "q", "both"])
def test_a_length_mismatch_wins_over_non_numeric_arrays_as_in_the_legacy_loader(
    tmp_path, caplog, kind, which
):
    bad = _non_numeric(kind)
    numeric = np.array([1.0])
    arrays = {
        "i": {"i_0": bad, "q_0": numeric},
        "q": {"i_0": numeric, "q_0": bad},
        "both": {"i_0": bad, "q_0": bad[:1]},
    }[which]
    path = _split_file(tmp_path, f"{kind}_{which}", **arrays)
    with caplog.at_level(logging.WARNING, logger="RsWaveform.npz.load"):
        legacy = LegacyLoad().load(path, allow_pickle=True)
    legacy_records = list(caplog.record_tuples)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="RsWaveform.npz.load"):
        (result,) = decode_entries(path, allow_pickle=True)
    assert result.reason is SkipReason.LENGTH_MISMATCH
    assert result.stored is None
    assert "lengths are not identical" in str(result.warning)
    assert caplog.record_tuples == legacy_records
    assert len(legacy.storages) == 1 and legacy.storages[0].data.shape == (1024,)


def test_every_skip_has_a_code_and_a_kept_entry_has_none(tmp_path):
    path = _save_entries(
        tmp_path / "codes.npz",
        [
            {"iq": _samples(3), "meta": {"clock": 1e6}},
            {"meta": {}},
            {"i": np.zeros(2), "q": np.zeros(3)},
            {"i": np.array(["a"]), "q": np.array(["b"])},
            {"iq": _samples(3), "meta": {"clock": 0}},
        ],
    )
    results = decode_entries(path, allow_pickle=True)
    assert [r.reason for r in results] == [
        None,
        SkipReason.NO_I_VALUES,
        SkipReason.LENGTH_MISMATCH,
        SkipReason.NOT_NUMBERS,
        None,
    ]
    assert [r.stored is None for r in results] == [False, True, True, True, False]
    assert [r.warning is None for r in results] == [True, False, False, True, True]
    assert [r.reason is None for r in results] == [
        r.stored is not None for r in results
    ]


def test_a_wrapper_that_raises_for_not_numbers_matches_the_legacy_loader(tmp_path):
    path = _save_entries(
        tmp_path / "wrapped.npz",
        [{"i": np.array(["a"])}],
    )
    with pytest.raises(TypeError):
        LegacyLoad().load(path, allow_pickle=True)
    with pytest.raises(TypeError):
        _legacy_result_of(decode_entries(path, allow_pickle=True))


def _datetime_samples() -> np.ndarray:
    return np.array(["2020-01-01", "2020-01-02"], dtype="M8[D]")


def _structured_samples() -> np.ndarray:
    return np.array([(1, 2.0), (3, 4.0)], dtype=[("a", "<i4"), ("b", "<f8")])


@pytest.mark.parametrize(
    "samples",
    [
        pytest.param(_datetime_samples(), id="datetime"),
        pytest.param(_structured_samples(), id="structured"),
        pytest.param([1 + 2j, 3 + 4j], id="list"),
    ],
)
def test_a_hand_made_pickled_entry_is_an_entry_result_and_not_an_exception(
    tmp_path, samples
):
    # One entry only: the legacy loader fails on a pickled file with several entries.
    path = _save_entries(
        tmp_path / "hand_made.npz", [{"iq": samples, "meta": {"clock": 1e6}}]
    )
    legacy = LegacyLoad().load(path, allow_pickle=True)
    (result,) = decode_entries(path, allow_pickle=True)
    assert result.stored is not None and result.reason is None
    assert result.stored.meta == {"clock": 1e6}
    np.testing.assert_array_equal(result.stored.iq, legacy.storages[0].data)
    if isinstance(samples, list):  # a list is widened to complex and is a model entry
        assert result.waveform is not None and result.error is None
    else:
        assert result.waveform is None and result.error
        with pytest.raises(ValueError, match="entry 0 cannot be read"):
            decode(path, allow_pickle=True)


def test_stored_iq_is_the_array_of_the_waveform_for_complex_samples(tmp_path):
    path = _save_entries(
        tmp_path / "shared.npz", [{"iq": _samples(4), "meta": {"clock": 1e6}}]
    )
    (result,) = decode_entries(path, allow_pickle=True)
    assert result.stored is not None and result.waveform is not None
    assert result.stored.iq is result.waveform.iq  # documented: no second copy


def test_stored_iq_is_a_separate_array_when_the_samples_are_widened(tmp_path):
    path = _save_entries(
        tmp_path / "widened.npz",
        [{"iq": np.array([1.0, 2.0], dtype=np.float32), "meta": {"clock": 1e6}}],
    )
    (result,) = decode_entries(path, allow_pickle=True)
    assert result.stored is not None and result.waveform is not None
    assert result.stored.iq.dtype == np.float32  # as the legacy loader keeps it
    assert result.waveform.iq.dtype == np.complex64
    assert not np.shares_memory(result.stored.iq, result.waveform.iq)


def test_stored_meta_shares_nothing_with_the_waveform_meta(tmp_path):
    meta = {"clock": 1e6, "nested": {"values": [1, 2]}}
    path = _save_entries(tmp_path / "meta.npz", [{"iq": _samples(2), "meta": meta}])
    (result,) = decode_entries(path, allow_pickle=True)
    assert result.stored is not None and result.waveform is not None
    result.stored.meta["nested"]["values"].append(3)
    result.stored.meta["clock"] = 5.0
    assert result.waveform.meta["nested"] == {"values": [1, 2]}
    assert result.waveform.clock == 1e6


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.uint64])
def test_split_entry_with_unsigned_arrays_is_read_like_the_legacy_loader(
    tmp_path, dtype
):
    i_values = np.array([1, 2, 3], dtype=dtype)
    q_values = np.array([4, 5, 6], dtype=dtype)
    path = _split_file(tmp_path, "unsigned", i_0=i_values, q_0=q_values)
    waveform = decode(path)
    np.testing.assert_array_equal(waveform.iq, i_values + 1j * q_values)
    np.testing.assert_array_equal(waveform.iq, _legacy_data(path))
    assert read_meta(path) == [{}]
    (result,) = decode_entries(path)
    assert result.reason is None
