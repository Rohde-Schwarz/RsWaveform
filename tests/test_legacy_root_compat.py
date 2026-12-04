"""The 0.6.0 package root, and the behavior of the alias modules under stress.

The legacy API stays backwards compatible until it is removed. In 0.6.0 the legacy
classes lived in the package root, so code could read, patch and delete their
dependencies there. These tests pin the root names of 0.6.0 and the effect of
patching them.
"""

from __future__ import annotations

import copy
import importlib
import io
import multiprocessing
import pickle
import threading
import types
import warnings
from pathlib import Path

import numpy as np
import pytest

import RsWaveform
from RsWaveform import legacy
from RsWaveform.legacy import meta as legacy_meta
from RsWaveform.legacy import rswaveform as legacy_module
from RsWaveform.legacy.meta import defaults as legacy_defaults

DATETIME = "datetime"


def _module(name: str) -> types.ModuleType:
    """Import a module as a plain module object, so attribute checks stay dynamic."""
    return importlib.import_module(name)


PICKLES = Path(__file__).resolve().parent / "data" / "pickles_060"

# ``dir(RsWaveform)`` of the 0.6.0 release, without dunders.
ROOT_NAMES_060 = [
    "BulkError",
    "CodecError",
    "CodecNotFoundError",
    "EncryptionNotSupportedError",
    "IntegerIndexedProperty",
    "IqTar",
    "IqTarParseError",
    "IqTarSpecWarning",
    "Iqw",
    "LoadInterface",
    "META_IQTAR_DEFAULTS",
    "META_WV_DEFAULTS",
    "Meta",
    "PackageNotFoundError",
    "ParentStorage",
    "ReadManyError",
    "RsWaveform",
    "RsWaveformError",
    "SaveInterface",
    "WaveformItem",
    "WriteManyError",
    "WvParseError",
    "WvSpecWarning",
    "WvWriter",
    "_KNOWN_META_KEYS",
    "annotations",
    "bulk",
    "calculate_par",
    "calculate_peak",
    "calculate_rms",
    "codecs",
    "conversion",
    "convert",
    "convert_to_db",
    "errors",
    "formats",
    "io",
    "iqtar",
    "iqw",
    "load_interface",
    "meta",
    "normalize",
    "np",
    "npz",
    "parent_storage",
    "read_many",
    "save_interface",
    "storage",
    "typing",
    "utility",
    "version",
    "warnings",
    "write_many",
    "wv",
]
ALL_060 = [
    "RsWaveform",
    "Iqw",
    "IqTar",
    "load_interface",
    "save_interface",
    "calculate_par",
    "calculate_peak",
    "calculate_rms",
    "normalize",
    "convert_to_db",
    "convert",
    "write_many",
    "read_many",
    "WaveformItem",
    "WvWriter",
    "RsWaveformError",
    "BulkError",
    "WriteManyError",
    "ReadManyError",
    "WvParseError",
    "IqTarParseError",
    "CodecError",
    "EncryptionNotSupportedError",
    "CodecNotFoundError",
    "WvSpecWarning",
    "IqTarSpecWarning",
]


# The root namespace #################################################################


def test_every_root_name_of_060_still_exists():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        missing = [name for name in ROOT_NAMES_060 if not hasattr(RsWaveform, name)]
    assert missing == []


def test_dir_lists_every_root_name_of_060():
    assert set(ROOT_NAMES_060) <= set(dir(RsWaveform))


def test_all_is_unchanged():
    assert RsWaveform.__all__ == ALL_060


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("META_WV_DEFAULTS", legacy_defaults.META_WV_DEFAULTS),
        ("META_IQTAR_DEFAULTS", legacy_defaults.META_IQTAR_DEFAULTS),
        ("_KNOWN_META_KEYS", legacy_module._KNOWN_META_KEYS),
        ("Meta", legacy.Meta),
        ("ParentStorage", legacy.ParentStorage),
        ("LoadInterface", legacy.LoadInterface),
        ("SaveInterface", legacy.SaveInterface),
        ("RsWaveform", legacy.RsWaveform),
        ("Iqw", legacy.Iqw),
        ("IqTar", legacy.IqTar),
        ("io", io),
        ("np", np),
    ],
)
def test_root_name_is_the_same_object_as_in_the_legacy_package(name, expected):
    assert getattr(RsWaveform, name) is expected


def test_root_submodule_names_are_the_old_module_paths():
    assert RsWaveform.meta.__name__ == "RsWaveform.meta"
    assert RsWaveform.storage.__name__ == "RsWaveform.storage"
    assert RsWaveform.load_interface.__name__ == "RsWaveform.load_interface"


def test_integer_indexed_property_stays_reachable_with_its_warning():
    with pytest.warns(DeprecationWarning, match="RsWaveform.legacy.IndexedAccessor"):
        alias = RsWaveform.IntegerIndexedProperty
    assert alias is legacy.IntegerIndexedProperty


def test_from_import_of_every_root_name_works():
    namespace: dict = {}
    names = [
        n for n in ROOT_NAMES_060 if n not in {"IntegerIndexedProperty", "annotations"}
    ]
    exec(f"from RsWaveform import {', '.join(names)}", namespace)  # noqa: S102
    assert namespace["META_WV_DEFAULTS"] is legacy_defaults.META_WV_DEFAULTS


# Patching the root names ############################################################


def test_patching_root_parent_storage_changes_what_a_waveform_builds(monkeypatch):
    class FakeParentStorage(legacy.ParentStorage):
        pass

    monkeypatch.setattr(RsWaveform, "ParentStorage", FakeParentStorage)
    assert type(RsWaveform.RsWaveform().parent_storage) is FakeParentStorage
    assert type(RsWaveform.Iqw().parent_storage) is FakeParentStorage
    assert type(RsWaveform.IqTar().parent_storage) is FakeParentStorage
    monkeypatch.undo()
    assert RsWaveform.ParentStorage is legacy.ParentStorage
    assert type(RsWaveform.RsWaveform().parent_storage) is legacy.ParentStorage


def test_patching_root_load_interface_changes_the_loader_check(monkeypatch):
    class NotALoader:
        pass

    with pytest.raises(ValueError, match="Loader is not of type"):
        RsWaveform.RsWaveform(load=NotALoader)  # ty: ignore[invalid-argument-type]
    monkeypatch.setattr(RsWaveform, "LoadInterface", object)
    assert isinstance(
        RsWaveform.RsWaveform(load=NotALoader).loader,  # ty: ignore[invalid-argument-type]
        NotALoader,
    )
    monkeypatch.undo()
    with pytest.raises(ValueError, match="Loader is not of type"):
        RsWaveform.RsWaveform(load=NotALoader)  # ty: ignore[invalid-argument-type]


def test_patching_root_save_interface_changes_the_saver_check(monkeypatch):
    class NotASaver:
        pass

    with pytest.raises(ValueError, match="Saver is not of type"):
        RsWaveform.RsWaveform(save=NotASaver)  # ty: ignore[invalid-argument-type]
    monkeypatch.setattr(RsWaveform, "SaveInterface", object)
    assert isinstance(
        RsWaveform.RsWaveform(save=NotASaver).saver,  # ty: ignore[invalid-argument-type]
        NotASaver,
    )
    monkeypatch.undo()
    with pytest.raises(ValueError, match="Saver is not of type"):
        RsWaveform.RsWaveform(save=NotASaver)  # ty: ignore[invalid-argument-type]


def test_patching_root_known_meta_keys_changes_the_spelling_check(monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        RsWaveform.RsWaveform(clock=1e6)
    monkeypatch.setattr(RsWaveform, "_KNOWN_META_KEYS", frozenset({"comment"}))
    with pytest.warns(UserWarning, match="clock"):
        RsWaveform.RsWaveform(clock=1e6)
    monkeypatch.undo()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        RsWaveform.RsWaveform(clock=1e6)


def test_patching_root_io_changes_how_bytes_are_written(monkeypatch):
    class FakeIo:
        @staticmethod
        def BytesIO(*args):  # noqa: N802 - mirrors io.BytesIO
            raise RuntimeError("patched io")

    monkeypatch.setattr(RsWaveform, "io", FakeIo)
    with pytest.raises(RuntimeError, match="patched io"):
        RsWaveform.RsWaveform().tobytes()
    monkeypatch.undo()
    assert RsWaveform.io is io
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert RsWaveform.RsWaveform().tobytes().startswith(b"{TYPE")


def test_patching_root_warnings_changes_the_warning_call(monkeypatch):
    calls = []

    class FakeWarnings:
        @staticmethod
        def warn(*args, **kwargs):
            calls.append(args[0])

    monkeypatch.setattr(RsWaveform, "warnings", FakeWarnings)
    RsWaveform.RsWaveform(not_a_known_key=1)
    assert len(calls) == 1
    monkeypatch.undo()
    with pytest.warns(UserWarning, match="not_a_known_key"):
        RsWaveform.RsWaveform(not_a_known_key=1)


@pytest.mark.parametrize(
    "name", ["ParentStorage", "LoadInterface", "SaveInterface", "_KNOWN_META_KEYS"]
)
def test_deleting_a_root_name_removes_it_for_the_classes_too(name):
    value = getattr(RsWaveform, name)
    try:
        delattr(RsWaveform, name)
        assert not hasattr(RsWaveform, name)
        assert name not in vars(legacy_module)
    finally:
        setattr(RsWaveform, name, value)
    assert getattr(legacy_module, name) is value


def test_patching_root_meta_does_not_change_the_waveform_like_in_060(monkeypatch):
    # In 0.6.0 the root ``Meta`` was only an annotation of the classes.
    class FakeMeta:
        pass

    monkeypatch.setattr(RsWaveform, "Meta", FakeMeta)
    assert isinstance(RsWaveform.RsWaveform().meta[0], legacy.Meta)


def test_patching_an_unrelated_root_name_stays_local(monkeypatch):
    monkeypatch.setattr(RsWaveform, "convert", None)
    assert not hasattr(legacy_module, "convert")


def test_root_import_of_a_submodule_still_works_after_patching(monkeypatch):
    monkeypatch.setattr(RsWaveform, "ParentStorage", legacy.ParentStorage)
    from RsWaveform import wv

    assert wv is RsWaveform.wv


# The alias mechanism ################################################################


def test_reload_keeps_the_active_override_so_the_undo_restores(monkeypatch):
    old = _module("RsWaveform.parent_storage")

    original = legacy.parent_storage.datetime
    monkeypatch.setattr(old, "datetime", 7)
    importlib.reload(old)
    assert legacy.parent_storage.datetime == 7
    monkeypatch.undo()
    assert legacy.parent_storage.datetime is original


def test_helper_names_are_not_kept_on_an_alias():
    old = _module("RsWaveform.storage")

    assert not {"typing", "forward_to", "_target"} & set(vars(old))


def test_write_of_a_former_helper_name_is_visible_and_deletable(monkeypatch):
    old = _module("RsWaveform.parent_storage")

    monkeypatch.setattr(old, "forward_to", 1, raising=False)
    assert old.forward_to == 1
    assert vars(legacy.parent_storage)["forward_to"] == 1
    monkeypatch.undo()
    assert not hasattr(old, "forward_to")
    assert not hasattr(legacy.parent_storage, "forward_to")


def test_write_then_plain_delete_restores_the_value_before_the_last_write():
    # Differs from 0.6.0, where the delete removed the name. Documented in the
    # alias module and in the changelog.
    old = _module("RsWaveform.parent_storage")

    original = legacy.parent_storage.datetime
    setattr(old, DATETIME, 1)
    setattr(old, DATETIME, 2)
    del old.datetime
    assert legacy.parent_storage.datetime == 1
    del old.datetime
    assert legacy.parent_storage.datetime is original


def test_concurrent_writes_and_deletes_end_in_the_original_state():
    old = _module("RsWaveform.parent_storage")

    original = legacy.parent_storage.datetime
    barrier = threading.Barrier(8)

    def work(index: int) -> None:
        barrier.wait()
        for step in range(200):
            setattr(old, DATETIME, (index, step))
            del old.datetime

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert legacy.parent_storage.datetime is original


# Copying and process boundaries #####################################################


def _load(name: str):
    return pickle.loads((PICKLES / f"{name}.pkl").read_bytes())  # noqa: S301


@pytest.mark.parametrize("name", ["storage", "parent_storage", "rswaveform", "meta"])
def test_copy_and_deepcopy_of_an_unpickled_legacy_object(name):
    original = _load(name)
    for duplicate in (copy.copy(original), copy.deepcopy(original)):
        assert type(duplicate) is type(original)
    deep = copy.deepcopy(original)
    if name == "storage":
        assert np.array_equal(deep.data, original.data)
        assert deep.data is not original.data
        assert deep.meta == original.meta
        assert deep.meta is not original.meta
    elif name == "parent_storage":
        assert deep.storages[1].meta == original.storages[1].meta
        assert deep.storages is not original.storages
    elif name == "rswaveform":
        assert np.array_equal(deep.data[0], original.data[0])
    else:
        assert deep == original


def _describe_storage(storage) -> tuple[str, int, float]:
    """Run in a child process: report type, length and clock of a Storage."""
    return (
        f"{type(storage).__module__}.{type(storage).__qualname__}",
        storage.samples,
        float(storage.meta["clock"]),
    )


def _make_storage(count: int):
    """Run in a child process: build a Storage and send it back."""
    storage = legacy.Storage()
    storage.data = np.arange(count, dtype=np.complex128)
    storage.meta["clock"] = 5e6
    return storage


def test_storage_crosses_a_spawned_process_in_both_directions():
    context = multiprocessing.get_context("spawn")
    sent = _load("storage")
    with context.Pool(1) as pool:
        described = pool.apply(_describe_storage, (sent,))
        received = pool.apply(_make_storage, (6,))
    assert described == ("RsWaveform.legacy.storage.Storage", 16, 2e6)
    assert type(received) is legacy.Storage
    assert received.samples == 6
    assert received.meta["clock"] == 5e6


def test_meta_is_reachable_through_every_path_after_a_round_trip():
    meta = pickle.loads(pickle.dumps(legacy_meta.Meta(clock=1e6)))  # noqa: S301
    assert isinstance(meta, RsWaveform.meta.Meta)
    assert meta["clock"] == 1e6
