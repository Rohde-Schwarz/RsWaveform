"""The 0.6.0 package root, and the behavior of the alias modules under stress.

The legacy API stays backwards compatible until it is removed. In 0.6.0 the legacy
classes lived in the package root, so code could read, patch and delete their
dependencies there. These tests pin the root names of 0.6.0 and the effect of
patching them.
"""

from __future__ import annotations

import _thread
import builtins
import contextlib
import copy
import dis
import functools
import importlib
import io
import multiprocessing
import os
import pickle
import runpy
import sys
import threading
import types
import typing
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

import RsWaveform
from RsWaveform import legacy
from RsWaveform.legacy import meta as legacy_meta
from RsWaveform.legacy import rswaveform as legacy_module
from RsWaveform.legacy.meta import defaults as legacy_defaults

from ._deprecated import allow_deprecated_name, allowing_deprecated_name

# The tests read and patch the old root names on purpose; the warning of the old path
# is covered by test_legacy_shims.py.
pytestmark = allow_deprecated_name(
    "RsWaveform", "Iqw", "IqTar", "Storage", "ParentStorage"
)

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


def test_all_keeps_060_names_in_order_then_adds_model_api_and_three_warnings():
    assert RsWaveform.__all__[: len(ALL_060)] == ALL_060
    assert RsWaveform.__all__[len(ALL_060) :] == [
        "load",
        "save",
        "Waveform",
        "MultiSegmentWaveform",
        "MultiChannelWaveform",
        "WaveformLike",
        "WaveformFileError",
        "ClippingWarning",
        "ClockNotStoredWarning",
        "ZeroedSamplesWarning",
    ]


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


@allow_deprecated_name(
    "RsWaveform",
    "Iqw",
    "IqTar",
    "ParentStorage",
    "Storage",
    "Meta",
    "LoadInterface",
    "SaveInterface",
    "IndexedAccessor",
    "META_WV_DEFAULTS",
    "META_IQTAR_DEFAULTS",
    "_KNOWN_META_KEYS",
)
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
        with allowing_deprecated_name("RsWaveform"):
            RsWaveform.RsWaveform(clock=1e6)
    monkeypatch.setattr(RsWaveform, "_KNOWN_META_KEYS", frozenset({"comment"}))
    with pytest.warns(UserWarning, match="clock"):
        RsWaveform.RsWaveform(clock=1e6)
    monkeypatch.undo()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with allowing_deprecated_name("RsWaveform"):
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


@allow_deprecated_name("parent_storage.forward_to", "parent_storage.datetime")
def test_write_of_a_former_helper_name_is_visible_and_deletable(monkeypatch):
    old = _module("RsWaveform.parent_storage")

    monkeypatch.setattr(old, "forward_to", 1, raising=False)
    assert old.forward_to == 1
    assert vars(legacy.parent_storage)["forward_to"] == 1
    monkeypatch.undo()
    assert not hasattr(old, "forward_to")
    assert not hasattr(legacy.parent_storage, "forward_to")


def test_write_then_plain_delete_removes_the_name_like_in_060():
    old = _module("RsWaveform.parent_storage")
    plain = types.ModuleType("plain")
    setattr(plain, DATETIME, "original")

    original = legacy.parent_storage.datetime
    try:
        for module in (old, plain):
            setattr(module, DATETIME, 1)
            setattr(module, DATETIME, 2)
            del module.datetime
            assert not hasattr(module, DATETIME)
            assert DATETIME not in vars(module)
        assert not hasattr(legacy.parent_storage, DATETIME)
    finally:
        setattr(old, DATETIME, original)
    assert legacy.parent_storage.datetime is original


# Patch tools undo each write exactly, in any order ##################################


def _record_out_of_order(module: types.ModuleType, start, stop) -> list[object]:
    """Start two patches, stop the first one first, and record what is visible."""
    first = start(module, "first")
    second = start(module, "second")
    seen = [getattr(module, DATETIME)]
    stop(first)
    seen.append(getattr(module, DATETIME))
    stop(second)
    seen.append(getattr(module, DATETIME))
    return seen


def _start_mock_patch(module: types.ModuleType, value: str):
    patcher = mock.patch.object(module, DATETIME, value)
    patcher.start()
    return patcher


def _start_monkeypatch(module: types.ModuleType, value: str):
    patcher = pytest.MonkeyPatch()
    patcher.setattr(module, DATETIME, value)
    return patcher


_STOPPERS = {
    "mock.patch": (_start_mock_patch, lambda patcher: patcher.stop()),
    "monkeypatch": (_start_monkeypatch, lambda patcher: patcher.undo()),
}


@pytest.mark.parametrize("tool", _STOPPERS)
def test_out_of_order_undo_ends_like_on_a_plain_module(tool):
    # The first patch is stopped while the second one is still active. A plain module
    # (the old ``RsWaveform.parent_storage`` of 0.6.0) defines what is visible then.
    start, stop = _STOPPERS[tool]
    old = _module("RsWaveform.parent_storage")
    plain = types.ModuleType("plain")
    setattr(plain, DATETIME, legacy.parent_storage.datetime)

    original = legacy.parent_storage.datetime
    try:
        expected = _record_out_of_order(plain, start, stop)
        actual = _record_out_of_order(old, start, stop)
    finally:
        setattr(old, DATETIME, original)
    assert actual == expected
    # The second patch is still visible after the first is stopped, and the original
    # is back in between.
    assert actual[:2] == ["second", original]
    assert legacy.parent_storage.datetime is original


@pytest.mark.parametrize("tool", _STOPPERS)
def test_stopping_the_patches_in_reverse_order_restores_the_original(tool):
    start, stop = _STOPPERS[tool]
    old = _module("RsWaveform.parent_storage")

    original = legacy.parent_storage.datetime
    first = start(old, "first")
    second = start(old, "second")
    assert legacy.parent_storage.datetime == "second"
    stop(second)
    assert legacy.parent_storage.datetime == "first"
    stop(first)
    assert legacy.parent_storage.datetime is original


# The namespace of an alias ##########################################################


def test_vars_of_an_alias_lists_the_names_of_the_class_like_in_060():
    old = _module("RsWaveform.storage")

    namespace = vars(old)
    assert namespace["Storage"] is legacy.Storage
    assert namespace["encode_datetime"] is legacy.storage.encode_datetime
    assert namespace["__name__"] == "RsWaveform.storage"
    assert not {"typing", "forward_to", "_target"} & set(namespace)


def test_vars_of_an_alias_follows_writes_to_the_target(monkeypatch):
    old = _module("RsWaveform.parent_storage")

    vars(old)
    monkeypatch.setattr(legacy.parent_storage, DATETIME, "marker")
    assert vars(old)[DATETIME] == "marker"
    monkeypatch.undo()
    assert vars(old)[DATETIME] is not None
    assert vars(old)[DATETIME] is legacy.parent_storage.datetime


def test_vars_of_an_alias_package_keeps_its_own_submodules():
    from RsWaveform import meta

    submodule = importlib.import_module("RsWaveform.meta.defaults")
    namespace = vars(meta)
    assert namespace["Meta"] is legacy.Meta
    assert namespace["defaults"] is submodule
    assert namespace["defaults"] is not legacy_defaults


def test_none_written_through_an_alias_reaches_the_target(monkeypatch):
    old = _module("RsWaveform.parent_storage")

    monkeypatch.setattr(old, "extra_name", None, raising=False)
    assert vars(legacy.parent_storage)["extra_name"] is None
    monkeypatch.undo()
    assert not hasattr(legacy.parent_storage, "extra_name")


def test_direct_writes_to_the_target_and_concurrent_alias_reads_do_not_fail():
    # Code may write the target module directly while others read the alias. The
    # refresh of the alias namespace must not iterate a dictionary that changes.
    old = _module("RsWaveform.parent_storage")
    target_namespace = vars(legacy.parent_storage)

    barrier = threading.Barrier(8)
    errors: list[BaseException] = []
    keys = [f"direct_write_{index}" for index in range(8)]

    def write(index: int) -> None:
        barrier.wait()
        try:
            for step in range(2000):
                target_namespace[f"{keys[index]}_{step % 40}"] = step
                target_namespace.pop(f"{keys[index]}_{(step + 20) % 40}", None)
        except BaseException as error:  # noqa: BLE001 - reported below
            errors.append(error)

    def read(_: int) -> None:
        barrier.wait()
        try:
            for _step in range(2000):
                vars(old)
                hasattr(old, "no_such_name")
                getattr(old, DATETIME)
                dir(old)
        except BaseException as error:  # noqa: BLE001 - reported below
            errors.append(error)

    threads = [
        threading.Thread(target=write if index < 4 else read, args=(index,))
        for index in range(8)
    ]
    switch_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        sys.setswitchinterval(switch_interval)
        for name in [
            n for n in list(target_namespace) if n.startswith("direct_write_")
        ]:
            del target_namespace[name]
    assert errors == []
    assert not [name for name in vars(old) if name.startswith("direct_write_")]


# Writes into ``vars(alias)`` act like writes into the namespace of a plain module ###


def _observe_namespace_patches(module: types.ModuleType, patch_tool: str) -> list:
    """Patch ``datetime`` through the namespace, and record what is visible."""
    namespace = vars(module)
    seen: list[object] = []
    if patch_tool == "patch.dict":
        with mock.patch.dict(namespace, {DATETIME: "patched", "extra_name": 1}):
            seen += [getattr(module, DATETIME), getattr(module, "extra_name")]  # noqa: B009
    else:
        with pytest.MonkeyPatch.context() as patcher:
            patcher.setitem(namespace, DATETIME, "patched")
            patcher.setitem(namespace, "extra_name", 1)
            seen += [getattr(module, DATETIME), getattr(module, "extra_name")]  # noqa: B009
    seen += [hasattr(module, "extra_name"), "extra_name" in vars(module)]
    return seen


@pytest.mark.parametrize("patch_tool", ["patch.dict", "monkeypatch.setitem"])
@allow_deprecated_name("parent_storage.datetime")
def test_patching_the_namespace_acts_like_on_a_plain_module(patch_tool):
    old = _module("RsWaveform.parent_storage")
    plain = types.ModuleType("plain")
    original = legacy.parent_storage.datetime
    setattr(plain, DATETIME, original)

    expected = _observe_namespace_patches(plain, patch_tool)
    actual = _observe_namespace_patches(old, patch_tool)

    assert actual == expected == ["patched", 1, False, False]
    assert old.datetime is original
    assert legacy.parent_storage.datetime is original
    assert not hasattr(legacy.parent_storage, "extra_name")


def test_namespace_patch_reaches_the_legacy_code(monkeypatch):
    old = _module("RsWaveform.parent_storage")
    marker = object()

    with mock.patch.dict(vars(old), {DATETIME: marker}):
        assert legacy.parent_storage.datetime is marker
    assert legacy.parent_storage.datetime is not marker


def test_namespace_is_one_object_and_the_module_dict():
    old = _module("RsWaveform.parent_storage")

    assert vars(old) is vars(old)
    assert vars(old) is old.__dict__
    assert vars(old)["__name__"] == "RsWaveform.parent_storage"


def test_namespace_methods_forward_to_the_target():
    old = _module("RsWaveform.parent_storage")
    namespace = vars(old)

    try:
        namespace["first_name"] = 1
        namespace.update({"second_name": 2}, third_name=3)
        namespace |= {"fourth_name": 4}
        assert namespace.setdefault("fifth_name", 5) == 5
        assert namespace.setdefault("fifth_name", 6) == 5
        for name, value in [("first_name", 1), ("second_name", 2), ("third_name", 3)]:
            assert getattr(legacy.parent_storage, name) == value
        assert namespace.pop("first_name") == 1
        assert namespace.pop("first_name", "default") == "default"
        with pytest.raises(KeyError):
            namespace.pop("first_name")
        with pytest.raises(KeyError):
            del namespace["first_name"]
        del namespace["second_name"]
        assert not hasattr(legacy.parent_storage, "second_name")
        assert not hasattr(legacy.parent_storage, "first_name")
    finally:
        for name in ("first_name", "second_name", "third_name", "fourth_name"):
            vars(legacy.parent_storage).pop(name, None)
        vars(legacy.parent_storage).pop("fifth_name", None)


def test_namespace_popitem_and_clear_restore_through_update():
    old = _module("RsWaveform.parent_storage")
    namespace = vars(old)
    saved = dict(namespace)

    try:
        namespace.clear()
        assert not hasattr(legacy.parent_storage, "ParentStorage")
        assert "__name__" in namespace
        namespace.update(saved)
        name, value = namespace.popitem()
        assert value is saved[name]
        assert not hasattr(legacy.parent_storage, name)
    finally:
        namespace.update(saved)
    assert legacy.parent_storage.ParentStorage is legacy.ParentStorage
    assert dict(vars(old)) == saved


def test_namespace_write_of_a_dunder_stays_on_the_alias():
    old = _module("RsWaveform.parent_storage")
    namespace = vars(old)

    try:
        namespace["__fixture_marker__"] = 1
        assert old.__fixture_marker__ == 1
        assert not hasattr(legacy.parent_storage, "__fixture_marker__")
        del namespace["__fixture_marker__"]
        assert not hasattr(old, "__fixture_marker__")
    finally:
        old.__dict__.pop("__fixture_marker__", None)


def test_exec_in_the_namespace_assigns_like_in_a_plain_module():
    old = _module("RsWaveform.parent_storage")

    try:
        exec("exec_assigned = 5", vars(old))  # noqa: S102
        assert vars(old)["exec_assigned"] == 5
        assert vars(legacy.parent_storage)["exec_assigned"] == 5
    finally:
        vars(legacy.parent_storage).pop("exec_assigned", None)


def test_reload_does_not_write_helper_names_to_the_target():
    old = _module("RsWaveform.storage")

    importlib.reload(old)

    assert not {"forward_to", "_target"} & set(vars(legacy.storage))
    assert not {"typing", "forward_to", "_target"} & set(vars(old))


# Edge cases of the namespace view ###################################################


@contextlib.contextmanager
def _without_getframe():
    """Remove ``sys._getframe`` and put it back, whatever happens."""
    saved = sys._getframe
    del sys._getframe
    try:
        yield
    finally:
        sys._getframe = saved


def test_vars_gives_the_view_without_sys_getframe():
    old = _module("RsWaveform.parent_storage")

    with _without_getframe():
        namespace = vars(old)

    assert type(namespace) is not dict
    assert namespace["ParentStorage"] is legacy.ParentStorage
    assert hasattr(sys, "_getframe")


def test_dict_access_without_a_python_caller_gives_the_view():
    # A C function started as a thread has no Python frame below the alias.
    old = _module("RsWaveform.parent_storage")
    done = _thread.allocate_lock()
    done.acquire()
    # Only C functions run: ``getattr`` has no Python frame below it. If it raises,
    # the lock is never released and the test fails after the timeout.
    steps = [
        functools.partial(getattr, old, "__dict__"),
        functools.partial(done.release),
    ]
    _thread.start_new_thread(tuple, (map(functools.partial.__call__, steps),))
    assert done.acquire(timeout=10)


def test_namespace_copy_is_a_plain_dict_that_is_not_tied_to_the_alias():
    old = _module("RsWaveform.parent_storage")
    plain = types.ModuleType("plain")

    for module in (plain, old):
        duplicate = copy.copy(vars(module))
        assert type(duplicate) is dict
        assert duplicate == vars(module)
    duplicate = copy.copy(vars(old))
    duplicate[DATETIME] = "copy only"
    duplicate["copy_only_name"] = 1

    assert legacy.parent_storage.datetime is not duplicate[DATETIME]
    assert not hasattr(legacy.parent_storage, "copy_only_name")
    assert vars(old).__reduce__()[0] is dict


def test_namespace_deepcopy_fails_like_the_namespace_of_a_plain_module():
    old = _module("RsWaveform.parent_storage")
    plain = types.ModuleType("plain")
    setattr(plain, "os", os)  # noqa: B010 - a module among the names, as in 0.6.0

    with pytest.raises(TypeError) as plain_error:
        copy.deepcopy(vars(plain))
    with pytest.raises(TypeError) as alias_error:
        copy.deepcopy(vars(old))

    assert str(alias_error.value) == str(plain_error.value)


def test_namespace_accepts_a_key_that_is_not_a_string():
    old = _module("RsWaveform.parent_storage")
    namespace: typing.Any = vars(old)
    saved = dict(namespace)

    try:
        namespace[1] = 2
        assert namespace[1] == 2
        assert namespace is vars(old)
        assert 1 in vars(old)
        assert 1 not in vars(legacy.parent_storage)
        assert namespace.pop(1) == 2
        namespace[3] = 4
        namespace.clear()
        assert 3 not in vars(old)
        assert not hasattr(legacy.parent_storage, "ParentStorage")
    finally:
        namespace.pop(1, None)
        namespace.pop(3, None)
        namespace.update(saved)
    assert legacy.parent_storage.ParentStorage is legacy.ParentStorage
    assert dict(vars(old)) == saved


# ``forward_to`` outside the import system and the import machinery check ############


@pytest.mark.filterwarnings("ignore:.*found in sys.modules:RuntimeWarning")
def test_alias_module_runs_under_runpy_without_being_in_sys_modules():
    namespace = runpy.run_module("RsWaveform.storage", run_name="not_in_sys_modules")

    assert namespace["__getattr__"]("Storage") is legacy.Storage
    with pytest.raises(AttributeError, match="no_such_name"):
        namespace["__getattr__"]("no_such_name")
    assert sys.modules["RsWaveform.storage"] is _module("RsWaveform.storage")
    assert vars(_module("RsWaveform.storage"))["Storage"] is legacy.Storage


def _namespace_seen_from(filename: str) -> typing.Any:
    """Run ``alias.__dict__`` in code that claims to come from ``filename``."""
    scope: dict[str, typing.Any] = {"alias": _module("RsWaveform.parent_storage")}
    exec(compile("seen = alias.__dict__", filename, "exec"), scope)  # noqa: S102
    return scope["seen"]


def test_a_user_file_named_like_importlib_gets_the_view(tmp_path):
    folder = tmp_path / "importlib_helpers"
    folder.mkdir()
    path = folder / "_bootstrap_user.py"
    path.write_text("seen = alias.__dict__\n", encoding="utf-8")
    scope = {"alias": _module("RsWaveform.parent_storage")}

    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), scope)  # noqa: S102

    assert type(scope["seen"]) is not dict
    assert scope["seen"] is vars(_module("RsWaveform.parent_storage"))


@pytest.mark.parametrize(
    "filename",
    [
        "<frozen importlib._bootstrap>",
        "<frozen importlib._bootstrap_external>",
        str(Path(importlib.__file__).parent / "_bootstrap_external.py"),
    ],
)
def test_the_files_of_importlib_get_the_real_namespace(filename):
    assert type(_namespace_seen_from(filename)) is dict


def test_reload_still_gets_the_real_namespace_from_importlib():
    old = _module("RsWaveform.parent_storage")

    importlib.reload(old)

    assert "forward_to" not in vars(legacy.parent_storage)


# The forwarded root names cannot drift ##############################################


def _globals_read_by(module: types.ModuleType) -> set[str]:
    """Return the global names that the functions of ``module`` read at run time."""

    def loaded(code: types.CodeType) -> set[str]:
        names = {
            instruction.argval
            for instruction in dis.get_instructions(code)
            if instruction.opname in {"LOAD_GLOBAL", "LOAD_NAME"}
        }
        for constant in code.co_consts:
            if isinstance(constant, types.CodeType):
                names |= loaded(constant)
        return names

    def functions(value: object) -> list[types.FunctionType]:
        value = getattr(value, "__func__", value)
        if isinstance(value, property):
            value = [value.fget, value.fset, value.fdel]
        if isinstance(value, list):
            return [item for item in value if isinstance(item, types.FunctionType)]
        return [value] if isinstance(value, types.FunctionType) else []

    names: set[str] = set()
    for value in vars(module).values():
        members = vars(value).values() if isinstance(value, type) else [value]
        for member in members:
            for function in functions(member):
                if function.__module__ == module.__name__:
                    names |= loaded(function.__code__)
    return names - set(dir(builtins))


def test_forwarded_root_names_are_the_globals_the_legacy_classes_read():
    forwarded = set(getattr(type(RsWaveform), "_forward_names"))  # noqa: B009

    read_at_run_time = _globals_read_by(legacy_module) & set(vars(RsWaveform))

    assert forwarded == read_at_run_time
    assert forwarded  # the derivation finds something to compare


def test_every_forwarded_root_name_exists_in_the_legacy_module():
    forwarded = set(getattr(type(RsWaveform), "_forward_names"))  # noqa: B009

    assert all(hasattr(legacy_module, name) for name in forwarded)


def test_concurrent_writes_and_namespace_reads_do_not_fail():
    old = _module("RsWaveform.parent_storage")

    original = legacy.parent_storage.datetime
    barrier = threading.Barrier(8)
    errors: list[BaseException] = []

    def work(index: int) -> None:
        barrier.wait()
        try:
            for step in range(200):
                setattr(old, DATETIME, (index, step))
                vars(old)[DATETIME]
                getattr(old, DATETIME)
                dir(old)
        except BaseException as error:  # noqa: BLE001 - reported below
            errors.append(error)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        setattr(old, DATETIME, original)
    assert errors == []
    assert vars(old)[DATETIME] is original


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


@allow_deprecated_name("Meta", "meta.Meta")
def test_meta_is_reachable_through_every_path_after_a_round_trip():
    meta = pickle.loads(pickle.dumps(legacy_meta.Meta(clock=1e6)))  # noqa: S301
    assert isinstance(meta, RsWaveform.meta.Meta)
    assert meta["clock"] == 1e6
