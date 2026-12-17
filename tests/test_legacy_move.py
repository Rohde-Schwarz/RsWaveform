"""The legacy classes live in ``RsWaveform.legacy``; the old paths are aliases.

Covers the move: identity across the old and the new import paths, no warnings from
importing the aliases or from reads through a function, forwarding of attribute
writes, and 0.6.0 pickles (which name the old module paths) that still load. The
warning of a read in source code is covered by ``test_legacy_shims.py``.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import io
import pickle
import re
import subprocess
import sys
import types
import typing
import warnings
from pathlib import Path

import numpy as np
import pytest

import RsWaveform
from RsWaveform import legacy
from RsWaveform.legacy import meta as legacy_meta
from RsWaveform.legacy.meta import defaults as legacy_defaults
from RsWaveform.legacy.meta.meta_base import MetaBase

ROOT = Path(__file__).resolve().parents[1]
PICKLES = Path(__file__).resolve().parent / "data" / "pickles_060"

# Old module path, new module path, names that both must expose as the same object.
ALIASES = [
    ("RsWaveform.storage", "RsWaveform.legacy.storage", ["Storage"]),
    (
        "RsWaveform.parent_storage",
        "RsWaveform.legacy.parent_storage",
        ["ParentStorage"],
    ),
    (
        "RsWaveform.load_interface",
        "RsWaveform.legacy.load_interface",
        ["LoadInterface"],
    ),
    (
        "RsWaveform.save_interface",
        "RsWaveform.legacy.save_interface",
        ["SaveInterface", "warn_gain_ignored", "warn_gain_and_scale_ignored"],
    ),
    ("RsWaveform.meta", "RsWaveform.legacy.meta", ["Meta", "MetaWv", "MetaIqtar"]),
    ("RsWaveform.meta.meta_base", "RsWaveform.legacy.meta.meta_base", ["MetaBase"]),
    ("RsWaveform.meta.meta_wv", "RsWaveform.legacy.meta.meta_wv", ["MetaWv"]),
    ("RsWaveform.meta.meta_iqtar", "RsWaveform.legacy.meta.meta_iqtar", ["MetaIqtar"]),
    (
        "RsWaveform.meta.defaults",
        "RsWaveform.legacy.meta.defaults",
        ["DefaultClock", "META_WV_DEFAULTS", "META_IQTAR_DEFAULTS"],
    ),
    (
        "RsWaveform.utility.indexed_access",
        "RsWaveform.legacy.indexed_access",
        ["IndexedAccessor"],
    ),
    (
        "RsWaveform.utility.integer_indexedproperty",
        "RsWaveform.legacy.integer_indexedproperty",
        ["IntegerIndexedProperty"],
    ),
]
ALIAS_IDS = [old for old, _, _ in ALIASES]

# Class names that moved, and the old root attribute that must still resolve to them.
MOVED_CLASSES = [
    "RsWaveform",
    "Iqw",
    "IqTar",
    "ParentStorage",
    "Storage",
    "Meta",
    "LoadInterface",
    "SaveInterface",
    "IndexedAccessor",
]

# The moved classes that a 0.6.0 pickle names at the package root. They stay bound.
PICKLED_ROOT_CLASSES = ["RsWaveform", "Iqw", "IqTar"]

MARKER = "__fixture_marker__"


def _module(name: str) -> types.ModuleType:
    """Import a module as a plain module object, so attribute checks stay dynamic."""
    return importlib.import_module(name)


def _run(code: str, *flags: str) -> subprocess.CompletedProcess:
    return subprocess.run(  # noqa: S603 - fixed arguments, test interpreter
        [sys.executable, *flags, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )


# Identity across the paths ##########################################################


@pytest.mark.parametrize("name", PICKLED_ROOT_CLASSES)
def test_root_name_is_the_legacy_class(name):
    assert getattr(RsWaveform, name) is getattr(legacy, name)


@pytest.mark.parametrize(
    "name", [name for name in MOVED_CLASSES if name not in PICKLED_ROOT_CLASSES]
)
def test_the_other_moved_classes_are_not_bound_at_the_root(name):
    # No 0.6.0 pickle names them at the root, see test_legacy_shims.py.
    assert not hasattr(RsWaveform, name)


@pytest.mark.parametrize(("old", "new", "names"), ALIASES, ids=ALIAS_IDS)
def test_old_module_gives_the_same_objects_as_the_legacy_module(old, new, names):
    old_module = importlib.import_module(old)
    new_module = importlib.import_module(new)
    for name in names:
        assert getattr(old_module, name) is getattr(new_module, name)


@pytest.mark.parametrize("name", ["storage", "parent_storage", "meta"])
def test_old_submodule_stays_an_attribute_of_the_package(name):
    assert getattr(RsWaveform, name).__name__ == f"RsWaveform.{name}"


def test_integer_indexed_property_alias_is_the_moved_class():
    module = _module("RsWaveform.utility.integer_indexedproperty")

    assert getattr(module, "IntegerIndexedProperty") is legacy.IntegerIndexedProperty  # noqa: B009 - silent read
    assert issubclass(legacy.IntegerIndexedProperty, legacy.IndexedAccessor)


def test_isinstance_holds_across_both_import_paths():
    Meta = getattr(_module("RsWaveform.meta"), "Meta")  # noqa: B009 - silent read
    ParentStorage = getattr(_module("RsWaveform.parent_storage"), "ParentStorage")  # noqa: B009 - silent read
    Storage = getattr(_module("RsWaveform.storage"), "Storage")  # noqa: B009 - silent read

    parent = legacy.ParentStorage(2)
    assert isinstance(parent, ParentStorage)
    assert isinstance(parent.storages[0], Storage)
    assert isinstance(parent.storages[0].meta, Meta)
    assert isinstance(ParentStorage().storages[0], legacy.Storage)
    assert isinstance(legacy.RsWaveform(), getattr(RsWaveform, "RsWaveform"))  # noqa: B009 - silent read
    assert issubclass(getattr(RsWaveform, "Iqw"), legacy.RsWaveform)  # noqa: B009 - silent read
    assert issubclass(legacy.IqTar, getattr(RsWaveform, "RsWaveform"))  # noqa: B009 - silent read


def test_subclass_of_old_base_class_path_is_a_legacy_subclass():
    OldLoadInterface = getattr(_module("RsWaveform.load_interface"), "LoadInterface")  # noqa: B009 - silent read

    class Loader(OldLoadInterface):
        def load(self, file):  # pragma: no cover - never called
            raise NotImplementedError

        def load_in_chunks(self, file, samples, offset):  # pragma: no cover
            raise NotImplementedError

        def load_meta(self, file):  # pragma: no cover
            raise NotImplementedError

    assert issubclass(Loader, legacy.LoadInterface)
    assert legacy.RsWaveform(load=Loader).loader.__class__ is Loader


def test_moved_classes_report_a_legacy_module():
    classes = [getattr(legacy, name) for name in legacy.__all__]
    wrong = [
        cls.__qualname__
        for cls in classes
        if not cls.__module__.startswith("RsWaveform.legacy.")
    ]
    assert wrong == []


def test_legacy_package_exports_every_moved_name():
    expected = {*MOVED_CLASSES, "IntegerIndexedProperty"}
    assert set(legacy.__all__) == expected


def test_format_packages_stay_where_they_are():
    assert RsWaveform.wv.Load.__module__ == "RsWaveform.wv.load"
    assert RsWaveform.iqtar.Save.__module__ == "RsWaveform.iqtar.save"


# No warnings ########################################################################


@pytest.mark.parametrize(("old", "new", "names"), ALIASES, ids=ALIAS_IDS)
def test_alias_module_emits_no_warning(old, new, names):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        module = importlib.reload(importlib.import_module(old))
        for name in names:
            getattr(module, name)
        dir(module)


def test_root_names_read_through_a_function_emit_no_warning():
    # Reading the old names in source code warns, see test_legacy_shims.py.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name in PICKLED_ROOT_CLASSES:
            getattr(RsWaveform, name)


@pytest.mark.parametrize(
    "code",
    [
        "import RsWaveform; "
        "[getattr(RsWaveform, n) for n in ('Iqw', 'RsWaveform', 'IqTar')]",
        "import RsWaveform.legacy",
        "import RsWaveform.storage, RsWaveform.parent_storage",
        "import RsWaveform.meta.defaults",
        "import RsWaveform.meta.meta_wv; "
        "from RsWaveform.utility.indexed_access import IndexedAccessor",
        # Importing a format package or the legacy modules first must not break the
        # import cycle between the legacy classes and the format packages.
        "import RsWaveform.wv.load",
        "import RsWaveform.iqtar",
        "import RsWaveform.legacy.rswaveform",
        "import RsWaveform.bulk",
        "import RsWaveform.utility.clock",
    ],
)
def test_import_is_silent_in_a_fresh_interpreter(code):
    result = _run(code, "-W", "error")
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


# Behavior of the alias modules ######################################################


def test_alias_module_raises_attribute_error_for_an_unknown_name():
    storage = _module("RsWaveform.storage")

    with pytest.raises(AttributeError, match=r"RsWaveform\.storage.*no_such_name"):
        storage.no_such_name  # noqa: B018


def test_alias_module_does_not_forward_dunder_lookups():
    storage = _module("RsWaveform.storage")

    assert not hasattr(storage, "__wrapped__")
    assert storage.__name__ == "RsWaveform.storage"


def test_alias_module_does_not_list_the_removed_names():
    storage = _module("RsWaveform.storage")

    assert not {"Storage", "encode_datetime", "msgpack_import"} & set(dir(storage))


def test_star_import_of_an_alias_gives_the_public_names():
    namespace: dict = {}
    exec("from RsWaveform.parent_storage import *", namespace)  # noqa: S102
    assert namespace["ParentStorage"] is legacy.ParentStorage


def test_removed_module_constants_stay_readable_through_getattr():
    storage = _module("RsWaveform.storage")

    assert callable(getattr(storage, "encode_datetime"))  # noqa: B009 - silent read
    assert getattr(storage, "msgpack_import") is legacy.storage.msgpack_import  # noqa: B009 - silent read


def test_patching_an_alias_attribute_changes_the_real_module(monkeypatch):
    old = _module("RsWaveform.parent_storage")

    original = legacy.parent_storage.datetime
    marker = object()
    monkeypatch.setattr(old, "datetime", marker)
    assert legacy.parent_storage.datetime is marker
    assert getattr(old, "datetime") is marker  # noqa: B009 - silent read
    monkeypatch.undo()
    assert legacy.parent_storage.datetime is original
    assert getattr(old, "datetime") is original  # noqa: B009 - silent read


def test_nested_patches_are_undone_in_reverse_order():
    old = _module("RsWaveform.parent_storage")

    original = legacy.parent_storage.datetime
    with pytest.MonkeyPatch.context() as outer:
        outer.setattr(old, "datetime", 1)
        with pytest.MonkeyPatch.context() as inner:
            inner.setattr(old, "datetime", 2)
            assert legacy.parent_storage.datetime == 2
        assert legacy.parent_storage.datetime == 1
    assert legacy.parent_storage.datetime is original


def test_new_name_written_through_an_alias_is_removed_again(monkeypatch):
    old = _module("RsWaveform.parent_storage")

    monkeypatch.setattr(old, "extra_name", 5, raising=False)
    assert vars(legacy.parent_storage)["extra_name"] == 5
    monkeypatch.undo()
    assert not hasattr(legacy.parent_storage, "extra_name")


def test_deleting_a_name_that_was_not_written_deletes_it_from_the_target():
    old = _module("RsWaveform.parent_storage")

    vars(legacy.parent_storage)["temporary_name"] = 1
    del old.temporary_name
    assert not hasattr(legacy.parent_storage, "temporary_name")
    assert not hasattr(old, "temporary_name")


def test_dunder_attribute_written_to_an_alias_stays_on_the_alias():
    old = _module("RsWaveform.parent_storage")

    setattr(old, MARKER, 1)
    try:
        assert not hasattr(legacy.parent_storage, "__fixture_marker__")
        del old.__fixture_marker__
        assert not hasattr(old, "__fixture_marker__")
    finally:
        old.__dict__.pop("__fixture_marker__", None)


def test_alias_package_keeps_its_old_submodules():
    from RsWaveform import meta

    importlib.import_module("RsWaveform.meta.meta_wv")
    importlib.import_module("RsWaveform.meta.defaults")
    assert meta.meta_wv.__name__ == "RsWaveform.meta.meta_wv"
    assert getattr(meta.meta_wv, "MetaWv") is legacy_meta.meta_wv.MetaWv  # noqa: B009 - silent read
    defaults = getattr(meta.defaults, "META_WV_DEFAULTS")  # noqa: B009 - silent read
    assert defaults is legacy_defaults.META_WV_DEFAULTS


def test_alias_module_type_is_named_in_error_messages():
    assert type(_module("RsWaveform.storage")).__name__ == "_AliasModule"


def test_the_unreleased_indexed_access_path_resolves_to_the_legacy_class():
    old = _module("RsWaveform.utility.indexed_access")

    assert old.IndexedAccessor is legacy.IndexedAccessor


def test_type_hints_of_the_legacy_classes_resolve():
    failures = {}
    for name in legacy.__all__:
        cls = getattr(legacy, name)
        if not isinstance(cls, type):
            continue
        for member_name, member in vars(cls).items():
            member = getattr(member, "__func__", member)
            member = member.fget if isinstance(member, property) else member
            if not inspect.isfunction(member):
                continue
            try:
                typing.get_type_hints(member)
            except Exception as error:  # noqa: BLE001 - collected for the message
                failures[f"{name}.{member_name}"] = repr(error)
    assert failures == {}


# Library code uses the new path #####################################################

ALIAS_MODULE_FILES = {
    "storage.py",
    "parent_storage.py",
    "load_interface.py",
    "save_interface.py",
    "meta/__init__.py",
    "meta/defaults.py",
    "meta/meta_base.py",
    "meta/meta_wv.py",
    "meta/meta_iqtar.py",
    "utility/indexed_access.py",
    "utility/integer_indexedproperty.py",
}
OLD_MODULES = {
    "storage",
    "parent_storage",
    "load_interface",
    "save_interface",
    "meta",
    "utility.indexed_access",
    "utility.integer_indexedproperty",
}


def _old_path_imports(path: Path, package: str) -> list[str]:
    """Return the imports in ``path`` that name an old module path."""
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.ImportFrom):
            continue
        module = node.module or ""
        parts = package.split(".")
        if node.level:
            base = parts[: len(parts) - node.level + 1]
            module = ".".join([*base, module] if module else base)
        stripped = module.removeprefix("RsWaveform.")
        candidates = [stripped]
        if module == "RsWaveform":
            candidates = [alias.name for alias in node.names]
        if any(
            c == m or c.startswith(f"{m}.") for c in candidates for m in OLD_MODULES
        ):
            found.append(f"{path.name}:{node.lineno}")
    return found


def test_library_code_imports_the_legacy_classes_from_the_legacy_package():
    src = ROOT / "src" / "RsWaveform"
    offenders = []
    for path in src.rglob("*.py"):
        relative = path.relative_to(src).as_posix()
        if relative in ALIAS_MODULE_FILES or relative.startswith("legacy/"):
            continue
        if relative == "__init__.py":
            # The root re-exports the alias modules on purpose.
            continue
        package = ".".join(["RsWaveform", *path.relative_to(src).parts[:-1]])
        offenders += [f"{relative} ({hit})" for hit in _old_path_imports(path, package)]
    assert offenders == []


# 0.6.0 pickles ######################################################################


def _same(left, right) -> bool:
    """Compare two objects deeply, with numpy arrays and the legacy containers."""
    if type(left) is not type(right):
        return False
    if isinstance(left, np.ndarray):
        return left.dtype == right.dtype and np.array_equal(left, right)
    if isinstance(left, MetaBase):
        return _same(left._items, right._items)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _same(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(map(_same, left, right))
    if hasattr(left, "__dict__") and not isinstance(left, float):
        return _same(vars(left), vars(right))
    return left == right


@pytest.fixture(scope="module")
def expected_objects():
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import make_pickles_060
    finally:
        sys.path.remove(str(ROOT / "tools"))
    return make_pickles_060.build_objects()


PICKLE_FILES = sorted(path.name for path in PICKLES.glob("*.pkl"))
EXPECTED_PICKLES = {
    "iqtar.pkl",
    "iqw.pkl",
    "meta.pkl",
    "meta_no_defaults.pkl",
    "parent_storage.pkl",
    "parent_storage_protocol2.pkl",
    "rswaveform.pkl",
    "storage.pkl",
    "storage_default_clock.pkl",
}


def _readme_hashes() -> dict[str, str]:
    rows = re.findall(
        r"^\| `([^`]+\.pkl)` \| ([0-9a-f]{64}) \|$",
        (PICKLES / "README.md").read_text(encoding="utf-8"),
        flags=re.MULTILINE,
    )
    return dict(rows)


def test_pickle_fixtures_are_the_expected_files():
    assert set(PICKLE_FILES) == EXPECTED_PICKLES


@pytest.mark.parametrize("name", sorted(EXPECTED_PICKLES))
def test_pickle_fixture_matches_the_hash_in_the_readme(name):
    digest = hashlib.sha256((PICKLES / name).read_bytes()).hexdigest()
    assert _readme_hashes()[name] == digest


def test_readme_lists_exactly_the_fixtures():
    assert set(_readme_hashes()) == EXPECTED_PICKLES


def test_fixtures_load_in_a_fresh_interpreter_with_warnings_as_errors():
    code = (
        "import pathlib, pickle\n"
        f"for path in sorted(pathlib.Path({str(PICKLES)!r}).glob('*.pkl')):\n"
        "    pickle.loads(path.read_bytes())\n"
        "print('loaded')\n"
    )
    result = _run(code, "-W", "error")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "loaded"
    assert result.stderr == ""


class _RecordingUnpickler(pickle.Unpickler):
    """Unpickler that records the (module, name) pair of every global it resolves."""

    def __init__(self, file):
        super().__init__(file)
        self.references: set[tuple[str, str]] = set()

    def find_class(self, module, name):
        self.references.add((module, name))
        return super().find_class(module, name)


def _global_references(data: bytes) -> set[tuple[str, str]]:
    """Return the (module, name) pairs that a pickle imports."""
    unpickler = _RecordingUnpickler(io.BytesIO(data))
    unpickler.load()
    return unpickler.references


@pytest.mark.parametrize("name", PICKLE_FILES)
def test_060_pickle_names_the_old_module_paths(name):
    modules = {m for m, _ in _global_references((PICKLES / name).read_bytes())}
    assert not any(m.startswith("RsWaveform.legacy") for m in modules)
    assert modules & {
        "RsWaveform",
        "RsWaveform.storage",
        "RsWaveform.meta",
        "RsWaveform.parent_storage",
    }


@pytest.mark.parametrize("name", PICKLE_FILES)
def test_060_pickle_loads_and_equals_the_expected_object(name, expected_objects):
    expected_name = name.removesuffix(".pkl").removesuffix("_protocol2")
    loaded = pickle.loads((PICKLES / name).read_bytes())  # noqa: S301 - committed fixture
    assert _same(loaded, expected_objects[expected_name])


def test_060_pickles_load_as_the_legacy_classes():
    def load(name):
        return pickle.loads((PICKLES / f"{name}.pkl").read_bytes())  # noqa: S301

    assert type(load("storage")) is legacy.Storage
    assert type(load("parent_storage")) is legacy.ParentStorage
    assert type(load("meta")) is legacy.Meta
    assert type(load("rswaveform")) is legacy.RsWaveform
    assert type(load("iqw")) is legacy.Iqw
    assert type(load("iqtar")) is legacy.IqTar
    assert type(load("meta").clock) is legacy_defaults.DefaultClock


def test_loaded_060_waveform_still_works():
    waveform = pickle.loads((PICKLES / "rswaveform.pkl").read_bytes())  # noqa: S301
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = legacy.RsWaveform()
        again.frombytes(waveform.tobytes())
    assert again.data[0].shape == waveform.data[0].shape
    assert again.meta[0]["clock"] == 4e6
    assert waveform.meta[0]["clock"] == 4e6


def test_loaded_060_parent_storage_keeps_its_values(expected_objects):
    parent = pickle.loads((PICKLES / "parent_storage.pkl").read_bytes())  # noqa: S301
    assert parent.number_of_storages() == 2
    assert parent.filename == "fixture.wv"
    assert parent.timestamp.year == 2026
    assert [s.meta["clock"] for s in parent.storages] == [1e6, 2e6]


# Pickles written by the current code ################################################


@pytest.mark.parametrize("protocol", [2, 5])
def test_pickle_round_trip_of_the_current_classes(protocol, expected_objects):
    for name, obj in expected_objects.items():
        again = pickle.loads(pickle.dumps(obj, protocol=protocol))  # noqa: S301
        assert _same(again, obj), name


def test_new_pickles_name_the_legacy_module_paths(expected_objects):
    storage_refs = _global_references(pickle.dumps(expected_objects["storage"], 5))
    assert ("RsWaveform.legacy.storage", "Storage") in storage_refs
    assert ("RsWaveform.legacy.meta", "Meta") in storage_refs
    waveform_refs = _global_references(pickle.dumps(expected_objects["rswaveform"], 5))
    assert ("RsWaveform.legacy.rswaveform", "RsWaveform") in waveform_refs
    clock_refs = _global_references(pickle.dumps(expected_objects["meta"], 5))
    assert ("RsWaveform.legacy.meta.defaults", "DefaultClock") in clock_refs
