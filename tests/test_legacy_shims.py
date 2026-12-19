"""The old names that RsWaveform 1.0 removed from the package root and the old modules.

Covers the error that reading a removed name raises (``AttributeError`` for attribute
access, ``ImportError`` for ``from X import name``), the hint in the message, the paths
that stay usable (``RsWaveform.legacy``, unpickling of 0.6.0 files, reads through a
function call that pickle uses), and the strict-mode checks in fresh interpreters.
"""

from __future__ import annotations

import ast
import importlib
import io
import pickle
import subprocess
import sys
import types
import typing
import warnings
from pathlib import Path
from unittest import mock

import pytest

import RsWaveform
from RsWaveform import _alias, _removed_names, legacy

ROOT = Path(__file__).resolve().parents[1]
PICKLES = Path(__file__).resolve().parent / "data" / "pickles_060"

# The class names that the package root removed.
ROOT_NAMES = [
    "RsWaveform",
    "Iqw",
    "IqTar",
    "ParentStorage",
    "Storage",
    "Meta",
    "LoadInterface",
    "SaveInterface",
    "IndexedAccessor",
    "IntegerIndexedProperty",
]

# Old module, name, and the path that the hint gives as the replacement.
ALIAS_NAMES = [
    ("RsWaveform.storage", "Storage", "RsWaveform.legacy.Storage"),
    (
        "RsWaveform.storage",
        "encode_datetime",
        "RsWaveform.legacy.storage.encode_datetime",
    ),
    (
        "RsWaveform.storage",
        "msgpack_import",
        "RsWaveform.legacy.storage.msgpack_import",
    ),
    ("RsWaveform.parent_storage", "ParentStorage", "RsWaveform.legacy.ParentStorage"),
    ("RsWaveform.load_interface", "LoadInterface", "RsWaveform.legacy.LoadInterface"),
    ("RsWaveform.save_interface", "SaveInterface", "RsWaveform.legacy.SaveInterface"),
    (
        "RsWaveform.save_interface",
        "warn_gain_ignored",
        "RsWaveform.legacy.save_interface.warn_gain_ignored",
    ),
    ("RsWaveform.meta", "Meta", "RsWaveform.legacy.Meta"),
    ("RsWaveform.meta", "MetaWv", "RsWaveform.legacy.meta.MetaWv"),
    ("RsWaveform.meta", "MetaIqtar", "RsWaveform.legacy.meta.MetaIqtar"),
    (
        "RsWaveform.meta.meta_base",
        "MetaBase",
        "RsWaveform.legacy.meta.meta_base.MetaBase",
    ),
    ("RsWaveform.meta.meta_wv", "MetaWv", "RsWaveform.legacy.meta.meta_wv.MetaWv"),
    (
        "RsWaveform.meta.meta_iqtar",
        "MetaIqtar",
        "RsWaveform.legacy.meta.meta_iqtar.MetaIqtar",
    ),
    (
        "RsWaveform.meta.defaults",
        "DefaultClock",
        "RsWaveform.legacy.meta.defaults.DefaultClock",
    ),
    (
        "RsWaveform.meta.defaults",
        "META_WV_DEFAULTS",
        "RsWaveform.legacy.meta.defaults.META_WV_DEFAULTS",
    ),
    (
        "RsWaveform.utility.integer_indexedproperty",
        "IntegerIndexedProperty",
        "RsWaveform.legacy.IndexedAccessor",
    ),
]
ALIAS_IDS = [f"{module}.{name}" for module, name, _ in ALIAS_NAMES]

# Root constants and the path where they live now.
ROOT_CONSTANTS = [
    ("META_WV_DEFAULTS", "RsWaveform.legacy.meta.defaults.META_WV_DEFAULTS"),
    ("META_IQTAR_DEFAULTS", "RsWaveform.legacy.meta.defaults.META_IQTAR_DEFAULTS"),
    ("_KNOWN_META_KEYS", "RsWaveform.legacy.rswaveform._KNOWN_META_KEYS"),
]
CONSTANT_NAMES = [name for name, _ in ROOT_CONSTANTS]

# The only removed root names that a 0.6.0 pickle names (see the fixtures in
# ``tests/data/pickles_060``). They stay bound for unpickling. ``Storage``,
# ``ParentStorage`` and ``Meta`` are pickled under their own module paths.
PICKLED_ROOT_NAMES = ["RsWaveform", "Iqw", "IqTar"]

# Every other removed root name is not bound at all.
UNBOUND_ROOT_NAMES = [n for n in ROOT_NAMES if n not in PICKLED_ROOT_NAMES] + (
    CONSTANT_NAMES
)

# The root names that the new API replaces, with the pieces that the hint must name.
NEW_API_HINTS = {
    "RsWaveform": ["RsWaveform.load", "RsWaveform.save"],
    "Iqw": ["RsWaveform.load", "RsWaveform.save"],
    "IqTar": ["RsWaveform.load", "RsWaveform.save"],
    "Storage": ["Waveform"],
    "ParentStorage": ["MultiSegmentWaveform", "MultiChannelWaveform"],
    "Meta": ["Waveform.meta"],
}


def read_attribute(module: types.ModuleType, name: str) -> typing.Any:
    """Read ``module.name`` with a source-level attribute access in this file."""
    code = compile(f"module.{name}", __file__, "eval")
    return eval(code, {"__name__": __name__, "module": module})  # noqa: S307


def import_from(module_name: str, name: str) -> typing.Any:
    """Run ``from module_name import name`` as source code of this file."""
    namespace = {"__name__": __name__}
    code = compile(f"from {module_name} import {name}", __file__, "exec")
    exec(code, namespace)  # noqa: S102
    return namespace[name]


def _run(code: str, *flags: str) -> subprocess.CompletedProcess:
    return subprocess.run(  # noqa: S603 - fixed arguments, test interpreter
        [sys.executable, *flags, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )


@pytest.fixture
def record():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield caught


def _deprecations(record) -> list[warnings.WarningMessage]:
    return [w for w in record if issubclass(w.category, DeprecationWarning)]


# Attribute reads raise ###############################################################


@pytest.mark.parametrize("name", ROOT_NAMES)
def test_reading_a_removed_root_name_raises_attribute_error(name):
    with pytest.raises(AttributeError, match=rf"RsWaveform\.{name} was removed in 1.0"):
        read_attribute(RsWaveform, name)


@pytest.mark.parametrize(("name", "replacement"), ROOT_CONSTANTS)
def test_reading_a_removed_root_constant_raises_attribute_error(name, replacement):
    with pytest.raises(AttributeError, match=rf"RsWaveform\.{name} was removed in 1.0"):
        read_attribute(RsWaveform, name)


@pytest.mark.parametrize(
    ("module_name", "name", "replacement"), ALIAS_NAMES, ids=ALIAS_IDS
)
def test_reading_a_removed_name_of_an_old_module_raises_attribute_error(
    module_name, name, replacement
):
    module = importlib.import_module(module_name)
    with pytest.raises(AttributeError, match=rf"{module_name}\.{name} was removed"):
        read_attribute(module, name)


@pytest.mark.parametrize(
    "name", [n for n in ROOT_NAMES if n != "IntegerIndexedProperty"]
)
def test_the_root_hint_names_the_legacy_replacement(name):
    with pytest.raises(AttributeError) as info:
        read_attribute(RsWaveform, name)

    assert f"use RsWaveform.legacy.{name} instead" in str(info.value)


@pytest.mark.parametrize(("name", "replacement"), ROOT_CONSTANTS)
def test_the_root_constant_hint_names_where_the_constant_lives_now(name, replacement):
    with pytest.raises(AttributeError) as info:
        read_attribute(RsWaveform, name)

    assert f"use {replacement} instead" in str(info.value)


@pytest.mark.parametrize(
    ("module_name", "name", "replacement"), ALIAS_NAMES, ids=ALIAS_IDS
)
def test_the_alias_hint_names_the_old_path_and_the_replacement(
    module_name, name, replacement
):
    with pytest.raises(AttributeError) as info:
        read_attribute(importlib.import_module(module_name), name)

    text = str(info.value)
    assert text.startswith(f"{module_name}.{name} was removed in 1.0")
    assert f"use {replacement} instead" in text


@pytest.mark.parametrize(("name", "pieces"), sorted(NEW_API_HINTS.items()))
def test_the_hint_points_to_the_new_api_where_there_is_one(name, pieces):
    with pytest.raises(AttributeError) as info:
        read_attribute(RsWaveform, name)

    for piece in pieces:
        assert piece in str(info.value)


def test_the_root_integer_indexed_property_hint_names_the_accessor():
    with pytest.raises(AttributeError, match=r"RsWaveform\.legacy\.IndexedAccessor"):
        read_attribute(RsWaveform, "IntegerIndexedProperty")


def test_every_read_of_a_removed_name_raises_and_nothing_is_recorded(record):
    for _ in range(3):
        with pytest.raises(AttributeError):
            read_attribute(RsWaveform, "Storage")

    assert _deprecations(record) == []


def test_a_read_site_raises_at_each_of_many_runs():
    def read():
        return RsWaveform.Storage  # ty: ignore[missing-attribute]

    for _ in range(20):
        with pytest.raises(AttributeError, match="was removed in 1.0"):
            read()


def test_unknown_root_name_raises_attribute_error_without_a_hint():
    with pytest.raises(AttributeError) as info:
        read_attribute(RsWaveform, "no_such_name")

    assert "was removed" not in str(info.value)


def test_unknown_name_of_an_old_module_raises_attribute_error_without_a_hint():
    module = importlib.import_module("RsWaveform.storage")
    with pytest.raises(AttributeError) as info:
        read_attribute(module, "no_such_name")

    assert "was removed" not in str(info.value)


# From-imports raise ImportError with the hint ########################################


@pytest.mark.parametrize("name", ROOT_NAMES + CONSTANT_NAMES)
def test_from_import_of_a_removed_root_name_raises_import_error_with_hint(name):
    with pytest.raises(ImportError, match=rf"RsWaveform\.{name} was removed in 1.0"):
        import_from("RsWaveform", name)


@pytest.mark.parametrize(
    ("module_name", "name", "replacement"), ALIAS_NAMES, ids=ALIAS_IDS
)
def test_from_import_of_a_removed_alias_name_raises_import_error_with_hint(
    module_name, name, replacement
):
    with pytest.raises(ImportError) as info:
        import_from(module_name, name)

    assert f"use {replacement} instead" in str(info.value)


# What stays usable ###################################################################


def test_the_legacy_package_exports_every_moved_name_and_stays_silent(record):
    from RsWaveform.legacy import meta
    from RsWaveform.legacy import storage as legacy_storage

    for name in legacy.__all__:
        assert getattr(legacy, name) is not None
    assert legacy.Storage is not None
    assert meta.Meta is legacy.Meta
    assert callable(legacy_storage.encode_datetime)
    assert _deprecations(record) == []


@pytest.mark.parametrize(
    "name", [n for n in ROOT_NAMES if n != "IntegerIndexedProperty"]
)
def test_from_import_of_each_legacy_name_works(name):
    value = import_from("RsWaveform.legacy", name)

    assert value is getattr(legacy, name)


@pytest.mark.parametrize("name", ["RsWaveform", "Storage", "Meta"])
def test_legacy_names_are_the_objects_that_the_legacy_package_exports(name):
    assert getattr(legacy, name) is import_from("RsWaveform.legacy", name)


@pytest.mark.parametrize(
    "code",
    [
        "import RsWaveform; import RsWaveform.legacy",
        "import RsWaveform.storage",
        "import RsWaveform.parent_storage, RsWaveform.load_interface",
        "import RsWaveform.save_interface, RsWaveform.meta.meta_wv",
        "import RsWaveform.meta.defaults, RsWaveform.utility.integer_indexedproperty",
        "import RsWaveform.storage as storage",
        "from RsWaveform import storage, meta, parent_storage",
        "from RsWaveform import load, save, Waveform, MultiSegmentWaveform",
        "from RsWaveform import MultiChannelWaveform, WaveformLike, convert",
        "from RsWaveform import read_many, write_many, WaveformItem, WvWriter",
        "from RsWaveform import wv, iqw, iqtar, load_interface, save_interface",
        "from RsWaveform.legacy import RsWaveform, Iqw, IqTar, Storage, Meta",
    ],
)
def test_imports_without_a_removed_name_are_silent_in_strict_mode(code):
    result = _run(code, "-W", "error::DeprecationWarning")

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


def test_the_library_does_not_read_a_removed_name(tmp_path):
    code = (
        "import numpy as np\n"
        "import RsWaveform\n"
        "from RsWaveform import legacy\n"
        "from RsWaveform import Waveform, MultiSegmentWaveform, load, save\n"
        "from RsWaveform import convert, read_many, write_many, WaveformItem\n"
        f"folder = {str(tmp_path)!r}\n"
        "iq = np.exp(1j * np.arange(32)).astype(np.complex64)\n"
        "classes = {'wv': legacy.RsWaveform, 'iqw': legacy.Iqw}\n"
        "classes['iq.tar'] = legacy.IqTar\n"
        "for suffix in ('wv', 'iqw', 'iq.tar', 'npz'):\n"
        "    path = folder + '/a.' + suffix\n"
        "    save(Waveform(iq=iq, clock=1e9), path)\n"
        "    assert load(path).iq.shape == (32,)\n"
        "    if suffix in classes:\n"
        "        old = classes[suffix](file=path)\n"
        "        old.save(folder + '/b.' + suffix)\n"
        "convert(folder + '/a.wv', folder + '/c.npz')\n"
        "[parent] = read_many([folder + '/a.wv'])\n"
        "write_many([(folder + '/d.wv', parent)])\n"
        "print('done')\n"
    )
    result = _run(code, "-W", "error::DeprecationWarning")

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "done"


def test_other_root_names_stay_usable(record):
    for name in ["load", "save", "Waveform", "wv", "iqw", "convert", "WvWriter"]:
        read_attribute(RsWaveform, name)

    assert _deprecations(record) == []


def test_the_module_attribute_of_an_old_module_is_still_the_module():
    storage = read_attribute(RsWaveform, "storage")

    assert isinstance(storage, types.ModuleType)
    assert storage.__name__ == "RsWaveform.storage"


# Reads through a function call, the way pickle reads them ###########################


@pytest.mark.parametrize(
    "read",
    [
        pytest.param(lambda m, n: getattr(m, n), id="getattr"),
        pytest.param(lambda m, n: getattr(m, n, None), id="getattr-default"),
    ],
)
def test_a_function_call_reads_a_pickled_root_name_as_the_legacy_object(read):
    for name in PICKLED_ROOT_NAMES:
        assert read(RsWaveform, name) is getattr(legacy, name)


@pytest.mark.parametrize(
    "read",
    [
        pytest.param(lambda m, n: getattr(m, n), id="getattr"),
        pytest.param(lambda m, n: getattr(m, n, None), id="getattr-default"),
    ],
)
def test_a_function_call_reads_a_removed_alias_name_as_the_legacy_object(read):
    assert read(importlib.import_module("RsWaveform.storage"), "Storage") is (
        legacy.Storage
    )


def test_hasattr_of_an_old_module_name_is_true_because_pickle_resolves_it():
    # 0.6.0 pickles name ``RsWaveform.storage.Storage``, so the old module keeps it.
    assert hasattr(importlib.import_module("RsWaveform.storage"), "Storage") is True


@pytest.mark.parametrize("name", UNBOUND_ROOT_NAMES)
def test_an_unbound_removed_root_name_is_absent_for_introspection(name):
    sentinel = object()

    assert hasattr(RsWaveform, name) is False
    assert getattr(RsWaveform, name, sentinel) is sentinel
    assert name not in vars(RsWaveform)
    assert name not in dir(RsWaveform)


@pytest.mark.parametrize("name", UNBOUND_ROOT_NAMES)
def test_a_hasattr_guarded_read_of_an_unbound_root_name_never_raises(name):
    if hasattr(RsWaveform, name):
        read_attribute(RsWaveform, name)


@pytest.mark.parametrize("name", PICKLED_ROOT_NAMES)
def test_the_pickled_root_names_stay_in_the_namespace_for_unpickling(name):
    assert vars(RsWaveform)[name] is getattr(legacy, name)
    assert name not in dir(RsWaveform)


def test_a_write_of_an_unbound_root_name_is_visible_until_the_undo(monkeypatch):
    monkeypatch.setattr(RsWaveform, "Storage", legacy.Storage, raising=False)
    assert read_attribute(RsWaveform, "Storage") is legacy.Storage
    monkeypatch.undo()

    assert hasattr(RsWaveform, "Storage") is False
    with pytest.raises(AttributeError, match="was removed in 1.0"):
        read_attribute(RsWaveform, "Storage")


def test_dir_of_the_root_hides_the_removed_names():
    names = set(dir(RsWaveform))

    assert "load" in names
    assert "Waveform" in names
    assert not set(ROOT_NAMES) & names
    assert not set(CONSTANT_NAMES) & names


def test_dir_of_an_old_module_hides_its_removed_names():
    names = set(dir(importlib.import_module("RsWaveform.storage")))

    assert "Storage" not in names


def test_star_import_of_the_root_gives_only_the_public_names():
    namespace: dict = {}
    exec("from RsWaveform import *", namespace)  # noqa: S102

    assert namespace["load"] is RsWaveform.load
    assert not set(ROOT_NAMES) & set(namespace)
    assert not set(CONSTANT_NAMES) & set(namespace)


REJECTING_MODULES = sorted({module for module, _, _ in ALIAS_NAMES})

# A module that still forwards a name that is not removed, so type checkers see it.
KEPT_PUBLIC_NAMES = {"RsWaveform.utility.integer_indexedproperty": {"IndexedAccessor"}}


@pytest.mark.parametrize("module_name", REJECTING_MODULES)
def test_star_import_of_an_old_module_binds_no_removed_name(module_name, record):
    namespace: dict = {}
    exec(f"from {module_name} import *", namespace)  # noqa: S102

    assert set(namespace) - {"__builtins__"} == set()
    assert importlib.import_module(module_name).__all__ == []
    assert _deprecations(record) == []


def _statements_that_type_checkers_see(path: str) -> list[ast.stmt]:
    """Return the top-level statements of a file, and the ones that follow a
    ``typing.TYPE_CHECKING`` test, without the ones under ``not typing.TYPE_CHECKING``.
    """
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    seen: list[ast.stmt] = []
    pending = list(tree.body)
    while pending:
        node = pending.pop(0)
        if isinstance(node, ast.If):
            test = ast.unparse(node.test)
            if test == "typing.TYPE_CHECKING":
                pending.extend(node.body)
            elif test == "not typing.TYPE_CHECKING":
                pending.extend(node.orelse)
            else:
                seen.append(node)
        else:
            seen.append(node)
    return seen


@pytest.mark.parametrize("module_name", REJECTING_MODULES)
def test_an_old_module_shows_no_name_to_a_type_checker(module_name):
    module = importlib.import_module(module_name)
    seen = _statements_that_type_checkers_see(module.__file__ or "")

    # Only the helper and the submodules of the alias package are visible, and the
    # names that the module still forwards (``IndexedAccessor`` for the module that
    # kept it in 0.7).
    allowed = {"typing", "forward_to", "defaults", "meta_base", "meta_iqtar", "meta_wv"}
    allowed |= KEPT_PUBLIC_NAMES.get(module_name, set())
    assert _public_names_bound_by(seen) <= allowed


def test_the_root_shows_no_removed_name_and_no_catch_all_hook_to_a_type_checker():
    seen = _statements_that_type_checkers_see(RsWaveform.__file__ or "")

    bound = _public_names_bound_by(seen)
    assert "__getattr__" not in {n.name for n in seen if hasattr(n, "name")}
    assert not {*PICKLED_ROOT_NAMES, *UNBOUND_ROOT_NAMES} & bound
    assert {"load", "save", "Waveform", "convert"} <= bound


def _public_names_bound_by(statements: list[ast.stmt]) -> set[str]:
    """Return the names that imports and definitions in ``statements`` bind."""
    names: set[str] = set()
    for node in statements:
        if isinstance(node, ast.Import | ast.ImportFrom):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.FunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return {name for name in names if not name.startswith("_")}


def test_star_import_of_the_unreleased_indexed_access_path_still_binds_its_name():
    namespace: dict = {}
    exec("from RsWaveform.utility.indexed_access import *", namespace)  # noqa: S102

    assert namespace["IndexedAccessor"] is legacy.IndexedAccessor


def test_star_import_of_the_root_does_not_bind_a_removed_class():
    namespace: dict = {}
    exec("from RsWaveform import *", namespace)  # noqa: S102

    assert "Iqw" not in namespace
    assert "IqTar" not in namespace


def test_patching_a_root_name_gives_the_patched_value_and_the_undo_restores_it(
    monkeypatch,
):
    marker = object()
    monkeypatch.setattr(RsWaveform, "IqTar", marker)
    assert getattr(RsWaveform, "IqTar") is marker  # noqa: B009 - silent read
    monkeypatch.undo()

    assert vars(RsWaveform)["IqTar"] is legacy.IqTar


def test_patching_a_pickled_root_name_with_mock_restores_it():
    sentinel = object()
    with mock.patch("RsWaveform.Iqw", sentinel):
        assert getattr(RsWaveform, "Iqw") is sentinel  # noqa: B009 - silent read

    assert getattr(RsWaveform, "Iqw") is legacy.Iqw  # noqa: B009 - silent read


# Unpickling 0.6.0 files ##############################################################


@pytest.mark.parametrize("path", sorted(PICKLES.glob("*.pkl")), ids=lambda p: p.name)
def test_unpickling_a_060_file_is_silent(path, record):
    obj = pickle.loads(path.read_bytes())  # noqa: S301 - committed fixture

    assert type(obj).__module__.startswith("RsWaveform.legacy.")
    assert _deprecations(record) == []


class _RecordingUnpickler(pickle.Unpickler):
    """Unpickler that remembers every global that the data resolves."""

    resolved: typing.ClassVar[set[tuple[str, str]]]

    def find_class(self, module: str, name: str) -> typing.Any:
        type(self).resolved.add((module, name))
        return super().find_class(module, name)


def test_the_060_fixtures_name_only_three_classes_at_the_package_root():
    _RecordingUnpickler.resolved = set()
    for path in sorted(PICKLES.glob("*.pkl")):
        _RecordingUnpickler(io.BytesIO(path.read_bytes())).load()

    at_the_root = {
        name for module, name in _RecordingUnpickler.resolved if module == "RsWaveform"
    }
    assert at_the_root == set(PICKLED_ROOT_NAMES)
    assert ("RsWaveform.storage", "Storage") in _RecordingUnpickler.resolved


def test_unpickling_with_the_pure_python_unpickler_is_silent(record):
    data = (PICKLES / "rswaveform.pkl").read_bytes()
    obj = pickle._Unpickler(io.BytesIO(data)).load()  # noqa: S301, SLF001

    assert isinstance(obj, legacy.RsWaveform)
    assert _deprecations(record) == []


def test_unpickling_in_strict_mode_in_a_fresh_interpreter():
    code = (
        "import pathlib, pickle\n"
        f"for path in sorted(pathlib.Path({str(PICKLES)!r}).glob('*.pkl')):\n"
        "    pickle.loads(path.read_bytes())\n"
        "print('loaded')\n"
    )
    result = _run(code, "-W", "error::DeprecationWarning")

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "loaded"
    assert result.stderr == ""


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (b"cRsWaveform\nIqw\n.", "Iqw"),
        (b"cRsWaveform\nIqTar\n.", "IqTar"),
        (b"cRsWaveform\nRsWaveform\n.", "RsWaveform"),
    ],
)
def test_unpickling_a_root_class_path_of_060_resolves_the_legacy_class(data, expected):
    obj = pickle.loads(data)  # noqa: S301 - a fixed reference

    assert obj is getattr(legacy, expected)


# Strict mode in fresh interpreters ###################################################


@pytest.mark.parametrize(
    "code",
    [
        "import RsWaveform; RsWaveform.Storage",
        "import RsWaveform; RsWaveform.IqTar",
        "import RsWaveform.storage; RsWaveform.storage.Storage",
        "import RsWaveform.meta; RsWaveform.meta.Meta",
    ],
)
def test_strict_mode_turns_an_attribute_read_into_attribute_error(code):
    result = _run(code, "-W", "error::DeprecationWarning")

    assert result.returncode != 0
    assert "AttributeError" in result.stderr
    assert "was removed in 1.0" in result.stderr
    assert "RsWaveform.legacy." in result.stderr


@pytest.mark.parametrize(
    "code",
    [
        "from RsWaveform import Iqw",
        "from RsWaveform import META_WV_DEFAULTS",
        "from RsWaveform.storage import Storage",
    ],
)
def test_strict_mode_turns_a_from_import_into_import_error_with_the_hint(code):
    result = _run(code, "-W", "error::DeprecationWarning")

    assert result.returncode != 0
    assert "ImportError" in result.stderr
    assert "was removed in 1.0" in result.stderr


# Helpers of the removal #############################################################


def test_a_frame_without_an_instruction_at_its_position_has_no_instruction():
    code = types.SimpleNamespace(co_code=b"")
    frame = typing.cast(
        "types.FrameType", types.SimpleNamespace(f_code=code, f_lasti=4)
    )

    assert _removed_names._instruction_at(frame) == ""  # noqa: SLF001


def test_no_error_without_a_calling_frame():
    with mock.patch.object(sys, "_getframe", side_effect=ValueError):
        assert (
            _removed_names.reject_old_name("RsWaveform", "Storage", legacy.Storage, "x")
            is None
        )


def test_a_removed_name_without_a_calling_frame_raises_attribute_error():
    with mock.patch.object(sys, "_getframe", side_effect=ValueError):
        with pytest.raises(AttributeError, match="was removed in 1.0"):
            _removed_names.raise_removed_name(
                "RsWaveform", "Storage", legacy.Storage, "RsWaveform.legacy"
            )


def test_the_replacement_of_a_name_that_legacy_does_not_export_is_its_module():
    text = _removed_names._message(  # noqa: SLF001
        "RsWaveform.storage", "encode_datetime", object(), "RsWaveform.legacy.storage"
    )

    assert "use RsWaveform.legacy.storage.encode_datetime instead" in text
    assert "or " not in text.split("instead", 1)[1]


def test_the_replacement_of_an_exported_name_is_the_legacy_package():
    text = _removed_names._message(  # noqa: SLF001
        "RsWaveform.storage", "Storage", legacy.Storage, "RsWaveform.legacy.storage"
    )

    assert "use RsWaveform.legacy.Storage instead" in text


def test_a_name_with_the_same_title_but_another_object_is_not_the_legacy_class():
    text = _removed_names._message(  # noqa: SLF001
        "RsWaveform.storage", "Storage", object(), "RsWaveform.legacy.storage"
    )

    assert "use RsWaveform.legacy.storage.Storage instead" in text


def test_reject_on_read_twice_for_a_module_adds_names_and_keeps_the_class(monkeypatch):
    module = types.ModuleType("fake_removed_root")
    vars(module).update(old=1, other=2)
    monkeypatch.setitem(sys.modules, "fake_removed_root", module)

    _alias.reject_on_read("fake_removed_root", {"old": "RsWaveform.legacy"})
    first_class = type(module)
    _alias.reject_on_read("fake_removed_root", {"old": "RsWaveform.legacy"})
    assert type(module) is first_class

    _alias.reject_on_read("fake_removed_root", {"other": "RsWaveform.legacy.meta"})
    shim_type = typing.cast("typing.Any", type(module))
    assert shim_type._removed_targets == {  # noqa: SLF001
        "old": "RsWaveform.legacy",
        "other": "RsWaveform.legacy.meta",
    }
    assert shim_type.__mro__.count(_alias._RejectingModule) == 1  # noqa: SLF001


def test_the_unreleased_indexed_access_path_stays_usable():
    module = importlib.import_module("RsWaveform.utility.indexed_access")

    assert read_attribute(module, "IndexedAccessor") is legacy.IndexedAccessor
    assert import_from("RsWaveform.utility.indexed_access", "IndexedAccessor")


def test_a_module_that_an_alias_target_imports_is_still_readable():
    storage = importlib.import_module("RsWaveform.storage")

    assert read_attribute(storage, "np").__name__ == "numpy"
    assert import_from("RsWaveform.storage", "abc").__name__ == "abc"
