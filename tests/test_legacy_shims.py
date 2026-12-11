"""The old import paths of the legacy classes warn once per name.

Covers the deprecation of the root names (``RsWaveform.Storage``) and of the alias
modules (``RsWaveform.storage`` and so on): one ``DeprecationWarning`` per name and
process, the warning text, the location that the warning points at, the paths that stay
silent (``RsWaveform.legacy``, unpickling, reads through a function call) and the
strict-mode checks in fresh interpreters.

The tests reset the once-per-process record, and they remove the root names that other
tests may have written back, so they pass in any order.
"""

from __future__ import annotations

import importlib
import io
import pickle
import re
import subprocess
import sys
import threading
import types
import typing
import warnings
from pathlib import Path
from unittest import mock

import pytest

import RsWaveform
from RsWaveform import _alias, _shim_warning, legacy

from ._deprecated import allow_deprecated_name

ROOT = Path(__file__).resolve().parents[1]
PICKLES = Path(__file__).resolve().parent / "data" / "pickles_060"

# The class names that reading the package root warns about.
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
]

# Old module, name, and the name that the warning gives as the replacement.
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

# The root names that the new API replaces, with the pieces that the text must name.
NEW_API_HINTS = {
    "RsWaveform": ["RsWaveform.load", "RsWaveform.save"],
    "Iqw": ["RsWaveform.load", "RsWaveform.save"],
    "IqTar": ["RsWaveform.load", "RsWaveform.save"],
    "Storage": ["Waveform"],
    "ParentStorage": ["MultiSegmentWaveform", "MultiChannelWaveform"],
    "Meta": ["Waveform.meta"],
}


@pytest.fixture(autouse=True)
def fresh_record():
    """Forget the names that were warned about, before and after each test."""
    _shim_warning.reset_record()
    yield
    _shim_warning.reset_record()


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


def deprecations(record) -> list[warnings.WarningMessage]:
    return [w for w in record if issubclass(w.category, DeprecationWarning)]


@pytest.fixture
def record():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield caught


def _run(code: str, *flags: str) -> subprocess.CompletedProcess:
    return subprocess.run(  # noqa: S603 - fixed arguments, test interpreter
        [sys.executable, *flags, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )


# Once per name ######################################################################


@pytest.mark.parametrize("name", ROOT_NAMES)
def test_root_name_warns_once_and_returns_the_legacy_class(name, record):
    first = read_attribute(RsWaveform, name)
    second = read_attribute(RsWaveform, name)
    third = read_attribute(RsWaveform, name)

    assert first is second is third is getattr(legacy, name)
    assert len(deprecations(record)) == 1


@pytest.mark.parametrize(
    ("module_name", "name", "replacement"), ALIAS_NAMES, ids=ALIAS_IDS
)
def test_alias_name_warns_once_and_returns_the_legacy_object(
    module_name, name, replacement, record
):
    module = importlib.import_module(module_name)
    first = read_attribute(module, name)
    second = read_attribute(module, name)

    alias_type = typing.cast("typing.Any", type(module))
    assert first is second is getattr(alias_type._alias_target, name)  # noqa: SLF001
    assert len(deprecations(record)) == 1


@pytest.mark.parametrize("name", ROOT_NAMES)
def test_the_warning_is_a_plain_deprecation_warning_for_the_old_name(name, record):
    read_attribute(RsWaveform, name)

    [warning] = deprecations(record)
    assert warning.category is DeprecationWarning
    assert str(warning.message).startswith(f"RsWaveform.{name} is deprecated")


@pytest.mark.parametrize("name", ROOT_NAMES)
def test_root_warning_names_the_legacy_replacement_and_the_removal(name, record):
    read_attribute(RsWaveform, name)

    [warning] = deprecations(record)
    text = str(warning.message)
    assert f"RsWaveform.legacy.{name}" in text
    assert "removed in 1.0" in text


@pytest.mark.parametrize(
    ("module_name", "name", "replacement"), ALIAS_NAMES, ids=ALIAS_IDS
)
def test_alias_warning_names_the_old_path_and_the_replacement(
    module_name, name, replacement, record
):
    read_attribute(importlib.import_module(module_name), name)

    [warning] = deprecations(record)
    text = str(warning.message)
    assert text.startswith(f"{module_name}.{name} is deprecated")
    assert f"use {replacement}" in text
    assert "removed in 1.0" in text


@pytest.mark.parametrize(("name", "pieces"), sorted(NEW_API_HINTS.items()))
def test_warning_points_to_the_new_api_where_there_is_one(name, pieces, record):
    read_attribute(RsWaveform, name)

    [warning] = deprecations(record)
    for piece in pieces:
        assert piece in str(warning.message)


def test_each_name_has_its_own_record(record):
    read_attribute(RsWaveform, "Storage")
    read_attribute(RsWaveform, "ParentStorage")
    read_attribute(RsWaveform, "Storage")

    texts = [str(w.message) for w in deprecations(record)]
    assert [t.split(" ")[0] for t in texts] == [
        "RsWaveform.Storage",
        "RsWaveform.ParentStorage",
    ]


def test_the_same_class_through_two_old_paths_warns_for_each_path(record):
    read_attribute(RsWaveform, "Storage")
    read_attribute(importlib.import_module("RsWaveform.storage"), "Storage")
    read_attribute(RsWaveform, "Storage")
    read_attribute(importlib.import_module("RsWaveform.storage"), "Storage")

    texts = [str(w.message).split(" ")[0] for w in deprecations(record)]
    assert texts == ["RsWaveform.Storage", "RsWaveform.storage.Storage"]


def test_the_record_can_be_reset(record):
    read_attribute(RsWaveform, "Storage")
    _shim_warning.reset_record()
    read_attribute(RsWaveform, "Storage")

    assert len(deprecations(record)) == 2


def test_the_name_is_not_used_up_when_the_warning_raises():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        for _ in range(2):
            with pytest.raises(DeprecationWarning, match=r"RsWaveform\.Storage"):
                read_attribute(RsWaveform, "Storage")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        read_attribute(RsWaveform, "Storage")
    assert len(deprecations(caught)) == 1


def test_threads_reading_one_name_give_one_warning(record):
    barrier = threading.Barrier(8)

    def read():
        barrier.wait()
        read_attribute(RsWaveform, "Meta")

    threads = [threading.Thread(target=read) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(deprecations(record)) == 1


# One read site, run many times ####################################################

# Each function reads a name at one place in the source, so that the interpreter can
# optimize the instruction after it ran a few times, as it does for code in a loop.


def _read_a_root_class():
    return RsWaveform.Storage


def _read_a_root_constant():
    return RsWaveform.META_WV_DEFAULTS


def _read_an_alias_class():
    return importlib.import_module("RsWaveform.storage").Storage


def _read_integer_indexed_property():
    return RsWaveform.IntegerIndexedProperty


ONE_SITE_READS = [
    _read_a_root_class,
    _read_a_root_constant,
    _read_an_alias_class,
    _read_integer_indexed_property,
]


@pytest.mark.parametrize("read", ONE_SITE_READS, ids=lambda read: read.__name__)
def test_a_read_site_warns_after_each_reset_however_often_it_ran(read, record):
    for _ in range(8):
        _shim_warning.reset_record()
        read()

    assert len(deprecations(record)) == 8


@pytest.mark.parametrize("read", ONE_SITE_READS, ids=lambda read: read.__name__)
def test_an_error_filter_raises_at_every_read_of_one_site(read):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        for _ in range(8):
            with pytest.raises(DeprecationWarning, match="is deprecated"):
                read()


# Where the warning points ###########################################################


@pytest.mark.parametrize("name", ROOT_NAMES)
def test_root_warning_points_at_the_line_that_reads_the_name(name, record):
    accessors = {
        "RsWaveform": lambda: RsWaveform.RsWaveform,
        "Iqw": lambda: RsWaveform.Iqw,
        "IqTar": lambda: RsWaveform.IqTar,
        "ParentStorage": lambda: RsWaveform.ParentStorage,
        "Storage": lambda: RsWaveform.Storage,
        "Meta": lambda: RsWaveform.Meta,
        "LoadInterface": lambda: RsWaveform.LoadInterface,
        "SaveInterface": lambda: RsWaveform.SaveInterface,
        "IndexedAccessor": lambda: RsWaveform.IndexedAccessor,
    }
    accessor = accessors[name]
    accessor()

    [warning] = deprecations(record)
    assert warning.filename == __file__
    assert warning.lineno == accessor.__code__.co_firstlineno


def test_alias_warning_points_at_the_line_that_reads_the_name(record):
    from RsWaveform import storage

    line = sys._getframe().f_lineno + 1
    _ = storage.Storage

    [warning] = deprecations(record)
    assert warning.filename == __file__
    assert warning.lineno == line


def test_method_style_call_on_a_root_name_points_at_this_file(record):
    line = sys._getframe().f_lineno + 1
    RsWaveform.RsWaveform()

    [warning] = deprecations(record)
    assert warning.filename == __file__
    assert warning.lineno == line


@pytest.mark.parametrize("name", ROOT_NAMES)
def test_root_from_import_points_at_this_file(name, record):
    import_from("RsWaveform", name)

    [warning] = deprecations(record)
    assert warning.filename == __file__
    assert str(warning.message).startswith(f"RsWaveform.{name} ")


@pytest.mark.parametrize(
    ("module_name", "name", "replacement"), ALIAS_NAMES, ids=ALIAS_IDS
)
def test_alias_from_import_points_at_this_file(module_name, name, replacement, record):
    import_from(module_name, name)

    [warning] = deprecations(record)
    assert warning.filename == __file__


def test_warning_locations_in_a_script(tmp_path):
    script = tmp_path / "user_script.py"
    script.write_text(
        "import RsWaveform\n"
        "from RsWaveform import Storage\n"
        "from RsWaveform.meta.meta_wv import MetaWv\n"
        "import RsWaveform.parent_storage as parent_storage\n"
        "parent_storage.ParentStorage\n"
        "RsWaveform.Iqw\n"
        "RsWaveform.Iqw\n"
        "from RsWaveform import Storage\n",
        encoding="utf-8",
    )

    result = subprocess.run(  # noqa: S603 - fixed arguments, test interpreter
        [sys.executable, "-W", "always::DeprecationWarning", str(script)],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    found = re.findall(
        r"user_script\.py:(\d+): DeprecationWarning: (\S+) is deprecated", result.stderr
    )
    assert found == [
        ("2", "RsWaveform.Storage"),
        ("3", "RsWaveform.meta.meta_wv.MetaWv"),
        ("5", "RsWaveform.parent_storage.ParentStorage"),
        ("6", "RsWaveform.Iqw"),
    ]


# What stays silent ##################################################################


def test_the_legacy_package_is_silent(record):
    from RsWaveform import legacy as legacy_package
    from RsWaveform.legacy import RsWaveform as LegacyRsWaveform
    from RsWaveform.legacy import Storage
    from RsWaveform.legacy.meta import Meta
    from RsWaveform.legacy.meta.defaults import DefaultClock
    from RsWaveform.legacy.storage import encode_datetime

    for name in legacy_package.__all__:
        getattr(legacy_package, name)
    assert legacy_package.Storage is Storage
    assert LegacyRsWaveform is legacy_package.RsWaveform
    assert legacy_package.Meta is Meta
    assert callable(encode_datetime)
    assert DefaultClock.__module__.startswith("RsWaveform.legacy.")
    assert deprecations(record) == []


def test_importing_the_package_and_the_legacy_package_is_silent():
    result = _run(
        "import RsWaveform; import RsWaveform.legacy", "-W", "error::DeprecationWarning"
    )

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


@pytest.mark.parametrize(
    "code",
    [
        "import RsWaveform.storage",
        "import RsWaveform.parent_storage, RsWaveform.load_interface",
        "import RsWaveform.save_interface, RsWaveform.meta.meta_wv",
        "import RsWaveform.meta.defaults, RsWaveform.utility.integer_indexedproperty",
        "from RsWaveform import storage, meta, parent_storage",
        "from RsWaveform import load, save, Waveform, MultiSegmentWaveform",
        "from RsWaveform import MultiChannelWaveform, WaveformLike, convert",
        "from RsWaveform import read_many, write_many, WaveformItem, WvWriter",
        "from RsWaveform import wv, iqw, iqtar, load_interface, save_interface",
        "from RsWaveform.legacy import RsWaveform, Iqw, IqTar, Storage, Meta",
    ],
)
def test_imports_without_a_moved_name_are_silent_in_strict_mode(code):
    result = _run(code, "-W", "error::DeprecationWarning")

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


def test_the_library_does_not_warn_about_its_own_names(tmp_path):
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


def test_unknown_root_name_raises_without_a_warning(record):
    with pytest.raises(AttributeError, match="no_such_name"):
        read_attribute(RsWaveform, "no_such_name")
    with pytest.raises(AttributeError, match="no_such_name"):
        read_attribute(importlib.import_module("RsWaveform.storage"), "no_such_name")

    assert deprecations(record) == []


def test_other_root_names_stay_silent(record):
    for name in ["load", "save", "Waveform", "wv", "iqw", "convert", "WvWriter"]:
        read_attribute(RsWaveform, name)

    assert deprecations(record) == []


@pytest.mark.parametrize(
    "read",
    [
        pytest.param(lambda m, n: getattr(m, n), id="getattr"),
        pytest.param(lambda m, n: hasattr(m, n), id="hasattr"),
        pytest.param(lambda m, n: getattr(m, n, None), id="getattr-default"),
        pytest.param(lambda m, n: vars(m).get(n), id="vars"),
        pytest.param(lambda m, n: n in dir(m), id="dir"),
    ],
)
def test_reads_through_a_function_are_silent_and_keep_the_record(read, record):
    storage = importlib.import_module("RsWaveform.storage")
    for name in ROOT_NAMES:
        read(RsWaveform, name)
    read(storage, "Storage")
    assert deprecations(record) == []

    read_attribute(RsWaveform, "Storage")
    read_attribute(storage, "Storage")
    assert len(deprecations(record)) == 2


def test_dir_lists_the_moved_names_without_a_warning(record):
    assert set(ROOT_NAMES) <= set(dir(RsWaveform))
    assert "Storage" in dir(importlib.import_module("RsWaveform.storage"))
    assert deprecations(record) == []


def test_star_import_is_silent(record):
    namespace: dict = {}
    exec("from RsWaveform import *", namespace)  # noqa: S102
    exec("from RsWaveform.parent_storage import *", namespace)  # noqa: S102

    assert namespace["Iqw"] is legacy.Iqw
    assert namespace["ParentStorage"] is legacy.ParentStorage
    assert deprecations(record) == []


def test_module_names_of_the_aliases_do_not_warn(record):
    import RsWaveform.meta.meta_wv  # noqa: F401

    names = (RsWaveform.storage, RsWaveform.meta.meta_wv, RsWaveform.meta.defaults)
    assert all(isinstance(item, types.ModuleType) for item in names)
    assert deprecations(record) == []


@allow_deprecated_name("Storage")
def test_a_patched_root_name_gives_the_patched_value_and_the_undo_restores_it(
    monkeypatch,
):
    marker = object()
    monkeypatch.setattr(RsWaveform, "Storage", marker)
    assert RsWaveform.Storage is marker
    monkeypatch.undo()

    assert vars(RsWaveform)["Storage"] is legacy.Storage
    assert read_attribute(RsWaveform, "Storage") is legacy.Storage


# The constants of the 0.6 root #####################################################

# Root name and the path that the warning gives as the replacement.
ROOT_CONSTANTS = [
    ("META_WV_DEFAULTS", "RsWaveform.legacy.meta.defaults.META_WV_DEFAULTS"),
    ("META_IQTAR_DEFAULTS", "RsWaveform.legacy.meta.defaults.META_IQTAR_DEFAULTS"),
    ("_KNOWN_META_KEYS", "RsWaveform.legacy.rswaveform._KNOWN_META_KEYS"),
]
CONSTANT_NAMES = [name for name, _ in ROOT_CONSTANTS]


@pytest.mark.parametrize(("name", "replacement"), ROOT_CONSTANTS)
def test_a_root_constant_warns_once_and_names_where_it_lives_now(
    name, replacement, record
):
    first = read_attribute(RsWaveform, name)
    second = read_attribute(RsWaveform, name)

    [warning] = deprecations(record)
    assert first is second
    assert str(warning.message) == (
        f"RsWaveform.{name} is deprecated and will be removed in 1.0; "
        f"use {replacement} instead"
    )


@pytest.mark.parametrize(("name", "replacement"), ROOT_CONSTANTS)
def test_the_replacement_of_a_root_constant_is_the_same_object(name, replacement):
    module_name, _, attribute = replacement.rpartition(".")

    assert (
        getattr(importlib.import_module(module_name), attribute)
        is vars(RsWaveform)[name]
    )


@pytest.mark.parametrize("name", CONSTANT_NAMES)
def test_a_root_constant_from_import_points_at_this_file(name, record):
    import_from("RsWaveform", name)

    [warning] = deprecations(record)
    assert warning.filename == __file__
    assert str(warning.message).startswith(f"RsWaveform.{name} ")


def test_a_root_constant_attribute_read_points_at_its_line(record):
    line = sys._getframe().f_lineno + 1
    _ = RsWaveform.META_WV_DEFAULTS

    [warning] = deprecations(record)
    assert warning.filename == __file__
    assert warning.lineno == line


@pytest.mark.parametrize(
    "read",
    [
        pytest.param(lambda m, n: getattr(m, n), id="getattr"),
        pytest.param(lambda m, n: hasattr(m, n), id="hasattr"),
        pytest.param(lambda m, n: vars(m)[n], id="vars"),
        pytest.param(lambda m, n: n in dir(m), id="dir"),
    ],
)
def test_root_constants_read_through_a_function_are_silent(read, record):
    for name in CONSTANT_NAMES:
        read(RsWaveform, name)
    assert deprecations(record) == []

    read_attribute(RsWaveform, "META_WV_DEFAULTS")
    assert len(deprecations(record)) == 1


def test_a_star_import_does_not_warn_about_the_root_constants(record):
    namespace: dict = {}
    exec("from RsWaveform import *", namespace)  # noqa: S102

    assert deprecations(record) == []


def test_writes_of_a_root_constant_do_not_warn_and_the_undo_restores_it(
    monkeypatch, record
):
    marker = {"clock": 1.0}
    monkeypatch.setattr(RsWaveform, "META_WV_DEFAULTS", marker)
    assert vars(RsWaveform)["META_WV_DEFAULTS"] is marker
    monkeypatch.undo()

    defaults = importlib.import_module("RsWaveform.legacy.meta.defaults")
    assert vars(RsWaveform)["META_WV_DEFAULTS"] is defaults.META_WV_DEFAULTS
    assert deprecations(record) == []


def test_patching_the_known_meta_keys_changes_the_spelling_check_silently(
    monkeypatch, record
):
    monkeypatch.setattr(RsWaveform, "_KNOWN_META_KEYS", frozenset({"comment"}))

    with pytest.warns(UserWarning, match="clock"):
        legacy.RsWaveform(clock=1e6)
    assert deprecations(record) == []


@pytest.mark.parametrize(
    "code",
    [
        "from RsWaveform import META_WV_DEFAULTS",
        "from RsWaveform import META_IQTAR_DEFAULTS",
        "from RsWaveform import _KNOWN_META_KEYS",
        "import RsWaveform; RsWaveform.META_WV_DEFAULTS",
    ],
)
def test_strict_mode_turns_a_root_constant_into_an_error(code):
    result = _run(code, "-W", "error::DeprecationWarning")

    assert result.returncode != 0
    assert "DeprecationWarning: RsWaveform." in result.stderr
    assert "RsWaveform.legacy." in result.stderr


def test_warn_on_read_twice_for_a_module_adds_names_and_keeps_the_class(monkeypatch):
    module = types.ModuleType("fake_shim_root")
    vars(module).update(old=1, other=2)
    monkeypatch.setitem(sys.modules, "fake_shim_root", module)

    _alias.warn_on_read("fake_shim_root", {"old": "RsWaveform.legacy"})
    first_class = type(module)
    _alias.warn_on_read("fake_shim_root", {"old": "RsWaveform.legacy"})
    assert type(module) is first_class

    _alias.warn_on_read("fake_shim_root", {"other": "RsWaveform.legacy.meta"})
    shim_type = typing.cast("typing.Any", type(module))
    assert dict(shim_type._warn_targets) == {  # noqa: SLF001
        "old": "RsWaveform.legacy",
        "other": "RsWaveform.legacy.meta",
    }
    assert shim_type.__mro__.count(_alias._WarningModule) == 1  # noqa: SLF001


# Unpickling #########################################################################


@pytest.mark.parametrize("path", sorted(PICKLES.glob("*.pkl")), ids=lambda p: p.name)
def test_unpickling_a_060_file_is_silent(path, record):
    obj = pickle.loads(path.read_bytes())  # noqa: S301 - committed fixture

    assert type(obj).__module__.startswith("RsWaveform.legacy.")
    assert deprecations(record) == []


def test_unpickling_does_not_use_up_the_warning_of_a_name(record):
    for path in sorted(PICKLES.glob("*.pkl")):
        pickle.loads(path.read_bytes())  # noqa: S301 - committed fixture
    assert deprecations(record) == []

    read_attribute(RsWaveform, "Storage")
    read_attribute(RsWaveform, "RsWaveform")
    read_attribute(
        importlib.import_module("RsWaveform.parent_storage"), "ParentStorage"
    )

    assert len(deprecations(record)) == 3


def test_unpickling_with_the_pure_python_unpickler_is_silent(record):
    data = (PICKLES / "rswaveform.pkl").read_bytes()
    obj = pickle._Unpickler(io.BytesIO(data)).load()  # noqa: S301, SLF001

    assert isinstance(obj, legacy.RsWaveform)
    assert deprecations(record) == []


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


# Strict mode ########################################################################


@pytest.mark.parametrize(
    "code",
    [
        "import RsWaveform; RsWaveform.Storage",
        "from RsWaveform import Iqw",
        "from RsWaveform.storage import Storage",
        "import RsWaveform.meta; RsWaveform.meta.Meta",
    ],
)
def test_strict_mode_turns_the_old_names_into_errors(code):
    result = _run(code, "-W", "error::DeprecationWarning")

    assert result.returncode != 0
    assert "DeprecationWarning: RsWaveform." in result.stderr
    assert "is deprecated and will be removed in 1.0" in result.stderr


def test_the_old_integer_indexed_property_warns_once_like_the_other_root_names(record):
    _ = RsWaveform.IntegerIndexedProperty
    _ = RsWaveform.IntegerIndexedProperty

    texts = [str(w.message) for w in deprecations(record)]
    assert len(texts) == 1
    assert "IndexedAccessor" in texts[0]


# Every name in the table ``warn_on_read`` uses for the root, read from the table
# itself, so a name added there is covered here without editing this test.
ROOT_WARN_NAMES = sorted(
    typing.cast("typing.Any", type(RsWaveform))._warn_targets  # noqa: SLF001
)


def test_the_root_warn_table_covers_the_deprecated_root_names():
    # The floor that keeps a name removed from the table from silently losing
    # its from-import test above; names added to the table are covered without
    # editing this list.
    assert {
        "IndexedAccessor",
        "IntegerIndexedProperty",
        "IqTar",
        "Iqw",
        "LoadInterface",
        "Meta",
        "ParentStorage",
        "RsWaveform",
        "SaveInterface",
        "Storage",
        "META_IQTAR_DEFAULTS",
        "META_WV_DEFAULTS",
        "_KNOWN_META_KEYS",
    } <= set(ROOT_WARN_NAMES)


@pytest.mark.parametrize("name", ROOT_WARN_NAMES)
def test_a_root_from_import_warns_exactly_once(name, record):
    value = import_from("RsWaveform", name)

    assert value is vars(RsWaveform)[name]
    [warning] = deprecations(record)
    assert warning.filename == __file__
    assert str(warning.message).startswith(f"RsWaveform.{name} is deprecated")


def test_the_alias_from_import_of_integer_indexed_property_warns_exactly_once(record):
    value = import_from(
        "RsWaveform.utility.integer_indexedproperty", "IntegerIndexedProperty"
    )

    assert value is legacy.IntegerIndexedProperty
    [warning] = deprecations(record)
    assert warning.filename == __file__


@pytest.mark.parametrize(
    ("read", "expected"),
    [
        pytest.param(
            lambda m, n: getattr(m, n), legacy.IntegerIndexedProperty, id="getattr"
        ),
        pytest.param(lambda m, n: hasattr(m, n), True, id="hasattr"),
        pytest.param(
            lambda m, n: getattr(m, n, None),
            legacy.IntegerIndexedProperty,
            id="getattr-default",
        ),
        pytest.param(
            lambda m, n: vars(m).get(n), legacy.IntegerIndexedProperty, id="vars"
        ),
        pytest.param(lambda m, n: n in dir(m), True, id="dir"),
    ],
)
def test_integer_indexed_property_reads_through_a_function_are_silent(
    read, expected, record
):
    assert read(RsWaveform, "IntegerIndexedProperty") is expected
    assert deprecations(record) == []

    read_attribute(RsWaveform, "IntegerIndexedProperty")
    assert len(deprecations(record)) == 1


def test_patching_integer_indexed_property_by_string_does_not_warn(record):
    sentinel = object()
    name = "IntegerIndexedProperty"
    with mock.patch("RsWaveform.IntegerIndexedProperty", sentinel):
        assert getattr(RsWaveform, name) is sentinel
        assert deprecations(record) == []

    assert getattr(RsWaveform, name) is legacy.IntegerIndexedProperty
    assert vars(RsWaveform)["IntegerIndexedProperty"] is legacy.IntegerIndexedProperty
    assert deprecations(record) == []

    read_attribute(RsWaveform, "IntegerIndexedProperty")
    assert len(deprecations(record)) == 1


def test_unpickling_the_root_integer_indexed_property_path_is_silent(record):
    data = b"cRsWaveform\nIntegerIndexedProperty\n."

    assert pickle.loads(data) is legacy.IntegerIndexedProperty  # noqa: S301
    assert (
        pickle._Unpickler(io.BytesIO(data)).load()  # noqa: S301, SLF001
        is legacy.IntegerIndexedProperty
    )
    assert deprecations(record) == []

    read_attribute(RsWaveform, "IntegerIndexedProperty")
    assert len(deprecations(record)) == 1


def test_integer_indexed_property_warns_at_a_single_hot_read_site(record):
    for _ in range(20):
        _shim_warning.reset_record()
        assert _read_integer_indexed_property() is legacy.IntegerIndexedProperty

    assert len(deprecations(record)) == 20


def test_the_unreleased_indexed_access_path_does_not_warn(record):
    module = importlib.import_module("RsWaveform.utility.indexed_access")

    assert read_attribute(module, "IndexedAccessor") is legacy.IndexedAccessor
    assert import_from("RsWaveform.utility.indexed_access", "IndexedAccessor")
    assert deprecations(record) == []


def test_a_module_that_an_alias_target_imports_is_not_a_deprecated_name(record):
    storage = importlib.import_module("RsWaveform.storage")

    assert read_attribute(storage, "np").__name__ == "numpy"
    assert import_from("RsWaveform.storage", "abc").__name__ == "abc"
    assert deprecations(record) == []


# The helper ##########################################################################


def test_a_frame_without_an_instruction_at_its_position_is_not_an_attribute_read():
    code = types.SimpleNamespace(co_code=b"")
    frame = typing.cast(
        "types.FrameType", types.SimpleNamespace(f_code=code, f_lasti=4)
    )

    assert _shim_warning._reads_an_attribute(frame) is False  # noqa: SLF001


def test_no_warning_without_a_calling_frame(record):
    with mock.patch.object(sys, "_getframe", side_effect=ValueError):
        _shim_warning.warn_old_name("RsWaveform", "Storage", legacy.Storage, "x")

    assert deprecations(record) == []
    read_attribute(RsWaveform, "Storage")
    assert len(deprecations(record)) == 1


def test_the_replacement_of_a_name_that_legacy_does_not_export_is_its_module():
    text = _shim_warning._message(  # noqa: SLF001
        "RsWaveform.storage", "encode_datetime", object(), "RsWaveform.legacy.storage"
    )

    assert "use RsWaveform.legacy.storage.encode_datetime instead" in text
    assert "or " not in text.split("instead", 1)[1]


def test_the_replacement_of_an_exported_name_is_the_legacy_package():
    text = _shim_warning._message(  # noqa: SLF001
        "RsWaveform.storage", "Storage", legacy.Storage, "RsWaveform.legacy.storage"
    )

    assert "use RsWaveform.legacy.Storage instead" in text


def test_a_name_with_the_same_title_but_another_object_is_not_the_legacy_class():
    text = _shim_warning._message(  # noqa: SLF001
        "RsWaveform.storage", "Storage", object(), "RsWaveform.legacy.storage"
    )

    assert "use RsWaveform.legacy.storage.Storage instead" in text


class _OtherThreadWins(set):
    """A record that says "not yet" once, as if another thread added the key then."""

    def __init__(self, *keys):
        super().__init__(keys)
        self.asked = 0

    def __contains__(self, key):
        self.asked += 1
        return self.asked > 1 and super().__contains__(key)


class _Probe:
    @property
    def served_name(self):
        _shim_warning.warn_old_name("RsWaveform", "Storage", legacy.Storage, "x")


def test_a_name_that_another_thread_just_warned_about_does_not_warn_again(
    monkeypatch, record
):
    record_of_names = _OtherThreadWins(("RsWaveform", "Storage"))
    monkeypatch.setattr(_shim_warning, "_warned", record_of_names)

    _ = _Probe().served_name

    assert record_of_names.asked == 2
    assert deprecations(record) == []
