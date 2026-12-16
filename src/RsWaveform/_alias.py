"""Alias modules for the old import paths of the classes in ``RsWaveform.legacy``.

An old module such as ``RsWaveform.storage`` keeps no code. It resolves every name
to the module in ``RsWaveform.legacy``, so both paths give the same objects. Reading
a removed name through an alias raises, see ``RsWaveform._removed_names``. Importing an
alias module is silent, and so is unpickling 0.6.0 data (which names the old paths)
that relies on the aliases.

Writes to an alias reach the module that holds the code, because code that patched
``RsWaveform.parent_storage.datetime`` in 0.6.0 changed what ``ParentStorage`` did.
The same goes for a few names of the package root, see ``forward_writes``.
"""

from __future__ import annotations

import importlib
import os
import sys
import threading
import types
import typing

from ._removed_names import reject_old_name


class _AliasModule(types.ModuleType):
    """Module type that mirrors a target module and forwards writes to it.

    The alias keeps only dunder names and its own submodules (which the import
    system attaches) in its real namespace. Every other name is read from, written
    to and deleted from the target.

    ``vars(alias)`` (and ``alias.__dict__``) returns a view of the namespace that a
    plain module would have: it lists the names of the target with their current
    values, as in 0.6.0, and it is the same object on every call. The view is
    refreshed each time it is asked for, so a view that someone keeps does not follow
    later writes to the target until they ask for ``vars()`` again. Writes into the
    view (``mock.patch.dict(vars(alias), ...)``, ``monkeypatch.setitem``) are
    forwarded to the target, so they take effect and their restore works.

    That gives the patch tools what they need to restore exactly, as they did in
    0.6.0: they read the previous value from the namespace and write it back.
    Out-of-order undo, nested patches and a delete after a write all end in the
    same state as in 0.6.0. A write is a plain write and a delete is a plain
    delete, so the alias holds no undo state of its own.

    The view also forwards assignments by code that runs with it as its globals
    (``exec(code, vars(alias))``). The import machinery is the exception: it gets
    the real namespace, so that ``importlib.reload`` re-runs the alias module without
    writing its helper names to the target.

    The difference left: the view is a ``dict`` subclass, not a plain ``dict``, and
    it holds a copy of the names, so it is not the namespace that module code uses
    as ``globals()``. ``copy.copy`` of the view gives a plain ``dict`` that is no
    longer tied to the alias.

    Cost: every attribute read goes through Python code. It takes about 0.3 us
    instead of 0.02 us on a plain module (roughly 12 to 15 times), and ``vars()``
    takes about 3 to 4 us (roughly 70 to 130 times). The old paths are meant for
    compatibility, not for hot loops; library code uses ``RsWaveform.legacy``.

    Reading a removed name of the target through the alias raises, see
    ``RsWaveform._removed_names``. The module-level ``__getattr__`` that ``forward_to``
    installs is never reached, because ``__getattribute__`` resolves every name first,
    so the check is made there. Only a read by an attribute instruction of the caller
    raises. ``vars()``, ``dir()``, ``getattr``, ``hasattr``, ``from X import *`` and
    unpickling get the object, as they did in 0.7.
    """

    _alias_target: types.ModuleType
    _alias_lock: threading.RLock
    _alias_namespace: _AliasNamespace
    _alias_rejects: bool

    def __getattribute__(self, name: str) -> typing.Any:
        """Read own submodules and dunders locally, the rest from the target."""
        get = types.ModuleType.__getattribute__
        if name.startswith("__"):
            if name == "__dict__" and not _asked_by_import_machinery():
                _refresh(self)
                return type(self)._alias_namespace
            return get(self, name)
        local = get(self, "__dict__").get(name)
        if _is_own_submodule(self, name, local):
            return local
        cls = type(self)
        try:
            value = getattr(cls._alias_target, name)
        except AttributeError:
            return get(self, name)
        if cls._alias_rejects and not isinstance(value, types.ModuleType):
            reject_old_name(
                get(self, "__name__"), name, value, cls._alias_target.__name__
            )
        return value

    def __setattr__(self, name: str, value: typing.Any) -> None:
        """Write to the target, except for dunders and own submodules."""
        if name.startswith("__") or _is_own_submodule(self, name, value):
            super().__setattr__(name, value)
            return
        setattr(type(self)._alias_target, name, value)

    def __delattr__(self, name: str) -> None:
        """Delete from the target, except for dunders and own submodules."""
        local = types.ModuleType.__getattribute__(self, "__dict__").get(name)
        if name.startswith("__") or _is_own_submodule(self, name, local):
            super().__delattr__(name)
            return
        delattr(type(self)._alias_target, name)

    def __dir__(self) -> list[str]:
        """List the alias names, and the target names unless they are removed."""
        own = set(_real_namespace(self))
        if type(self)._alias_rejects:
            return sorted(own)
        return sorted(own | set(dir(type(self)._alias_target)))


def _is_own_submodule(alias: types.ModuleType, name: str, value: typing.Any) -> bool:
    """Tell whether ``value`` is the submodule ``name`` of the alias package."""
    alias_name = types.ModuleType.__getattribute__(alias, "__name__")
    module = sys.modules.get(f"{alias_name}.{name}")
    return module is not None and value is module


_IMPORTLIB_DIRECTORY = os.path.dirname(importlib.__file__ or "")
_IMPORTLIB_FILES = frozenset(
    os.path.normcase(path)
    for path in (
        "<frozen importlib._bootstrap>",
        "<frozen importlib._bootstrap_external>",
        os.path.join(_IMPORTLIB_DIRECTORY, "_bootstrap.py"),
        os.path.join(_IMPORTLIB_DIRECTORY, "_bootstrap_external.py"),
    )
)


def _asked_by_import_machinery() -> bool:
    """Tell whether the caller of ``__dict__`` is importlib, which runs module code.

    ``importlib.reload`` executes the module code in ``module.__dict__``. That code
    must assign into the real namespace, not into the view (which forwards writes to
    the target), so the import machinery gets the real one. Only the frozen and the
    real files of ``importlib._bootstrap`` and ``importlib._bootstrap_external``
    count. Without a Python caller or without ``sys._getframe`` the answer is no,
    which gives the view, the safe default.
    """
    try:
        filename = sys._getframe(2).f_code.co_filename
    except (AttributeError, ValueError):
        return False
    return os.path.normcase(filename) in _IMPORTLIB_FILES


def _real_namespace(alias: types.ModuleType) -> dict[str, typing.Any]:
    """Return the real namespace of ``alias``: dunders and own submodules."""
    return types.ModuleType.__getattribute__(alias, "__dict__")


class _AliasNamespace(dict[str, typing.Any]):
    """The view that ``vars(alias)`` returns; writes into it reach the target.

    Dunders and own submodules are written to the real namespace of the alias, every
    other name to the target. The view itself is refreshed by ``_refresh``.
    """

    def __init__(self, alias: _AliasModule) -> None:
        super().__init__()
        self._alias = alias

    def _lock(self) -> threading.RLock:
        return type(self._alias)._alias_lock

    def _forwards_to_target(self, name: typing.Any, value: typing.Any) -> bool:
        """Tell whether a pair belongs to the target (a public string name)."""
        return (
            isinstance(name, str)
            and not name.startswith("__")
            and not _is_own_submodule(self._alias, name, value)
        )

    def __copy__(self) -> dict[str, typing.Any]:
        """Return a plain ``dict`` that is not tied to the alias."""
        return dict(self)

    def __reduce__(self) -> tuple[typing.Any, ...]:
        """Reduce to a plain ``dict``, as the namespace of a plain module does."""
        return (dict, (dict(self),))

    def __setitem__(self, name: typing.Any, value: typing.Any) -> None:
        """Write the name to the target, or to the alias for a dunder."""
        with self._lock():
            if self._forwards_to_target(name, value):
                setattr(type(self._alias)._alias_target, name, value)
            else:
                _real_namespace(self._alias)[name] = value
            super().__setitem__(name, value)

    def __delitem__(self, name: typing.Any) -> None:
        """Delete the name from the target, or from the alias for a dunder."""
        with self._lock():
            _refresh(self._alias)
            if name not in self:
                raise KeyError(name)
            if self._forwards_to_target(name, self[name]):
                delattr(type(self._alias)._alias_target, name)
            else:
                del _real_namespace(self._alias)[name]
            super().__delitem__(name)

    def update(self, *args: typing.Any, **kwargs: typing.Any) -> None:
        """Write every given pair through ``__setitem__``."""
        for name, value in dict(*args, **kwargs).items():
            self[name] = value

    def __ior__(self, other: typing.Any) -> _AliasNamespace:
        """Update in place."""
        self.update(other)
        return self

    def setdefault(self, name: str, default: typing.Any = None) -> typing.Any:
        """Return the value of ``name``; write ``default`` first if it is missing."""
        with self._lock():
            _refresh(self._alias)
            if name not in self:
                self[name] = default
            return self[name]

    def pop(self, name: typing.Any, *default: typing.Any) -> typing.Any:
        """Remove ``name`` and return its value, or the default if it is missing."""
        with self._lock():
            _refresh(self._alias)
            if name in self:
                value = self[name]
                del self[name]
                return value
        if default:
            return default[0]
        raise KeyError(name)

    def popitem(self) -> tuple[str, typing.Any]:
        """Remove and return the last pair."""
        with self._lock():
            _refresh(self._alias)
            # The dunders of the alias keep the view from ever being empty.
            name = next(reversed(self))
            value = self[name]
            del self[name]
            return name, value

    def clear(self) -> None:
        """Delete every name of the target. Dunders and own submodules stay."""
        with self._lock():
            _refresh(self._alias)
            for name, value in list(self.items()):
                if self._forwards_to_target(name, value) or not isinstance(name, str):
                    del self[name]


def _refresh(alias: _AliasModule) -> None:
    """Make the view of ``alias`` list the names of its target.

    The real namespace of the alias (dunders and own submodules) comes first. A
    submodule of the target is not copied: the alias package has its own module for
    that name. Both dictionaries can change in other threads while this runs, so it
    works on snapshots, and it changes the view only where something differs.
    """
    cls = type(alias)
    target = cls._alias_target
    view = cls._alias_namespace
    prefix = f"{target.__name__}."
    real = list(_real_namespace(alias).items())
    current = {
        name: value
        for name, value in real
        if not isinstance(name, str)
        or name.startswith("__")
        or _is_own_submodule(alias, name, value)
    }
    for name, value in list(vars(target).items()):
        if (
            not name.startswith("__")
            and name not in current
            and not (
                isinstance(value, types.ModuleType)
                and value.__name__ == f"{prefix}{name}"
            )
        ):
            current[name] = value
    with cls._alias_lock:
        for name in list(view):
            if name not in current:
                dict.__delitem__(view, name)
        for name, value in current.items():
            if name not in view or view[name] is not value:
                dict.__setitem__(view, name, value)


def forward_to(
    alias_name: str, target: types.ModuleType, *, reject: bool = True
) -> typing.Callable[[str], typing.Any]:
    """Turn the module ``alias_name`` into an alias of ``target``.

    Call it in the alias module as ``__getattr__ = forward_to(__name__, target)``.
    Reading a removed name through the alias raises, unless ``reject`` is false (for a
    path that no release has removed).
    It removes the helper names of the alias module (``typing``, ``forward_to``,
    ``_target``), so that reads and writes agree: the alias keeps only dunders and
    submodules. It also sets ``__all__`` to the public names of ``target``, which is
    what a star import of the old module returned before the move.

    Running it again (``importlib.reload``) keeps the module type.
    """

    def module_getattr(name: str) -> typing.Any:
        if not name.startswith("__"):
            try:
                return getattr(target, name)
            except AttributeError:
                pass
        raise AttributeError(f"module {alias_name!r} has no attribute {name!r}")

    module = sys.modules.get(alias_name)
    if module is None:
        # The code runs outside the import system (``runpy.run_module``): there is no
        # module to turn into an alias, so only the plain ``__getattr__`` remains.
        return module_getattr
    if not isinstance(module, _AliasModule):
        module.__class__ = cls = type(
            "_AliasModule",
            (_AliasModule,),
            {
                "_alias_target": target,
                "_alias_lock": threading.RLock(),
                "_alias_rejects": reject,
            },
        )
        cls._alias_namespace = _AliasNamespace(typing.cast("_AliasModule", module))
    real = _real_namespace(module)
    for name, value in list(real.items()):
        if (
            isinstance(name, str)
            and not name.startswith("__")
            and value is not sys.modules.get(f"{alias_name}.{name}")
        ):
            del real[name]
    real["__all__"] = list(
        getattr(target, "__all__", None)
        or [name for name in list(vars(target)) if not name.startswith("_")]
    )
    return module_getattr


class _ForwardingModule(types.ModuleType):
    """Module type that copies writes of some names to a second module."""

    _forward_target: types.ModuleType
    _forward_names: frozenset[str]

    def __setattr__(self, name: str, value: typing.Any) -> None:
        """Write the name here and, for a forwarded name, to the target."""
        super().__setattr__(name, value)
        if name in self._forward_names:
            setattr(self._forward_target, name, value)

    def __delattr__(self, name: str) -> None:
        """Delete the name here and, for a forwarded name, from the target."""
        super().__delattr__(name)
        if name in self._forward_names:
            target = self._forward_target
            if name in target.__dict__:
                delattr(target, name)


class _RejectingModule(types.ModuleType):
    """Module type that raises when some removed names are read as attributes.

    Cost: the type replaces the class of the package root, so every attribute read on
    the root goes through ``__getattribute__`` in Python, not only the read of a
    removed name. On Python 3.14 a root read takes about 0.11 to 0.12 us instead of
    0.02 us on a plain module. That is small next to the file I/O of ``load`` and
    ``save``, but a tight loop of root reads such as ``RsWaveform.calculate_rms(x)`` on
    tiny arrays shows it; ``from RsWaveform import calculate_rms`` once, or
    ``RsWaveform.legacy``, avoids it.
    """

    _removed_targets: typing.Mapping[str, str]

    def __getattribute__(self, name: str) -> typing.Any:
        """Read the name; raise if it is a removed name read by source code."""
        value = types.ModuleType.__getattribute__(self, name)
        target_name = type(self)._removed_targets.get(name)
        if target_name is not None:
            reject_old_name(
                types.ModuleType.__getattribute__(self, "__name__"),
                name,
                value,
                target_name,
            )
        return value


def reject_on_read(module_name: str, targets: typing.Mapping[str, str]) -> None:
    """Make reading one of the removed names in ``targets`` on ``module_name`` raise.

    The names stay in the namespace of the module, so writes, deletes and unpickling
    behave as before. Only a read as an attribute raises, see
    ``RsWaveform._removed_names``. Calling it again for the same module adds names and
    leaves the ones that are set up as they are.

    Args:
        module_name: The module that holds the names, as it is in ``sys.modules``.
        targets: Each removed name with the module of ``RsWaveform.legacy`` that the new
            name lives in.
    """
    module = sys.modules[module_name]
    current = type(module)
    if issubclass(current, _RejectingModule):
        merged = {**current._removed_targets, **targets}
        if merged == current._removed_targets:
            return
        bases = current.__bases__
    else:
        merged = dict(targets)
        bases = (_RejectingModule, current)
    module.__class__ = type(
        "_RejectingModule", bases, {"_removed_targets": types.MappingProxyType(merged)}
    )


def forward_writes(
    module_name: str, target: types.ModuleType, names: typing.Iterable[str]
) -> None:
    """Make writes of ``names`` on ``module_name`` also reach ``target``.

    In 0.6.0 the legacy classes lived in the package root and read names such as
    ``ParentStorage`` from its namespace, so assigning ``RsWaveform.ParentStorage``
    changed how ``RsWaveform.RsWaveform()`` built its storage. The classes now read
    those names in ``target``; this keeps the assignment effective. Reads and
    ``from RsWaveform import X`` are not affected.
    """
    module = sys.modules[module_name]
    module.__class__ = type(
        "_ForwardingModule",
        (_ForwardingModule,),
        {"_forward_target": target, "_forward_names": frozenset(names)},
    )
