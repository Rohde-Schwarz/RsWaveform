"""Alias modules for the old import paths of the classes in ``RsWaveform.legacy``.

An old module such as ``RsWaveform.storage`` keeps no code. It resolves every name
to the module in ``RsWaveform.legacy``, so both paths give the same objects. The
aliases are silent: they emit no warning, and unpickling 0.6.0 data (which names the
old paths) relies on them.

Writes to an alias reach the module that holds the code, because code that patched
``RsWaveform.parent_storage.datetime`` in 0.6.0 changed what ``ParentStorage`` did.
The same goes for a few names of the package root, see ``forward_writes``.
"""

from __future__ import annotations

import sys
import threading
import types
import typing


class _AliasModule(types.ModuleType):
    """Module type that mirrors a target module and forwards writes to it.

    The alias keeps only dunder names and its own submodules (which the import
    system attaches). Every other name is read from, written to and deleted from the
    target.

    ``vars(alias)`` lists the names of the target with their current values, as it
    did in 0.6.0. The dictionary is refreshed each time it is asked for, so a
    dictionary that someone keeps does not follow later writes to the target until
    they ask for ``__dict__`` again.

    That refresh gives the patch tools what they need to restore exactly, as they
    did in 0.6.0: they read the previous value from ``alias.__dict__`` and write it
    back. Out-of-order undo, nested patches and a delete after a write all end in
    the same state as in 0.6.0. A write is a plain write and a delete is a plain
    delete, so the alias holds no undo state of its own.
    """

    _alias_target: types.ModuleType
    _alias_lock: threading.Lock

    def __getattribute__(self, name: str) -> typing.Any:
        """Read own submodules and dunders locally, the rest from the target."""
        get = types.ModuleType.__getattribute__
        if name.startswith("__"):
            if name == "__dict__":
                _refresh(self)
            return get(self, name)
        target = type(self)._alias_target
        local = get(self, "__dict__").get(name)
        if _is_own_submodule(self, name, local):
            return local
        try:
            return getattr(target, name)
        except AttributeError:
            # A name that left the target must not survive in the alias namespace.
            _refresh(self)
            return get(self, name)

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
        """List the names of the alias and of the target."""
        return sorted(set(super().__dir__()) | set(dir(type(self)._alias_target)))


def _is_own_submodule(alias: types.ModuleType, name: str, value: typing.Any) -> bool:
    """Tell whether ``value`` is the submodule ``name`` of the alias package."""
    alias_name = types.ModuleType.__getattribute__(alias, "__name__")
    module = sys.modules.get(f"{alias_name}.{name}")
    return module is not None and value is module


def _refresh(alias: _AliasModule) -> None:
    """Make the namespace of ``alias`` list the names of its target.

    Dunders and own submodules stay as they are. A submodule of the target is not
    copied: the alias package has its own module for that name.
    """
    get = types.ModuleType.__getattribute__
    namespace = get(alias, "__dict__")
    target = type(alias)._alias_target
    prefix = f"{target.__name__}."
    with type(alias)._alias_lock:
        current = {
            name: value
            for name, value in vars(target).items()
            if not name.startswith("__")
            and not (
                isinstance(value, types.ModuleType)
                and value.__name__ == f"{prefix}{name}"
            )
        }
        for name in list(namespace):
            if (
                not name.startswith("__")
                and name not in current
                and not _is_own_submodule(alias, name, namespace[name])
            ):
                del namespace[name]
        for name, value in current.items():
            if name not in namespace or not _is_own_submodule(
                alias, name, namespace[name]
            ):
                namespace[name] = value


def forward_to(
    alias_name: str, target: types.ModuleType
) -> typing.Callable[[str], typing.Any]:
    """Turn the module ``alias_name`` into an alias of ``target``.

    Call it in the alias module as ``__getattr__ = forward_to(__name__, target)``.
    It removes the helper names of the alias module (``typing``, ``forward_to``,
    ``_target``), so that reads and writes agree: the alias keeps only dunders and
    submodules. It also sets ``__all__`` to the public names of ``target``, which is
    what a star import of the old module returned before the move.

    Running it again (``importlib.reload``) keeps the module type.
    """
    module = sys.modules[alias_name]
    if not isinstance(module, _AliasModule):
        module.__class__ = type(
            "_AliasModule",
            (_AliasModule,),
            {"_alias_target": target, "_alias_lock": threading.Lock()},
        )
    for name, value in list(module.__dict__.items()):
        if not name.startswith("__") and value is not sys.modules.get(
            f"{alias_name}.{name}"
        ):
            del module.__dict__[name]
    module.__dict__["__all__"] = list(
        getattr(target, "__all__", None)
        or [name for name in vars(target) if not name.startswith("_")]
    )

    def module_getattr(name: str) -> typing.Any:
        if not name.startswith("__"):
            try:
                return getattr(target, name)
            except AttributeError:
                pass
        raise AttributeError(f"module {alias_name!r} has no attribute {name!r}")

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
