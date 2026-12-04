"""Alias modules for the old import paths of the classes in ``RsWaveform.legacy``.

An old module such as ``RsWaveform.storage`` keeps no code. It resolves every name
through a module ``__getattr__`` to the module in ``RsWaveform.legacy``, so both paths
give the same objects. The aliases are silent: they emit no warning, and unpickling
0.6.0 data (which names the old paths) relies on them.

Writes to an alias reach the module that holds the code, because code that patched
``RsWaveform.parent_storage.datetime`` in 0.6.0 changed what ``ParentStorage`` did.
The same goes for a few names of the package root, see ``forward_writes``.
"""

from __future__ import annotations

import sys
import threading
import types
import typing

_MISSING = object()


class _AliasModule(types.ModuleType):
    """Module type that forwards attribute writes and deletes to the target.

    ``monkeypatch.setattr(RsWaveform.parent_storage, "datetime", ...)`` must change
    the module that holds the code. The alias keeps only dunder names and its own
    submodules (which the import system attaches); every other name lives in the
    target.

    Deleting a name that was written through the alias undoes that write: the value
    from before the last write comes back (last in, first out). The test tooling
    relies on this, because the alias holds no entry of its own for it to restore.
    This differs from 0.6.0 in one case: there, writing a name and then deleting it
    removed the name. Deleting a name that was never written through the alias
    deletes it from the target, as in 0.6.0.
    """

    _alias_target: types.ModuleType
    _alias_overrides: dict[str, list[typing.Any]]
    _alias_lock: threading.Lock

    def __setattr__(self, name: str, value: typing.Any) -> None:
        """Write to the target, except for names the alias holds itself."""
        if (
            name.startswith("__")
            or name in self.__dict__
            or value is sys.modules.get(f"{self.__name__}.{name}")
        ):
            super().__setattr__(name, value)
            return
        target = self._alias_target
        with self._alias_lock:
            previous = target.__dict__.get(name, _MISSING)
            self._alias_overrides.setdefault(name, []).append(previous)
            setattr(target, name, value)

    def __delattr__(self, name: str) -> None:
        """Undo the last write of ``name`` through the alias, else delete it."""
        if name in self.__dict__:
            super().__delattr__(name)
            return
        target = self._alias_target
        with self._alias_lock:
            saved = self._alias_overrides.get(name)
            previous = saved.pop() if saved else _MISSING
            if previous is _MISSING:
                delattr(target, name)
            else:
                setattr(target, name, previous)

    def __dir__(self) -> list[str]:
        """List the names of the alias and of the target."""
        return sorted(set(super().__dir__()) | set(dir(self._alias_target)))


def forward_to(
    alias_name: str, target: types.ModuleType
) -> typing.Callable[[str], typing.Any]:
    """Turn the module ``alias_name`` into an alias of ``target``.

    Call it in the alias module as ``__getattr__ = forward_to(__name__, target)``.
    It removes the helper names of the alias module (``typing``, ``forward_to``,
    ``_target``), so that reads and writes agree: the alias keeps only dunders and
    submodules. It also sets ``__all__`` to the public names of ``target``, which is
    what a star import of the old module returned before the move.

    Running it again (``importlib.reload``) keeps the module type and with it the
    writes that are still active.
    """
    module = sys.modules[alias_name]
    if not isinstance(module, _AliasModule):
        module.__class__ = type(
            "_AliasModule",
            (_AliasModule,),
            {
                "_alias_target": target,
                "_alias_overrides": {},
                "_alias_lock": threading.Lock(),
            },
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
