"""Alias modules for the old import paths of the classes in ``RsWaveform.legacy``.

An old module such as ``RsWaveform.storage`` keeps no code. It resolves every name
through a module ``__getattr__`` to the module in ``RsWaveform.legacy``, so both paths
give the same objects. The aliases are silent: they emit no warning, and unpickling
0.6.0 data (which names the old paths) relies on them.
"""

from __future__ import annotations

import sys
import types
import typing

_MISSING = object()


class _AliasModule(types.ModuleType):
    """Module type that forwards attribute writes and deletes to the target.

    ``monkeypatch.setattr(RsWaveform.parent_storage, "datetime", ...)`` must change
    the module that holds the code. Dunder names and the submodules that the import
    system attaches stay on the alias itself.

    Deleting a name that was written through the alias undoes that write (last in,
    first out), because the alias holds no entry of its own for the test tooling to
    restore. Deleting any other name deletes it from the target.
    """

    _alias_target: types.ModuleType
    _alias_overrides: dict[str, list[typing.Any]]

    def __setattr__(self, name: str, value: typing.Any) -> None:
        """Write to the target, except for dunders and the alias's own submodules."""
        if name.startswith("__") or value is sys.modules.get(f"{self.__name__}.{name}"):
            super().__setattr__(name, value)
            return
        target = self._alias_target
        previous = target.__dict__.get(name, _MISSING)
        self._alias_overrides.setdefault(name, []).append(previous)
        setattr(target, name, value)

    def __delattr__(self, name: str) -> None:
        """Undo the last write of ``name`` through the alias, else delete it."""
        if name in self.__dict__:
            super().__delattr__(name)
            return
        target = self._alias_target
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

    Call it at the end of the alias module as
    ``__getattr__ = forward_to(__name__, target)``. It also sets ``__all__`` to the
    public names of ``target``, which is what a star import of the old module
    returned before the move.
    """
    module = sys.modules[alias_name]
    module.__class__ = type(
        "_AliasModule",
        (_AliasModule,),
        {"_alias_target": target, "_alias_overrides": {}},
    )
    module.__all__ = list(  # ty: ignore[unresolved-attribute]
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
