"""Reject the old names that RsWaveform 1.0 removed from the package and old modules.

Pickles written by 0.6.0 name some of them (``RsWaveform.IqTar``, ``RsWaveform.Iqw``,
``RsWaveform.RsWaveform`` at the package root, and ``RsWaveform.storage.Storage``,
``RsWaveform.meta.Meta`` and so on in the old modules). Unpickling resolves them
through a function call, without any warning, so those names stay bound. Source code
that reads one of them as an attribute gets an error that names the replacement:

- ``RsWaveform.IqTar`` and ``RsWaveform.storage.Storage`` raise ``AttributeError``.
- ``from RsWaveform import IqTar`` and ``from RsWaveform.storage import Storage``
  raise ``ImportError``. The import machinery turns an ``AttributeError`` of an
  import into a generic ``ImportError`` that drops the hint, so the hint is raised as
  ``ImportError``.

``getattr``, ``hasattr``, ``vars`` and ``dir`` of such a bound name give the object,
as in 0.7. The caller of the read is found by the instruction it executes, so only
source code that reads the name as an attribute is refused.

The removed root names that no pickle names at the root (``Storage`` and the rest) are
not bound at all. The module ``__getattr__`` raises for them through
``raise_removed_name``, so ``hasattr`` is false, ``getattr`` with a default returns the
default, and the ``AttributeError`` or ``ImportError`` carries the hint.
"""

from __future__ import annotations

import sys
import types
import typing
from opcode import opmap, opname

_ATTRIBUTE_READS = frozenset({"LOAD_ATTR", "LOAD_METHOD", "IMPORT_FROM"})

# The module that holds the ``__getattribute__`` hooks, which can sit between the hook
# of a package and the code that read the name.
_ALIAS_MODULE = f"{__package__}._alias"

# The filler entries that follow an instruction with an inline cache (3.11 and later).
_CACHE = opmap.get("CACHE")

# The old names that have a different replacement than ``RsWaveform.legacy.<name>``.
_REPLACEMENTS = {"IntegerIndexedProperty": "RsWaveform.legacy.IndexedAccessor"}

_LOAD_AND_SAVE = (
    "RsWaveform.load and RsWaveform.save with the model types Waveform, "
    "MultiSegmentWaveform and MultiChannelWaveform"
)

# What new code uses instead of the old name, where the model has an equivalent.
_NEW_API = {
    "RsWaveform": _LOAD_AND_SAVE,
    "Iqw": _LOAD_AND_SAVE,
    "IqTar": _LOAD_AND_SAVE,
    "Storage": "the model type Waveform",
    "ParentStorage": (
        "the model types Waveform, MultiSegmentWaveform and MultiChannelWaveform"
    ),
    "Meta": "the typed metadata in Waveform.meta",
}


def _instruction_at(frame: types.FrameType) -> str:
    """Return the name of the instruction that ``frame`` executes, or ``""``.

    Once the interpreter has specialized an instruction (in 3.12, after it ran a few
    times), the position of the frame points at the last cache entry that follows the
    instruction, so the check steps back over those entries first.
    """
    code = frame.f_code.co_code
    index = frame.f_lasti
    try:
        while _CACHE is not None and index > 0 and code[index] == _CACHE:
            index -= 2
        return opname[code[index]]
    except IndexError:
        return ""


def _caller_instruction() -> str:
    """Return the instruction that the code which read the name executes, or ``""``.

    The caller of the helper that calls this is the module hook (``__getattribute__``
    or ``__getattr__``), and the code that read the name is one frame above that. When
    the root package reaches its ``__getattr__`` through the ``__getattribute__`` of
    ``RsWaveform._alias``, that frame lies in between and is skipped.
    """
    try:
        caller: types.FrameType | None = sys._getframe(3)  # noqa: SLF001
    except ValueError:
        return ""
    while caller is not None and caller.f_globals.get("__name__") == _ALIAS_MODULE:
        caller = caller.f_back
    instruction = "" if caller is None else _instruction_at(caller)
    del caller
    return instruction


def _replacement(name: str, value: typing.Any, target_name: str) -> str:
    """Return the new path of the object that the old ``name`` gave."""
    if name in _REPLACEMENTS:
        return _REPLACEMENTS[name]
    legacy = sys.modules.get("RsWaveform.legacy")
    if name in getattr(legacy, "__all__", ()) and getattr(legacy, name) is value:
        return f"RsWaveform.legacy.{name}"
    return f"{target_name}.{name}"


def _message(module_name: str, name: str, value: typing.Any, target_name: str) -> str:
    """Return the text of the error for a removed ``module_name.name``."""
    text = (
        f"{module_name}.{name} was removed in 1.0; "
        f"use {_replacement(name, value, target_name)} instead"
    )
    if name in _NEW_API:
        text += f", or {_NEW_API[name]} in new code"
    return text


def reject_old_name(
    module_name: str, name: str, value: typing.Any, target_name: str
) -> None:
    """Raise if source code reads the removed ``module_name.name`` as an attribute.

    Call it directly from the ``__getattribute__`` of the module that serves the old
    name: it looks at the frame of the code that read the name, two frames up. A read by
    any other kind of caller returns without an error, so the object is returned.

    Args:
        module_name: The old module, for example ``RsWaveform.storage``.
        name: The old name.
        value: The object that the old name resolves to.
        target_name: The module of ``RsWaveform.legacy`` that holds the object.

    Raises:
        AttributeError: For an attribute read in source code.
        ImportError: For a ``from module_name import name`` in source code.
    """
    instruction = _caller_instruction()
    if instruction not in _ATTRIBUTE_READS:
        return
    _raise(module_name, name, value, target_name, instruction)


def raise_removed_name(
    module_name: str, name: str, value: typing.Any, target_name: str
) -> typing.NoReturn:
    """Raise for the removed ``module_name.name``, which the module does not bind.

    Call it directly from the module ``__getattr__`` that is reached for the name. It
    always raises, so ``hasattr`` is false and ``getattr`` with a default returns the
    default. A ``from module_name import name`` in source code raises ``ImportError``
    with the hint, every other read raises ``AttributeError`` with the hint.

    Args:
        module_name: The module that lost the name, for example ``RsWaveform``.
        name: The removed name.
        value: The object that the old name gave, or ``None`` for a constant of
            ``RsWaveform.legacy`` that has no class.
        target_name: The module of ``RsWaveform.legacy`` that holds the object.

    Raises:
        AttributeError: For every read except a from-import in source code.
        ImportError: For a ``from module_name import name`` in source code.
    """
    _raise(module_name, name, value, target_name, _caller_instruction())


def _raise(
    module_name: str,
    name: str,
    value: typing.Any,
    target_name: str,
    instruction: str,
) -> typing.NoReturn:
    text = _message(module_name, name, value, target_name)
    if instruction == "IMPORT_FROM":
        raise ImportError(text, name=module_name)
    raise AttributeError(text)
