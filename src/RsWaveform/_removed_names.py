"""Reject the old names that RsWaveform 1.0 removed from the package and old modules.

The names stay in their namespaces. Pickles written by 0.6.0 name them (for example
``RsWaveform.IqTar`` or ``RsWaveform.storage.Storage``), and unpickling resolves them
through a function call, without any warning. Source code that reads one of them as
an attribute gets an error that names the replacement:

- ``RsWaveform.Storage`` and ``RsWaveform.storage.Storage`` raise ``AttributeError``.
- ``from RsWaveform import Storage`` and ``from RsWaveform.storage import Storage``
  raise ``ImportError``. The import machinery turns an ``AttributeError`` of an
  import into a generic ``ImportError`` that drops the hint, so the hint is raised as
  ``ImportError``.

Any other read, such as ``getattr``, ``hasattr``, ``vars``, ``dir`` or
``from X import *``, returns the object as it did in 0.7. The caller of the read is
found by the instruction it executes, so only source code that reads the name as an
attribute is refused.
"""

from __future__ import annotations

import sys
import types
import typing
from opcode import opmap, opname

_ATTRIBUTE_READS = frozenset({"LOAD_ATTR", "LOAD_METHOD", "IMPORT_FROM"})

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


def _reads_an_attribute(frame: types.FrameType) -> bool:
    """Tell whether ``frame`` is executing an instruction that reads an attribute."""
    return _instruction_at(frame) in _ATTRIBUTE_READS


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
    try:
        caller = sys._getframe(2)  # noqa: SLF001 - the code that read the name
    except ValueError:
        return
    instruction = _instruction_at(caller)
    del caller
    if instruction not in _ATTRIBUTE_READS:
        return
    text = _message(module_name, name, value, target_name)
    if instruction == "IMPORT_FROM":
        raise ImportError(text, name=module_name)
    raise AttributeError(text)
