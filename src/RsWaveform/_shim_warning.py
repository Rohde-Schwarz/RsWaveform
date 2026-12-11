"""Warn once per name that an old import path of a legacy class is deprecated.

The package root and the alias modules (``RsWaveform.storage`` and so on) call
``warn_old_name`` when code reads a moved name through the old path. The warning is a
``DeprecationWarning``; it is issued once per old name and process, and its location is
the line of the code that read the name.

The warning is for source code that uses the old path, so it stays silent when the
name is not read by an attribute instruction of the caller:

- ``RsWaveform.Storage``, ``from RsWaveform import Storage`` and
  ``from RsWaveform.storage import Storage`` read the name by an attribute
  instruction of the caller (``LOAD_ATTR``, ``LOAD_METHOD`` or ``IMPORT_FROM``) and
  warn.
- Unpickling a 0.6.0 pickle resolves the old module paths from C code or from the
  pickle module. The caller of the attribute read is then a function call, so loading
  stays silent, and it does not use up the warning of a name. The same holds for
  ``getattr``, ``hasattr``, ``dir``, ``vars`` and ``mock.patch``, and for
  ``from X import *``. The module aliases that 0.6.0 pickles need stay in 1.0.

``inspect.getmembers(RsWaveform)`` is not silent, but not because of this module: it
reads the deprecated ``IntegerIndexedProperty`` of the root, which warns on every read.

Python's own ``warnings`` module skips the frames of the import system when it counts
the ``stacklevel``, so ``from RsWaveform import Storage`` points at the importing line
too.
"""

from __future__ import annotations

import sys
import threading
import types
import typing
import warnings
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

# A name is recorded before the warning is issued. Under an error filter, a second
# thread that reads the same name between the record and the removal after the error
# reads without a warning, so one concurrent read can escape the error.
_warned: set[tuple[str, str]] = set()
_lock = threading.Lock()


def reset_record() -> None:
    """Forget which names were warned about, so that each warns again once."""
    with _lock:
        _warned.clear()


def _reads_an_attribute(frame: types.FrameType) -> bool:
    """Tell whether ``frame`` is executing an instruction that reads an attribute.

    Once the interpreter has specialized an instruction (in 3.12, after it ran a few
    times), the position of the frame points at the last cache entry that follows the
    instruction, so the check steps back over those entries first.
    """
    code = frame.f_code.co_code
    index = frame.f_lasti
    try:
        while _CACHE is not None and index > 0 and code[index] == _CACHE:
            index -= 2
        return opname[code[index]] in _ATTRIBUTE_READS
    except IndexError:
        return False


def _replacement(name: str, value: typing.Any, target_name: str) -> str:
    """Return the new path of the object that the old ``name`` gives."""
    if name in _REPLACEMENTS:
        return _REPLACEMENTS[name]
    legacy = sys.modules.get("RsWaveform.legacy")
    if name in getattr(legacy, "__all__", ()) and getattr(legacy, name) is value:
        return f"RsWaveform.legacy.{name}"
    return f"{target_name}.{name}"


def _message(module_name: str, name: str, value: typing.Any, target_name: str) -> str:
    text = (
        f"{module_name}.{name} is deprecated and will be removed in 1.0; "
        f"use {_replacement(name, value, target_name)} instead"
    )
    if name in _NEW_API:
        text += f", or {_NEW_API[name]} in new code"
    return text


def warn_old_name(
    module_name: str, name: str, value: typing.Any, target_name: str
) -> None:
    """Warn once that ``module_name.name`` is a deprecated path of ``value``.

    Call it directly from the ``__getattr__`` or ``__getattribute__`` of the module
    that serves the old name: it looks at the frame of the code that read the name, two
    frames up, and uses it as the location of the warning.

    Args:
        module_name: The old module, for example ``RsWaveform.storage``.
        name: The old name.
        value: The object that the old name resolves to.
        target_name: The module of ``RsWaveform.legacy`` that holds the object.
    """
    key = (module_name, name)
    if key in _warned:
        return
    try:
        caller = sys._getframe(2)  # noqa: SLF001 - the code that read the name
    except ValueError:
        return
    reads_attribute = _reads_an_attribute(caller)
    del caller
    if not reads_attribute:
        return
    with _lock:
        if key in _warned:
            return
        _warned.add(key)
    try:
        warnings.warn(
            _message(module_name, name, value, target_name),
            DeprecationWarning,
            stacklevel=3,
        )
    except BaseException:
        # A filter that turns the warning into an error must raise on every read.
        with _lock:
            _warned.discard(key)
        raise
