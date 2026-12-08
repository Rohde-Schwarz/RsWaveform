"""Build the legacy ``ParentStorage`` view of model parts.

``legacy_view`` wraps a ``Waveform``, a ``MultiSegmentWaveform`` or a
``MultiChannelWaveform`` in the legacy ``ParentStorage`` and ``Storage`` objects. The
samples are not copied: ``Storage.data`` is the array of the part, so a change to one
is a change to the other. The metadata is built through the typed-meta mapping
(``meta_to_legacy``), which returns a new ``Meta`` that shares its values with the
model.

The module is internal. The package does not import it: no other code uses it yet.
"""

from datetime import datetime
from typing import Any, cast

# The submodules, not the package: the legacy loaders import this module while the
# package ``legacy`` is still being imported, and its names do not exist yet.
from .legacy.meta import Meta
from .legacy.parent_storage import ParentStorage
from .legacy.storage import Storage
from .model.meta_mapping import meta_to_legacy
from .model.meta_types import WaveformMeta
from .model.multi import MultiChannelWaveform, MultiSegmentWaveform, _merge_meta
from .model.waveform import Waveform

__all__ = ["legacy_view"]


def legacy_view(
    source: Waveform | MultiSegmentWaveform | MultiChannelWaveform,
    *,
    filename: str = "",
) -> ParentStorage:
    """Return a legacy ``ParentStorage`` that views the parts of ``source``.

    Each part becomes one ``Storage``, in the order of the parts. A ``Waveform`` gives
    one storage.

    - ``Storage.data`` is the ``iq`` array of the part itself: same object, same
      memory, same dtype.
    - ``Storage.meta`` is a new legacy ``Meta`` without default keys. The metadata of
      the part and, for a collection, the file metadata are each mapped to the legacy
      spelling first (``full_scale_volts`` to ``scalingfactor``, ``rms`` and ``peak``
      from a ``level_offs`` entry, a ``marker_mode`` dict to ``marker_mode_<n>``
      keys). Then they are merged as ``split()`` merges them, shallow with a key of the
      part winning, so the part wins also when the two sides spell a key differently.
      Because the merge works on the legacy keys, marker modes merge per marker
      number, which ``split()`` does not do for the ``marker_mode`` dict. The value
      objects are shared with the model, so changing a marker dict in the view changes
      it in the model; adding, replacing or removing a key changes only the view.
    - The ``clock`` of the storage is the ``clock`` of the part, as the same object,
      so a ``DefaultClock`` keeps its type. It wins over a ``clock`` key in the
      metadata.

    The model objects are not changed. The reverse direction, saving legacy storages
    through the model, is not part of this function.

    Args:
        source: A ``Waveform`` (or a subclass), a ``MultiSegmentWaveform`` or a
            ``MultiChannelWaveform``.
        filename: The ``filename`` of the returned ``ParentStorage``. Defaults to an
            empty string, as for a new ``ParentStorage``.

    Returns:
        A new ``ParentStorage``. Its ``timestamp`` is the time of this call.

    Raises:
        TypeError: If ``source`` is not one of the model types above.
        ValueError: If the metadata mapping of the file or of a part finds a rename
            target that already exists or two conflicting values (see
            ``meta_to_legacy``).
    """
    if isinstance(source, Waveform):
        parts: list[Waveform] = [source]
        file_meta: dict[str, Any] = {}
    elif isinstance(source, (MultiSegmentWaveform, MultiChannelWaveform)):
        parts, file_meta = source.parts_, source.meta
    else:
        raise TypeError(
            "source must be a Waveform, MultiSegmentWaveform or MultiChannelWaveform, "
            f"got {type(source).__name__}"
        )
    legacy_file_meta = dict(meta_to_legacy(cast(WaveformMeta, file_meta)).items())
    storages = [_storage_of(part, legacy_file_meta) for part in parts]
    return _new_parent_storage(storages, filename)


def _storage_of(part: Waveform, legacy_file_meta: dict[str, Any]) -> Storage:
    """Return the ``Storage`` of one part: its array and its merged metadata.

    ``legacy_file_meta`` is the file metadata in the legacy spelling. The metadata of
    the part is mapped here. The clock of the part is added before the mapping, so it
    wins over a ``clock`` key of the file metadata or of the part.
    """
    part_meta = {**part.meta, "clock": part.clock}
    legacy_part_meta = dict(meta_to_legacy(cast(WaveformMeta, part_meta)).items())
    meta = Meta(no_defaults=True)
    meta.update(_merge_meta(legacy_file_meta, legacy_part_meta))
    # ``Storage()`` allocates a placeholder array that is replaced at once, so the
    # object is created without ``__init__``. A test compares its attributes with
    # those of a new legacy ``Storage``, so a change of the class is noticed.
    storage = Storage.__new__(Storage)
    storage.data = part.iq
    storage.meta = meta
    return storage


def _new_parent_storage(storages: list[Storage], filename: str) -> ParentStorage:
    """Return a ``ParentStorage`` that holds ``storages``, without placeholders.

    ``ParentStorage()`` creates one default ``Storage`` with a placeholder array, so
    the object is created without ``__init__`` and gets the attributes that
    ``__init__`` sets. A test compares them with those of a new ``ParentStorage``.
    """
    parent = ParentStorage.__new__(ParentStorage)
    parent.storages = storages
    parent.filename = filename
    parent._timestamp = datetime.now()
    return parent
