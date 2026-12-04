"""Build the legacy ``ParentStorage`` view of model parts.

``legacy_view`` wraps a ``Waveform``, a ``MultiSegmentWaveform`` or a
``MultiChannelWaveform`` in the legacy ``ParentStorage`` and ``Storage`` objects. The
samples are not copied: ``Storage.data`` is the array of the part, so a change to one
is a change to the other. The metadata is built through the typed-meta mapping
(``meta_to_legacy``), which returns a new ``Meta`` that shares its values with the
model.

The module is internal. The package does not import it: no other code uses it yet.
"""

from typing import Any, cast

from .legacy import ParentStorage, Storage
from .model.meta_mapping import meta_to_legacy
from .model.meta_types import WaveformMeta
from .model.multi import MultiChannelWaveform, MultiSegmentWaveform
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
    - ``Storage.meta`` is a new legacy ``Meta`` without default keys. It holds the
      metadata of the part and, for a collection, the file metadata of the collection,
      merged as ``split()`` merges them: a key the part holds wins. The typed keys
      are mapped to the legacy spelling (``full_scale_volts`` to ``scalingfactor``, a
      ``marker_mode`` dict to ``marker_mode_<n>`` keys). The value objects are shared
      with the model, so changing a marker dict in the view changes it in the model;
      adding, replacing or removing a key changes only the view.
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
        ValueError: If the metadata mapping finds a rename target that already exists
            or two conflicting values (see ``meta_to_legacy``).
    """
    if isinstance(source, Waveform):
        parts, file_meta = [source], {}
    elif isinstance(source, (MultiSegmentWaveform, MultiChannelWaveform)):
        parts, file_meta = source.parts_, source.meta
    else:
        raise TypeError(
            "source must be a Waveform, MultiSegmentWaveform or MultiChannelWaveform, "
            f"got {type(source).__name__}"
        )
    parent = ParentStorage(number_of_storages=1, no_defaults=True)
    parent.storages = [_storage_of(part, file_meta) for part in parts]
    parent.filename = filename
    return parent


def _storage_of(part: Waveform, file_meta: dict[str, Any]) -> Storage:
    """Return the ``Storage`` of one part: its array and its merged metadata."""
    merged = {**file_meta, **part.meta, "clock": part.clock}
    storage = Storage(no_defaults=True)
    storage.data = part.iq
    storage.meta = meta_to_legacy(cast(WaveformMeta, merged))
    return storage
