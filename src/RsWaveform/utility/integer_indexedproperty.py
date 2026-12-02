"""Deprecated alias of ``IndexedAccessor``, kept for backward compatibility."""

import typing
import warnings

from .indexed_access import IndexedAccessor


class IntegerIndexedProperty(IndexedAccessor):
    """Deprecated alias of ``IndexedAccessor``; use that class instead.

    Creating an instance emits a ``DeprecationWarning``. The class will be removed
    in 1.0.
    """

    def __init__(
        self,
        getter: typing.Callable[[typing.Any, int], typing.Any],
        setter: typing.Callable[..., typing.Any] | None = None,
        length: typing.Callable[..., int] | None = None,
    ) -> None:
        """Warn that the alias is deprecated and create the accessor."""
        warnings.warn(
            "IntegerIndexedProperty is deprecated and will be removed in 1.0; "
            "use IndexedAccessor from RsWaveform.utility.indexed_access instead",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(getter, setter, length)
