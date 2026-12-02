"""Sequence-style item access for properties that hold one value per storage."""

import collections.abc
import typing
import warnings

_T = typing.TypeVar("_T")

_INTEGER_KEY_ERROR = "Just integer as keys allowed."
_BOOL_KEY_WARNING = "bool indices are deprecated and will raise in 1.0; use an int"


class IndexedAccessor(typing.Generic[_T]):
    """Descriptor that gives a class attribute list-like item access.

    The decorated function reads one item: ``getter(obj, index)``. Add
    ``@<name>.setter`` for ``setter(obj, index, value)`` and ``@<name>.length``
    for ``length(obj)``. Without a length, ``len()`` raises ``TypeError`` and
    integer keys are passed to the getter unchecked.

    Accessing the attribute returns a proxy bound to the instance. Keys must be
    ``int``. A ``bool`` key is deprecated: the proxy reads or writes it as ``1`` or
    ``0`` and emits a ``DeprecationWarning``. Negative keys count from the end.
    Slices read a list, and slice assignment and item deletion raise ``TypeError``.
    ``in`` and ``index()`` compare items with ``==``, which is not meaningful for
    numpy arrays.
    """

    def __init__(
        self,
        getter: typing.Callable[[typing.Any, int], _T],
        setter: typing.Callable[..., typing.Any] | None = None,
        length: typing.Callable[..., int] | None = None,
    ) -> None:
        """Create an accessor from its getter and optional setter and length."""
        self._getter = getter
        self._setter = setter
        self._length = length
        self._name = getattr(getter, "__name__", "indexed")
        self.__doc__ = getter.__doc__

    def setter(self, setter: typing.Callable[..., typing.Any]) -> "IndexedAccessor[_T]":
        """Register the function that writes one item."""
        self._setter = setter
        return self

    def length(self, length: typing.Callable[..., int]) -> "IndexedAccessor[_T]":
        """Register the function that returns the number of items."""
        self._length = length
        return self

    @typing.overload
    def __get__(
        self, obj: None, objtype: typing.Any = None
    ) -> "IndexedAccessor[_T]": ...

    @typing.overload
    def __get__(
        self, obj: object, objtype: typing.Any = None
    ) -> "_IndexedProxy[_T]": ...

    def __get__(
        self, obj: typing.Any, objtype: typing.Any = None
    ) -> "IndexedAccessor[_T] | _IndexedProxy[_T]":
        """Return a sequence proxy bound to ``obj``, or the accessor itself."""
        if obj is None:
            return self
        return _IndexedProxy(self, obj)

    def count(self, owner: typing.Any) -> int:
        """Return the number of items of ``owner``."""
        if self._length is None:
            raise TypeError(f"object of type '{self._name}' has no len()")
        return self._length(owner)

    def normalize(self, owner: typing.Any, key: typing.Any) -> int:
        """Validate an integer key and resolve negative keys against the length.

        ``bool`` is rejected here; the proxy converts a deprecated bool key first.
        """
        if isinstance(key, bool) or not isinstance(key, int):
            raise ValueError(_INTEGER_KEY_ERROR)
        if self._length is None:
            return key
        count = self.count(owner)
        if not -count <= key < count:
            raise IndexError(
                f"{self._name} index {key} out of range for {count} item(s)"
            )
        return key % count

    def read(self, owner: typing.Any, index: int) -> _T:
        """Read the item at a validated index."""
        return self._getter(owner, index)

    def write(self, owner: typing.Any, index: int, value: _T) -> None:
        """Write the item at a validated index."""
        if self._setter is None:
            raise NotImplementedError(f"no setter defined for '{self._name}'")
        self._setter(owner, index, value)


class _IndexedProxy(collections.abc.Sequence[_T]):
    """Sequence view of one ``IndexedAccessor`` bound to its owner."""

    __slots__ = ("_accessor", "_owner")

    def __init__(self, accessor: IndexedAccessor[_T], owner: typing.Any) -> None:
        """Bind ``accessor`` to ``owner``."""
        self._accessor = accessor
        self._owner = owner

    def __len__(self) -> int:
        """Return the number of items."""
        return self._accessor.count(self._owner)

    @staticmethod
    def _int_key(key: typing.Any) -> typing.Any:
        """Return a bool key as its int value and warn; other keys pass unchanged.

        Called from ``__getitem__`` or ``__setitem__``, so ``stacklevel=3`` points
        at the line that indexed the waveform property.
        """
        if isinstance(key, bool):
            warnings.warn(_BOOL_KEY_WARNING, DeprecationWarning, stacklevel=3)
            return int(key)
        return key

    @typing.overload
    def __getitem__(self, key: slice) -> list[_T]: ...

    @typing.overload
    def __getitem__(self, key: typing.SupportsIndex) -> _T: ...

    def __getitem__(self, key: typing.Any) -> typing.Any:
        """Read one item by integer key, or a list of items for a slice."""
        if isinstance(key, slice):
            return [
                self._accessor.read(self._owner, index)
                for index in range(*key.indices(len(self)))
            ]
        index = self._accessor.normalize(self._owner, self._int_key(key))
        return self._accessor.read(self._owner, index)

    def __iter__(self) -> typing.Iterator[_T]:
        """Yield every item in order."""
        for index in range(len(self)):
            yield self._accessor.read(self._owner, index)

    def __setitem__(self, key: typing.SupportsIndex | slice, value: typing.Any) -> None:
        """Write one item by integer key."""
        # The value type belongs to the setter, which the accessor cannot see.
        # Plain dicts are accepted for meta, so the write side stays untyped.
        if isinstance(key, slice):
            raise TypeError("slice assignment is not supported; use one index")
        index = self._accessor.normalize(self._owner, self._int_key(key))
        self._accessor.write(self._owner, index, value)

    def __delitem__(self, key: typing.Any) -> None:
        """Reject item deletion: the number of storages is fixed."""
        raise TypeError("item deletion is not supported")
