"""Check the ``offset`` and ``count`` options that select a window of samples.

The module is private. It is the single place that decides which values of ``offset``
and ``count`` the format adapters accept, so that every format rejects a bad window
with the same exception and the same message.

The rule covers the type and the sign of the two values. What a window that reaches
past the end of the data does is not part of the rule: that depends on the format (a
raw format can give the samples that exist, a format with entries can refuse).

The rule accepts every window that the legacy ``load_in_chunks`` methods accept and
that makes sense: ``samples`` and ``offset`` there are integers that are not negative.
It differs from the legacy methods in these points:

- ``offset`` and ``count`` may be None, which means "from the start" and "to the end".
  The legacy methods need both as integers.
- A ``bool``, also a numpy bool, is rejected with ``TypeError``. The legacy methods
  read ``True`` as 1.
- A value that is neither an integer nor None, such as a float, is rejected with
  ``TypeError`` before any file is read. The legacy iq.tar method rejects a float
  later, while reading. The legacy wv method fails on a float count but, by accident,
  accepts a float offset such as ``1.0``; that is the one legacy call this rule
  refuses.
- The message of a negative value names the one option that is negative.
"""

import operator

import numpy as np
import numpy.typing as npt


def checked_window(
    offset: object = None, count: object = None
) -> tuple[int, int | None]:
    """Return ``(offset, count)`` as built-in ints, ``count`` being None for "all".

    Args:
        offset: The number of samples to skip. None means 0. Any integer type of numpy
            is accepted.
        count: The number of samples to read, or None to read to the end. Any integer
            type of numpy is accepted.

    Returns:
        The offset as an int and the count as an int or None.

    Raises:
        TypeError: If a value is neither None nor an integer (a ``bool`` or numpy
            bool is not accepted).
        ValueError: If a value is negative.
    """
    return 0 if offset is None else _checked("offset", offset), (
        None if count is None else _checked("count", count)
    )


def checked_complex_dtype(
    dtype: npt.DTypeLike | None, *, allow_none: bool = False
) -> None:
    """Raise ``ValueError`` unless ``dtype`` is complex64 or complex128.

    Args:
        dtype: The ``dtype`` option of a load.
        allow_none: Accept None, which means the default of the format.

    Raises:
        TypeError: If numpy cannot read ``dtype`` as a data type.
        ValueError: If it is another data type.
    """
    if dtype is None:
        if allow_none:
            return
        raise ValueError("dtype must be complex64 or complex128")
    if np.dtype(dtype) not in (np.dtype(np.complex64), np.dtype(np.complex128)):
        raise ValueError("dtype must be complex64 or complex128")


def _checked(name: str, value: object) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an int, not bool")
    try:
        number = operator.index(value)  # ty: ignore[invalid-argument-type]
    except TypeError:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}") from None
    if number < 0:
        raise ValueError(f"{name} must not be negative, got {number}")
    return number
