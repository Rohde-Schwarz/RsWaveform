"""Check the ``offset`` and ``count`` options that select a window of samples.

The module is private. The format adapters share it so that every format rejects a bad
window with the same exception and message.
"""

import operator


def checked_window(offset: object, count: object) -> tuple[int, int | None]:
    """Return ``(offset, count)`` as built-in ints, ``count`` being None for "all".

    Args:
        offset: The number of samples to skip. Any integer type of numpy is accepted.
        count: The number of samples to read, or None to read to the end.

    Raises:
        TypeError: If a value is not an integer (``bool`` included) or, for
            ``offset``, is None.
        ValueError: If a value is negative.
    """
    return _checked("offset", offset), None if count is None else _checked(
        "count", count
    )


def _checked(name: str, value: object) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an int, not bool")
    try:
        number = operator.index(value)  # ty: ignore[invalid-argument-type]
    except TypeError:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}") from None
    if number < 0:
        raise ValueError(f"{name} must not be negative, got {number}")
    return number
