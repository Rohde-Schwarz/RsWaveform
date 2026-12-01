"""Npz interface."""

import typing

import numpy as np
import numpy.typing as npt


class NpzInterface:
    """Interface class for Npz."""

    def __init__(self) -> None:
        """Instantiate interface class."""
        self._dtype: typing.Optional[np.dtype] = None

    @property
    def dtype(self) -> typing.Optional[np.dtype]:
        """Dtype for loading and saving.

        ``None`` (the default) keeps the stored precision when loading and writes
        the samples as complex64 or complex128 without rounding when saving. A
        complex dtype casts the samples to it. A real float dtype makes the saver
        write the split ``i``/``q`` layout of format ``rswaveform-npz-2``.

        Returns:
            Optional[np.dtype]: Numpy dtype, or None for the stored precision.
        """
        return self._dtype

    @dtype.setter
    def dtype(self, value: typing.Optional[npt.DTypeLike]) -> None:
        """Dtype for loading and saving.

        Args:
            value (Optional[DTypeLike]): A complex or real float Numpy dtype, or None.

        Raises:
            ValueError: If the dtype is neither complex, real float nor None.
        """
        if value is None:
            self._dtype = None
            return
        dtype = np.dtype(value)
        if dtype.kind not in "cf":
            raise ValueError(f"npz dtype must be complex or float, not {dtype}")
        self._dtype = dtype
