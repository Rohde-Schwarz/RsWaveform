"""Checks on sample arrays before they are written."""

import numpy as np


def require_one_dimensional(samples: np.ndarray) -> None:
    """Raise ValueError unless ``samples`` is a one-dimensional array.

    Several savers would otherwise write the element count of the array, not its
    shape, so a 2-D array produces a file that does not match its header.

    Raises:
        ValueError: If the array does not have exactly one dimension.
    """
    shape = np.shape(samples)
    if len(shape) != 1:
        raise ValueError(f"samples must be one-dimensional, got shape {shape}")
