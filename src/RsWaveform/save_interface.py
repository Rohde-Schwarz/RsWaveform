"""Save R&S waveform files."""

from __future__ import annotations

import abc
import typing
import warnings

from .parent_storage import ParentStorage

if typing.TYPE_CHECKING:
    from pathlib import Path


def warn_gain_and_scale_ignored(
    format_name: str, scale: float, gain: float | None
) -> None:
    """Warn once when a format without gain receives a gain or scale other than 1.

    The samples are written unchanged; the values are ignored. ``gain=None`` means
    no gain was given.
    """
    if scale == 1.0 and gain in (None, 1.0):
        return
    warnings.warn(
        f"{format_name} stores no gain: the samples are written unchanged and "
        "the given scale or gain is ignored",
        UserWarning,
        stacklevel=3,
    )


def warn_gain_ignored(format_name: str, gain: float | None) -> None:
    """Warn once when a format without gain receives a gain other than 1.

    The samples are written unchanged; the gain is ignored.
    """
    if gain in (None, 1.0):
        return
    warnings.warn(
        f"{format_name} stores no gain: the samples are written unchanged and "
        "the given gain is ignored",
        UserWarning,
        stacklevel=3,
    )


class SaveInterface(abc.ABC):
    """Load R&S waveform implementation."""

    @abc.abstractmethod
    def save(
        self,
        file: typing.Union[str, typing.IO, Path],
        datas: ParentStorage,
        scale: float = 1.0,
    ) -> None:
        """Abstract save implementation."""
        pass
