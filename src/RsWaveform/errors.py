"""Exceptions and warnings of RsWaveform."""

from __future__ import annotations


class RsWaveformError(Exception):
    """Base class of all RsWaveform specific errors."""


class WvParseError(RsWaveformError, ValueError):
    """The wv container is damaged and cannot be interpreted."""


class IqTarParseError(RsWaveformError, ValueError):
    """The iq.tar archive is damaged and cannot be interpreted."""


class WriteManyError(RsWaveformError, ValueError):
    """Some files of ``write_many`` could not be written.

    Attributes:
        errors: ``(index, target, exception)`` for each failed item, in input order.
            The other items are written.
    """

    def __init__(self, errors: list, total: int) -> None:
        """Summarize the failed items; ``total`` is the number of items written."""
        self.errors = errors
        index, target, error = errors[0]
        super().__init__(
            f"{len(errors)} of {total} files could not be written; first error at "
            f"item {index} ({target}): {error}"
        )


class CodecError(RsWaveformError):
    """A payload codec failed or violates the codec protocol."""


class EncryptionNotSupportedError(CodecError, NotImplementedError, ValueError):
    """An operation does not support encrypted (``WWAVEFORM``) payloads."""


class CodecNotFoundError(CodecError, ValueError):
    """No payload codec is registered for a payload tag."""


class WvSpecWarning(UserWarning):
    """A wv file deviates from the R&S wv specification but is readable."""


class IqTarSpecWarning(UserWarning):
    """An iq.tar file deviates from the iq-tar specification but is readable."""
