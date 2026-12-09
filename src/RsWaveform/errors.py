"""Exceptions and warnings of RsWaveform."""

from __future__ import annotations


class RsWaveformError(Exception):
    """Base class of all RsWaveform specific errors."""


class WvParseError(RsWaveformError, ValueError):
    """The wv container is damaged and cannot be interpreted."""


class IqTarParseError(RsWaveformError, ValueError):
    """The iq.tar archive is damaged and cannot be interpreted."""


class WaveformFileError(RsWaveformError, ValueError):
    """A file or stream could not be read as the format that was asked for.

    ``RsWaveform.load`` raises it when the decoder of the format fails on the content:
    an empty or damaged file, or a file of another format. The message names the
    format and the path (or says "a stream"). The original exception is the
    ``__cause__``. It is a ``ValueError``, so ``except ValueError`` keeps working.
    """


class BulkError(RsWaveformError, ValueError):
    """Some items of a bulk call (``write_many``, ``read_many``) failed.

    Attributes:
        errors: ``(index, target, exception)`` for each failed item, in input order.
            The other items are processed.
    """

    def __init__(self, errors: list, total: int, action: str = "processed") -> None:
        """Summarize the failed items; ``total`` is the number of items in the call."""
        self.errors = errors
        index, target, error = errors[0]
        super().__init__(
            f"{len(errors)} of {total} files could not be {action}; first error at "
            f"item {index} ({target}): {error}"
        )


class WriteManyError(BulkError):
    """Some files of ``write_many`` could not be written.

    The successful files stay written. A failed target has no partial file and keeps
    the content it had before, if any.
    """

    def __init__(self, errors: list, total: int) -> None:
        """Summarize the failed items; ``total`` is the number of items in the call."""
        super().__init__(errors, total, "written")


class ReadManyError(BulkError):
    """Some files of ``read_many`` could not be read.

    Attributes:
        results: The loaded objects in input order, ``None`` at each failed index.
    """

    def __init__(self, errors: list, total: int, results: list) -> None:
        """Summarize the failed items and keep the results of the other items."""
        super().__init__(errors, total, "read")
        self.results = results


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
