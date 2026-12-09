"""File handling utilities."""

from __future__ import annotations

import io
import mmap
import os
import tarfile
import tempfile
import typing
from contextlib import contextmanager
from pathlib import Path


def is_stream(file: typing.Any) -> bool:
    """Return True for file-like objects (anything with read or write)."""
    return (
        isinstance(file, io.IOBase) or hasattr(file, "read") or hasattr(file, "write")
    )


class StagedFile:
    """A file that is written beside its target and not moved there yet.

    The staging directory sits beside the target, on the same file system, so
    ``os.replace`` stays atomic. The staged file keeps the target's name, because
    some savers derive names inside the file from it. Call :meth:`commit` to move
    the file to the target, or :meth:`discard` to remove it; the target is not
    touched before ``commit``. A caller must do one of the two.

    Raises:
        Exception: Whatever ``write`` raises; the directory is removed then and the
            target is left unchanged.
    """

    def __init__(self, target: Path, write: typing.Callable[[Path], None]) -> None:
        """Stage the file: call ``write`` with the path of the staged file."""
        self._target = target
        self._stage = tempfile.TemporaryDirectory(
            dir=target.parent, prefix=".rswaveform-", ignore_cleanup_errors=True
        )
        self._staged = Path(self._stage.name) / target.name
        try:
            write(self._staged)
        except BaseException:
            self._stage.cleanup()
            raise

    def commit(self) -> None:
        """Move the staged file to the target and remove the staging directory."""
        try:
            os.replace(self._staged, self._target)
        finally:
            self._stage.cleanup()

    def discard(self) -> None:
        """Remove the staging directory; the target keeps its content."""
        self._stage.cleanup()


def replace_with_staged(target: Path, write: typing.Callable[[Path], None]) -> None:
    """Call ``write`` with a staged path, then move the file to ``target``.

    See :class:`StagedFile`. The directory is removed on success and on failure, so
    the target keeps its old content or does not exist.

    Raises:
        Exception: Whatever ``write`` raises; the target is then left unchanged.
    """
    StagedFile(target, write).commit()


@contextmanager
def read_file_handle(
    file: str | typing.IO | Path,
) -> typing.Generator[typing.IO, None, None]:
    """Read from a waveform file."""
    return _file_handle(file, "rb")


@contextmanager
def write_file_handle(
    file: str | typing.IO | Path,
) -> typing.Generator[typing.IO, None, None]:
    """Write to a waveform file."""
    return _file_handle(file, "wb+")


@contextmanager
def open_buffer(
    file: str | typing.IO | Path,
) -> typing.Generator[typing.Any, None, None]:
    """Yield the complete file content as a bytes-like object.

    Files on disk are memory mapped (nothing is copied until a slice is taken);
    streams are read from their current position. Empty files yield ``b""``.
    """
    if is_stream(file):
        yield typing.cast(typing.IO, file).read()
        return
    with open(typing.cast(str, file), "rb") as handle:
        try:
            mapped = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        except (ValueError, OSError):  # empty file, pipe, device or network mount
            yield handle.read()
            return
        try:
            yield mapped
        finally:
            try:
                mapped.close()
            except BufferError:  # a view is still alive; the GC releases the map
                pass


def _file_handle(
    file: str | typing.IO | Path,
    mode: str,
    encoding: str | None = None,
) -> typing.Generator[typing.IO, None, None]:
    """File handler context manager implementation."""
    if is_stream(file):
        yield typing.cast(typing.IO, file)
    else:
        with open(typing.cast(str, file), mode, encoding=encoding) as f:
            yield f


@contextmanager
def read_file_handle_tar(
    file: str | tarfile.TarFile | typing.IO | Path,
) -> typing.Generator[tarfile.TarFile, None, None]:
    """Read from a tar file."""
    return _file_handle_tar(file, "r:")


@contextmanager
def write_file_handle_tar(
    file: str | tarfile.TarFile | typing.IO | Path,
) -> typing.Generator[tarfile.TarFile, None, None]:
    """Write to a tar file."""
    return _file_handle_tar(file, "w:")


def _file_handle_tar(
    file: str | tarfile.TarFile | typing.IO | Path,
    mode: typing.Literal["w:", "r:"],
) -> typing.Generator[tarfile.TarFile, None, None]:
    """File handler context manager implementation."""
    if isinstance(file, tarfile.TarFile):
        yield file
    elif is_stream(file):
        with tarfile.open(fileobj=file, mode=mode) as f:  # ty: ignore[no-matching-overload]
            yield f
    else:
        with tarfile.open(name=typing.cast(str, file), mode=mode) as f:
            yield f
