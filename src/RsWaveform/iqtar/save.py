"""Save implementation for iqtar (iq-tar file format version 2).

The archive is assembled in memory; no temporary files are written.
"""

from __future__ import annotations

import io
import math
import re
import tarfile
import typing
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from ..formats.float32_iq import encode_float_iq
from ..meta.defaults import META_IQTAR_DEFAULTS as META_DEFAULTS
from ..parent_storage import ParentStorage
from ..save_interface import SaveInterface, warn_gain_ignored
from ..storage import Storage
from ..utility.clock import require_clock, warn_default_clock
from ..utility.file_handling import write_file_handle_tar

_LEGACY_WRITER_NAME = "Python iq.tar Writer"
_FLOAT_TYPES = {"float32": "<f4", "float64": "<f8"}


_XML_ILLEGAL = re.compile(r"[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


def _xml_text(value: typing.Any) -> str:
    """Escape a value as XML 1.0 text; None becomes empty text.

    Raises:
        ValueError: If the text holds a character that XML 1.0 cannot store.
    """
    text = "" if value is None else str(value)
    if _XML_ILLEGAL.search(text):
        raise ValueError("text holds characters that XML 1.0 cannot store")
    return escape(text)


def _scaling_factor_text(scale: float) -> str:
    """Return the ScalingFactor text, the full-scale voltage in volts.

    Integral values are written without a decimal point, so the default ``1.0``
    is written as ``1``.

    Raises:
        ValueError: If the scale is not a positive, finite number.
    """
    number = float(scale)
    if not (math.isfinite(number) and number > 0):
        raise ValueError("scale must be a positive, finite number")
    if number.is_integer():
        return str(int(number))
    return repr(number)


def _archive_mtime(moment: datetime) -> int:
    """Return whole seconds since 1970 for the tar header, never negative.

    Platforms such as Windows refuse to convert dates before 1970 to a
    timestamp; those dates are stored as 0.
    """
    try:
        seconds = moment.timestamp()
    except (OSError, OverflowError, ValueError):
        return 0
    return max(0, int(seconds))


def _writer_name(meta: typing.Any) -> str:
    from .. import __version__

    name = str(meta.get("name") or "")
    if not name or name.startswith(_LEGACY_WRITER_NAME):
        return f"RsWaveform {__version__}"
    return name


class Save(SaveInterface):
    """Save class for iqtar."""

    def save(
        self,
        file: typing.Union[str, typing.IO, Path],
        datas: ParentStorage,
        scale: float = 1.0,
        *,
        legacy_block_layout: bool = False,
        gain: float | None = None,
    ) -> None:
        """Save iq samples to iqtar file.

        Args:
            file: Path or binary stream.
            datas: Storages to write; multichannel data are time-interleaved.
            scale: Full-scale voltage, written as the ``ScalingFactor`` in volts.
                The samples are written unchanged, and loading multiplies them by
                this factor. The default writes 1.
            legacy_block_layout: Store multichannel data channel after channel, as
                RsWaveform <= 0.5 did. Readers of the specification expect the
                time-interleaved default; use this only for 0.5.x tooling.
            gain: Ignored, because iq.tar stores no gain. A value other than 1.0
                emits a ``UserWarning``.

        Raises:
            ValueError: If ``scale`` is not a positive, finite number.
        """
        warn_gain_ignored("iq.tar", gain)
        factor = _scaling_factor_text(scale)
        self._write(file, datas, legacy_block_layout, factor)

    @staticmethod
    def _write_date(file: typing.IO, data: ParentStorage, storage=None):
        date = storage.meta.get("date") if storage is not None else None
        if not isinstance(date, datetime):
            date = data.timestamp
        line = f"<DateTime>{date.isoformat()}</DateTime>\n"
        file.write(line.encode("utf-8"))

    @staticmethod
    def _write_comment(file: typing.IO, data: Storage):
        comment = _xml_text(data.meta.get("comment", META_DEFAULTS["comment"]))
        file.write(f"<Comment>{comment}</Comment>\n".encode("utf-8"))

    @staticmethod
    def _write_samples(file: typing.IO, data: Storage):
        line = f"<Samples>{len(data.data)}</Samples>\n"
        file.write(line.encode("utf-8"))

    @staticmethod
    def _write_clock(file: typing.IO, data: Storage):
        clock = require_clock(data.meta.get("clock"))
        line = f'<Clock unit="Hz">{clock}</Clock>\n'
        file.write(line.encode("utf-8"))

    @staticmethod
    def _write_center_frequency(file: typing.IO, data: Storage):
        if data.meta.get("center_frequency", 0) != 0:
            file.write(
                (
                    f"<UserData><RohdeSchwarz>"
                    f"<SpectrumAnalyzer>"
                    f'<CenterFrequency unit="Hz">'
                    f'{data.meta.get("center_frequency")}'
                    f"</CenterFrequency>"
                    f"</SpectrumAnalyzer>"
                    f"</RohdeSchwarz></UserData>\n"
                ).encode("utf-8")
            )

    @staticmethod
    def _write_number_of_channels(file: typing.IO, data: ParentStorage):
        line = f"<NumberOfChannels>{data.number_of_storages()}</NumberOfChannels>\n"
        file.write(line.encode("utf-8"))

    @staticmethod
    def _write_overhead(file: typing.IO, name: str = "RsWaveform"):
        file.write('<?xml version="1.0" encoding="UTF-8"?>\n'.encode("utf-8"))
        file.write(
            '<?xml-stylesheet type="text/xsl" '
            'href="open_IqTar_xml_file_in_web_browser.xslt"?>\n'.encode("utf-8")
        )
        file.write(
            "<RS_IQ_TAR_FileFormat "
            'fileFormatVersion="2" '
            "xsi:noNamespaceSchemaLocation="
            '"http://www.rohde-schwarz.com/file/RsIqTar.xsd" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            "\n".encode("utf-8")
        )
        file.write(f"<Name>{_xml_text(name)}</Name>\n".encode("utf-8"))

    @staticmethod
    def _write_datafilename(file: typing.IO, filenameiqw):
        line = "<DataFilename>" + _xml_text(filenameiqw) + "</DataFilename>\n"
        file.write(line.encode("utf-8"))

    @staticmethod
    def _write_scaling_factor(file: typing.IO, factor: str):
        file.write(f'<ScalingFactor unit="V">{factor}</ScalingFactor>\n'.encode())

    def _build_xml(
        self, data: ParentStorage, data_type: str, filename: str, factor: str
    ) -> bytes:
        first = data.storages[0]
        with io.BytesIO() as xml_file:
            self._write_overhead(xml_file, _writer_name(first.meta))
            self._write_comment(xml_file, first)
            self._write_date(xml_file, data, first)
            self._write_samples(xml_file, first)
            self._write_clock(xml_file, first)
            xml_file.write("<Format>complex</Format>\n".encode("utf-8"))
            xml_file.write(f"<DataType>{data_type}</DataType>\n".encode("utf-8"))
            self._write_scaling_factor(xml_file, factor)
            self._write_number_of_channels(xml_file, data)
            self._write_datafilename(xml_file, filename)
            self._write_center_frequency(xml_file, first)
            xml_file.write("</RS_IQ_TAR_FileFormat>\n".encode("utf-8"))
            return xml_file.getvalue()

    @staticmethod
    def _encode_channels(
        data: ParentStorage, wire: str, legacy_block_layout: bool
    ) -> bytes:
        """Encode the channels time-interleaved, or block by block if legacy."""
        channels = [np.asarray(s.data) for s in data.storages]
        length = len(channels[0])
        if any(len(channel) != length for channel in channels):
            raise ValueError("all channels must have the same number of samples")
        if legacy_block_layout:
            ordered = np.concatenate(channels)
        elif len(channels) > 1:
            ordered = np.stack(channels, axis=1)
        else:
            ordered = channels[0]
        return encode_float_iq(ordered.reshape(-1), wire).tobytes()

    def _write(
        self,
        file: typing.Union[str, typing.IO, Path],
        data: ParentStorage,
        legacy_block_layout: bool,
        factor: str,
    ):
        data_type = str(data.storages[0].meta.get("datatype") or "float32").lower()
        if data_type not in _FLOAT_TYPES:
            data_type = "float32"
        channels = data.number_of_storages()
        if isinstance(file, (str, Path)):
            stem = re.sub(r"\.iq\.tar$", "", Path(file).name, flags=re.IGNORECASE)
        else:
            stem = "data"
        binary_name = f"{stem}.complex.{channels}ch.{data_type}"
        xml_name = f"{stem}.xml"
        binary = self._encode_channels(
            data, _FLOAT_TYPES[data_type], legacy_block_layout
        )
        xml = self._build_xml(data, data_type, binary_name, factor)
        warn_default_clock([data.storages[0].meta.get("clock")])
        date = data.storages[0].meta.get("date")
        mtime = _archive_mtime(date if isinstance(date, datetime) else data.timestamp)
        with write_file_handle_tar(file) as tar:
            for name, payload in ((binary_name, binary), (xml_name, xml)):
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                info.mtime = mtime
                tar.addfile(info, io.BytesIO(payload))
