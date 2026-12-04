"""Load implementation for iqtar (iq-tar file format version 2).

Everything is read in memory: no file is ever extracted to disk.
"""

from __future__ import annotations

import math
import re
import tarfile
import typing
import warnings
import xml.etree.ElementTree as ET
from datetime import datetime
from xml.parsers import expat

import numpy as np

from ..errors import IqTarParseError, IqTarSpecWarning
from ..legacy.load_interface import LoadInterface
from ..legacy.meta import Meta
from ..legacy.parent_storage import ParentStorage
from ..legacy.storage import Storage
from ..utility.file_handling import read_file_handle_tar
from ..utility.meta_utils import map_meta_information_name

try:  # optional hardening: pip install RsWaveform[iqtar-secure]
    from defusedxml import ElementTree as _DEFUSED_ET
except ImportError:  # pragma: no cover - depends on the environment
    _DEFUSED_ET = None

if typing.TYPE_CHECKING:
    from pathlib import Path

_ELEMENT_ORDER = (
    "Name",
    "Comment",
    "DateTime",
    "Samples",
    "Clock",
    "Format",
    "DataType",
    "ScalingFactor",
    "NumberOfChannels",
    "DataFilename",
    "UserData",
    "PreviewData",
)
_MANDATORY = ("Samples", "Clock", "Format", "DataType", "DataFilename")
_WIRE_TYPES = {
    "int8": ("<i1", 8),
    "int16": ("<i2", 16),
    "int32": ("<i4", 32),
    "float32": ("<f4", 0),
    "float64": ("<f8", 0),
}
_LEGACY_WRITER_NAME = "Python iq.tar Writer"
_MAX_MEMBERS = 4096
_MAX_XML_BYTES = 1 << 20


def _report(message: str, strict: bool) -> None:
    if strict:
        raise IqTarParseError(message)
    warnings.warn(message, IqTarSpecWarning, stacklevel=4)


def _reject_declarations(content: bytes) -> None:
    """Raise if the XML declares a DOCTYPE or an entity, in any encoding.

    expat decodes the document (UTF-8, UTF-16 with or without BOM, declared
    encodings) before it reports declarations, so a byte search is not needed.
    The check stops at the first declaration, before any entity is expanded.
    """

    def forbidden(*_args: typing.Any) -> None:
        raise IqTarParseError("DOCTYPE and ENTITY declarations are not allowed")

    parser = expat.ParserCreate()
    parser.StartDoctypeDeclHandler = forbidden
    parser.EntityDeclHandler = forbidden
    try:
        parser.Parse(content, True)
    except expat.ExpatError as exc:
        raise IqTarParseError(f"the iq.tar XML is not well-formed: {exc}") from exc


class Load(LoadInterface):
    """Load class for iq.tar."""

    def load(
        self,
        file: str | typing.IO | Path,
        *,
        strict: bool = False,
        legacy_block_layout: bool = False,
        dtype: type | str | np.dtype = np.complex64,
    ) -> ParentStorage:
        """Load iq tar data from file.

        Args:
            file: Path or binary stream.
            strict: Raise ``IqTarParseError`` on spec deviations instead of warning.
            legacy_block_layout: Multichannel data are stored channel after channel
                (RsWaveform <= 0.5 wrote files like that). The specification
                interleaves the channels by time, which is the default.
            dtype: ``complex64`` (default) or ``complex128``.
        """
        parent_storage = self._read(file, strict, legacy_block_layout, dtype)
        if isinstance(file, str):
            parent_storage.filename = file
        return parent_storage

    def load_in_chunks(
        self,
        file: str | typing.IO | Path,
        samples: int,
        offset: int,
        *,
        strict: bool = False,
    ) -> ParentStorage:
        """Load chunk iq tar data from file.

        Args:
            file: Path or binary stream.
            samples: Number of samples to read.
            offset: Index of the first sample to read.
            strict: Raise ``IqTarParseError`` on spec deviations instead of warning.

        Raises:
            ValueError: If ``samples`` or ``offset`` is negative.
        """
        if samples < 0 or offset < 0:
            raise ValueError("samples and offset must not be negative")
        parent_storage = self._read_in_chunks(file, samples, offset, strict)
        if isinstance(file, str):
            parent_storage.filename = file
        return parent_storage

    def load_meta(self, file: str | typing.IO | Path) -> ParentStorage:
        """Load meta information only from iqtar file."""
        with read_file_handle_tar(file) as tar:
            xml_content = self._read_xml(tar)
        tags = self._split_data_via_tags(xml_content)
        meta = self._extract_meta(tags)
        parent_storage = ParentStorage()
        parent_storage.storages[0].data = np.array([])
        parent_storage.storages[0].meta = Meta(**meta)
        return parent_storage

    # -- XML -------------------------------------------------------------------

    @staticmethod
    def _allowed_tags() -> list:
        return [
            [["Clock"], "unit"],
            [["DataFilename"], None],
            [["Samples"], None],
            [["ScalingFactor"], "unit"],
            [["NumberOfChannels"], "unit"],
            [["DataType"], None],
            [["Format"], None],
            [["Name"], None],
            [["Comment"], None],
            [["DateTime"], None],
            [["UserData", "RohdeSchwarz", "SpectrumAnalyzer", "CenterFrequency"], None],
        ]

    @staticmethod
    def _parse_xml(content: bytes) -> ET.Element:
        _reject_declarations(content)
        try:
            if _DEFUSED_ET is not None:
                return _DEFUSED_ET.fromstring(content)
            # DOCTYPE/ENTITY are rejected above and Expat does not resolve external
            # entities; defusedxml (extra iqtar-secure) adds further checks.
            return ET.fromstring(content)  # nosec B314  # noqa: S314 - guarded above
        except (ET.ParseError, ValueError) as exc:
            raise IqTarParseError(f"the iq.tar XML is not well-formed: {exc}") from exc

    def _split_data_via_tags(self, content: bytes, strict: bool = False) -> dict:
        root = self._parse_xml(content)
        children = [child.tag for child in root]
        known = [name for name in children if name in _ELEMENT_ORDER]
        positions = [_ELEMENT_ORDER.index(name) for name in known]
        legacy_writer = (root.findtext("Name") or "").startswith(_LEGACY_WRITER_NAME)
        if positions != sorted(positions) and not legacy_writer:
            _report("iq.tar XML elements are not in the specified order", strict)
        for mandatory in _MANDATORY:
            if root.find(mandatory) is None:
                _report(f"iq.tar XML element {mandatory} is missing", strict)
        extracted: dict[str, typing.Any] = {}
        for tags, unit in self._allowed_tags():
            xml_tag = root.find("/".join(tags))
            if xml_tag is None:
                continue
            meta_key = map_meta_information_name(tags[-1].lower())
            if meta_key == "centerfrequency":
                meta_key = "center_frequency"
            extracted[meta_key] = [xml_tag.text, xml_tag.get(unit) if unit else None]
        return extracted

    @staticmethod
    def _parse_datetime(value: str) -> datetime | None:
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        # .NET writes 7 fractional digits; Python before 3.11 accepts 3 or 6 only
        text = re.sub(r"(\.\d{6})\d+", r"\1", text)
        text = re.sub(
            r"\.(\d{1,5})(?!\d)", lambda m: "." + m.group(1).ljust(6, "0"), text
        )
        try:
            return datetime.fromisoformat(text)
        except ValueError:
            return None

    @staticmethod
    def _finite_float(key: str, value: str) -> float:
        try:
            number = float(value)
        except ValueError as exc:
            raise IqTarParseError(f"iq.tar XML {key} is not a number") from exc
        if not math.isfinite(number):
            raise IqTarParseError(f"iq.tar XML {key} is not finite")
        return number

    @staticmethod
    def _integer(key: str, value: str, minimum: int) -> int:
        try:
            number = int(value)
        except ValueError as exc:
            raise IqTarParseError(f"iq.tar XML {key} is not an integer") from exc
        if number < minimum:
            raise IqTarParseError(f"iq.tar XML {key} must be at least {minimum}")
        return number

    @staticmethod
    def _extract_meta(tags: dict, strict: bool = False) -> dict:
        meta: dict[str, typing.Any] = {}
        for key, [value, unit] in tags.items():
            if isinstance(value, bytes):
                value = value.decode()
            if value is None:
                value = ""
            if key in ("clock", "scalingfactor", "center_frequency"):
                value = Load._finite_float(key, value)
                if key == "scalingfactor" and unit and unit != "V":
                    raise IqTarParseError("unsupported ScalingFactor unit!")
            elif key == "samples":
                value = Load._integer(key, value, minimum=0)
            elif key == "numberofchannels":
                value = Load._integer(key, value, minimum=1)
            elif key == "datafilename":
                value = str(value)
            elif key == "date":
                parsed = Load._parse_datetime(value)
                if parsed is None:
                    _report(f"unparseable DateTime {value!r}", strict)
                    continue
                value = parsed
            meta.update({key: value})
        return meta

    # -- tar members --------------------------------------------------------------

    @staticmethod
    def _members(tar) -> list:
        """List the archive members, refusing archives with too many of them."""
        members = []
        names: set[str] = set()
        try:
            for member in tar:
                members.append(member)
                if len(members) > _MAX_MEMBERS:
                    raise IqTarParseError(
                        f"the iq.tar archive has more than {_MAX_MEMBERS} members"
                    )
                if member.name in names:
                    raise IqTarParseError(
                        f"the iq.tar archive has more than one entry {member.name!r}"
                    )
                names.add(member.name)
        except tarfile.TarError as exc:
            raise IqTarParseError(f"the iq.tar archive is damaged: {exc}") from exc
        return members

    @staticmethod
    def _archive_size(tar) -> int | None:
        stream = tar.fileobj
        try:
            position = stream.tell()
            size = stream.seek(0, 2)
            stream.seek(position)
            return typing.cast(int, size)
        except (AttributeError, OSError, ValueError):
            return None

    @classmethod
    def _open_checked(cls, tar, member, limit: int | None = None):
        """Open a member after checking type, size limit and archive bounds.

        Sparse members would expand to their announced size in memory, and a
        header may announce more bytes than the archive holds.
        """
        name = member.name
        if member.issparse():
            raise IqTarParseError(f"iq.tar entry {name!r} is a sparse file")
        if not member.isreg():
            raise IqTarParseError(f"iq.tar entry {name!r} is not a regular file")
        if limit is not None and member.size > limit:
            raise IqTarParseError(f"iq.tar entry {name!r} is larger than {limit} bytes")
        archive_size = cls._archive_size(tar)
        if archive_size is not None and member.offset_data + member.size > archive_size:
            raise IqTarParseError(f"iq.tar entry {name!r} extends beyond the archive")
        handle = tar.extractfile(member)
        if handle is None:
            raise IqTarParseError(f"iq.tar entry {name!r} is not a regular file")
        return handle

    @classmethod
    def _read_xml(cls, tar) -> bytes:
        xml_members = [m for m in cls._members(tar) if m.name.lower().endswith(".xml")]
        if not xml_members:
            raise IqTarParseError("the iq.tar archive contains no XML file")
        if len(xml_members) > 1:
            raise IqTarParseError("the iq.tar archive contains more than one XML file")
        with cls._open_checked(tar, xml_members[0], _MAX_XML_BYTES) as handle:
            return handle.read()

    @classmethod
    def _open_member(cls, tar, filename: str):
        names = {m.name: m for m in cls._members(tar)}
        base = filename.replace("\\", "/").split("/")[-1]
        member = names.get(filename) or next(
            (m for name, m in names.items() if name.split("/")[-1] == base), None
        )
        if member is None:
            raise IqTarParseError(f"the iq.tar archive has no entry {filename!r}")
        return cls._open_checked(tar, member)

    # -- sample decoding ---------------------------------------------------------

    @staticmethod
    def _sample_layout(meta: dict) -> tuple[str, int, str]:
        """Return the wire dtype, the bit depth and the format of the samples."""
        data_type = str(meta.get("datatype", "float32")).strip().lower()
        fmt = str(meta.get("format", "complex")).strip().lower()
        if data_type not in _WIRE_TYPES:
            raise IqTarParseError(f"unsupported DataType {data_type!r}")
        if fmt not in ("complex", "real", "polar"):
            raise IqTarParseError(f"unsupported Format {fmt!r}")
        wire, bits = _WIRE_TYPES[data_type]
        return wire, bits, fmt

    @staticmethod
    def _decode(
        content: bytes,
        meta: dict,
        channels: int,
        dtype: typing.Any = np.complex64,
        legacy_block_layout: bool = False,
    ) -> list[np.ndarray]:
        wire, bits, fmt = Load._sample_layout(meta)
        raw = np.frombuffer(content, dtype=wire)
        per_sample = 1 if fmt == "real" else 2
        if raw.size % (per_sample * channels):
            raise IqTarParseError("the binary size does not match the channel layout")
        real_type = np.float32 if np.dtype(dtype) == np.complex64 else np.float64
        values: typing.Any = raw.astype(real_type)
        if bits:
            values /= real_type(2 ** (bits - 1))
        scaling = float(meta.get("scalingfactor", 1))
        # Polar samples carry the ScalingFactor in the magnitude column only.
        if fmt != "polar" and scaling != 1:
            values *= real_type(scaling)
        if legacy_block_layout:
            blocks = values.reshape(channels, -1, per_sample)
        else:
            blocks = values.reshape(-1, channels, per_sample).transpose(1, 0, 2)
        result = []
        for block in blocks:
            out = np.empty(block.shape[0], dtype=dtype)
            if fmt == "real":
                out.real, out.imag = block[:, 0], 0
            elif fmt == "polar":
                out[:] = block[:, 0] * real_type(scaling) * np.exp(1j * block[:, 1])
            else:
                view = out.view(real_type).reshape(-1, 2)
                view[...] = block
            result.append(out)
        return result

    def _read(
        self,
        file: str | typing.IO | Path,
        strict: bool = False,
        legacy_block_layout: bool = False,
        dtype: typing.Any = np.complex64,
    ) -> ParentStorage:
        with read_file_handle_tar(file) as tar:
            xml_content = self._read_xml(tar)
            tags = self._split_data_via_tags(xml_content, strict)
            meta = self._extract_meta(tags, strict)
            if meta.get("scalingfactor") == 0:
                _report("iq.tar ScalingFactor must not be zero", strict)
            binary_file_name = meta.pop("datafilename", None)
            if binary_file_name is None:
                raise IqTarParseError("the iq.tar XML has no DataFilename")
            with self._open_member(tar, binary_file_name) as handle:
                content = handle.read()
        channels = meta.pop("numberofchannels", 1)
        if (
            channels > 1
            and not legacy_block_layout
            and str(meta.get("name", "")).startswith(_LEGACY_WRITER_NAME)
        ):
            warnings.warn(
                "this multichannel file was written by RsWaveform <= 0.5 with "
                "channels stored one after another; pass legacy_block_layout=True "
                "to read it that way",
                IqTarSpecWarning,
                stacklevel=3,
            )
        channel_data = self._decode(content, meta, channels, dtype, legacy_block_layout)
        announced = meta.get("samples")
        if announced is not None and any(len(c) != announced for c in channel_data):
            _report(
                f"iq.tar XML Samples is {announced} but the binary holds "
                f"{len(channel_data[0])} samples per channel",
                strict,
            )
        parent_storage = ParentStorage()
        parent_storage.storages = []
        for samples in channel_data:
            storage = Storage()
            storage.data = samples
            storage.meta = Meta(**meta)
            parent_storage.storages.append(storage)
        return parent_storage

    def _read_in_chunks(
        self,
        file: str | typing.IO | Path,
        nr_samples: int,
        samples_offset: int,
        strict: bool = False,
    ) -> ParentStorage:
        with read_file_handle_tar(file) as tar:
            tags = self._split_data_via_tags(self._read_xml(tar), strict)
            meta = self._extract_meta(tags, strict)
            if meta.get("scalingfactor") == 0:
                _report("iq.tar ScalingFactor must not be zero", strict)
            if meta.pop("numberofchannels", 1) > 1:
                raise ValueError("Reading in chunks only supported for single channel!")
            binary_file_name = meta.pop("datafilename", None)
            if binary_file_name is None:
                raise IqTarParseError("the iq.tar XML has no DataFilename")
            wire, _bits, fmt = self._sample_layout(meta)
            sample_bytes = np.dtype(wire).itemsize * (1 if fmt == "real" else 2)
            with self._open_member(tar, binary_file_name) as handle:
                handle.seek(samples_offset * sample_bytes)
                content = handle.read(nr_samples * sample_bytes)
        samples = self._decode(content, meta, 1)[0]
        parent_storage = ParentStorage()
        storage = Storage()
        storage.data = samples
        storage.meta = Meta(**meta)
        parent_storage.storages = [storage]
        return parent_storage
