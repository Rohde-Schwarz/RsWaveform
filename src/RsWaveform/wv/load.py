"""Load implementation for generic waveform."""

from __future__ import annotations

import logging
import math
import re
import typing
import warnings
from datetime import datetime

import numpy as np

from ..codecs import get_codec
from ..errors import EncryptionNotSupportedError, WvParseError
from ..formats.int16_iq import decode_int16_iq
from ..load_interface import LoadInterface
from ..meta import Meta
from ..parent_storage import ParentStorage
from ..storage import Storage
from ..utility.file_handling import open_buffer, read_file_handle
from ._container import Tag, Truncated, iter_tags
from ._validate import report
from .utility.array_to_bytes import unpack_bytes_to_bool_array

if typing.TYPE_CHECKING:
    from pathlib import Path


LOGGER = logging.getLogger(__name__)

_WAVEFORM_TAGS = ("WAVEFORM", "WWAVEFORM")
_BINARY_NAMES = {"CONTROL LIST WIDTH4", "EMPTYTAG", *_WAVEFORM_TAGS}
_MANDATORY = ("TYPE", "CLOCK", "LEVEL OFFS", "SAMPLES")
_HEADER_CHUNK = 65536
_MAX_SEGMENTS = 1 << 20  # sane upper bound for MWV_SEGMENT_COUNT


def _key(name: str) -> str:
    return name.lower().replace(" ", "_").replace(".", "")


def _decode_text(value: bytes) -> str:
    try:
        return value.decode("utf-8")
    except UnicodeDecodeError:
        return value.decode("latin-1")


def _to_int(value: typing.Union[str, bytes], name: str = "tag") -> int:
    text = value.decode(errors="replace") if isinstance(value, bytes) else value
    try:
        return int(text)
    except ValueError:
        pass
    try:
        number = float(text)
        if not math.isfinite(number):
            raise OverflowError(text)
        return int(number)
    except (ValueError, OverflowError) as exc:
        raise WvParseError(f"invalid value {text.strip()!r} for {name}") from exc


def _to_float(value: typing.Union[str, bytes], name: str) -> float:
    """Parse a numeric tag value; text that is not a number is a parse error."""
    text = value.decode(errors="replace") if isinstance(value, bytes) else value
    try:
        return float(text)
    except ValueError as exc:
        raise WvParseError(f"invalid value {text.strip()!r} for {name}") from exc


def _list_entry(text: str, index: int, name: str) -> str:
    """Return entry ``index`` of a comma separated tag value, or a parse error."""
    entries = text.split(",")
    if not 0 <= index < len(entries):
        raise WvParseError(
            f"{name} lists {len(entries)} values but entry {index} is needed"
        )
    return entries[index]


def _to_count(value: typing.Union[str, bytes], name: str) -> int:
    """Parse a count or length tag; negative values are a parse error."""
    number = _to_int(value, name)
    if number < 0:
        raise WvParseError(f"{name} must not be negative, got {number}")
    return number


class Load(LoadInterface):
    """Load class for generic waveform."""

    def load(
        self,
        file: typing.Union[str, typing.IO, Path],
        *,
        strict: bool = False,
        dtype: typing.Union[type, str, np.dtype] = np.complex64,
    ) -> ParentStorage:
        """Load waveform data from file.

        Args:
            file: Path or binary stream.
            strict: Raise ``WvParseError`` on spec deviations instead of warning.
            dtype: ``complex64`` (default) or ``complex128``.
        """
        with open_buffer(file) as content:
            size = len(content)
            tag_list = self._parse(content, strict)
            tags = self._tags_from(tag_list, content)
            samples_tag = tags.get("samples")
            tags.update(self._waveform_from(tag_list, content))
            samples = (
                _to_count(samples_tag, "SAMPLES") if samples_tag is not None else None
            )
            tags.update(self._control_list_from(tag_list, content, samples or 0))
        self._validate_header(tag_list, tags, strict)

        parent_storage = ParentStorage()
        if isinstance(file, str):
            parent_storage.filename = file
        mwv_segment_count = _to_count(
            tags.pop("mwv_segment_count", b"1"), "MWV_SEGMENT_COUNT"
        )
        if mwv_segment_count > 1:  # multi segment waveform
            if mwv_segment_count > min(size, _MAX_SEGMENTS):
                raise WvParseError(
                    f"MWV_SEGMENT_COUNT {mwv_segment_count} exceeds what the file "
                    "can hold"
                )
            if "mwv_segment_length" not in tags:
                raise WvParseError("multi segment waveform without MWV_SEGMENT_LENGTH")
            value = tags.pop("mwv_segment_length").decode()
            segment_lengths = [
                _to_count(length, "MWV_SEGMENT_LENGTH") for length in value.split(",")
            ]
            if len(segment_lengths) != mwv_segment_count:
                report(
                    f"MWV_SEGMENT_LENGTH lists {len(segment_lengths)} segments, "
                    f"MWV_SEGMENT_COUNT is {mwv_segment_count}",
                    strict,
                )
                segment_lengths = (segment_lengths + [0] * mwv_segment_count)[
                    :mwv_segment_count
                ]
        else:
            segment_lengths = [samples or 0]

        iq_data = self._decode_waveform(tags, dtype)
        if samples is None:
            samples = len(iq_data)
            segment_lengths = [samples] if mwv_segment_count == 1 else segment_lengths
        bounds = np.concatenate(([0], np.cumsum(segment_lengths)))
        storages = [Storage() for _ in range(mwv_segment_count)]
        for index, storage in enumerate(storages):
            storage.data = iq_data[bounds[index] : bounds[index + 1]]
            meta = self._extract_meta(tags, index)
            meta = self._handle_mwv_meta_data(meta, index)
            storage.meta = Meta(**meta)
        if samples != len(iq_data):
            LOGGER.warning(
                (
                    "Sanity problem. Sample count from tag '%s' and actual sample "
                    "count from bytes '%s' does not match."
                ),
                samples,
                len(iq_data),
            )
            report(
                f"SAMPLES tag ({samples}) differs from the payload ({len(iq_data)})",
                strict,
            )
        parent_storage.storages = storages
        return parent_storage

    def _decode_waveform(self, tags: dict, dtype: typing.Any) -> np.ndarray:
        """Run the payload codec (encrypted tags) and the sample decoder."""
        extract = type(self)._extract_iq
        if tags.get("encryption_flag"):
            if extract is Load._extract_iq:
                tags["waveform"] = _decode_encrypted(tags)
            else:
                LOGGER.warning(
                    "%s overrides _extract_iq, so the encrypted WWAVEFORM payload "
                    "is not decrypted",
                    type(self).__name__,
                )
        if np.dtype(dtype) == np.dtype(np.complex64):
            return self._extract_iq(tags)
        return self._extract_iq(tags, dtype=dtype)  # type: ignore[call-arg]

    @staticmethod
    def _parse(content: typing.Any, strict: bool) -> typing.List[Tag]:
        unparsed: typing.List[int] = []
        try:
            tag_list = list(iter_tags(content, unparsed=unparsed))
        except Truncated as exc:
            raise WvParseError(str(exc)) from exc
        if unparsed:
            report(f"unexpected bytes between tags at offset {unparsed[0]}", strict, 4)
        if not any(tag.name in _WAVEFORM_TAGS for tag in tag_list):
            raise WvParseError("Waveform does not contain waveform tag.")
        return tag_list

    @staticmethod
    def _validate_header(tag_list: typing.List[Tag], tags: dict, strict: bool) -> None:
        names = [tag.name for tag in tag_list]
        if names and names[0] != "TYPE":
            report("the TYPE tag must be the first tag of a wv file", strict, 4)
        for mandatory in _MANDATORY:
            if mandatory == "LEVEL OFFS" and "MWV_SEGMENT_LEVEL_OFFS" in names:
                continue  # multi segment files carry one pair per segment
            if mandatory not in names:
                report(f"mandatory tag {mandatory} is missing", strict, 4)

    @classmethod
    def _read_header(
        cls, fp: typing.IO
    ) -> typing.Tuple[typing.List[Tag], int, int, int, bytes]:
        """Read tags up to the waveform payload.

        Returns the tags, the absolute payload start, the payload length and the
        number of bytes consumed from ``fp``.
        """
        buffer = b""
        chunk = _HEADER_CHUNK
        while True:
            more = _read_exact(fp, chunk)
            buffer += more
            try:
                tag_list = list(iter_tags(buffer, stop_at_waveform=True))
            except Truncated as exc:
                if not more:
                    raise WvParseError(str(exc)) from exc
                chunk *= 2
                continue
            if tag_list and tag_list[-1].binary and tag_list[-1].name in _WAVEFORM_TAGS:
                last = tag_list[-1]
                return tag_list, last.start, last.end - last.start, len(buffer), buffer
            if not more:
                raise WvParseError("Waveform does not contain waveform tag.")
            chunk *= 2

    def load_in_chunks(
        self,
        file: typing.Union[str, typing.IO, Path],
        samples: int,
        offset: int,
        *,
        strict: bool = False,
    ) -> ParentStorage:
        """Load chunk waveform data from file.

        ``samples`` and ``offset`` larger than the file are clamped to its end.
        The header tags read before the waveform are checked as in ``load``.

        Args:
            file: Path or binary stream.
            samples: Number of samples to read.
            offset: Index of the first sample to read.
            strict: Raise ``WvParseError`` on spec deviations instead of warning.
        """
        if samples < 0 or offset < 0:
            raise ValueError("samples and offset must not be negative")
        with read_file_handle(file) as fp:
            tag_list, payload_start, payload_len, consumed, header = self._read_header(
                fp
            )
            if tag_list[-1].name == "WWAVEFORM":
                raise EncryptionNotSupportedError(
                    "chunked loading is not supported for encrypted data"
                )
            total = payload_len // 4
            samples = min(samples, total)
            offset = max(0, min(offset, total - samples))
            wanted = payload_start + offset * 4
            if wanted >= consumed:
                skip = wanted - consumed
                if skip:
                    if _seekable(fp):
                        fp.seek(skip, 1)
                    else:
                        _discard(fp, skip)
                raw = _read_exact(fp, samples * 4)
            else:  # requested window starts inside the already read header block
                raw = header[wanted : wanted + samples * 4]
                if len(raw) < samples * 4:
                    raw += _read_exact(fp, samples * 4 - len(raw))
        tags = self._tags_from(tag_list, header)
        self._validate_header(tag_list, tags, strict)
        mwv_segment_count = _to_count(
            tags.pop("mwv_segment_count", b"1"), "MWV_SEGMENT_COUNT"
        )
        if mwv_segment_count > 1:  # multi segment waveform
            raise ValueError("feature only supported for non multi segment wv")
        parent_storage = ParentStorage()
        if isinstance(file, str):
            parent_storage.filename = file
        iq_data = self._decode_chunk(raw, tags, samples)
        if len(iq_data) != samples:
            raise ValueError(
                "Sanity problem. Sample setting and actual sample count does not match."
            )
        storage = Storage()
        storage.data = iq_data
        meta = self._handle_mwv_meta_data(self._extract_meta(tags, 0), 0)
        storage.meta = Meta(**meta)
        parent_storage.storages = [storage]
        return parent_storage

    def _decode_chunk(self, raw: bytes, tags: dict, samples: int) -> np.ndarray:
        """Decode a payload window, honoring overridden 0.5.x hooks.

        A subclass that overrides ``_extract_iq_chunks`` receives the window as
        ``tags["waveform"]`` with ``samples_offset`` 0; one that only overrides
        ``_extract_iq`` is called like in ``load``.
        """
        hook_tags = {**tags, "waveform": raw}
        cls = type(self)
        if cls._extract_iq_chunks is not Load._extract_iq_chunks:
            return self._extract_iq_chunks(hook_tags, samples, 0)
        if cls._extract_iq is not Load._extract_iq:
            return self._extract_iq(hook_tags)
        return decode_int16_iq(raw)

    def load_meta(self, file: typing.Union[str, typing.IO, Path]) -> ParentStorage:
        """Load meta information only from wv file."""
        with read_file_handle(file) as fp:
            tag_list, _, _, _, header = self._read_header(fp)
        tags = self._tags_from(tag_list, header)
        tags.update(self._control_list_from(tag_list, header, tags.get("samples")))
        meta = self._extract_meta(tags)
        parent_storage = ParentStorage()
        parent_storage.storages[0].meta = Meta(**meta)
        parent_storage.storages[0].data = np.array([])
        return parent_storage

    # -- legacy template hooks (kept for subclasses such as rsg-waveform) ---------

    @staticmethod
    def _extract_iq(tags: dict, dtype: typing.Any = np.complex64) -> np.ndarray:
        iq_bytes = tags.pop("waveform")  # empty for a waveform without samples
        return decode_int16_iq(iq_bytes, dtype)

    @staticmethod
    def _extract_iq_chunks(
        tags: dict, nr_samples: int, samples_offset: int
    ) -> np.ndarray:
        _deprecated("_extract_iq_chunks")
        iq_bytes = tags.pop("waveform")
        total = len(iq_bytes) // 4
        count = min(nr_samples, total)
        start = max(0, min(samples_offset, total - count))
        return decode_int16_iq(iq_bytes[start * 4 : (start + count) * 4])

    @staticmethod
    def _fix_to_double(values: np.ndarray, to_float_type: np.dtype) -> np.ndarray:
        _deprecated("_fix_to_double")
        maximum = np.iinfo(values.dtype).max
        return to_float_type.type(values) / to_float_type.type(maximum)

    @staticmethod
    def _extract_pairs(
        buf: bytes, start: int = 0, offset: int = 0, length: int = 0
    ) -> bytes:
        """Extract the I (start=0) or Q (start=1) int16 values as bytes."""
        _deprecated("_extract_pairs")
        values = np.frombuffer(buf, dtype="<i2")
        pairs: np.ndarray = values[: len(values) // 2 * 2].reshape(-1, 2)
        if length and length <= len(pairs):
            first = min(offset, len(pairs) - length)
            pairs = pairs[first : first + length]
        return pairs[:, start].tobytes()

    # -- removed 0.5.x helpers, kept as deprecated shims ---------------------------

    @staticmethod
    def _read_chunks(stream: typing.IO, separators: list) -> typing.Tuple[bytes, bytes]:
        """Split the stream at the first separator (0.5.x helper)."""
        _deprecated("_read_chunks")
        regex = ("(" + "|".join(separators) + ")").encode("utf-8")
        buffer = b""
        while True:
            chunk = stream.read(4096)
            if not chunk:
                return buffer, b""
            buffer += chunk
            parts = re.split(regex, buffer, maxsplit=1)
            if len(parts) == 3:
                return parts[0], parts[1] + parts[2]

    @staticmethod
    def _create_regex_pattern() -> bytes:
        """Return the regular expression of the 0.5.x tag tokenizer."""
        _deprecated("_create_regex_pattern")
        tok_regex = "|".join(
            rf"(?P<{pair[0].lower().replace(' ', '_').replace('.', '')}"
            rf"{'_%s' % pair[1].replace(' ', '') if pair[1] != '' else ''}>"
            rf"(?<={{{pair[0]}{pair[1]}:)\s{{0,1}}({pair[2]})(?=}}))"
            for pair in Load._get_regex_tokens()
        )
        return tok_regex.encode("utf-8")

    @staticmethod
    def _get_regex_mwv_comment_tokens(mwv_segment_count: int) -> list:
        """Return the MWV segment comment tokens (0.5.x helper)."""
        _deprecated("_get_regex_mwv_comment_tokens")
        return [
            (f"MWV_SEGMENT{idx}_COMMENT", r"[\w \.]+")
            for idx in range(mwv_segment_count)
        ]

    @staticmethod
    def _create_regex_mwv_comment_pattern(mwv_segment_count: int) -> bytes:
        """Return the regular expression for MWV segment comments (0.5.x helper)."""
        _deprecated("_create_regex_mwv_comment_pattern")
        tokens = [
            (f"MWV_SEGMENT{idx}_COMMENT", r"[\w \.]+")
            for idx in range(mwv_segment_count)
        ]
        tok_regex = "|".join(
            rf"(?P<{pair[0].lower().replace(' ', '_').replace('.', '')}>"
            rf"(?<={{{pair[0]}:)\s{{0,1}}({pair[1]})(?=}}))"
            for pair in tokens
        )
        return tok_regex.encode("utf-8")

    @staticmethod
    def _extract_mwv_comments(
        mwv_segment_count: int, tags: dict, content: bytes
    ) -> dict:
        """Add the MWV segment comments found in ``content`` to ``tags``."""
        _deprecated("_extract_mwv_comments")
        pattern = re.compile(
            "|".join(
                rf"(?P<mwv_segment{idx}_comment>"
                rf"(?<={{MWV_SEGMENT{idx}_COMMENT:)\s{{0,1}}([\w \.]+)(?=}}))"
                for idx in range(mwv_segment_count)
            ).encode("utf-8")
        )
        if not mwv_segment_count:
            return tags
        for meta_part in re.finditer(rb"^(.*?)\{W{0,1}WAV", content, re.DOTALL):
            for match in pattern.finditer(meta_part.group()):
                if match.lastgroup:
                    tags[match.lastgroup] = match.group()
        return tags

    @staticmethod
    def _tags_from(tag_list: typing.List[Tag], content: typing.Any) -> dict:
        """Build the legacy tag dictionary (lower-case keys, raw bytes values)."""
        known = {pair[0] + pair[1] for pair in Load._get_regex_tokens()}
        extracted: typing.Dict[str, typing.Any] = {}
        unknown: typing.List[typing.Tuple[str, bytes]] = []
        for tag in tag_list:
            if tag.binary:
                if tag.name not in _BINARY_NAMES:
                    unknown.append((tag.name, bytes(content[tag.start : tag.end])))
                continue
            value = typing.cast(bytes, tag.value)
            if tag.name in known:
                extracted[_key(tag.name)] = value
            elif re.fullmatch(r"MWV_SEGMENT\d+_COMMENT", tag.name):
                extracted[_key(tag.name)] = value
            elif tag.name in ("MWV_SEGMENT_CLOCK_MODE", "MWV_SEGMENT_LEVEL_MODE"):
                if value.strip().upper() != b"UNCHANGED":  # default stays implicit
                    extracted[_key(tag.name)] = value
            elif not tag.name.startswith("MWV_SEGMENT"):
                unknown.append((tag.name, value))
        if unknown:
            extracted["unknown_tags"] = unknown
        return extracted

    @staticmethod
    def _control_list_from(
        tag_list: typing.List[Tag], content: bytes, samples: typing.Any
    ) -> dict:
        for tag in tag_list:
            if tag.binary and tag.name == "CONTROL LIST WIDTH4" and samples is not None:
                raw = bytes(content[tag.start : tag.end])
                if not raw:
                    return {}
                return {
                    "control_list": unpack_bytes_to_bool_array(raw, _to_int(samples))
                }
        return {}

    @staticmethod
    def _waveform_from(tag_list: typing.List[Tag], content: typing.Any) -> dict:
        """Return the payload bytes and encryption flag of the waveform tag."""
        for tag in tag_list:
            if tag.name in _WAVEFORM_TAGS:
                return {
                    "waveform": bytes(content[tag.start : tag.end]),
                    "encryption_flag": Load._is_waveform_encrypted(tag.name.encode()),
                }
        raise WvParseError("Waveform does not contain waveform tag.")

    @staticmethod
    def _split_data_via_tags_meta(content: bytes) -> dict:
        return Load._tags_from(list(iter_tags(content)), content)

    @staticmethod
    def _split_data_via_tags_waveform(
        content: bytes, partial_read: bool = False
    ) -> dict:
        waveform, encryption_flag = Load._extract_waveform(content, partial_read)
        return {"waveform": waveform, "encryption_flag": encryption_flag}

    @staticmethod
    def _split_data_via_tags_control_list_width4(
        content: bytes, samples: int, partial_read: bool = False
    ) -> dict:
        control_list = Load._extract_binary_tags(
            content, "CONTROL LIST WIDTH4", partial_read
        )
        if control_list:
            return {"control_list": unpack_bytes_to_bool_array(control_list, samples)}
        return {}

    @staticmethod
    def _extract_waveform(
        content: bytes, partial_read: bool = False
    ) -> typing.Tuple[bytes, bool]:
        for tag in iter_tags(content, stop_at_waveform=partial_read):
            if tag.name in _WAVEFORM_TAGS:
                encrypted = Load._is_waveform_encrypted(tag.name.encode())
                return bytes(content[tag.start : tag.end]), encrypted
        raise WvParseError("Waveform does not contain waveform tag.")

    @staticmethod
    def _extract_binary_tags(
        content: bytes, tag: str, partial_read: bool = False
    ) -> typing.Optional[bytes]:
        for found in iter_tags(content, stop_at_waveform=partial_read):
            if found.binary and found.name == tag.upper():
                return bytes(content[found.start : found.end])
            if partial_read and found.name in _WAVEFORM_TAGS:
                break
        return None

    @staticmethod
    def _is_waveform_encrypted(waveform_tag: bytes) -> bool:
        encrypted = re.findall(rb"(\w{0,1})WAVEFORM", waveform_tag, re.IGNORECASE)
        if encrypted[0] == b"":
            return False
        if encrypted[0] != b"W":
            raise ValueError(
                f"Not supported waveform tag format {waveform_tag.decode()}"
            )
        return True

    @staticmethod
    def _extract_meta(tags: dict, index: int = 0) -> dict:
        meta: typing.Dict[str, typing.Any] = {}
        marker = {}
        for key, value in tags.items():
            if key in ("unknown_tags",):
                meta[key] = value
                continue
            if isinstance(value, bytes):
                value = _decode_text(value)
            if key == "type":
                value = tuple(x.strip() for x in value.split(","))[0]
            elif key == "level_offs":
                parts = value.split(",")
                if len(parts) != 2:
                    raise WvParseError(f"{key} needs two values, got {len(parts)}")
                value = None
                rms, peak = (_to_float(part, key) for part in parts)
                meta.update(rms=rms, peak=peak)
            elif key in ["vector_max", "clock"]:
                value = _to_float(value, key)
            elif key == "date":
                value = datetime.strptime(value.strip(), "%Y-%m-%d;%H:%M:%S")
            elif key == "control_length":
                value = _to_int(value)
            elif re.match(r"marker_list_\d+", key):
                marker_list = []
                for sub in value.split(";"):
                    marker_list.append([int(x) for x in sub.split(":")])
                if marker_list:
                    marker.update({key: marker_list})
                continue
            elif key == "samples":
                value = _to_int(value)
            elif key == "reflevel":
                value = _to_float(value, key)
            elif key == "mwv_segment_level_offs":
                offset_text = _list_entry(value, index * 2, key)
                peak_text = _list_entry(value, index * 2 + 1, key)
                value = (_to_float(offset_text, key), _to_float(peak_text, key))
            elif key == "mwv_segment_clock":
                value = _to_float(_list_entry(value, index, key), key)
            elif key == "mwv_segment_length":
                value = _to_float(_list_entry(value, index, key), key)
            elif (
                re.search(r"mwv_segment\d{1,}_comment", key)
                and key != f"mwv_segment{index}_comment"
            ):
                continue
            if value is None:
                continue
            meta.update({key: value})
        meta.update(marker=marker)
        return meta

    @staticmethod
    def _handle_mwv_meta_data(meta: dict, index: int = 0) -> dict:
        if "mwv_segment_clock" in meta:
            meta["clock"] = meta.pop("mwv_segment_clock")
        if "mwv_segment_level_offs" in meta:
            offset, peak = meta.pop("mwv_segment_level_offs")
            meta.update(rms=float(offset), peak=float(peak))
        if "mwv_segment_length" in meta:
            meta["samples"] = meta.pop("mwv_segment_length")
        if f"mwv_segment{index}_comment" in meta:
            meta["comment"] = meta.pop(f"mwv_segment{index}_comment")
        return meta

    @staticmethod
    def _get_regex_tokens() -> list:
        """Return the known text tags as ``(name, suffix, value pattern)``."""
        token_specification = [
            ("TYPE", r"", r"([\w-]+)(,[\s]*([\d]+))?"),  # Waveform type
            ("COPYRIGHT", r"", r"[\w \&]+"),  # Copyright of waveform
            ("COMMENT", r"", r"[\w \.]+"),  # Comment of waveform
            ("DATE", r"", r"[\d\-;\:]+"),  # Timestamp of waveform
            ("SAMPLES", r"", r"[\de\-\+]+"),  # Sample count
            ("CLOCK", r"", r"[\d\.e\-\+]+"),  # Waveform sampling frequency
            ("REFLEVEL", r"", r"[\d\.e\-\+]+"),  # Reference level for playback
            ("VECTOR MAX", r"", r"[\d\.\-e\+]+"),  # tbd
            ("LEVEL OFFS", r"", r"([\d\.\-e\+]+),([\d\.\-e\+]+)"),
            # Level offset to dBFS
            ("CONTROL LENGTH", r"", r"[\d\.e\-\+]+"),  # control length count
            ("MWV_SEGMENT_LENGTH", r"", r"[\d,]+"),  # multi segment length
            ("MWV_SEGMENT_COUNT", r"", r"[\de\.\+\-]+"),  # multi segment counter
            ("MWV_SEGMENT_CLOCK", r"", r"[\d\.e\-\+,]+"),
            # list of clocks in multi segment wv
            ("MWV_SEGMENT_LEVEL_OFFS", r"", r"[\d\.e\-\+,]+"),
            # list of level offsets in multi segment wv
        ]
        token_specification.extend(
            [("MARKER LIST", f" {idx}", r"[\d:;]+") for idx in range(1, 5)]
        )
        token_specification.extend(
            [("MARKER MODE", f" {idx}", r"[\w]+") for idx in range(1, 5)]
        )
        return token_specification


def _deprecated(name: str) -> None:
    warnings.warn(
        f"Load.{name} is deprecated and will be removed in 1.0",
        DeprecationWarning,
        stacklevel=3,
    )


def _decode_encrypted(tags: dict) -> bytes:
    """Decrypt the WWAVEFORM payload with its codec; failures are parse errors."""
    codec = get_codec("WWAVEFORM")
    try:
        return codec.decode(tags["waveform"], tags)
    except Exception as exc:  # noqa: BLE001 - codecs may raise any exception
        raise WvParseError(f"WWAVEFORM payload could not be decoded: {exc}") from exc


def _read_exact(fp: typing.IO, size: int) -> bytes:
    """Read ``size`` bytes, retrying short reads; stop early only at end of file."""
    parts: typing.List[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = fp.read(remaining)
        if not chunk:
            break
        parts.append(chunk)
        remaining -= len(chunk)
    return b"".join(parts)


def _discard(fp: typing.IO, size: int) -> None:
    """Skip ``size`` bytes of a non-seekable stream in bounded chunks."""
    remaining = size
    while remaining > 0:
        chunk = fp.read(min(remaining, _HEADER_CHUNK))
        if not chunk:
            break
        remaining -= len(chunk)


def _seekable(fp: typing.IO) -> bool:
    try:
        return bool(fp.seekable())
    except (AttributeError, ValueError):
        return False
