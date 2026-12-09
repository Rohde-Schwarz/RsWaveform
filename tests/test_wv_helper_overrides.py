"""Subclasses of ``wv.Load`` and ``wv.Save`` that override a protected helper.

Before the wv classes ran on the adapter, an override of any of their protected
helpers took effect, and a ``super()`` call into the base helper worked. These tests
use real subclasses (the base classes are never patched) to pin that for each group of
helpers: the parser helpers, the metadata helpers, the decode helpers, the writers of
the tags and the payload helpers.
"""

from __future__ import annotations

import inspect
import io
import logging
import typing
import warnings
from datetime import datetime

import numpy as np
import pytest

from RsWaveform import codecs, wv
from RsWaveform.errors import WvParseError, WvSpecWarning
from RsWaveform.legacy import ParentStorage, Storage

from ._wvhelp import make_wv_from_codes

CODES = np.arange(40, dtype="<i2").reshape(-1, 2) * 37
DATE = datetime(2020, 1, 2, 3, 4, 5)


def multi_segment_file() -> bytes:
    """Return a wv file with segments of 12 and 8 samples."""
    raw = np.ascontiguousarray(CODES, dtype="<i2").tobytes()
    header = (
        b"{TYPE: SMU-MWV}{COPYRIGHT: X}{DATE: 2020-01-02;03:04:05}{SAMPLES: 20}"
        b"{CLOCK: 2000000.0}{MWV_SEGMENT_COUNT: 2}{MWV_SEGMENT_LENGTH: 12,8}"
        b"{MWV_SEGMENT_CLOCK: 1000000.0,2000000.0}"
        b"{MWV_SEGMENT_LEVEL_OFFS: -1.0,-2.0,-3.0,-4.0}"
        b"{MWV_SEGMENT0_COMMENT: first}{MWV_SEGMENT1_COMMENT: second}"
    )
    return header + f"{{WAVEFORM-{len(raw) + 1}:#".encode() + raw + b"}"


def single_file() -> bytes:
    return make_wv_from_codes(CODES, 1e6)


def storage(data: np.ndarray, **meta: typing.Any) -> Storage:
    result = Storage()
    result.data = data
    result.meta.update(meta)
    return result


def single_parent() -> ParentStorage:
    parent = ParentStorage()
    parent.storages = [
        storage(np.linspace(-0.4, 0.4, 12).astype(np.complex64), clock=1e6, date=DATE)
    ]
    return parent


def multi_parent() -> ParentStorage:
    samples = np.linspace(-0.4, 0.4, 12).astype(np.complex64)
    parent = ParentStorage()
    parent.storages = [
        storage(samples[:7], clock=1e6, date=DATE, comment="a"),
        storage(samples[7:], clock=2e6, comment="b"),
    ]
    return parent


def spy_subclass(base: type, name: str, log: list[str]) -> type:
    """Return a subclass of ``base`` that logs each call of ``name`` and calls on."""
    original = inspect.getattr_static(base, name)
    if isinstance(original, (staticmethod, classmethod)):
        function = getattr(base, name)

        def static_spy(*args, **kwargs):
            log.append(name)
            return function(*args, **kwargs)

        return type(f"Spy{name}", (base,), {name: staticmethod(static_spy)})

    def method_spy(self, *args, **kwargs):
        log.append(name)
        return original(self, *args, **kwargs)

    return type(f"Spy{name}", (base,), {name: method_spy})


def calls_of(base: type, name: str, run: typing.Callable[[typing.Any], object]):
    """Return how often ``run(instance)`` calls the helper ``name`` of a subclass."""
    log: list[str] = []
    run(spy_subclass(base, name, log)())
    return log.count(name)


def load_whole(loader):
    return loader.load(io.BytesIO(single_file()))


def load_multi(loader):
    return loader.load(io.BytesIO(multi_segment_file()))


def load_window(loader):
    return loader.load_in_chunks(io.BytesIO(single_file()), 5, 3)


def load_meta(loader):
    return loader.load_meta(io.BytesIO(single_file()))


# What the old classes called through ``self``, for each way to load.
LOAD_HELPERS = {
    load_whole: [
        "_parse",
        "_tags_from",
        "_waveform_from",
        "_control_list_from",
        "_validate_header",
        "_decode_waveform",
        "_extract_iq",
        "_extract_meta",
        "_handle_mwv_meta_data",
    ],
    load_window: [
        "_read_header",
        "_tags_from",
        "_validate_header",
        "_decode_chunk",
        "_extract_iq",
        "_extract_meta",
        "_handle_mwv_meta_data",
    ],
    load_meta: [
        "_read_header",
        "_tags_from",
        "_control_list_from",
        "_extract_meta",
    ],
}
LOAD_CASES = [(run, name) for run, names in LOAD_HELPERS.items() for name in names]


@pytest.mark.parametrize(
    ("run", "name"), LOAD_CASES, ids=[f"{r.__name__}-{n}" for r, n in LOAD_CASES]
)
def test_load_calls_each_helper_through_the_loader(run, name):
    assert calls_of(wv.Load, name, run) >= 1


def test_load_calls_the_segment_helpers_once_per_segment():
    assert calls_of(wv.Load, "_extract_meta", load_multi) == 2
    assert calls_of(wv.Load, "_handle_mwv_meta_data", load_multi) == 2
    assert calls_of(wv.Load, "_decode_waveform", load_multi) == 1


def test_a_chunk_hook_is_called_for_a_window():
    with pytest.warns(
        DeprecationWarning, match="Load._extract_iq_chunks is deprecated"
    ):
        assert calls_of(wv.Load, "_extract_iq_chunks", load_window) == 1


class MetaCopyright(wv.Load):
    @staticmethod
    def _extract_meta(tags: dict, index: int = 0) -> dict:
        meta = wv.Load._extract_meta(tags, index)
        meta["copyright"] = f"segment {index}"
        return meta


def test_an_extract_meta_override_changes_the_loaded_meta():
    parent = load_multi(MetaCopyright())
    assert [s.meta["copyright"] for s in parent.storages] == ["segment 0", "segment 1"]
    assert load_whole(MetaCopyright()).storages[0].meta["copyright"] == "segment 0"
    assert load_meta(MetaCopyright()).storages[0].meta["copyright"] == "segment 0"
    assert load_window(MetaCopyright()).storages[0].meta["copyright"] == "segment 0"


class WithoutCopyright(wv.Load):
    @staticmethod
    def _tags_from(tag_list, content):
        tags = wv.Load._tags_from(tag_list, content)
        tags.pop("copyright", None)
        return tags


def test_a_tags_from_override_changes_the_loaded_meta():
    default = load_whole(wv.Load()).storages[0].meta["copyright"]
    assert default == "test"
    assert load_whole(WithoutCopyright()).storages[0].meta["copyright"] != default
    assert load_window(WithoutCopyright()).storages[0].meta["copyright"] != default
    assert load_meta(WithoutCopyright()).storages[0].meta["copyright"] != default


class FirstSegmentComment(wv.Load):
    @staticmethod
    def _handle_mwv_meta_data(meta: dict, index: int = 0) -> dict:
        meta = wv.Load._handle_mwv_meta_data(meta, index)
        meta["comment"] = "handled"
        return meta


def test_a_handle_mwv_meta_data_override_changes_the_loaded_meta():
    parent = load_multi(FirstSegmentComment())
    assert [s.meta["comment"] for s in parent.storages] == ["handled", "handled"]
    assert load_window(FirstSegmentComment()).storages[0].meta["comment"] == "handled"


class Strict(wv.Load):
    @staticmethod
    def _validate_header(tag_list, tags, strict):
        raise WvParseError("header refused")


class Silent(wv.Load):
    @staticmethod
    def _validate_header(tag_list, tags, strict):
        return None


def test_a_validate_header_override_decides_about_the_header():
    with pytest.raises(WvParseError, match="header refused"):
        load_whole(Strict())
    with pytest.raises(WvParseError, match="header refused"):
        load_window(Strict())
    no_clock = single_file().replace(b"{CLOCK: 1000000.0}", b"")
    with pytest.warns(WvSpecWarning, match="CLOCK"):
        wv.Load().load(io.BytesIO(no_clock))
    with warnings.catch_warnings():
        warnings.simplefilter("error", WvSpecWarning)
        Silent().load(io.BytesIO(no_clock))


class NoTags(wv.Load):
    @staticmethod
    def _parse(content, strict):
        raise WvParseError("parser replaced")


def test_a_parse_override_replaces_the_parser():
    with pytest.raises(WvParseError, match="parser replaced"):
        load_whole(NoTags())


class ShortHeader(wv.Load):
    @staticmethod
    def _read_header(fp):
        raise WvParseError("header reader replaced")


def test_a_read_header_override_replaces_the_header_reader():
    with pytest.raises(WvParseError, match="header reader replaced"):
        load_window(ShortHeader())
    with pytest.raises(WvParseError, match="header reader replaced"):
        load_meta(ShortHeader())


class CountingHeader(wv.Load):
    seen: typing.ClassVar[list[type]] = []

    @classmethod
    def _read_header(cls, fp):
        cls.seen.append(cls)
        return super()._read_header(fp)


def test_read_header_is_a_classmethod_that_a_subclass_can_extend():
    assert isinstance(inspect.getattr_static(wv.Load, "_read_header"), classmethod)
    assert wv.Load._read_header.__self__ is wv.Load
    CountingHeader.seen.clear()
    expected = load_window(wv.Load()).storages[0].data
    np.testing.assert_array_equal(
        load_window(CountingHeader()).storages[0].data, expected
    )
    assert CountingHeader.seen == [CountingHeader]
    load_meta(CountingHeader())
    assert CountingHeader.seen == [CountingHeader, CountingHeader]


class NoWaveform(wv.Load):
    @staticmethod
    def _waveform_from(tag_list, content):
        found = wv.Load._waveform_from(tag_list, content)
        found["waveform"] = bytes(found["waveform"])[:16]
        return found


def test_a_waveform_from_override_changes_the_payload():
    with pytest.warns(WvSpecWarning, match="SAMPLES tag"):
        parent = load_whole(NoWaveform())
    assert len(parent.storages[0].data) == 4


class Controls(wv.Load):
    seen: typing.ClassVar[list] = []

    @staticmethod
    def _control_list_from(tag_list, content, samples):
        Controls.seen.append(samples)
        return {"control_list": np.ones((2, 4), dtype=bool)}


def test_a_control_list_from_override_adds_the_control_list():
    Controls.seen.clear()
    assert load_whole(Controls()).storages[0].meta["control_list"].shape == (2, 4)
    assert Controls.seen == [20]


class ShortDecode(wv.Load):
    def _decode_waveform(self, tags, dtype):
        return super()._decode_waveform(tags, dtype)[:5]


class PassChunk(wv.Load):
    def _decode_chunk(self, raw, tags, samples):
        return super()._decode_chunk(raw, tags, samples)


class ShortChunk(wv.Load):
    def _decode_chunk(self, raw, tags, samples):
        return super()._decode_chunk(raw, tags, samples)[:3]


def test_decode_waveform_accepts_a_super_call():
    with pytest.warns(WvSpecWarning, match="SAMPLES tag"):
        parent = load_whole(ShortDecode())
    assert len(parent.storages[0].data) == 5


def test_decode_chunk_accepts_a_super_call():
    expected = load_window(wv.Load()).storages[0].data
    np.testing.assert_array_equal(load_window(PassChunk()).storages[0].data, expected)
    with pytest.raises(ValueError, match="Sanity problem"):
        load_window(ShortChunk())


# -- debug log of an overridden _extract_iq --------------------------------------


class Reverse:
    tags = ("WWAVEFORM",)
    api_version = 1

    def decode(self, payload, tags):
        return bytes(payload)

    def encode(self, payload, meta):
        return bytes(payload)


@pytest.fixture
def passthrough_codec():
    codecs.register_codec(Reverse())
    yield
    codecs.unregister_codec("WWAVEFORM")


def encrypted_file() -> bytes:
    return single_file().replace(b"{WAVEFORM-", b"{WWAVEFORM-")


class Hooked(wv.Load):
    @staticmethod
    def _extract_iq(tags, dtype=np.complex64):
        return wv.Load._extract_iq(tags, dtype)


class Inheriting(Hooked):
    pass


def test_the_debug_log_names_the_class_of_the_loader(passthrough_codec, caplog):
    with caplog.at_level(logging.DEBUG, logger="RsWaveform.wv.load"):
        Inheriting().load(io.BytesIO(encrypted_file()))
    (record,) = [r for r in caplog.records if r.levelno == logging.DEBUG]
    assert record.name == "RsWaveform.wv.load"
    assert record.getMessage() == (
        "Inheriting: _extract_iq is overridden; the override must decrypt the "
        "encrypted WWAVEFORM payload"
    )


def test_the_debug_log_names_a_class_defined_in_a_function(passthrough_codec, caplog):
    class Local(wv.Load):
        @staticmethod
        def _extract_iq(tags, dtype=np.complex64):
            return wv.Load._extract_iq(tags, dtype)

    with caplog.at_level(logging.DEBUG, logger="RsWaveform.wv.load"):
        Local().load(io.BytesIO(encrypted_file()))
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert messages[0].startswith("Local: _extract_iq is overridden")


def test_a_stock_loader_logs_nothing_for_an_encrypted_payload(
    passthrough_codec, caplog
):
    with caplog.at_level(logging.DEBUG, logger="RsWaveform.wv.load"):
        wv.Load().load(io.BytesIO(encrypted_file()))
    assert not [r for r in caplog.records if r.levelno == logging.DEBUG]


# -- the writers ------------------------------------------------------------------


def save_single(saver) -> bytes:
    buffer = io.BytesIO()
    saver.save(buffer, single_parent())
    return buffer.getvalue()


def save_multi(saver) -> bytes:
    buffer = io.BytesIO()
    saver.save(buffer, multi_parent())
    return buffer.getvalue()


SAVE_HELPERS = {
    save_single: [
        "_write",
        "_prepare",
        "_prepare_data",
        "_write_common_header",
        "_write_control_list",
        "_write_marker",
        "_write_empty_tag",
        "_write_waveform",
    ],
    save_multi: [
        "_write_mwv",
        "_prepare",
        "_prepare_data",
        "_write_type",
        "_write_copyright",
        "_write_date",
        "_write_samples",
        "_write_reflevel",
        "_write_mwv_segment_count",
        "_write_mwv_segment_length",
        "_write_mwv_segment_start",
        "_write_mwv_clock_mode",
        "_write_mwv_level_mode",
        "_write_mwv_clock",
        "_write_mwv_segment_level_offs",
        "_write_mwv_segment_comment",
        "_write_mwv_segment_files",
        "_write_empty_tag",
        "_write_waveform",
    ],
}
SAVE_CASES = [(run, name) for run, names in SAVE_HELPERS.items() for name in names]


@pytest.mark.parametrize(
    ("run", "name"), SAVE_CASES, ids=[f"{r.__name__}-{n}" for r, n in SAVE_CASES]
)
def test_save_calls_each_helper_through_the_saver(run, name):
    assert calls_of(wv.Save, name, run) == 1


@pytest.mark.parametrize("name", ["_write", "_write_mwv"])
def test_save_dispatches_to_the_writer_of_the_file_type(name):
    assert calls_of(wv.Save, name, save_single) == (name == "_write")
    assert calls_of(wv.Save, name, save_multi) == (name == "_write_mwv")


class CustomWrite(wv.Save):
    def _write(self, file, data, scale=32767, rounding="half_away", level_shift_db=0.0):
        file.write(b"CUSTOM")


class CustomWriteMulti(wv.Save):
    def _write_mwv(
        self, file, datas, scale=32767, rounding="half_away", level_shift_db=0.0
    ):
        file.write(b"CUSTOM-MWV")


def test_a_write_override_replaces_the_file_writer():
    assert save_single(CustomWrite()) == b"CUSTOM"
    assert save_multi(CustomWrite()).startswith(b"{TYPE:SMU-MWV}")
    assert save_multi(CustomWriteMulti()) == b"CUSTOM-MWV"
    assert save_single(CustomWriteMulti()).startswith(b"{TYPE:SMU-WV")


class CustomMarker(wv.Save):
    @staticmethod
    def _write_marker(file, data):
        file.write(b"{MARKER LIST 1: 9:9}")


class CustomMultiTag(wv.Save):
    @staticmethod
    def _write_samples(file, data):
        file.write(b"{SAMPLES: 1}")


class CustomPayloadTag(wv.Save):
    @staticmethod
    def _write_waveform(file, view, encryption_flag=False):
        file.write(b"{PAYLOAD}")


def test_tag_writer_overrides_change_the_file():
    assert b"{MARKER LIST 1: 9:9}" in save_single(CustomMarker())
    assert b"{MARKER LIST 1: 9:9}" not in save_single(wv.Save())
    assert b"{SAMPLES: 1}" in save_multi(CustomMultiTag())
    assert save_single(CustomPayloadTag()).endswith(b"{PAYLOAD}")
    assert save_multi(CustomPayloadTag()).endswith(b"{PAYLOAD}")


class Reversed(wv.Save):
    def _prepare(self, storage, scale, rounding):
        payload, encrypted = super()._prepare(storage, scale, rounding)
        return payload[::-1].copy(), encrypted


def test_a_prepare_override_can_call_super():
    plain, reverse = save_single(wv.Save()), save_single(Reversed())
    assert plain != reverse
    assert len(plain) == len(reverse)
    assert save_multi(Reversed()) != save_multi(wv.Save())


class Halving(wv.Save):
    """Overrides ``_prepare_data`` as a regular method that uses ``self``."""

    factor = 0.5

    def _prepare_data(self, data, scale=32767, rounding="half_away"):
        return wv.Save._prepare_data(data, scale * self.factor, rounding)


def test_a_prepare_data_override_may_be_a_regular_method():
    assert save_single(Halving()) != save_single(wv.Save())
    assert save_multi(Halving()) != save_multi(wv.Save())
    quiet = Halving()
    quiet.factor = 0.25
    assert save_single(quiet) != save_single(Halving())


def test_a_prepare_data_override_is_called_with_the_scale_of_the_call():
    scales: list[float] = []

    class Records(wv.Save):
        def _prepare_data(self, data, scale=32767, rounding="half_away"):
            scales.append(scale)
            return wv.Save._prepare_data(data, scale, rounding)

    Records().save(io.BytesIO(), single_parent(), gain=0.5)
    assert scales == [pytest.approx(32767 * 0.5)]


@pytest.mark.parametrize("write", ["_write", "_write_mwv"])
def test_the_private_writers_apply_a_prepare_data_override(write):
    parent = single_parent() if write == "_write" else multi_parent()
    plain, halved = io.BytesIO(), io.BytesIO()
    getattr(wv.Save(), write)(plain, parent)
    getattr(Halving(), write)(halved, parent)
    assert plain.getvalue() != halved.getvalue()
    assert len(plain.getvalue()) == len(halved.getvalue())


def test_the_private_writers_reject_rounding_without_a_parameter_for_it():
    class NoRounding(wv.Save):
        @staticmethod
        def _prepare_data(data, scale=32767):  # ty: ignore[incompatible-method-override]
            return wv.Save._prepare_data(data, scale)

    for write, parent in (("_write", single_parent()), ("_write_mwv", multi_parent())):
        with pytest.raises(TypeError, match="NoRounding overrides _prepare_data"):
            getattr(NoRounding(), write)(io.BytesIO(), parent, rounding="half_even")
