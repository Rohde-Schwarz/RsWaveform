"""Byte identity of the iq.tar adapter with the legacy loader and saver.

The contract: the adapter writes the bytes that the legacy saver writes and reads the
samples that the legacy loader reads, for every reference file. The tar member mtime
and the ``DateTime`` element come from the ``date`` metadata (see
``test_iqtar_mtime.py``), so two saves of the same content are equal. The
``ScalingFactor`` is the ``full_scale_volts`` metadata in the model and the legacy
``scalingfactor`` key; the legacy saver takes it from its ``scale`` argument. Without
``scale`` the adapter stores the samples divided by ``full_scale_volts``, so the file
is the one the legacy saver writes for those divided samples.
"""

import io
import sys
import tarfile
import warnings
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from RsWaveform import iqtar
from RsWaveform.errors import IqTarSpecWarning
from RsWaveform.iqtar import _model
from RsWaveform.iqtar._model import encode, read_meta
from RsWaveform.legacy import Meta, ParentStorage, Storage
from RsWaveform.legacy.meta.defaults import DefaultClock
from RsWaveform.model.meta_mapping import meta_from_legacy
from RsWaveform.model.multi import MultiChannelWaveform
from RsWaveform.model.waveform import Waveform

DATA = Path(__file__).parent / "data"
REFERENCE_FILES = sorted(DATA.glob("*.iq.tar"))
FIXED_DATE = datetime(2026, 3, 4, 5, 6, 7)

# The tests check the type of the result at run time, so the type checker sees the
# function without its static signature.
decode: Callable[..., Any] = _model.decode


def _legacy_load(path: Path, **options) -> ParentStorage:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IqTarSpecWarning)
        return iqtar.Load().load(str(path), **options)


def _legacy_bytes(parent: ParentStorage, **options) -> bytes:
    buffer = io.BytesIO()
    iqtar.Save().save(buffer, parent, **options)
    return buffer.getvalue()


def _model_of(parent: ParentStorage) -> Waveform | MultiChannelWaveform:
    """Build the model object of loaded legacy storages, with their metadata."""
    parts = [
        Waveform(
            storage.data,
            storage.meta["clock"],
            meta_from_legacy(storage.meta.copy(), "iqtar"),
        )
        for storage in parent.storages
    ]
    if len(parts) == 1:
        return parts[0]
    return MultiChannelWaveform(parts, {})


def test_there_are_reference_files():
    assert {path.name for path in REFERENCE_FILES} >= {
        "dummy.iq.tar",
        "dummy_multi_channel.iq.tar",
    }


@pytest.mark.parametrize("path", REFERENCE_FILES, ids=lambda path: path.name)
@pytest.mark.parametrize("layout", [False, True])
@pytest.mark.parametrize("scale", [1.0, 0.25])
def test_adapter_bytes_equal_legacy_bytes_for_reference_files(path, layout, scale):
    parent = _legacy_load(path, legacy_block_layout=layout)
    expected = _legacy_bytes(parent, scale=scale, legacy_block_layout=layout)

    buffer = io.BytesIO()
    encode(buffer, _model_of(parent), scale=scale, legacy_block_layout=layout)

    assert buffer.getvalue() == expected


@pytest.mark.parametrize("path", REFERENCE_FILES, ids=lambda path: path.name)
@pytest.mark.parametrize("layout", [False, True])
def test_adapter_samples_equal_legacy_samples_for_reference_files(path, layout):
    parent = _legacy_load(path, legacy_block_layout=layout)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IqTarSpecWarning)
        model = decode(path, legacy_block_layout=layout)

    assert len(model.parts) == parent.number_of_storages()
    for part, storage in zip(model.parts, parent.storages, strict=True):
        assert part.iq.dtype == storage.data.dtype
        np.testing.assert_array_equal(part.iq, storage.data)
        assert part.clock == storage.meta["clock"]


def _legacy_storage() -> ParentStorage:
    storage = Storage()
    storage.data = np.array([1 + 2j, -0.5 + 0.25j], dtype=np.complex64)
    storage.meta = Meta(no_defaults=True)
    storage.meta.update({"clock": 2e6, "date": FIXED_DATE})
    parent = ParentStorage()
    parent.storages = [storage]
    return parent


@pytest.mark.parametrize("scale", [1, 2, 2.5, 0.001, 1e-9])
def test_full_scale_volts_is_the_scaling_factor_of_the_legacy_saver(scale):
    stored = _legacy_storage()
    samples = stored.storages[0].data
    factor = np.float32(scale)
    stored.storages[0].data = (samples.real / factor) + 1j * (samples.imag / factor)
    expected = _legacy_bytes(stored, scale=scale)
    meta: Any = {"date": FIXED_DATE, "full_scale_volts": scale}
    waveform = Waveform(np.array([1 + 2j, -0.5 + 0.25j], np.complex64), 2e6, meta)

    buffer = io.BytesIO()
    encode(buffer, waveform)

    assert buffer.getvalue() == expected


@pytest.mark.parametrize("value", [True, False, np.True_])
def test_a_bool_is_not_a_full_scale_voltage(value):
    meta: Any = {"date": FIXED_DATE, "full_scale_volts": value}
    waveform = Waveform(np.ones(2, np.complex64), 1e6, meta)

    with pytest.raises(TypeError, match="full_scale_volts"):
        encode(io.BytesIO(), waveform)
    with pytest.raises(TypeError, match="full_scale_volts"):
        encode(io.BytesIO(), MultiChannelWaveform([waveform, waveform], meta))


@pytest.mark.parametrize("value", [True, False, np.True_])
def test_a_bool_is_not_a_scale(value):
    waveform = Waveform(np.ones(2, np.complex64), 1e6, {"date": FIXED_DATE})

    with pytest.raises(TypeError, match="scale"):
        encode(io.BytesIO(), waveform, scale=value)


def test_a_numeric_text_is_still_accepted_as_a_scale_like_the_legacy_saver():
    meta: Any = {"date": FIXED_DATE, "full_scale_volts": "2"}
    waveform = Waveform(np.ones(2, np.complex64), 1e6, meta)
    number: Any = {"date": FIXED_DATE, "full_scale_volts": 2.0}
    as_text, as_number = io.BytesIO(), io.BytesIO()

    encode(as_text, waveform)
    encode(as_number, Waveform(np.ones(2, np.complex64), 1e6, number))

    assert as_text.getvalue() == as_number.getvalue()
    as_text.seek(0)
    np.testing.assert_array_equal(decode(as_text).iq, waveform.iq)


@pytest.mark.parametrize("date", ["2020-01-01", "2020-01-01T00:00:00", 20200101, None])
def test_a_date_that_is_not_a_datetime_is_replaced_by_the_time_of_the_call(date):
    meta: Any = {"date": date}
    before = datetime.now().replace(microsecond=0)
    buffer = io.BytesIO()

    encode(buffer, Waveform(np.ones(2, np.complex64), 1e6, meta))
    after = datetime.now()
    buffer.seek(0)
    written = decode(buffer).meta["date"]

    assert isinstance(written, datetime)
    assert before <= written <= after


def test_a_file_with_a_scaling_factor_gives_full_scale_volts_back():
    buffer = io.BytesIO()
    waveform = Waveform(np.ones(3, np.complex64), 1e6, {"date": FIXED_DATE})
    encode(buffer, waveform, scale=2.5)
    buffer.seek(0)

    loaded = decode(buffer)

    assert isinstance(loaded, Waveform)
    assert loaded.meta["full_scale_volts"] == 2.5
    assert "scalingfactor" not in loaded.meta
    np.testing.assert_array_equal(loaded.iq, np.full(3, 2.5, np.complex64))


def test_the_mtime_comes_from_the_date_and_is_fixed():
    waveform = Waveform(np.ones(2, np.complex64), 1e6, {"date": FIXED_DATE})
    first, second = io.BytesIO(), io.BytesIO()

    encode(first, waveform)
    encode(second, waveform)

    assert first.getvalue() == second.getvalue()
    legacy = _legacy_bytes(_legacy_storage_of(waveform))
    assert first.getvalue() == legacy


def _legacy_storage_of(waveform: Waveform) -> ParentStorage:
    storage = Storage()
    storage.data = waveform.iq
    storage.meta = Meta(no_defaults=True)
    storage.meta.update({"clock": waveform.clock, "date": FIXED_DATE})
    parent = ParentStorage()
    parent.storages = [storage]
    return parent


_FILE_DEFAULT_ORDER = (
    "<Name>{name}</Name>\n<Comment>c</Comment>\n<DateTime>2023-03-01T10:19:37"
    '</DateTime>\n<Samples>2</Samples>\n<Clock unit="Hz">1000</Clock>\n'
    "<Format>complex</Format>\n<DataType>float32</DataType>\n"
    '<ScalingFactor unit="V">1</ScalingFactor>\n'
    "<DataFilename>d.complex.1ch.float32</DataFilename>\n"
)


def _archive(elements: str, data: bytes | None = None) -> io.BytesIO:
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<RS_IQ_TAR_FileFormat fileFormatVersion="2">\n'
        f"{elements}</RS_IQ_TAR_FileFormat>\n"
    ).encode()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, payload in (
            (
                "d.complex.1ch.float32",
                np.arange(4, dtype="<f4").tobytes() if data is None else data,
            ),
            ("d.xml", xml),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    buffer.seek(0)
    return buffer


def test_elements_in_the_order_of_a_05x_file_are_accepted_without_warning():
    # Files of RsWaveform 0.5.x list DateTime and Comment in another place.
    swapped = _FILE_DEFAULT_ORDER.format(name="Python iq.tar Writer (iqdata.py)")
    swapped = swapped.replace("<Comment>c</Comment>\n", "") + "<Comment>c</Comment>\n"

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for strict in (False, True):
            loaded = decode(_archive(swapped), strict=strict)
            assert loaded.meta["comment"] == "c"
            np.testing.assert_array_equal(loaded.iq, [0 + 1j, 2 + 3j])


def test_the_same_order_is_a_deviation_for_another_writer():
    swapped = _FILE_DEFAULT_ORDER.format(name="Other Writer")
    swapped = swapped.replace("<Comment>c</Comment>\n", "") + "<Comment>c</Comment>\n"

    with pytest.warns(IqTarSpecWarning, match="order"):
        decode(_archive(swapped))


def _real_archive() -> io.BytesIO:
    elements = _FILE_DEFAULT_ORDER.format(name="Other Writer").replace(
        "<Format>complex</Format>", "<Format>real</Format>"
    )
    return _archive(elements.replace("<Samples>2<", "<Samples>4<"))


@pytest.mark.parametrize(
    ("offset", "count", "expected"),
    [(0, 4, [0, 1, 2, 3]), (1, 2, [1, 2]), (3, None, [3]), (None, 1, [0])],
)
def test_a_window_of_real_samples_counts_one_value_per_sample(offset, count, expected):
    window = decode(_real_archive(), offset=offset, count=count)

    np.testing.assert_array_equal(window.iq.real, expected)
    assert not window.iq.imag.any()


@pytest.mark.parametrize(
    "window", [{"offset": -1}, {"count": -1}, {"offset": -1, "count": 1}]
)
def test_a_negative_offset_or_count_is_refused_at_the_edge(window):
    with pytest.raises(ValueError, match="must not be negative"):
        decode(_archive(_FILE_DEFAULT_ORDER.format(name="x")), **window)


def test_a_file_without_clock_keeps_the_default_clock_and_the_saver_warns():
    elements = _FILE_DEFAULT_ORDER.format(name="x").replace(
        '<Clock unit="Hz">1000</Clock>\n', ""
    )
    with pytest.warns(IqTarSpecWarning, match="Clock"):
        loaded = decode(_archive(elements))

    assert isinstance(loaded.clock, DefaultClock)
    assert loaded.clock == 1e9
    with pytest.warns(UserWarning, match="default"):
        encode(io.BytesIO(), loaded)


def test_spec_warnings_point_to_the_caller_of_decode():
    elements = _FILE_DEFAULT_ORDER.format(name="Other Writer")
    elements = elements.replace("<Comment>c</Comment>\n", "") + "<Comment>c</Comment>\n"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        decode(_archive(elements))
        read_meta(_archive(elements))

    assert [Path(w.filename).name for w in caught] == [Path(__file__).name] * 2


def test_the_block_layout_warning_points_to_the_caller_of_decode():
    path = DATA / "dummy_multi_channel.iq.tar"

    with pytest.warns(IqTarSpecWarning, match="legacy_block_layout") as caught:
        decode(path)

    assert Path(caught[0].filename).name == Path(__file__).name


@pytest.mark.parametrize(
    ("writer", "warns"),
    [
        ("Python iq.tar Writer", True),
        ("Python iq.tar Writer 0.5.2", True),
        ("A copy of Python iq.tar Writer", False),
        ("Python iq.tar Writer?", True),
        ("python iq.tar writer", False),
    ],
)
def test_the_block_layout_warning_is_for_names_that_start_like_the_old_writer(
    writer, warns
):
    elements = _FILE_DEFAULT_ORDER.format(name=writer)
    elements += "<NumberOfChannels>2</NumberOfChannels>\n"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        decode(_archive(elements))

    assert any("legacy_block_layout" in str(w.message) for w in caught) is warns


def test_a_window_of_a_multichannel_file_names_the_single_channel_rule():
    with pytest.raises(ValueError, match="single channel"):
        decode(DATA / "dummy_multi_channel.iq.tar", offset=0, count=1)


def test_the_position_limit_of_one_byte_samples_is_the_file_position_limit():
    elements = _FILE_DEFAULT_ORDER.format(name="x")
    elements = elements.replace("<Format>complex<", "<Format>real<")
    elements = elements.replace("<DataType>float32<", "<DataType>int8<")
    limit = sys.maxsize

    assert len(decode(_archive(elements), offset=limit).iq) == 0
    with pytest.raises(ValueError, match=f"offset {limit + 1} is too large"):
        decode(_archive(elements), offset=limit + 1)


@pytest.mark.parametrize("name", ["offset", "count"])
@pytest.mark.parametrize("value", [True, np.True_, 1.0, "1", [1]])
def test_a_window_value_that_is_not_an_integer_is_a_type_error(name, value):
    with pytest.raises(TypeError, match=name):
        decode(DATA / "dummy.iq.tar", **{name: value})


def test_numpy_integers_are_accepted_as_a_window():
    window = decode(DATA / "dummy.iq.tar", offset=np.int64(1), count=np.uint8(1))

    assert len(window.iq) == 1


@pytest.mark.parametrize("name", ["offset", "count"])
def test_a_window_value_beyond_a_file_position_is_a_value_error_naming_it(name):
    with pytest.raises(ValueError, match=f"{name} .* too large"):
        decode(DATA / "dummy.iq.tar", **{name: 2**70})


@pytest.mark.parametrize("reader", [decode, read_meta], ids=["decode", "read_meta"])
def test_input_that_is_not_a_tar_archive_raises_the_tarfile_error(reader):
    # Inherited from the legacy loader, which raises the same error.
    with pytest.raises(tarfile.ReadError):
        reader(io.BytesIO(b"not a tar archive"))
    with pytest.raises(tarfile.ReadError):
        iqtar.Load().load(io.BytesIO(b"not a tar archive"))


@pytest.mark.parametrize("window", [{}, {"offset": 0}])
def test_a_data_member_of_a_partial_sample_raises_the_numpy_error(window):
    # 13 bytes are not a whole number of complex float32 samples. The legacy loader
    # raises the same numpy error.
    archive = _archive(_FILE_DEFAULT_ORDER.format(name="x"), data=b"\0" * 13)

    with pytest.raises(ValueError, match="multiple of element size"):
        decode(archive, **window)
    archive.seek(0)
    with pytest.raises(ValueError, match="multiple of element size"):
        iqtar.Load().load(archive)


@pytest.mark.parametrize("name", ["offset", "count"])
def test_the_position_limit_is_counted_in_bytes_of_the_sample_layout(name):
    # A complex float32 sample takes 8 bytes: the first count of samples whose bytes
    # no longer fit in a file position is refused, the one before it is only clamped.
    limit = sys.maxsize // 8
    path = DATA / "dummy.iq.tar"

    assert len(decode(path, **{name: limit}).iq) == (0 if name == "offset" else 2)
    with pytest.raises(ValueError, match=f"{name} {limit + 1} is too large"):
        decode(path, **{name: limit + 1})


def test_a_window_past_the_end_is_clamped_without_reading_more_than_the_file_has():
    huge = 2**59  # in bytes below the file position limit, far above the data

    assert len(decode(DATA / "dummy.iq.tar", count=huge).iq) == 2
    assert len(decode(DATA / "dummy.iq.tar", offset=huge).iq) == 0
    assert len(decode(DATA / "dummy.iq.tar", offset=1, count=huge).iq) == 1


# Keys of other formats that the typed-meta mapping refuses or rewrites. The iq.tar
# saver never reads them, so they must neither fail a save nor change its bytes.
_FOREIGN_KEYS = [
    {"level_offs": "not numbers"},
    {"marker_mode": "RESTART"},
    {"marker_mode": {9: "x"}},
    {"rms": 1.0, "level_offs": (2.0, 3.0)},
    {"scalingfactor": 4.0},
    {"unknown_tags": [("A", b"b")], "type": ("SMU-WV", 0)},
]


@pytest.mark.parametrize("foreign", _FOREIGN_KEYS, ids=lambda f: next(iter(f)))
@pytest.mark.parametrize("as_channels", [1, 2])
def test_keys_of_other_formats_do_not_change_or_fail_a_save(foreign, as_channels):
    iq = np.arange(4, dtype=np.complex64)
    own: Any = {"date": FIXED_DATE, "comment": "c", "full_scale_volts": 2.0}
    merged: Any = {**own, **foreign}

    def build(meta: Any) -> Any:
        if as_channels == 1:
            return Waveform(iq, 1e6, meta)
        return MultiChannelWaveform([Waveform(iq, 1e6), Waveform(iq, 1e6)], meta)

    plain, with_foreign = io.BytesIO(), io.BytesIO()
    encode(plain, build(own))
    encode(with_foreign, build(merged))

    assert with_foreign.getvalue() == plain.getvalue()
