"""Byte identity of the iq.tar adapter with the legacy loader and saver.

The contract: the adapter writes the bytes that the legacy saver writes and reads the
samples that the legacy loader reads, for every reference file. The tar member mtime
and the ``DateTime`` element come from the ``date`` metadata (see
``test_iqtar_mtime.py``), so two saves of the same content are equal. The
``ScalingFactor`` is the ``full_scale_volts`` metadata in the model and the legacy
``scalingfactor`` key; the legacy saver takes it from its ``scale`` argument.
"""

import io
import tarfile
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from RsWaveform import iqtar
from RsWaveform.errors import IqTarSpecWarning
from RsWaveform.iqtar._model import decode, encode
from RsWaveform.legacy import Meta, ParentStorage, Storage
from RsWaveform.model.meta_mapping import meta_from_legacy
from RsWaveform.model.multi import MultiChannelWaveform
from RsWaveform.model.waveform import Waveform

DATA = Path(__file__).parent / "data"
REFERENCE_FILES = sorted(DATA.glob("*.iq.tar"))
FIXED_DATE = datetime(2026, 3, 4, 5, 6, 7)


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

    assert len(model.parts()) == parent.number_of_storages()
    for part, storage in zip(model.parts(), parent.storages, strict=True):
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
    expected = _legacy_bytes(_legacy_storage(), scale=scale)
    meta = {"date": FIXED_DATE, "full_scale_volts": scale}
    waveform = Waveform(np.array([1 + 2j, -0.5 + 0.25j], np.complex64), 2e6, meta)

    buffer = io.BytesIO()
    encode(buffer, waveform)

    assert buffer.getvalue() == expected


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


def _archive(elements: str) -> io.BytesIO:
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<RS_IQ_TAR_FileFormat fileFormatVersion="2">\n'
        f"{elements}</RS_IQ_TAR_FileFormat>\n"
    ).encode()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, payload in (
            ("d.complex.1ch.float32", np.arange(4, dtype="<f4").tobytes()),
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
