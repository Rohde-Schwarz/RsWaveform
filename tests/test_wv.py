import io
import pathlib
import re
from datetime import datetime

import numpy as np
import pytest

from RsWaveform import normalize
from RsWaveform.errors import WvParseError
from RsWaveform.legacy import RsWaveform
from RsWaveform.legacy.meta import Meta
from RsWaveform.legacy.parent_storage import ParentStorage
from RsWaveform.legacy.storage import Storage
from RsWaveform.wv.load import Load
from RsWaveform.wv.save import Save

from ._wvhelp import payload_codes

# Complex samples are compared against the reference values with this relative
# tolerance (pytest.approx uses the magnitude of the error). The codes of
# tests/data/dummy.wv were written at the 0.5.x scale 32768 and load with the
# 32767 full scale, so the largest magnitude error in these files is 4.8e-5.
# 5e-5 is the smallest one-digit bound that passes; 3e-5 does not.
SAMPLE_RTOL = 5e-5
# int16 codes stored in tests/data/dummy.wv (scale 32768), in the same order as
# the reference fixture.
DUMMY_CODES = np.array([6554 + 13107j, 19661 + 26214j])


@pytest.fixture
def reference() -> np.ndarray:
    return np.array([0.2, 0.6]) + 1j * np.array([0.4, 0.8])


@pytest.fixture
def reference_mwv() -> np.ndarray:
    return np.zeros(1000) + 1j * np.zeros(1000)


@pytest.fixture
def reference_huge() -> np.ndarray:
    return np.concatenate((np.array([0.2 + 0.6j] * 5), np.array([0.5 + 0.5j] * 5)))


@pytest.fixture
def meta() -> Meta:
    return Meta(
        **{
            "type": "SMU-WV",
            "copyright": "Rohde & Schwarz",
            "comment": "Test waveform file",
            "control_length": 2,
            "date": datetime(2025, 7, 29, 9, 43, 51),
            "clock": 100000000.0,
            "marker": {"marker_list_1": [[0, 1], [32, 0], [63, 0]]},
            "control_list": np.array([[0, 1], [1, 0], [1, 0], [0, 1]]),
            "encryption_flag": False,
            "rms": 2.220703,
            "peak": 0.0,
            "samples": 2,
            "reflevel": -20.0,
        }
    )


@pytest.fixture
def meta_mwv() -> Meta:
    return Meta(
        **{
            "type": "SMU-MWV",
            "copyright": "Rohde&Schwarz",
            "comment": "Test waveform file",
            "date": datetime(2023, 1, 4, 15, 48, 50),
            "clock": 2e8,
            "encryption_flag": False,
            "rms": 200.0,
            "peak": 200.0,
            "samples": 2000,
            "reflevel": -10.0,
        }
    )


def _strip_padding(content: bytes) -> bytes:
    """Drop the EMPTYTAG padding (random in 0.5.x, deterministic now)."""
    return re.sub(rb"\{EMPTYTAG-\d+:#\s*\}", b"", content)


# Test Load/Save interfaces #


def test_get_regex_token():
    tokens = Load._get_regex_tokens()
    assert isinstance(tokens, list)
    for x in tokens:
        assert isinstance(x, tuple)


def test_is_waveform_encrypted():
    assert Load._is_waveform_encrypted(b"WWAVEFORM")
    assert not Load._is_waveform_encrypted(b"WAVEFORM")
    with pytest.raises(ValueError):
        Load._is_waveform_encrypted(b"BWAVEFORM")
    with pytest.raises(ValueError):
        assert Load._is_waveform_encrypted(b"UWAVEFORM")


def test_loader(reference_waveform_file_name, meta, reference):
    loader = Load()
    parent_storage = loader.load(reference_waveform_file_name)
    assert len(parent_storage.storages) == 1
    data = parent_storage.storages[0].data
    assert data == pytest.approx(reference, rel=SAMPLE_RTOL)
    np.testing.assert_allclose(data, DUMMY_CODES / 32767, rtol=1e-6)
    obtained_meta = parent_storage.storages[0].meta.copy()
    obtained_control_list = obtained_meta.pop("control_list", np.array([]))
    ref_meta = meta.copy()
    ref_control_list = ref_meta.pop("control_list", np.array([]))
    assert np.array_equal(obtained_control_list, ref_control_list)
    assert obtained_meta == ref_meta


def test_loader_chunks(
    reference_waveform_file_name_huge: str, reference_huge: np.ndarray
):
    loader = Load()
    parent_storage = loader.load_in_chunks(reference_waveform_file_name_huge, 10, 5)
    assert len(parent_storage.storages) == 1
    assert parent_storage.storages[0].data == pytest.approx(
        reference_huge, rel=SAMPLE_RTOL
    )


def test_loader_meta_only(reference_waveform_file_name: str, meta):
    loader = Load()
    parent_storage = loader.load_meta(reference_waveform_file_name)
    meta.pop("encryption_flag")
    obtained_meta = parent_storage.storages[0].meta.copy()
    obtained_control_list = obtained_meta.pop("control_list", np.array([]))
    ref_meta = meta.copy()
    ref_control_list = ref_meta.pop("control_list", np.array([]))
    assert np.array_equal(obtained_control_list, ref_control_list)
    assert obtained_meta == ref_meta


def test_meta_provides_date_field(reference_waveform_file_name: str, meta):
    loader = Load()
    parent_storage = loader.load_meta(reference_waveform_file_name)
    obtained_meta = parent_storage.storages[0].meta
    assert obtained_meta.date == meta["date"]


def test_loader_mwv(
    reference_waveform_mwv_file_name: str, meta_mwv: dict, reference_mwv: np.ndarray
):
    loader = Load()
    parent_storage = loader.load(reference_waveform_mwv_file_name)
    assert len(parent_storage.storages) == 2
    assert parent_storage.storages[0].data == pytest.approx(
        reference_mwv, rel=SAMPLE_RTOL
    )
    assert parent_storage.storages[0].meta == meta_mwv
    assert parent_storage.storages[1].meta == meta_mwv


# Test Save class #
@pytest.mark.parametrize("calculate", [True, False])
def test_saver(
    calculate, reference_waveform_file_name: str, reference: np.ndarray, meta: Meta
):
    np.random.seed(900)
    saver = Save()
    parent_storage = ParentStorage()
    parent_storage.storages[0].data = normalize(reference)
    parent_storage.storages[0].meta = meta
    if calculate:
        parent_storage.storages[0].meta._items["rms"] = None
        parent_storage.storages[0].meta._items["peak"] = None
    with io.BytesIO() as file, pytest.warns(DeprecationWarning, match="scale"):
        saver.save(file, parent_storage, scale=32768)
        bins = file.getvalue()
    bins = _strip_padding(bins)
    with open(reference_waveform_file_name, "rb") as file:
        ref = file.read()
    ref = _strip_padding(re.sub(rb": #", b":#", ref))
    if calculate:  # computed in float64 now, 0.5.x rounded through float16
        level = rb"\{LEVEL OFFS:([\d\.\-]+),([\d\.\-]+)\}"
        found = re.search(level, bins)
        assert found is not None
        rms, peak = (float(v) for v in found.groups())
        assert rms == pytest.approx(2.2207, abs=5e-3)
        assert peak == pytest.approx(0.0, abs=2e-3)
        bins, ref = re.sub(level, b"", bins), re.sub(level, b"", ref)
    assert bins == ref


def test_saver_mwv(
    reference_waveform_mwv_file_name: str, reference_mwv: np.ndarray, meta_mwv: Meta
):
    np.random.seed(900)

    saver = Save()
    parent_storage = ParentStorage()

    data1 = Storage()
    data1.data = normalize(reference_mwv)
    data1.meta = meta_mwv

    data2 = Storage()
    data2.data = normalize(reference_mwv)
    data2.meta = meta_mwv

    parent_storage.storages = [data1, data2]
    with io.BytesIO() as file, pytest.warns(DeprecationWarning, match="scale"):
        saver.save(file, parent_storage, scale=32768)
        bins = file.getvalue()
    bins = _strip_padding(bins)
    with open(reference_waveform_mwv_file_name, "rb") as file:
        ref = file.read()
    assert bins == _strip_padding(ref)


# Test RsWaveform


def test_load(reference_waveform_file_name, meta, reference):
    wv = RsWaveform(file=reference_waveform_file_name)
    assert wv.parent_storage.number_of_storages() == 1
    assert wv.filename == reference_waveform_file_name
    assert wv.data[0] == pytest.approx(reference, rel=SAMPLE_RTOL)
    obtained_meta = wv.meta[0].copy()
    obtained_control_list = obtained_meta.pop("control_list", np.array([]))
    ref_meta = meta.copy()
    ref_control_list = ref_meta.pop("control_list", np.array([]))
    assert np.array_equal(obtained_control_list, ref_control_list)
    assert obtained_meta == ref_meta


def test_load_with_sample_sanity_checking(
    reference_waveform_file_name, tmp_path, caplog
):
    ref_path = pathlib.Path(reference_waveform_file_name)
    mod_file = tmp_path / ref_path.name
    with open(reference_waveform_file_name, "rb") as frp, open(mod_file, "wb") as fwp:
        read_content = frp.read()
        new_content = read_content[:-1] + b"ffff" + read_content[-1:]
        fwp.write(new_content)
    with pytest.raises(
        ValueError,
        match=(
            r"Could not extract [\w]+ data. Malformed [\w]+ section because "
            r"there is no '}' after [\d]+ binary samples."
        ),
    ):
        RsWaveform(file=mod_file)


def test_load_chunks(
    reference_waveform_file_name_huge: str, reference_huge: np.ndarray
):
    wv = RsWaveform(
        file=reference_waveform_file_name_huge, nr_samples=10, samples_offset=5
    )
    assert wv.parent_storage.number_of_storages() == 1
    assert wv.filename == reference_waveform_file_name_huge
    assert wv.data[0] == pytest.approx(reference_huge, rel=SAMPLE_RTOL)


def test_load_meta_only(reference_waveform_file_name: str, meta: dict):
    wv = RsWaveform(file=reference_waveform_file_name, only_meta_data=True)
    meta.pop("encryption_flag")
    obtained_meta = wv.meta[0].copy()
    obtained_control_list = obtained_meta.pop("control_list", np.array([]))
    ref_meta = meta.copy()
    ref_control_list = ref_meta.pop("control_list", np.array([]))
    assert np.array_equal(obtained_control_list, ref_control_list)
    assert obtained_meta == ref_meta


def test_save(reference_waveform_file_name: str, reference: np.ndarray, meta: dict):
    np.random.seed(900)
    wv = RsWaveform()
    wv.data[0] = normalize(reference)
    wv.meta[0] = meta
    with io.BytesIO() as file, pytest.warns(DeprecationWarning, match="scale"):
        wv.save(file, scale=32768)
        bins = file.getvalue()
    bins = _strip_padding(bins)
    with open(reference_waveform_file_name, "rb") as file:
        ref = file.read()
    ref = _strip_padding(re.sub(rb": #", b":#", ref))
    assert bins == ref


class _NoSeek(io.BytesIO):
    """Stream that refuses to seek, like a pipe."""

    def seekable(self):
        return False

    def seek(self, *args, **kwargs):
        raise io.UnsupportedOperation("seek")

    def tell(self):
        raise io.UnsupportedOperation("tell")


def test_default_save_writes_full_scale_32767_with_half_away_rounding():
    wv = RsWaveform()
    wv.data[0] = np.array([1, -1, 0.5 - 0.5j, 0], dtype=np.complex64)
    wv.meta[0]["clock"] = 1e6
    expected = np.array(
        [[32767, 0], [-32767, 0], [16384, -16384], [0, 0]], dtype="<i2"
    )  # 0.5 * 32767 = 16383.5 rounds away from zero to 16384

    np.testing.assert_array_equal(payload_codes(wv.tobytes()), expected)


def test_chunks_from_stream_without_seek_inside_header_block():
    buf = io.BytesIO()
    Save().save(buf, _small_parent())
    raw = buf.getvalue()
    data = np.arange(40, dtype=np.float32) / 100 + 1j * np.arange(40) / 200
    for offset in (0, 3, 17):
        stream = _NoSeek(raw)
        loaded = Load().load_in_chunks(stream, 5, offset)
        expected = data[offset : offset + 5]
        assert np.allclose(loaded.storages[0].data, expected, atol=1e-3)


def _small_parent() -> ParentStorage:
    storage = Storage()
    storage.data = np.arange(40, dtype=np.float32) / 100 + 1j * np.arange(40) / 200
    storage.meta = Meta(clock=1e6, type="SMU-WV")
    parent = ParentStorage()
    parent.storages = [storage]
    return parent


def test_own_multi_segment_file_loads_without_warning():
    import warnings

    parent = ParentStorage()
    storages = []
    for size in (8, 16):
        item = Storage()
        item.data = (np.arange(size) / 100 + 0j).astype(np.complex64)
        item.meta = Meta(clock=1e6, type="SMU-MWV")
        storages.append(item)
    parent.storages = storages
    buf = io.BytesIO()
    Save().save(buf, parent)
    buf.seek(0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded = Load().load(buf, strict=True)
    assert [len(s.data) for s in loaded.storages] == [8, 16]


def test_mismatched_segment_length_is_reported():
    header = (
        b"{TYPE: SMU-MWV}{CLOCK: 1e6}{LEVEL OFFS: 0,0}{SAMPLES: 2}"
        b"{MWV_SEGMENT_COUNT: 2}{MWV_SEGMENT_LENGTH: 2}{WAVEFORM-9:#"
    )
    raw = header + bytes(8) + b"}"
    with pytest.raises(WvParseError, match="MWV_SEGMENT_LENGTH"):
        Load().load(io.BytesIO(raw), strict=True)


def test_segment_lengths_beyond_the_payload_are_reported():
    header = (
        b"{TYPE: SMU-MWV}{CLOCK: 1e6}{LEVEL OFFS: 0,0}{SAMPLES: 4}"
        b"{MWV_SEGMENT_COUNT: 2}{MWV_SEGMENT_LENGTH: 3,3}{WAVEFORM-9:#"
    )
    raw = header + bytes(8) + b"}"  # 8 bytes hold 2 samples, the lengths sum to 6
    with pytest.raises(WvParseError, match="differs from the payload"):
        Load().load(io.BytesIO(raw), strict=True)


def test_load_scans_the_tag_stream_once(monkeypatch):
    from RsWaveform.wv import _decode as decode_module
    from RsWaveform.wv._container import iter_tags

    from ._wvhelp import make_wv_from_codes

    scans = []

    def counting(*args, **kwargs):
        scans.append(1)
        return iter_tags(*args, **kwargs)

    monkeypatch.setattr(decode_module, "iter_tags", counting)
    wv = make_wv_from_codes(np.arange(8, dtype="<i2").reshape(-1, 2))
    Load().load(io.BytesIO(wv))
    assert len(scans) == 1


class _Trickle(io.RawIOBase):
    """Non-seekable raw stream that returns at most ``step`` bytes per read."""

    def __init__(self, data, step=3):
        super().__init__()
        self._source = io.BytesIO(data)
        self._step = step

    def readable(self):
        return True

    def seekable(self):
        return False

    def readinto(self, buffer):
        chunk = self._source.read(min(len(buffer), self._step))
        buffer[: len(chunk)] = chunk
        return len(chunk)


@pytest.mark.parametrize("offset", [0, 3, 17])
def test_chunks_from_stream_with_short_reads(offset):
    codes = np.arange(80, dtype="<i2").reshape(-1, 2)
    expected = (codes[:, 0] + 1j * codes[:, 1]).astype(np.complex64) / 32767
    from ._wvhelp import make_wv_from_codes

    stream = _Trickle(make_wv_from_codes(codes))
    loaded = Load().load_in_chunks(stream, 5, offset)  # ty: ignore[invalid-argument-type]
    np.testing.assert_allclose(loaded.storages[0].data, expected[offset : offset + 5])
