"""Pin the 0.5.x public surface; these must keep passing through 0.6.x."""

from __future__ import annotations

import inspect
import io
import warnings
from pathlib import Path

import numpy as np
import pytest

import RsWaveform
from RsWaveform import iqtar, iqw, npz, wv

from ._wvhelp import payload_codes

WV_META_KEYS = {
    "type", "copyright", "comment", "clock", "marker", "control_length",
    "control_list", "rms", "peak", "samples", "reflevel", "date",
    "encryption_flag",
}  # fmt: skip


ROOT_SURFACE_NAMES = [
    "calculate_par",
    "calculate_peak",
    "calculate_rms",
    "normalize",
    "convert_to_db",
]

# The classes of the 0.5.x root live in ``RsWaveform.legacy`` since 0.7.
LEGACY_SURFACE_NAMES = [
    "RsWaveform",
    "Iqw",
    "IqTar",
    "Meta",
    "ParentStorage",
    "LoadInterface",
    "SaveInterface",
]


@pytest.mark.parametrize("name", ROOT_SURFACE_NAMES)
def test_import_surface(name):
    assert hasattr(RsWaveform, name)


@pytest.mark.parametrize("name", LEGACY_SURFACE_NAMES)
def test_legacy_import_surface(name):
    assert hasattr(RsWaveform.legacy, name)


def test_format_modules_expose_load_and_save_classes():
    for module in (wv, iqw, iqtar, npz):
        assert inspect.isclass(module.Load) and inspect.isclass(module.Save)


def test_constructor_and_save_signatures():
    params = list(inspect.signature(RsWaveform.legacy.RsWaveform.__init__).parameters)
    assert params[:7] == ["self", "load", "save", "file", "nr_samples",
                          "samples_offset", "only_meta_data"]  # fmt: skip
    save_params = list(inspect.signature(RsWaveform.legacy.RsWaveform.save).parameters)
    assert save_params[:3] == ["self", "file", "scale"]  # extra options are additive


def test_wv_load_shape_dtype_and_meta(reference_waveform_file_name):
    wf = RsWaveform.legacy.RsWaveform(file=reference_waveform_file_name)
    assert wf.data[0].dtype == np.complex64
    assert WV_META_KEYS <= set(wf.meta[0].keys())
    assert wf.meta[0]["clock"] == 100e6
    assert wf.meta[0]["comment"] == "Test waveform file"


def test_mwv_load_segments(reference_waveform_mwv_file_name):
    wf = RsWaveform.legacy.RsWaveform(file=reference_waveform_mwv_file_name)
    assert len(wf.parent_storage.storages) == 2
    assert wf.meta[1]["clock"] == 200e6


def test_iqtar_load_meta_keys(reference_iqtar_file_name):
    wf = RsWaveform.legacy.IqTar(file=reference_iqtar_file_name)
    assert wf.data[0].dtype == np.complex64
    assert {"clock", "scalingfactor", "datatype", "format"} <= set(wf.meta[0].keys())


def test_tobytes_frombytes_roundtrip_shape(reference_waveform_file_name):
    wf = RsWaveform.legacy.RsWaveform(file=reference_waveform_file_name)
    other = RsWaveform.legacy.RsWaveform()
    other.frombytes(wf.tobytes())
    assert other.data[0].shape == wf.data[0].shape
    assert other.meta[0]["clock"] == wf.meta[0]["clock"]


def test_io_objects_accepted(reference_waveform_file_name):
    with open(reference_waveform_file_name, "rb") as fh:
        wf = RsWaveform.legacy.RsWaveform(file=io.BytesIO(fh.read()))
    assert len(wf.data[0]) == 2


def test_private_loader_hooks_still_exist():
    for name in ("_get_regex_tokens", "_is_waveform_encrypted", "_extract_meta"):
        assert hasattr(wv.Load, name), name


def test_fake_jit_import_keeps_working():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from RsWaveform.utility.fake_jit import jit

        assert jit(lambda: 1)() == 1


def test_legacy_subclass_hooks_still_drive_load_and_save():
    """Downstream 0.2 subclasses override these private hooks; keep them working."""
    from RsWaveform.wv.load import Load as WvLoad
    from RsWaveform.wv.save import Save as WvSave

    class LegacySave(WvSave):
        @staticmethod
        def _prepare_data(data, scale=32768):  # ty: ignore[incompatible-method-override]
            prepared = WvSave._prepare_data(data, scale)
            # set while preparing, as downstream 0.2 code does
            data.meta["encryption_flag"] = True
            return (prepared ^ 0x1111).astype(np.int16)

    class LegacyLoad(WvLoad):
        @staticmethod
        def _extract_iq(tags):  # ty: ignore[incompatible-method-override]
            if tags.get("encryption_flag"):
                raw = np.frombuffer(tags["waveform"], dtype=np.int16) ^ 0x1111
                tags["waveform"] = raw.astype(np.int16).tobytes()
            return WvLoad._extract_iq(tags)

    wf = RsWaveform.legacy.RsWaveform(load=LegacyLoad, save=LegacySave)
    wf.data[0] = np.array([0.25 + 0.5j, -0.5 + 0.0j], dtype=np.complex64)
    wf.meta[0]["clock"] = 1e6
    content = wf.tobytes()
    assert b"{WWAVEFORM-" in content
    other = RsWaveform.legacy.RsWaveform(load=LegacyLoad, save=LegacySave)
    other.frombytes(content)
    np.testing.assert_allclose(other.data[0], wf.data[0], atol=1e-4)


def _mwv_comment_content() -> bytes:
    return (
        b"{TYPE: SMU-MWV}{MWV_SEGMENT0_COMMENT: first}"
        b"{MWV_SEGMENT1_COMMENT: second}{WAVEFORM-1:#}"
    )


_SHIM_ARGS: dict = {
    "_read_chunks": lambda: (io.BytesIO(b"ab{WAVEFORM-1:#}"), ["{WAVEFORM"]),
    "_create_regex_pattern": lambda: (),
    "_get_regex_mwv_comment_tokens": lambda: (2,),
    "_create_regex_mwv_comment_pattern": lambda: (2,),
    "_extract_mwv_comments": lambda: (2, {}, _mwv_comment_content()),
}


@pytest.mark.parametrize("name", sorted(_SHIM_ARGS))
def test_removed_050_helpers_are_deprecated_shims(name):
    with pytest.warns(DeprecationWarning, match=name):
        result = getattr(wv.Load, name)(*_SHIM_ARGS[name]())
    assert result is not None


def test_shimmed_helpers_keep_their_050_results():
    with pytest.warns(DeprecationWarning):
        part, rest = wv.Load._read_chunks(
            io.BytesIO(b"ab{WAVEFORM-1:#}"), ["{WAVEFORM"]
        )
    assert part == b"ab"
    assert rest.startswith(b"{WAVEFORM")
    with pytest.warns(DeprecationWarning):
        tags = wv.Load._extract_mwv_comments(2, {}, _mwv_comment_content())
    assert tags == {
        "mwv_segment0_comment": b" first",
        "mwv_segment1_comment": b" second",
    }


def _chunk_file() -> io.BytesIO:
    wf = RsWaveform.legacy.RsWaveform()
    wf.data[0] = np.linspace(-0.5, 0.5, 20).astype(np.complex64)
    wf.meta[0]["clock"] = 1e6
    return io.BytesIO(wf.tobytes())


def test_load_in_chunks_calls_overridden_extract_iq_chunks():
    seen = {}

    class ChunkLoad(wv.Load):
        @staticmethod
        def _extract_iq_chunks(tags, nr_samples, samples_offset):
            seen["bytes"] = len(tags["waveform"])
            return np.full(nr_samples, 7 + 0j, dtype=np.complex64)

    parent = ChunkLoad().load_in_chunks(_chunk_file(), 5, 3)
    assert seen["bytes"] >= 5 * 4
    np.testing.assert_array_equal(parent.storages[0].data, np.full(5, 7 + 0j))


def test_load_in_chunks_calls_overridden_extract_iq():
    class IqLoad(wv.Load):
        @staticmethod
        def _extract_iq(tags, dtype=np.complex64):
            tags.pop("waveform")
            return np.full(5, 3 + 0j, dtype=np.complex64)

    parent = IqLoad().load_in_chunks(_chunk_file(), 5, 3)
    np.testing.assert_array_equal(parent.storages[0].data, np.full(5, 3 + 0j))


def test_load_in_chunks_without_overrides_is_unchanged():
    parent = wv.Load().load_in_chunks(_chunk_file(), 5, 3)
    expected = np.linspace(-0.5, 0.5, 20).astype(np.complex64)[3:8]
    np.testing.assert_allclose(parent.storages[0].data, expected, atol=1e-4)


def test_0_5_save_recipe_reproduces_the_0_5_sample_codes(reference_waveform_file_name):
    """The 0.5.x full scale and ties-to-even rounding reproduce the 0.5.x codes.

    The public ``save`` takes no scale in 1.0, so the recipe calls the protected
    writer with the 0.5.x full scale of 32768. The input is the float data that 0.5.x
    wrote, ``codes / 32768``. Re-saving the samples loaded from a 0.5.x file is not
    the recipe: the 0.6 loader already applies the 32767 full scale, so the codes move
    by one LSB.
    """
    codes = payload_codes(Path(reference_waveform_file_name).read_bytes())
    wf = RsWaveform.legacy.RsWaveform()
    wf.data[0] = (codes[:, 0] + 1j * codes[:, 1]) / 32768.0
    wf.meta[0]["clock"] = 1e6
    with io.BytesIO() as file:
        wv.Save()._write(file, wf.parent_storage, 32768, "half_even")
        written = payload_codes(file.getvalue())
    np.testing.assert_array_equal(written, codes)


_DEPRECATED_HELPER_CALLS = {
    "_extract_pairs": (b"\x01\x00\x02\x00", 0),
    "_fix_to_double": (np.array([32767], dtype=np.int16), np.dtype("float32")),
    "_extract_iq_chunks": ({"waveform": b"\x01\x00\x02\x00\x03\x00\x04\x00"}, 1, 0),
}


@pytest.mark.parametrize("name", sorted(_DEPRECATED_HELPER_CALLS))
def test_deprecated_050_sample_helpers_warn(name):
    args = _DEPRECATED_HELPER_CALLS[name]
    with pytest.warns(DeprecationWarning, match=name):
        result = getattr(wv.Load, name)(*args)
    assert result is not None


def test_legacy_block_layout_reads_multichannel_without_spec_warning(
    reference_iqtar_file_name_multi_channel,
):
    path = reference_iqtar_file_name_multi_channel
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        legacy = iqtar.Load().load(path, legacy_block_layout=True)
    assert not [w for w in caught if "legacy_block_layout" in str(w.message)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        default = iqtar.Load().load(path)
    assert len(legacy.storages) == len(default.storages) == 2
    assert not np.array_equal(legacy.storages[0].data, default.storages[0].data)


def test_legacy_prepare_data_override_rejects_non_default_rounding():
    from RsWaveform.wv.save import Save as WvSave

    class LegacySave(WvSave):
        @staticmethod
        def _prepare_data(data, scale=32768):  # ty: ignore[incompatible-method-override]
            return WvSave._prepare_data(data, scale)

    parent = RsWaveform.legacy.ParentStorage()
    parent.storages[0].data = np.ones(4, dtype=np.complex64)
    parent.storages[0].meta["clock"] = 1e6
    with pytest.raises(TypeError, match="without a 'rounding' parameter"):
        LegacySave().save(io.BytesIO(), parent, rounding="half_even")
    LegacySave().save(io.BytesIO(), parent)
