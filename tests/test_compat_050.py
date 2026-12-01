"""Pin the 0.5.x public surface; these must keep passing through 0.6.x."""

from __future__ import annotations

import inspect
import io
import warnings

import numpy as np

import RsWaveform
from RsWaveform import iqtar, iqw, npz, wv

WV_META_KEYS = {
    "type", "copyright", "comment", "clock", "marker", "control_length",
    "control_list", "rms", "peak", "samples", "reflevel", "date",
    "encryption_flag",
}  # fmt: skip


def test_import_surface():
    for name in ("RsWaveform", "Iqw", "IqTar", "calculate_par", "calculate_peak",
                 "calculate_rms", "normalize", "convert_to_db", "Meta",
                 "ParentStorage", "LoadInterface", "SaveInterface"):  # fmt: skip
        assert hasattr(RsWaveform, name), name
    for module in (wv, iqw, iqtar, npz):
        assert inspect.isclass(module.Load) and inspect.isclass(module.Save)


def test_constructor_and_save_signatures():
    params = list(inspect.signature(RsWaveform.RsWaveform.__init__).parameters)
    assert params[:7] == ["self", "load", "save", "file", "nr_samples",
                          "samples_offset", "only_meta_data"]  # fmt: skip
    save_params = list(inspect.signature(RsWaveform.RsWaveform.save).parameters)
    assert save_params[:3] == ["self", "file", "scale"]  # extra options are additive


def test_wv_load_shape_dtype_and_meta(reference_waveform_file_name):
    wf = RsWaveform.RsWaveform(file=reference_waveform_file_name)
    assert wf.data[0].dtype == np.complex64
    assert WV_META_KEYS <= set(wf.meta[0].keys())
    assert wf.meta[0]["clock"] == 100e6
    assert wf.meta[0]["comment"] == "Test waveform file"


def test_mwv_load_segments(reference_waveform_mwv_file_name):
    wf = RsWaveform.RsWaveform(file=reference_waveform_mwv_file_name)
    assert len(wf.parent_storage.storages) == 2
    assert wf.meta[1]["clock"] == 200e6


def test_iqtar_load_meta_keys(reference_iqtar_file_name):
    wf = RsWaveform.IqTar(file=reference_iqtar_file_name)
    assert wf.data[0].dtype == np.complex64
    assert {"clock", "scalingfactor", "datatype", "format"} <= set(wf.meta[0].keys())


def test_tobytes_frombytes_roundtrip_shape(reference_waveform_file_name):
    wf = RsWaveform.RsWaveform(file=reference_waveform_file_name)
    other = RsWaveform.RsWaveform()
    other.frombytes(wf.tobytes())
    assert other.data[0].shape == wf.data[0].shape
    assert other.meta[0]["clock"] == wf.meta[0]["clock"]


def test_io_objects_accepted(reference_waveform_file_name):
    with open(reference_waveform_file_name, "rb") as fh:
        wf = RsWaveform.RsWaveform(file=io.BytesIO(fh.read()))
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
    """rsg-waveform 0.2 overrides these private hooks; they must keep working."""
    from RsWaveform.wv.load import Load as WvLoad
    from RsWaveform.wv.save import Save as WvSave

    class LegacySave(WvSave):
        @staticmethod
        def _prepare_data(data, scale=32768):  # ty: ignore[incompatible-method-override]
            prepared = WvSave._prepare_data(data, scale)
            data.meta["encryption_flag"] = True  # set while preparing, as rsg does
            return (prepared ^ 0x1111).astype(np.int16)

    class LegacyLoad(WvLoad):
        @staticmethod
        def _extract_iq(tags):  # ty: ignore[incompatible-method-override]
            if tags.get("encryption_flag"):
                raw = np.frombuffer(tags["waveform"], dtype=np.int16) ^ 0x1111
                tags["waveform"] = raw.astype(np.int16).tobytes()
            return WvLoad._extract_iq(tags)

    wf = RsWaveform.RsWaveform(load=LegacyLoad, save=LegacySave)
    wf.data[0] = np.array([0.25 + 0.5j, -0.5 + 0.0j], dtype=np.complex64)
    wf.meta[0]["clock"] = 1e6
    content = wf.tobytes()
    assert b"{WWAVEFORM-" in content
    other = RsWaveform.RsWaveform(load=LegacyLoad, save=LegacySave)
    other.frombytes(content)
    np.testing.assert_allclose(other.data[0], wf.data[0], atol=1e-4)
