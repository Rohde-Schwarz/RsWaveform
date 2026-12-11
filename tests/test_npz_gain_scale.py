"""npz stores no gain: gain and scale warn and are ignored, as in convert."""

from __future__ import annotations

import io
import typing
import warnings

import numpy as np
import pytest

from RsWaveform import WaveformItem, convert, npz, write_many
from RsWaveform.legacy import RsWaveform
from RsWaveform.legacy.parent_storage import ParentStorage
from RsWaveform.legacy.storage import Storage

SAMPLES = np.array([0.5 + 0.25j, -0.75j, 0.1 - 0.9j], dtype=np.complex64)


def _parent() -> ParentStorage:
    storage = Storage()
    storage.data = SAMPLES
    storage.meta.update({"clock": 1e6})
    parent = ParentStorage()
    parent.storages = [storage]
    return parent


def _loaded_samples(buf: io.BytesIO) -> np.ndarray:
    buf.seek(0)
    return npz.Load().load(buf).storages[0].data


def test_gain_is_accepted_as_keyword_and_warns_then_is_ignored():
    buf = io.BytesIO()
    with pytest.warns(UserWarning, match="gain"):
        npz.Save().save(buf, _parent(), gain=0.5)
    np.testing.assert_array_equal(_loaded_samples(buf), SAMPLES)


def test_scale_warns_and_is_ignored():
    buf = io.BytesIO()
    with pytest.warns(UserWarning, match="scale"):
        npz.Save().save(buf, _parent(), 32768.0)
    np.testing.assert_array_equal(_loaded_samples(buf), SAMPLES)


def test_gain_is_keyword_only():
    # Typed as Any: the test calls with a deliberately invalid positional gain.
    saver: typing.Any = npz.Save()
    with pytest.raises(TypeError):
        saver.save(io.BytesIO(), _parent(), 1.0, 0.5)


def test_default_save_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        npz.Save().save(io.BytesIO(), _parent())
        npz.Save().save(io.BytesIO(), _parent(), 1.0, gain=1.0)


def test_convert_to_npz_warns_and_ignores_gain(tmp_path):
    source = tmp_path / "source.wv"
    wf = RsWaveform()
    wf.data[0] = SAMPLES
    wf.meta[0]["clock"] = 1e6
    wf.save(str(source))
    target = tmp_path / "out.npz"
    with pytest.warns(UserWarning, match="gain"):
        convert(source, target, save_options={"gain": 0.5})
    written = npz.Load().load(str(target)).storages[0].data
    np.testing.assert_array_equal(written, RsWaveform(file=str(source)).data[0])


def test_write_many_npz_warns_and_ignores_gain(tmp_path):
    item: WaveformItem = {"data": SAMPLES, "meta": {"clock": 1e6}}
    with pytest.warns(UserWarning, match="gain"):
        write_many([(tmp_path / "out.npz", item)], gain=0.5)
    np.testing.assert_array_equal(
        npz.Load().load(str(tmp_path / "out.npz")).storages[0].data, SAMPLES
    )
