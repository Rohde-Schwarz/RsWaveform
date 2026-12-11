"""Default scale of RsWaveform.save() is left to the saver."""

from __future__ import annotations

import numpy as np
import pytest

from RsWaveform import iqtar, iqw
from RsWaveform.legacy import RsWaveform
from RsWaveform.legacy.meta.defaults import DEFAULT_CLOCK_HZ

IQ = np.array([0.5 + 0.25j, -0.75 + 0.1j], dtype=np.complex64)


@pytest.mark.parametrize(
    "load,save,name",
    [
        (iqw.Load, iqw.Save, "a.iqw"),
        (iqtar.Load, iqtar.Save, "a.iq.tar"),
    ],
)
def test_base_save_without_scale_keeps_float_samples(tmp_path, load, save, name):
    path = tmp_path / name
    wf = RsWaveform(load=load, save=save)
    wf.data[0] = IQ
    wf.meta[0]["clock"] = DEFAULT_CLOCK_HZ
    wf.save(str(path))

    back = RsWaveform(load=load, file=str(path))
    np.testing.assert_allclose(back.data[0], IQ, atol=1e-6)
