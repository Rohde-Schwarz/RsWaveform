"""``bool`` indices of ``wf.data`` and ``wf.meta`` are removed in 1.0: they raise."""

from __future__ import annotations

import pytest

from RsWaveform.legacy import RsWaveform


def test_a_bool_index_raises_type_error_with_a_hint_to_use_int(
    reference_waveform_file_name,
):
    wf = RsWaveform(file=reference_waveform_file_name)
    with pytest.raises(TypeError, match="use an int"):
        wf.data[True]
    with pytest.raises(TypeError, match="use an int"):
        wf.meta[False]
    with pytest.raises(TypeError, match="use an int"):
        wf.data[True] = wf.data[0]
