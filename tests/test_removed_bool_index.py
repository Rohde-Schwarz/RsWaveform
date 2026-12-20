"""``bool`` indices of ``wf.data`` and ``wf.meta`` are removed in 1.0: they raise
``ValueError``, like every other key that is not an ``int``."""

from __future__ import annotations

import pytest

from RsWaveform.legacy import RsWaveform


def test_a_bool_index_raises_value_error_with_a_hint_to_use_int(
    reference_waveform_file_name,
):
    wf = RsWaveform(file=reference_waveform_file_name)
    with pytest.raises(ValueError, match="bool keys are removed.*use an int"):
        wf.data[True]
    with pytest.raises(ValueError, match="bool keys are removed.*use an int"):
        wf.meta[False]
    with pytest.raises(ValueError, match="bool keys are removed.*use an int"):
        wf.data[True] = wf.data[0]
