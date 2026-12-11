"""Constructor keyword handling of RsWaveform (metadata keywords)."""

from __future__ import annotations

import warnings

import pytest

import RsWaveform


def test_misspelled_keyword_warns_and_is_still_stored():
    with pytest.warns(UserWarning, match="nr_sample"):
        wf = RsWaveform.legacy.RsWaveform(nr_sample=10)
    assert wf.meta[0]["nr_sample"] == 10


def test_known_metadata_keywords_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wf = RsWaveform.legacy.RsWaveform(clock=2e6, comment="x", center_frequency=1e9)
    assert wf.meta[0]["clock"] == 2e6
