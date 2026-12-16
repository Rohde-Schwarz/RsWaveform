"""The 0.5.x helper shims of ``wv.Load`` and ``utility.fake_jit`` are removed in 1.0."""

from __future__ import annotations

import importlib.util

import pytest

from RsWaveform import wv

REMOVED_HELPERS = [
    "_extract_iq_chunks",
    "_fix_to_double",
    "_extract_pairs",
    "_read_chunks",
    "_create_regex_pattern",
    "_get_regex_mwv_comment_tokens",
    "_create_regex_mwv_comment_pattern",
    "_extract_mwv_comments",
]


@pytest.mark.parametrize("name", REMOVED_HELPERS)
def test_the_050_helpers_of_wv_load_and_fake_jit_are_removed(name):
    assert not hasattr(wv.Load, name)
    assert importlib.util.find_spec("RsWaveform.utility.fake_jit") is None
