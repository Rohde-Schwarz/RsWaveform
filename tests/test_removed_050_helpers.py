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
def test_the_050_helpers_of_wv_load_are_removed(name):
    assert not hasattr(wv.Load, name)


def test_the_fake_jit_module_is_removed():
    assert importlib.util.find_spec("RsWaveform.utility.fake_jit") is None


def test_a_subclass_that_overrides_extract_iq_chunks_raises_type_error():
    # The 0.5 hook would be silently ignored by load_in_chunks, so the class is refused.
    with pytest.raises(TypeError, match=r"_extract_iq_chunks.*removed in 1\.0") as info:

        class OldLoader(wv.Load):
            def _extract_iq_chunks(self, *args, **kwargs):
                return None

    assert "_extract_iq" in str(info.value)


def test_a_subclass_that_overrides_extract_iq_is_still_accepted():
    class PayloadLoader(wv.Load):
        @staticmethod
        def _extract_iq(tags, dtype=None):
            return wv.Load._extract_iq(tags, dtype)

    assert issubclass(PayloadLoader, wv.Load)
