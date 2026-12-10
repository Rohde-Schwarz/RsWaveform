"""Behavior of ``WaveformLike``: what a waveform-like object offers at runtime.

Every model type returns its parts as a sequence of ``Waveform``. A single
``Waveform`` is its own only part.
"""

import numpy as np
import pytest

from RsWaveform.model.multi import MultiChannelWaveform, MultiSegmentWaveform
from RsWaveform.model.protocol import WaveformLike
from RsWaveform.model.waveform import Waveform


def _waveform(clock: float = 1e6, length: int = 4) -> Waveform:
    return Waveform(np.zeros(length, dtype=np.complex64), clock)


def _all_model_objects() -> list[WaveformLike]:
    part = _waveform()
    return [
        part,
        MultiSegmentWaveform([part, _waveform(2e6, 8)]),
        MultiChannelWaveform([part, _waveform()]),
    ]


class TestWaveformParts:
    def test_waveform_is_its_own_only_part(self):
        waveform = _waveform()

        parts = waveform.parts

        assert len(parts) == 1
        assert parts[0] is waveform

    def test_waveform_parts_is_a_read_only_tuple_that_holds_only_itself(self):
        waveform = _waveform()

        assert waveform.parts == (waveform,)
        with pytest.raises(AttributeError):
            waveform.parts = ()  # ty: ignore[invalid-assignment]
        assert not callable(waveform.parts)

    def test_waveform_subclass_is_its_own_part(self):
        class Tagged(Waveform):
            pass

        tagged = Tagged(np.zeros(2, dtype=np.complex64), 1e6)

        assert tagged.parts[0] is tagged

    def test_collection_parts_are_the_stored_part_objects(self):
        first, second = _waveform(), _waveform()

        parts = MultiChannelWaveform([first, second]).parts

        assert parts[0] is first
        assert parts[1] is second


class TestWaveformLikeRuntime:
    @pytest.mark.parametrize(
        "model", _all_model_objects(), ids=lambda m: type(m).__name__
    )
    def test_model_types_are_instances_of_the_protocol(self, model):
        assert isinstance(model, WaveformLike)

    @pytest.mark.parametrize(
        "model", _all_model_objects(), ids=lambda m: type(m).__name__
    )
    def test_parts_yield_waveforms(self, model):
        parts = model.parts

        assert len(parts) >= 1
        assert all(isinstance(part, Waveform) for part in parts)

    @pytest.mark.parametrize(
        "other", [object(), np.zeros(4, dtype=np.complex64), [1, 2], "abc", None]
    )
    def test_unrelated_objects_are_not_instances(self, other):
        assert not isinstance(other, WaveformLike)

    def test_any_object_with_parts_and_save_satisfies_the_protocol(self):
        class Duck:
            @property
            def parts(self):
                return (_waveform(),)

            def save(self, target, **options):
                raise NotImplementedError

        assert isinstance(Duck(), WaveformLike)

    def test_an_object_with_parts_but_no_save_does_not_satisfy_the_protocol(self):
        class OnlyParts:
            @property
            def parts(self):
                return (_waveform(),)

        assert not isinstance(OnlyParts(), WaveformLike)
