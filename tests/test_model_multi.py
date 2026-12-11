"""Behavior of the multi-part collections, written from ADR 0001.

The contract: ``MultiSegmentWaveform`` holds segments that may differ in length and
clock. ``MultiChannelWaveform`` holds channels that must share one length and one clock,
compared as float values. Both keep their parts and metadata as given, check them when
they are built, merge the file metadata into the parts in ``split()`` with the part's
own keys winning, and compare by type, metadata and parts. ``join()`` builds a
collection of the receiving class from any iterable of parts.
"""

import dataclasses
from typing import Any

import numpy as np
import pytest

from RsWaveform.legacy.meta.defaults import DefaultClock
from RsWaveform.model.meta_types import WvsMeta
from RsWaveform.model.multi import MultiChannelWaveform, MultiSegmentWaveform
from RsWaveform.model.waveform import Waveform

COLLECTIONS = [MultiSegmentWaveform, MultiChannelWaveform]


def _iq(count: int = 4, offset: int = 0) -> np.ndarray:
    return (np.arange(count, dtype=np.complex64) + offset).astype(np.complex64)


def _part(count: int = 4, clock: Any = 1e6, offset: int = 0, meta=None) -> Waveform:
    return Waveform(_iq(count, offset), clock, {} if meta is None else meta)


# --------------------------------------------------------------------------- #
# Construction: fields, storage, defaults
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_stores_the_part_objects_in_a_tuple_and_keeps_the_meta_dict_as_given(
    collection,
):
    parts = [_part(), _part(offset=1)]
    meta: dict[str, Any] = {"comment": "file"}

    built = collection(parts, meta)

    assert isinstance(built.parts, tuple)
    assert built.parts == tuple(parts)
    assert built.parts[0] is parts[0]
    assert built.meta is meta


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_changing_the_list_that_was_given_does_not_change_the_collection(collection):
    parts = [_part()]
    built = collection(parts)

    parts.append(_part())

    assert len(built) == 1


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_parts_is_read_only(collection):
    built = collection([_part()])

    with pytest.raises(AttributeError, match="read-only"):
        built.parts = (_part(),)
    with pytest.raises(AttributeError):
        del built.parts
    assert len(built) == 1


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_the_other_field_can_still_be_replaced(collection):
    built = collection([_part()])
    new_meta = {"comment": "new"}

    built.meta = new_meta

    assert built.meta is new_meta


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_other_attributes_can_be_set_and_deleted(collection):
    built = collection([_part()])

    built.note = "x"  # type: ignore[attr-defined]
    assert built.note == "x"  # type: ignore[attr-defined]
    del built.note  # type: ignore[attr-defined]
    assert not hasattr(built, "note")


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_there_is_no_parts_underscore_keyword_and_parts_is_not_a_method(collection):
    part = _part()

    with pytest.raises(TypeError):
        collection(parts_=[part])
    assert collection([part]).parts == (part,)
    assert not callable(collection([part]).parts)


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_dataclasses_replace_builds_a_new_checked_collection(collection):
    built = collection([_part()], {"comment": "file"})

    other = dataclasses.replace(built, parts=[_part(), _part(offset=1)])

    assert len(other) == 2
    assert other.meta == {"comment": "file"}
    assert len(built) == 1
    with pytest.raises(ValueError, match="at least one part"):
        dataclasses.replace(built, parts=[])


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_meta_defaults_to_a_fresh_empty_dict(collection):
    first = collection([_part()])
    second = collection([_part()])

    assert first.meta == {}
    first.meta["comment"] = "only first"

    assert first.meta is not second.meta
    assert "comment" not in second.meta


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_a_single_part_is_accepted(collection):
    built = collection([_part()])

    assert len(built) == 1


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_a_tuple_of_parts_is_accepted(collection):
    part = _part()

    assert collection((part,)).parts == (part,)


@pytest.mark.parametrize("collection", COLLECTIONS)
@pytest.mark.parametrize(
    "bad", [iter([_part()]), {"a": _part()}, "text", None, _part()]
)
def test_parts_that_are_not_a_list_or_a_tuple_are_rejected(collection, bad):
    with pytest.raises(TypeError, match="parts must be a list or a tuple"):
        collection(bad)


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_a_part_that_is_not_a_waveform_is_rejected_with_its_index(collection):
    with pytest.raises(TypeError, match="part 1"):
        collection([_part(), _iq()])


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_meta_that_is_not_a_dict_is_rejected(collection):
    with pytest.raises(TypeError, match="meta"):
        collection([_part()], [("comment", "x")])


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_an_empty_list_of_parts_is_rejected(collection):
    with pytest.raises(ValueError, match="at least one part"):
        collection([])


# --------------------------------------------------------------------------- #
# Segments: lengths and clocks may differ
# --------------------------------------------------------------------------- #


def test_segments_may_differ_in_length_and_clock():
    segments = MultiSegmentWaveform([_part(4, 1e6), _part(9, 2.5e6), _part(1, 3e9)])

    assert [len(part.iq) for part in segments] == [4, 9, 1]
    assert [part.clock for part in segments] == [1e6, 2.5e6, 3e9]


# --------------------------------------------------------------------------- #
# Channels: equal length and equal clock
# --------------------------------------------------------------------------- #


def test_channels_with_equal_length_and_clock_are_accepted():
    channels = MultiChannelWaveform([_part(6, 1e6, 0), _part(6, 1e6, 10)])

    assert len(channels) == 2


def test_channels_with_zero_samples_and_equal_clock_are_accepted():
    channels = MultiChannelWaveform([_part(0, 1e6), _part(0, 1e6)])

    assert len(channels) == 2


def test_channel_with_a_different_length_is_rejected_and_named():
    with pytest.raises(ValueError, match="channel 1 has 5 samples, channel 0 has 4"):
        MultiChannelWaveform([_part(4, 1e6), _part(5, 1e6)])


def test_every_channel_is_compared_with_the_first_channel():
    with pytest.raises(ValueError, match="channel 2 has 3 samples"):
        MultiChannelWaveform([_part(4, 1e6), _part(4, 1e6), _part(3, 1e6)])


def test_channel_with_a_different_clock_is_rejected_and_named():
    with pytest.raises(ValueError, match="channel 1 has clock"):
        MultiChannelWaveform([_part(4, 1e6), _part(4, 2e6)])


def test_length_is_checked_before_clock():
    with pytest.raises(ValueError, match="samples"):
        MultiChannelWaveform([_part(4, 1e6), _part(5, 2e6)])


@pytest.mark.parametrize(
    "clock",
    [1_000_000, np.float32(1e6), np.float64(1e6), 1e6, DefaultClock(1e6)],
)
def test_clocks_with_the_same_float_value_are_equal(clock):
    channels = MultiChannelWaveform([_part(4, 1e6), _part(4, clock)])

    assert len(channels) == 2


def test_a_clock_one_float64_step_away_is_a_different_clock():
    nearby = float(np.nextafter(1e6, np.inf))

    with pytest.raises(ValueError, match="clock"):
        MultiChannelWaveform([_part(4, 1e6), _part(4, nearby)])


def test_float32_clock_is_compared_with_the_float64_value_it_stores():
    # float32(1e6 + 0.1) stores 1000000.125, which is not the float64 value 1000000.1.
    # The check compares float(a) == float(b), so the two clocks are different.
    stored = np.float32(1e6 + 0.1)

    with pytest.raises(ValueError, match="clock"):
        MultiChannelWaveform([_part(4, stored), _part(4, 1e6 + 0.1)])


def test_the_clock_check_does_not_change_the_stored_clock_objects():
    stored_default = DefaultClock(1e6)

    channels = MultiChannelWaveform([_part(4, stored_default), _part(4, 1e6)])

    assert channels[0].clock is stored_default


def test_segments_do_not_check_the_clock_or_length_of_other_parts():
    MultiSegmentWaveform([_part(4, np.float32(1e6)), _part(4, 1e6 + 0.1)])


def test_integer_clocks_that_round_to_one_float64_form_a_valid_channel_pair():
    """One clock rule: ``10**17 + 1`` and ``1e17`` are the same float64 value.

    The channel rule compares ``float(a) == float(b)``, so the pair is accepted.
    ``Waveform`` equality uses the same rule; see the next test.
    """
    channels = MultiChannelWaveform([_part(4, 10**17 + 1), _part(4, 1e17)])

    assert len(channels) == 2


def test_waveform_equality_treats_integer_clocks_that_round_together_as_equal():
    """One clock rule: ``Waveform`` equality compares the clocks as float64 values.

    The same pair as in the channel test above is equal as waveforms, so the two
    rules agree.
    """
    assert _part(4, 10**17 + 1) == _part(4, 1e17)


def test_float32_clock_is_unequal_to_its_float64_source_in_both_rules():
    """One clock rule: a float32 clock compares with the float64 value it stores.

    ``np.float32(1e6 + 0.1)`` stores 1000000.125, so it is not the float64 value
    1000000.1. The channel rule rejects the pair, and ``Waveform`` equality reports
    the two waveforms as unequal.
    """
    stored = np.float32(1e6 + 0.1)

    assert _part(4, stored) != _part(4, 1e6 + 0.1)
    with pytest.raises(ValueError, match="clock"):
        MultiChannelWaveform([_part(4, stored), _part(4, 1e6 + 0.1)])


# --------------------------------------------------------------------------- #
# join(): the receiving class, the parts and the metadata
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_join_returns_an_instance_of_the_receiving_class(collection):
    joined = collection.join([_part()])

    assert type(joined) is collection


def test_join_keeps_the_part_objects_in_the_given_order():
    first, second = _part(4, 1e6), _part(4, 1e6, offset=10)

    joined = MultiChannelWaveform.join([first, second])

    assert joined[0] is first
    assert joined[1] is second


def test_join_accepts_any_iterable_of_parts():
    parts = [_part(), _part(offset=1)]

    joined = MultiSegmentWaveform.join(part for part in parts)

    assert list(joined) == parts


def test_join_without_meta_gives_a_fresh_empty_dict():
    first = MultiSegmentWaveform.join([_part()])
    second = MultiSegmentWaveform.join([_part()])

    assert first.meta == {}
    assert first.meta is not second.meta


def test_join_stores_the_given_meta_dict_as_is():
    meta: WvsMeta = {"comment": "file"}

    joined = MultiSegmentWaveform.join([_part()], meta)

    assert joined.meta is meta


def test_join_with_no_parts_is_rejected():
    with pytest.raises(ValueError, match="at least one part"):
        MultiSegmentWaveform.join([])


def test_join_applies_the_channel_rules():
    with pytest.raises(ValueError, match="channel 1"):
        MultiChannelWaveform.join([_part(4, 1e6), _part(4, 2e6)])


def test_join_does_not_apply_channel_rules_to_segments():
    joined = MultiSegmentWaveform.join([_part(4, 1e6), _part(7, 2e6)])

    assert len(joined) == 2


def test_join_rejects_a_non_iterable_argument_with_type_error():
    not_iterable: Any = None
    with pytest.raises(TypeError):
        MultiSegmentWaveform.join(not_iterable)


def test_join_rejects_a_part_that_is_not_a_waveform():
    arrays: Any = [np.zeros(2, dtype=np.complex64)]
    with pytest.raises(TypeError, match="part 0"):
        MultiSegmentWaveform.join(arrays)


# --------------------------------------------------------------------------- #
# Sequence access
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_len_and_iteration_follow_the_part_order(collection):
    parts = [_part(offset=0), _part(offset=5), _part(offset=9)]
    built = collection.join(parts)

    assert len(built) == 3
    assert list(built) == parts


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_index_access_returns_the_part_and_negative_indices_count_from_the_end(
    collection,
):
    parts = [_part(offset=0), _part(offset=5)]
    built = collection.join(parts)

    assert built[0] is parts[0]
    assert built[-1] is parts[1]


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_a_bool_index_is_rejected_with_type_error(collection):
    """A bool is an int in Python, but it is not a valid index here.

    Bool indices are removed in 1.0, so they are refused now.
    """
    built = collection.join([_part(offset=0), _part(offset=5)])

    with pytest.raises(TypeError, match="bool"):
        built[True]
    with pytest.raises(TypeError, match="bool"):
        built[False]


@pytest.mark.parametrize("collection", COLLECTIONS)
@pytest.mark.parametrize(
    "index", [slice(0, 1), slice(None, None, -1), 1.0, "0"], ids=repr
)
def test_a_non_integer_index_is_rejected_with_type_error(collection, index):
    """A slice is refused: ``__getitem__`` returns one part, so the index is an int."""
    built = collection.join([_part(offset=0), _part(offset=5)])

    with pytest.raises(TypeError):
        built[index]


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_a_numpy_integer_index_selects_the_part(collection):
    parts = [_part(offset=0), _part(offset=5)]
    built = collection.join(parts)

    assert built[np.int64(1)] is parts[1]
    assert built[np.int32(-2)] is parts[0]


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_index_out_of_range_raises_index_error(collection):
    built = collection.join([_part()])

    with pytest.raises(IndexError):
        built[1]
    with pytest.raises(IndexError):
        built[-2]


def test_parts_are_the_parts_in_order_as_a_tuple_of_the_same_objects():
    first, second = _part(4, 1e6), _part(4, 1e6, offset=3)
    channels = MultiChannelWaveform([first, second], {"comment": "file"})

    parts = channels.parts

    assert isinstance(parts, tuple)
    assert parts[0] is first
    assert parts[1] is second


def test_parts_does_not_merge_the_file_metadata():
    part = _part(meta={"clock_tag": 1})
    segments = MultiSegmentWaveform([part], {"comment": "file"})

    assert segments.parts[0].meta == {"clock_tag": 1}


def test_parts_is_the_same_tuple_on_each_access():
    segments = MultiSegmentWaveform([_part()])

    assert segments.parts is segments.parts


# --------------------------------------------------------------------------- #
# split(): file metadata merged into each part
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_split_returns_one_waveform_per_part_in_order(collection):
    parts = [_part(offset=0), _part(offset=3)]
    built = collection.join(parts)

    pieces = built.split()

    assert len(pieces) == 2
    assert all(isinstance(piece, Waveform) for piece in pieces)
    assert [piece.iq[0] for piece in pieces] == [parts[0].iq[0], parts[1].iq[0]]


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_split_adds_the_file_metadata_to_every_part(collection):
    built = collection.join(
        [_part(meta={"clock_tag": 1}), _part(meta={})], {"comment": "file"}
    )

    pieces = built.split()

    assert pieces[0].meta == {"comment": "file", "clock_tag": 1}
    assert pieces[1].meta == {"comment": "file"}


def test_a_part_key_wins_over_the_same_file_key():
    built = MultiSegmentWaveform.join(
        [_part(meta={"comment": "segment"})], {"comment": "file"}
    )

    assert built.split()[0].meta == {"comment": "segment"}


def test_split_meta_is_a_new_dict_per_part():
    built = MultiSegmentWaveform.join([_part(), _part()], {"comment": "file"})

    first, second = built.split()
    first.meta["comment"] = "changed"

    assert second.meta == {"comment": "file"}
    assert built.meta == {"comment": "file"}
    assert built[0].meta == {}


def test_split_keeps_the_sample_arrays_and_clock_objects_without_a_copy():
    first, second = _part(4, DefaultClock(1e6)), _part(4, 1e6)
    built = MultiChannelWaveform.join([first, second])

    pieces = built.split()

    assert pieces[0].iq is first.iq
    assert pieces[1].iq is second.iq
    assert pieces[0].clock is first.clock
    assert pieces[1].clock is second.clock


def test_split_does_not_change_the_collection():
    built = MultiSegmentWaveform.join([_part()], {"comment": "file"})
    before = (list(built.parts), dict(built.meta), built[0].meta)

    built.split()

    assert (list(built.parts), dict(built.meta), built[0].meta) == before
    assert "comment" not in built[0].meta


def test_split_shares_nested_metadata_values_with_the_collection():
    """The merge is shallow: nested values are the same objects, not copies."""
    table: list[int] = [1, 2]
    built = MultiSegmentWaveform.join([_part()], {"table": table})

    piece = built.split()[0]
    piece.meta["table"].append(3)

    assert piece.meta["table"] is table
    assert table == [1, 2, 3]
    assert built.meta["table"] is table


def test_split_shares_nested_values_of_the_part_metadata_too():
    """A nested value of the part's own meta is shared with the split piece."""
    nested: dict[str, int] = {"gain": 1}
    part = _part(meta={"settings": nested})
    built = MultiSegmentWaveform.join([part], {"comment": "file"})

    piece = built.split()[0]
    piece.meta["settings"]["gain"] = 2

    assert part.meta["settings"]["gain"] == 2
    assert nested["gain"] == 2


def test_split_returns_plain_waveforms_for_a_subclass_part():
    class TaggedWaveform(Waveform):
        """A subclass of the model that adds nothing for this test."""

    part = TaggedWaveform(_iq(), 1e6, {"comment": "tagged"})
    built = MultiSegmentWaveform.join([part])

    piece = built.split()[0]

    assert type(piece) is Waveform
    assert built.parts[0] is part
    assert type(built.parts[0]) is TaggedWaveform


def test_join_of_parts_and_meta_round_trips_to_an_equal_collection():
    built = MultiSegmentWaveform.join(
        [_part(offset=1), _part(offset=2)], {"comment": "f"}
    )

    rebuilt = MultiSegmentWaveform.join(built.parts, built.meta)

    assert rebuilt == built


def test_join_of_split_parts_does_not_round_trip_to_the_original():
    """The merged file keys stay on the parts, so the rebuilt parts differ."""
    built = MultiSegmentWaveform.join(
        [_part(offset=1), _part(offset=2)], {"comment": "f"}
    )

    rebuilt = MultiSegmentWaveform.join(built.split(), built.meta)

    assert rebuilt != built
    assert rebuilt.meta == built.meta
    assert rebuilt[0].meta == {"comment": "f"}
    assert built[0].meta == {}


def test_split_with_no_file_metadata_gives_equal_parts():
    part = _part(meta={"comment": "segment"})
    built = MultiSegmentWaveform.join([part])

    assert built.split() == [part]


# --------------------------------------------------------------------------- #
# Equality
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_collections_with_equal_parts_and_meta_are_equal(collection):
    first = collection.join([_part(offset=1)], {"comment": "file"})
    second = collection.join([_part(offset=1)], {"comment": "file"})

    assert first == second
    assert not (first != second)


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_different_file_meta_is_not_equal(collection):
    first = collection.join([_part()], {"comment": "a"})
    second = collection.join([_part()], {"comment": "b"})

    assert first != second


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_different_part_count_is_not_equal(collection):
    first = collection.join([_part()])
    second = collection.join([_part(), _part()])

    assert first != second


@pytest.mark.parametrize("collection", COLLECTIONS)
def test_parts_are_compared_in_order(collection):
    first_part, second_part = _part(offset=0), _part(offset=5)

    forward = collection.join([first_part, second_part])
    backward = collection.join([second_part, first_part])

    assert forward != backward


def test_a_segment_and_a_channel_collection_with_the_same_parts_are_not_equal():
    parts = [_part(4, 1e6)]

    assert MultiSegmentWaveform.join(parts) != MultiChannelWaveform.join(parts)


def test_comparison_with_another_kind_of_object_is_not_equal():
    built = MultiSegmentWaveform.join([_part()])

    assert built != [built[0]]
    assert built != object()


def test_meta_with_arrays_compares_without_raising():
    first = MultiSegmentWaveform.join([_part()], {"table": np.arange(3)})
    second = MultiSegmentWaveform.join([_part()], {"table": np.arange(3)})
    other = MultiSegmentWaveform.join([_part()], {"table": np.arange(4)})

    assert first == second
    assert first != other


def test_nan_in_file_meta_equals_nan():
    first = MultiSegmentWaveform.join([_part()], {"rms": float("nan")})
    second = MultiSegmentWaveform.join([_part()], {"rms": float("nan")})

    assert first == second


def test_collections_are_unhashable():
    with pytest.raises(TypeError):
        hash(MultiSegmentWaveform.join([_part()]))
    with pytest.raises(TypeError):
        hash(MultiChannelWaveform.join([_part()]))
