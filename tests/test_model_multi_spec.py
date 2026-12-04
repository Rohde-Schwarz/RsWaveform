"""Spec tests for the multi-part collections (R05 of the 0.7 plan, ADR 0001).

The tests are written from the written contract only: ADR 0001, the R05 entry of the
plan, the plan addendum and the description of the pull request that adds the
collections. They use the public constructor, ``join``, ``split``, ``parts`` and
sequence access, and assert behavior. Nothing internal is mocked.

Rule sources, named in each test docstring:

* ADR: ``docs/adr/0001-lean-waveform-model.md``
* PLAN: the R05 entry and the model section of the 0.7/1.0 plan
* ADDENDUM: the notes from the R04 final review (channel clock equality)
* PR: the behavior section of the pull request that adds the collections
"""

import numpy as np
import pytest

from RsWaveform.meta.defaults import DefaultClock
from RsWaveform.model.multi import (
    MultiChannelWaveform,
    MultiSegmentWaveform,
    _WaveformCollection,
)
from RsWaveform.model.waveform import Waveform

BOTH_TYPES = [MultiSegmentWaveform, MultiChannelWaveform]
BOTH_IDS = ["segments", "channels"]


def make_part(length=4, clock=1e6, meta=None, dtype=np.complex64, offset=0.0):
    """Return a Waveform with deterministic samples."""
    iq = (np.arange(length) + offset + 1j * np.arange(length)).astype(dtype)
    return Waveform(iq=iq, clock=clock, meta={} if meta is None else meta)


@pytest.fixture(params=BOTH_TYPES, ids=BOTH_IDS)
def collection_type(request):
    """Run a test once per collection type."""
    return request.param


# --------------------------------------------------------------------------- #
# Types and shared base
# --------------------------------------------------------------------------- #


def test_adr_both_collection_types_share_one_base():
    """ADR: shared logic lives in _WaveformCollection; PLAN: two types on one base."""
    assert issubclass(MultiSegmentWaveform, _WaveformCollection)
    assert issubclass(MultiChannelWaveform, _WaveformCollection)


def test_adr_segments_and_channels_are_separate_types():
    """ADR: segments and channels are separate types because their rules differ."""
    assert not issubclass(MultiSegmentWaveform, MultiChannelWaveform)
    assert not issubclass(MultiChannelWaveform, MultiSegmentWaveform)


def test_pr_constructor_stores_parts_and_defaults_to_empty_meta(collection_type):
    """PR: built from parts_ (a list of Waveform) and meta (file metadata)."""
    part = make_part()
    collection = collection_type([part])
    assert collection.parts_ == [part]
    assert collection.meta == {}


def test_pr_constructor_accepts_keyword_arguments(collection_type):
    """PLAN: the fields are named parts_ and meta."""
    part = make_part()
    collection = collection_type(parts_=[part], meta={"comment": "file"})
    assert collection.parts_ == [part]
    assert collection.meta == {"comment": "file"}


def test_adr_default_meta_is_not_shared_between_instances(collection_type):
    """ADR/PLAN: meta has a default factory, so each instance gets its own dict."""
    first = collection_type([make_part()])
    second = collection_type([make_part()])
    first.meta["comment"] = "only first"
    assert second.meta == {}


# --------------------------------------------------------------------------- #
# join: the receiving class, any iterable, meta
# --------------------------------------------------------------------------- #


def test_pr_join_returns_instance_of_receiving_class(collection_type):
    """PR: join(parts, meta=None) returns an instance of the receiving class."""
    result = collection_type.join([make_part(), make_part()])
    assert type(result) is collection_type


def test_pr_join_returns_instance_of_a_subclass_when_called_on_it():
    """PR: join returns an instance of the receiving class (also for subclasses)."""

    class Sub(MultiChannelWaveform):
        pass

    assert type(Sub.join([make_part()])) is Sub


@pytest.mark.parametrize(
    "as_iterable",
    [list, tuple, iter, lambda items: (item for item in items)],
    ids=["list", "tuple", "iterator", "generator"],
)
def test_pr_join_accepts_any_iterable_of_parts(collection_type, as_iterable):
    """PR: join accepts any iterable of parts (list, tuple, iterator, generator)."""
    parts = [make_part(offset=0), make_part(offset=1), make_part(offset=2)]
    result = collection_type.join(as_iterable(parts))
    assert len(result) == 3
    assert list(result) == parts


def test_plan_join_without_meta_gives_empty_file_meta(collection_type):
    """PLAN: join(parts, meta: FileMeta | None = None); None means no file meta."""
    assert collection_type.join([make_part()]).meta == {}


def test_plan_join_without_meta_does_not_share_a_dict_between_results(
    collection_type,
):
    """ADR/PLAN: every collection owns its meta dict, including those from join."""
    first = collection_type.join([make_part()])
    second = collection_type.join([make_part()])
    first.meta["comment"] = "only first"
    assert second.meta == {}


def test_plan_join_stores_the_given_file_meta(collection_type):
    """PLAN: join(parts, meta) sets the file metadata of the result."""
    file_meta = {"comment": "file", "copyright": "R&S"}
    result = collection_type.join([make_part()], meta=file_meta)
    assert result.meta == file_meta


def test_plan_join_accepts_meta_as_second_positional_argument(collection_type):
    """PLAN: signature join(cls, parts, meta=None)."""
    result = collection_type.join([make_part()], {"comment": "file"})
    assert result.meta == {"comment": "file"}


def test_pr_join_keeps_part_order(collection_type):
    """PR: sequence access follows the order the parts were given in."""
    parts = [make_part(offset=3), make_part(offset=1), make_part(offset=2)]
    result = collection_type.join(parts)
    assert [p.iq[0] for p in result] == [3, 1, 2]


# --------------------------------------------------------------------------- #
# Sequence access and parts()
# --------------------------------------------------------------------------- #


def test_pr_len_counts_parts(collection_type):
    """PR: sequence access provides len."""
    assert len(collection_type([make_part(), make_part(), make_part()])) == 3


def test_pr_integer_indexing_returns_the_part_at_that_position(collection_type):
    """PR: sequence access provides integer indexing."""
    parts = [make_part(offset=0), make_part(offset=1)]
    collection = collection_type(parts)
    assert collection[0] == parts[0]
    assert collection[1] == parts[1]


def test_pr_negative_index_counts_from_the_end(collection_type):
    """PR: integer indexing is sequence-like, so -1 is the last part."""
    parts = [make_part(offset=0), make_part(offset=1)]
    assert collection_type(parts)[-1] == parts[1]


def test_pr_index_out_of_range_raises_index_error(collection_type):
    """PR: integer indexing is sequence-like, so an index past the end raises."""
    collection = collection_type([make_part()])
    with pytest.raises(IndexError):
        collection[1]


def test_pr_iteration_yields_the_parts_in_order(collection_type):
    """PR: sequence access provides iteration."""
    parts = [make_part(offset=0), make_part(offset=1), make_part(offset=2)]
    collection = collection_type(parts)
    assert list(collection) == parts


def test_pr_iteration_can_be_repeated(collection_type):
    """PR: iterating a collection is not one-shot."""
    collection = collection_type([make_part(), make_part()])
    assert list(collection) == list(collection)


def test_pr_parts_returns_a_tuple_of_the_stored_parts(collection_type):
    """PR: parts() is a tuple of the stored parts."""
    parts = [make_part(offset=0), make_part(offset=1)]
    collection = collection_type(parts)
    result = collection.parts()
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert result[0] is collection.parts_[0]
    assert result[1] is collection.parts_[1]


def test_pr_parts_does_not_merge_file_meta(collection_type):
    """PR: parts() returns the stored parts, not merged with the file meta."""
    collection = collection_type(
        [make_part(meta={"own": 1})], meta={"comment": "file", "own": 99}
    )
    assert collection.parts()[0].meta == {"own": 1}


def test_adr_changing_the_returned_parts_tuple_cannot_change_the_collection(
    collection_type,
):
    """PR: parts() is a tuple, so it is immutable and the collection stays intact."""
    collection = collection_type([make_part(), make_part()])
    result = collection.parts()
    with pytest.raises((TypeError, AttributeError)):
        result.append(make_part())  # type: ignore[attr-defined]
    assert len(collection) == 2


# --------------------------------------------------------------------------- #
# split: meta merge, part key wins, no copies, collection unchanged
# --------------------------------------------------------------------------- #


def test_pr_split_returns_one_waveform_per_part(collection_type):
    """PR: split() returns one Waveform per part."""
    collection = collection_type([make_part(), make_part(), make_part()])
    result = collection.split()
    assert len(result) == 3
    assert all(isinstance(part, Waveform) for part in result)


def test_adr_split_merges_file_meta_into_each_part(collection_type):
    """ADR: split() moves container metadata into each part."""
    collection = collection_type(
        [make_part(meta={"a": 1}), make_part(meta={"b": 2})],
        meta={"comment": "file", "copyright": "R&S"},
    )
    first, second = collection.split()
    assert first.meta == {"comment": "file", "copyright": "R&S", "a": 1}
    assert second.meta == {"comment": "file", "copyright": "R&S", "b": 2}


def test_adr_split_part_key_wins_over_file_key(collection_type):
    """ADR: a key already set on a part wins over the file meta during split()."""
    collection = collection_type(
        [make_part(meta={"comment": "part"})], meta={"comment": "file"}
    )
    assert collection.split()[0].meta["comment"] == "part"


def test_adr_split_part_key_wins_only_for_its_own_part(collection_type):
    """ADR: the part key wins per part; other parts still get the file value."""
    collection = collection_type(
        [make_part(meta={"comment": "part"}), make_part()], meta={"comment": "file"}
    )
    first, second = collection.split()
    assert first.meta["comment"] == "part"
    assert second.meta["comment"] == "file"


@pytest.mark.parametrize("held", [None, 0, "", False, []])
def test_pr_split_part_key_wins_even_for_a_falsy_value(collection_type, held):
    """PR: a key the part already holds wins, whatever value it holds."""
    collection = collection_type(
        [make_part(meta={"comment": held})], meta={"comment": "file"}
    )
    merged = collection.split()[0].meta["comment"]
    assert merged == held
    assert type(merged) is type(held)


def test_adr_split_with_empty_file_meta_keeps_part_meta(collection_type):
    """ADR: nothing to merge when the container holds no metadata."""
    collection = collection_type([make_part(meta={"a": 1})])
    assert collection.split()[0].meta == {"a": 1}


def test_adr_split_with_empty_part_meta_takes_the_file_meta(collection_type):
    """ADR: a part without keys receives all file keys."""
    collection = collection_type([make_part()], meta={"a": 1, "b": 2})
    assert collection.split()[0].meta == {"a": 1, "b": 2}


def test_pr_split_does_not_copy_samples(collection_type):
    """PR: samples are not copied by split(): the iq array is the same object."""
    first, second = make_part(offset=0), make_part(offset=1)
    result = collection_type([first, second], meta={"comment": "file"}).split()
    assert result[0].iq is first.iq
    assert result[1].iq is second.iq


def test_pr_split_samples_share_memory_with_the_source_array(collection_type):
    """PR: a write to the source array is visible in the split part (no copy)."""
    source = make_part()
    result = collection_type([source], meta={"comment": "file"}).split()
    source.iq[0] = 42 + 7j
    assert result[0].iq[0] == 42 + 7j
    assert np.shares_memory(result[0].iq, source.iq)


def test_pr_split_does_not_copy_clock_objects(collection_type):
    """PR: clock objects are not copied by split(); the type of the clock is kept."""
    clock = np.float32(2.5e6)
    result = collection_type([make_part(clock=clock)], meta={"x": 1}).split()
    assert result[0].clock is clock
    assert type(result[0].clock) is np.float32


def test_adr_split_keeps_the_default_clock_type(collection_type):
    """ADR: Waveform.clock keeps its type, so DefaultClock survives split()."""
    result = collection_type([make_part(clock=DefaultClock(1e9))]).split()
    assert type(result[0].clock) is DefaultClock


def test_pr_split_does_not_change_the_collection(collection_type):
    """PR: split() leaves the collection unchanged (file meta and part meta)."""
    collection = collection_type(
        [make_part(meta={"a": 1}), make_part(meta={"comment": "part"})],
        meta={"comment": "file", "copyright": "R&S"},
    )
    collection.split()
    assert collection.meta == {"comment": "file", "copyright": "R&S"}
    assert collection.parts()[0].meta == {"a": 1}
    assert collection.parts()[1].meta == {"comment": "part"}
    assert len(collection) == 2


def test_pr_split_can_run_twice_with_the_same_result(collection_type):
    """PR: split() has no side effect, so repeating it gives equal parts."""
    collection = collection_type([make_part(meta={"a": 1})], meta={"comment": "file"})
    assert collection.split() == collection.split()


def test_pr_split_returns_a_new_container_each_time(collection_type):
    """PR: the result of split() is its own list; changing it keeps the collection."""
    collection = collection_type([make_part(), make_part()])
    result = collection.split()
    result.clear()
    assert len(collection) == 2
    assert len(collection.split()) == 2


def test_pr_split_meta_dicts_are_isolated_from_the_collection(collection_type):
    """PR/ADR: changing meta of a split part does not change the collection."""
    collection = collection_type([make_part(meta={"a": 1})], meta={"comment": "file"})
    part = collection.split()[0]
    part.meta["a"] = 2
    part.meta["comment"] = "changed"
    part.meta["new"] = True
    assert collection.meta == {"comment": "file"}
    assert collection.parts()[0].meta == {"a": 1}


def test_pr_split_meta_dicts_are_isolated_from_the_file_meta(collection_type):
    """PR/ADR: changing the file meta after split() does not reach split parts."""
    collection = collection_type([make_part()], meta={"comment": "file"})
    part = collection.split()[0]
    collection.meta["comment"] = "changed"
    collection.meta["late"] = 1
    assert part.meta == {"comment": "file"}


def test_pr_split_meta_dicts_are_isolated_between_parts(collection_type):
    """PR/ADR: each split part owns its meta dict; parts do not share one."""
    collection = collection_type([make_part(), make_part()], meta={"comment": "f"})
    first, second = collection.split()
    first.meta["only_first"] = 1
    assert "only_first" not in second.meta


def test_pr_split_meta_dicts_are_isolated_between_calls(collection_type):
    """PR/ADR: two split() calls return parts with independent meta dicts."""
    collection = collection_type([make_part()], meta={"comment": "file"})
    first = collection.split()[0]
    second = collection.split()[0]
    first.meta["x"] = 1
    assert "x" not in second.meta


def test_pr_split_part_meta_is_not_the_stored_meta_dict(collection_type):
    """PR: split() returns merged parts, so their meta is not the stored dict."""
    collection = collection_type([make_part(meta={"a": 1})], meta={"comment": "f"})
    assert collection.split()[0].meta is not collection.parts()[0].meta


def test_pr_split_returns_parts_in_collection_order(collection_type):
    """PR: split() keeps the order of the parts."""
    parts = [make_part(offset=2), make_part(offset=0), make_part(offset=1)]
    result = collection_type(parts).split()
    assert [p.iq[0] for p in result] == [2, 0, 1]


def test_pr_split_of_a_single_part_collection(collection_type):
    """PR: a collection of one part splits into one merged Waveform."""
    collection = collection_type([make_part(meta={"a": 1})], meta={"b": 2})
    result = collection.split()
    assert len(result) == 1
    assert result[0].meta == {"a": 1, "b": 2}


# --------------------------------------------------------------------------- #
# Aliasing of iq (no copy) outside split
# --------------------------------------------------------------------------- #


def test_plan_constructor_keeps_the_sample_array_without_copy(collection_type):
    """PLAN: no copy; the samples of the parts are the arrays the caller gave."""
    part = make_part()
    array = part.iq
    collection = collection_type([part])
    assert collection[0].iq is array


def test_plan_join_keeps_the_sample_arrays_without_copy(collection_type):
    """PLAN: no copy; join keeps the arrays of the given parts."""
    first, second = make_part(offset=0), make_part(offset=1)
    result = collection_type.join([first, second])
    assert result[0].iq is first.iq
    assert result[1].iq is second.iq


def test_plan_join_does_not_convert_the_dtype_of_the_samples(collection_type):
    """PLAN: no copy and no conversion: complex64 stays complex64."""
    part = make_part(dtype=np.complex64)
    assert collection_type.join([part])[0].iq.dtype == np.complex64


def test_plan_a_write_through_the_collection_reaches_the_caller_array(
    collection_type,
):
    """PLAN: aliasing is visible in both directions."""
    part = make_part()
    collection = collection_type.join([part])
    collection[0].iq[1] = 9 + 9j
    assert part.iq[1] == 9 + 9j


# --------------------------------------------------------------------------- #
# Round trips
# --------------------------------------------------------------------------- #


def test_plan_round_trip_split_join_without_file_meta(collection_type):
    """PLAN: join(split()) restores a collection that has no file meta."""
    original = collection_type([make_part(meta={"a": 1}), make_part(offset=1)])
    assert collection_type.join(original.split()) == original


def test_plan_round_trip_parts_join_with_file_meta(collection_type):
    """PLAN/PR: join(parts(), meta) restores a collection (parts() is not merged)."""
    original = collection_type(
        [make_part(meta={"a": 1}), make_part(offset=1)], meta={"comment": "file"}
    )
    assert collection_type.join(original.parts(), original.meta) == original


def test_plan_round_trip_split_join_split_is_stable(collection_type):
    """PLAN: split(join(split(c), c.meta)) equals split(c)."""
    original = collection_type(
        [make_part(meta={"comment": "part"}), make_part(offset=1)],
        meta={"comment": "file", "copyright": "R&S"},
    )
    rejoined = collection_type.join(original.split(), original.meta)
    assert rejoined.split() == original.split()


def test_plan_round_trip_pushes_file_meta_into_the_parts(collection_type):
    """ADR: join(split(c)) has no file meta; the file keys now live on the parts."""
    original = collection_type([make_part()], meta={"comment": "file"})
    rejoined = collection_type.join(original.split())
    assert rejoined.meta == {}
    assert rejoined[0].meta == {"comment": "file"}


def test_plan_round_trip_keeps_array_identity(collection_type):
    """PLAN/PR: split then join never copies the samples."""
    part = make_part()
    rejoined = collection_type.join(collection_type([part], {"x": 1}).split())
    assert rejoined[0].iq is part.iq


def test_plan_round_trip_of_segments_with_different_lengths_and_clocks():
    """PLAN: segments may differ in length and clock, and still round trip."""
    original = MultiSegmentWaveform(
        [make_part(length=3, clock=1e6), make_part(length=7, clock=2e6)],
        meta={"comment": "file"},
    )
    rejoined = MultiSegmentWaveform.join(original.parts(), original.meta)
    assert rejoined == original
    assert [len(p.iq) for p in rejoined] == [3, 7]
    assert [p.clock for p in rejoined] == [1e6, 2e6]


# --------------------------------------------------------------------------- #
# Empty list and single part
# --------------------------------------------------------------------------- #


def test_pr_constructor_rejects_an_empty_parts_list(collection_type):
    """PR: an empty parts_ raises ValueError."""
    with pytest.raises(ValueError):
        collection_type([])


@pytest.mark.parametrize("empty", [[], (), iter(())], ids=["list", "tuple", "iter"])
def test_pr_join_rejects_an_empty_iterable(collection_type, empty):
    """PR: join checks the parts like the constructor; empty raises ValueError."""
    with pytest.raises(ValueError):
        collection_type.join(empty)


def test_pr_a_single_part_is_a_valid_collection(collection_type):
    """PR: one part is allowed for both types."""
    collection = collection_type([make_part()])
    assert len(collection) == 1
    assert collection[0] == make_part()


def test_pr_join_of_a_single_part_is_valid(collection_type):
    """PR: join accepts exactly one part, also for channels (nothing to compare)."""
    result = collection_type.join([make_part()])
    assert len(result) == 1


# --------------------------------------------------------------------------- #
# Wrong types
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "bad_parts",
    [
        (make_part(),),
        None,
        make_part(),
        "text",
        {"a": make_part()},
    ],
    ids=["tuple", "none", "bare-waveform", "str", "dict"],
)
def test_pr_constructor_rejects_a_non_list_parts_argument(collection_type, bad_parts):
    """PR: parts_ must be a list; a tuple or any other type is rejected."""
    with pytest.raises(TypeError):
        collection_type(bad_parts)


def test_pr_constructor_rejects_a_generator_as_parts(collection_type):
    """PR: the constructor needs a list; only join accepts any iterable."""
    with pytest.raises(TypeError):
        collection_type(part for part in [make_part()])


@pytest.mark.parametrize(
    "bad_element",
    [
        np.zeros(4, dtype=complex),
        {"iq": np.zeros(4, dtype=complex), "clock": 1e6},
        None,
        1.0,
        "wave",
        (np.zeros(4, dtype=complex), 1e6),
    ],
    ids=["ndarray", "dict", "none", "float", "str", "tuple"],
)
def test_pr_constructor_rejects_a_non_waveform_part(collection_type, bad_element):
    """PR: a non-Waveform part is rejected."""
    with pytest.raises(TypeError):
        collection_type([make_part(), bad_element])


@pytest.mark.parametrize("position", [0, 1])
def test_pr_join_rejects_a_non_waveform_part_at_any_position(collection_type, position):
    """PR: join checks every part, not only the first."""
    parts = [make_part(), make_part()]
    parts[position] = np.zeros(4, dtype=complex)
    with pytest.raises(TypeError):
        collection_type.join(parts)


def test_pr_join_rejects_a_collection_as_a_part(collection_type):
    """ADR: collections hold Waveform parts, not other collections."""
    nested = collection_type([make_part()])
    with pytest.raises(TypeError):
        collection_type.join([nested])


def test_pr_join_rejects_a_non_iterable_argument(collection_type):
    """PR: join takes an iterable of parts; an int is not one."""
    with pytest.raises(TypeError):
        collection_type.join(5)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_meta", [[("comment", "x")], "text", 5, (1, 2)])
def test_pr_constructor_rejects_a_non_dict_meta(collection_type, bad_meta):
    """PR: a non-dict meta is rejected."""
    with pytest.raises(TypeError):
        collection_type([make_part()], meta=bad_meta)


@pytest.mark.parametrize("bad_meta", [[("comment", "x")], "text", 5])
def test_pr_join_rejects_a_non_dict_meta(collection_type, bad_meta):
    """PR: join rejects a non-dict meta like the constructor."""
    with pytest.raises(TypeError):
        collection_type.join([make_part()], meta=bad_meta)


def test_pr_constructor_rejects_none_as_meta(collection_type):
    """PR: meta must be a dict; None is only the join default, not a field value."""
    with pytest.raises(TypeError):
        collection_type([make_part()], meta=None)


# --------------------------------------------------------------------------- #
# List versus tuple
# --------------------------------------------------------------------------- #


def test_pr_join_accepts_a_tuple_but_the_constructor_does_not(collection_type):
    """PR: join accepts any iterable; the constructor requires a list."""
    parts = (make_part(), make_part())
    assert len(collection_type.join(parts)) == 2
    with pytest.raises(TypeError):
        collection_type(parts)


def test_pr_join_result_stores_parts_as_a_list(collection_type):
    """PR: parts_ is a list of Waveform, also when join received a tuple."""
    result = collection_type.join((make_part(), make_part()))
    assert isinstance(result.parts_, list)


def test_pr_parts_is_a_tuple_while_parts_field_is_a_list(collection_type):
    """PR: parts() returns a tuple; the field parts_ is a list."""
    collection = collection_type([make_part()])
    assert isinstance(collection.parts_, list)
    assert isinstance(collection.parts(), tuple)


def test_pr_split_returns_a_list(collection_type):
    """PR/PLAN: split() returns a list of Waveform."""
    assert isinstance(collection_type([make_part()]).split(), list)


# --------------------------------------------------------------------------- #
# Channel rules: equal length and equal clock
# --------------------------------------------------------------------------- #


def test_adr_channels_with_equal_length_and_clock_are_valid():
    """ADR: channels must share length and clock; equal values are accepted."""
    result = MultiChannelWaveform.join([make_part(), make_part(offset=1)])
    assert len(result) == 2


def test_adr_channels_may_hold_different_samples_and_meta():
    """ADR: only length and clock are shared; samples and part meta may differ."""
    result = MultiChannelWaveform.join(
        [make_part(offset=0, meta={"a": 1}), make_part(offset=5, meta={"b": 2})]
    )
    assert result[0].meta == {"a": 1}
    assert result[1].meta == {"b": 2}


def test_adr_channels_with_different_sample_dtypes_are_not_rejected():
    """PR: channels with different complex dtypes are not rejected."""
    result = MultiChannelWaveform.join(
        [make_part(dtype=np.complex64), make_part(dtype=np.complex128)]
    )
    assert len(result) == 2


def test_adr_empty_channels_of_equal_length_zero_are_valid():
    """ADR: a Waveform may hold an empty array; equal length 0 is equal length."""
    result = MultiChannelWaveform.join([make_part(length=0), make_part(length=0)])
    assert len(result) == 2


def test_plan_join_rejects_channels_with_mismatched_length():
    """PLAN: mismatched channel length raises ValueError."""
    with pytest.raises(ValueError):
        MultiChannelWaveform.join([make_part(length=8), make_part(length=9)])


def test_plan_constructor_rejects_channels_with_mismatched_length():
    """PR: the constructor and join() check the parts the same way."""
    with pytest.raises(ValueError):
        MultiChannelWaveform([make_part(length=8), make_part(length=9)])


def test_plan_join_rejects_channels_when_one_is_empty_and_one_is_not():
    """PLAN: length 0 differs from length 8; ValueError."""
    with pytest.raises(ValueError):
        MultiChannelWaveform.join([make_part(length=0), make_part(length=8)])


def test_plan_join_rejects_channels_with_mismatched_clock():
    """PLAN: mismatched channel clock raises ValueError."""
    with pytest.raises(ValueError):
        MultiChannelWaveform.join([make_part(clock=1e6), make_part(clock=2e6)])


def test_plan_constructor_rejects_channels_with_mismatched_clock():
    """PR: the constructor and join() check the parts the same way."""
    with pytest.raises(ValueError):
        MultiChannelWaveform([make_part(clock=1e6), make_part(clock=2e6)])


def test_plan_join_rejects_a_clock_that_differs_in_the_last_digit():
    """PLAN: the clock rule is exact equality, not a tolerance."""
    with pytest.raises(ValueError):
        MultiChannelWaveform.join([make_part(clock=1e6), make_part(clock=1e6 + 1e-3)])


def test_pr_length_mismatch_message_names_the_channel_index():
    """PR: a mismatch raises ValueError naming the channel index."""
    parts = [make_part(length=8), make_part(length=8), make_part(length=9)]
    with pytest.raises(ValueError, match=r"\b2\b"):
        MultiChannelWaveform.join(parts)


def test_pr_clock_mismatch_message_names_the_channel_index():
    """PR: a clock mismatch raises ValueError naming the channel index."""
    parts = [make_part(clock=1e6), make_part(clock=1e6), make_part(clock=3e6)]
    with pytest.raises(ValueError, match=r"\b2\b"):
        MultiChannelWaveform.join(parts)


def test_pr_length_mismatch_message_names_the_first_offending_channel():
    """PR: the message names the channel index that breaks the rule (here 1)."""
    parts = [make_part(length=8), make_part(length=9), make_part(length=8)]
    with pytest.raises(ValueError, match=r"\b1\b"):
        MultiChannelWaveform.join(parts)


def test_adr_segments_may_differ_in_length():
    """ADR/PLAN: segment lengths may differ; join does not raise."""
    result = MultiSegmentWaveform.join([make_part(length=3), make_part(length=11)])
    assert [len(p.iq) for p in result] == [3, 11]


def test_adr_segments_may_differ_in_clock():
    """ADR/PLAN: segment clocks may differ; join does not raise."""
    result = MultiSegmentWaveform.join(
        [make_part(clock=1e6), make_part(clock=2.5e6), make_part(clock=100.0)]
    )
    assert [p.clock for p in result] == [1e6, 2.5e6, 100.0]


def test_adr_segments_may_differ_in_length_and_clock_through_the_constructor():
    """ADR/PLAN: the constructor accepts what join accepts."""
    result = MultiSegmentWaveform(
        [make_part(length=3, clock=1e6), make_part(length=5, clock=2e6)]
    )
    assert len(result) == 2


def test_adr_channel_rules_are_not_applied_to_segments():
    """ADR: rules differ per type; valid as segments, invalid as channels."""
    parts = [make_part(length=3, clock=1e6), make_part(length=4, clock=2e6)]
    assert len(MultiSegmentWaveform.join(parts)) == 2
    with pytest.raises(ValueError):
        MultiChannelWaveform.join(parts)


# --------------------------------------------------------------------------- #
# Channel clock equality: float(a) == float(b), numpy scalars
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (1_000_000, 1e6),
        (1e6, 1_000_000),
        (np.float64(1e6), 1e6),
        (1e6, np.float64(1e6)),
        (np.int64(1_000_000), 1e6),
        (np.int32(1_000_000), 1_000_000),
        (np.float32(1e6), 1e6),
        (np.float32(1e6), np.float64(1e6)),
        (np.float32(1e6), np.int64(1_000_000)),
        (np.float32(2.5e6), np.float32(2.5e6)),
        (DefaultClock(1e9), 1e9),
        (1e9, DefaultClock(1e9)),
        (DefaultClock(1e9), np.float64(1e9)),
        (DefaultClock(1e9), 1_000_000_000),
        (DefaultClock(1e9), DefaultClock(1e9)),
    ],
    ids=[
        "int-float",
        "float-int",
        "float64-float",
        "float-float64",
        "int64-float",
        "int32-int",
        "float32-float-exact",
        "float32-float64-exact",
        "float32-int64-exact",
        "float32-float32",
        "default-float",
        "float-default",
        "default-float64",
        "default-int",
        "default-default",
    ],
)
def test_addendum_channel_clocks_with_equal_float_value_are_equal(left, right):
    """ADDENDUM/PR: channel clocks are equal when float(a) == float(b)."""
    result = MultiChannelWaveform.join([make_part(clock=left), make_part(clock=right)])
    assert len(result) == 2


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (np.float32(1e6 + 0.1), 1e6 + 0.1),
        (1e6 + 0.1, np.float32(1e6 + 0.1)),
        (np.float32(1e6 + 0.1), np.float64(1e6 + 0.1)),
        (np.float32(0.1), 0.1),
        (np.float32(0.1), np.float64(0.1)),
    ],
    ids=[
        "float32-float",
        "float-float32",
        "float32-float64",
        "float32-0.1-float",
        "float32-0.1-float64",
    ],
)
def test_addendum_float32_clock_is_compared_with_the_float64_it_stores(left, right):
    """ADDENDUM/PR: float32(1e6 + 0.1) differs from the float64 1e6 + 0.1 here.

    Weak promotion in numpy 2 would call them equal; the channel check compares
    float(a) == float(b), so the rounded float32 value counts as different.
    """
    with pytest.raises(ValueError):
        MultiChannelWaveform.join([make_part(clock=left), make_part(clock=right)])


def test_addendum_two_equal_float32_values_from_the_same_source_are_equal():
    """ADDENDUM/PR: float32 against float32 holds when the stored values match."""
    clock = np.float32(1e6 + 0.1)
    result = MultiChannelWaveform.join(
        [make_part(clock=clock), make_part(clock=np.float32(1e6 + 0.1))]
    )
    assert len(result) == 2


def test_addendum_channel_clocks_are_compared_with_every_other_channel():
    """ADDENDUM/PR: a mismatch in a later channel is found, not only in the second."""
    parts = [make_part(clock=1e6), make_part(clock=1e6), make_part(clock=1e6 + 1)]
    with pytest.raises(ValueError):
        MultiChannelWaveform.join(parts)


def test_addendum_numpy_scalar_clock_is_kept_as_given_after_join():
    """ADR: clock is stored as given; join does not convert numpy scalars."""
    clock = np.float64(1e6)
    result = MultiChannelWaveform.join([make_part(clock=clock), make_part(clock=1e6)])
    assert result[0].clock is clock
    assert type(result[0].clock) is np.float64
    assert type(result[1].clock) is float


def test_addendum_channel_clock_check_does_not_change_the_clock_objects():
    """ADR: validation checks the clock; it does not replace it by a converted one."""
    int_clock = 1_000_000
    parts = [make_part(clock=int_clock), make_part(clock=1e6)]
    result = MultiChannelWaveform.join(parts)
    assert result[0].clock is int_clock
    assert type(result[0].clock) is int


def test_addendum_segment_clocks_are_not_compared_for_numpy_scalars():
    """ADR: segments may differ in clock, also with numpy scalars of any type."""
    result = MultiSegmentWaveform.join(
        [make_part(clock=np.float32(1e6)), make_part(clock=np.int64(2_000_000))]
    )
    assert len(result) == 2


# --------------------------------------------------------------------------- #
# Equality and hashing
# --------------------------------------------------------------------------- #


def test_pr_equal_collections_of_the_same_type(collection_type):
    """PR: equality compares type, file metadata and parts in order."""
    left = collection_type([make_part(meta={"a": 1})], meta={"comment": "f"})
    right = collection_type([make_part(meta={"a": 1})], meta={"comment": "f"})
    assert left == right
    assert not left != right


def test_pr_collection_equals_itself(collection_type):
    """PR: equality is reflexive."""
    collection = collection_type([make_part()])
    assert collection == collection


def test_pr_equality_depends_on_the_file_meta(collection_type):
    """PR: equality compares the file metadata."""
    left = collection_type([make_part()], meta={"comment": "one"})
    right = collection_type([make_part()], meta={"comment": "two"})
    assert left != right


def test_pr_equality_distinguishes_missing_and_present_file_meta(collection_type):
    """PR: an empty file meta differs from a non-empty one."""
    assert collection_type([make_part()]) != collection_type(
        [make_part()], meta={"comment": "x"}
    )


def test_pr_equality_depends_on_the_samples_of_the_parts(collection_type):
    """PR: equality compares the parts, hence their samples."""
    left = collection_type([make_part(offset=0)])
    right = collection_type([make_part(offset=1)])
    assert left != right


def test_pr_equality_depends_on_the_clock_of_the_parts(collection_type):
    """PR: equality compares the parts, hence their clock (segments: differs)."""
    left = collection_type([make_part(clock=1e6)])
    right = collection_type([make_part(clock=2e6)])
    assert left != right


def test_pr_equality_depends_on_the_meta_of_the_parts(collection_type):
    """PR: equality compares the parts, hence their meta."""
    left = collection_type([make_part(meta={"a": 1})])
    right = collection_type([make_part(meta={"a": 2})])
    assert left != right


def test_pr_equality_depends_on_part_order(collection_type):
    """PR: parts compare in order; swapped parts are a different collection."""
    first, second = make_part(offset=0), make_part(offset=1)
    assert collection_type([first, second]) != collection_type([second, first])


def test_pr_equality_depends_on_the_number_of_parts(collection_type):
    """PR: a collection with an extra part is not equal."""
    assert collection_type([make_part()]) != collection_type([make_part(), make_part()])


def test_pr_different_collection_types_are_never_equal():
    """PR: different collection types are never equal, even with equal content."""
    parts = [make_part(), make_part()]
    segments = MultiSegmentWaveform(list(parts), meta={"comment": "f"})
    channels = MultiChannelWaveform(list(parts), meta={"comment": "f"})
    assert segments != channels
    assert channels != segments
    assert not segments == channels
    assert not channels == segments


def test_pr_collection_is_never_equal_to_a_plain_list_or_tuple_of_its_parts(
    collection_type,
):
    """PR: equality compares type first, so a list of parts is not equal."""
    parts = [make_part(), make_part()]
    collection = collection_type(parts)
    assert collection != parts
    assert collection != tuple(parts)
    assert parts != collection


def test_pr_collection_is_not_equal_to_a_single_waveform(collection_type):
    """PR: a one-part collection is not a Waveform; equality needs the same type."""
    part = make_part()
    collection = collection_type([part])
    assert collection != part
    assert part != collection


@pytest.mark.parametrize("other", [None, 1, "text", object()])
def test_pr_comparison_with_an_unrelated_object_is_false_not_an_error(
    collection_type, other
):
    """PR: equality against an unrelated object returns False and does not raise."""
    collection = collection_type([make_part()])
    assert (collection == other) is False
    assert (collection != other) is True


def test_pr_equality_follows_the_waveform_value_rules_for_parts(collection_type):
    """PR: parts compare as Waveform values; a copy of the array is equal."""
    part = make_part()
    copy = Waveform(iq=part.iq.copy(), clock=part.clock, meta=part.meta.copy())
    assert collection_type([part]) == collection_type([copy])


def test_pr_collections_are_unhashable(collection_type):
    """PR: collections are unhashable."""
    collection = collection_type([make_part()])
    with pytest.raises(TypeError):
        hash(collection)
    with pytest.raises(TypeError):
        {collection}  # noqa: B018


def test_pr_equality_with_numpy_scalar_part_clocks(collection_type):
    """PR: part clocks compare by value; np.float64 equals an equal float."""
    left = collection_type([make_part(clock=np.float64(1e6))])
    right = collection_type([make_part(clock=1e6)])
    assert left == right


# --------------------------------------------------------------------------- #
# Mutability
# --------------------------------------------------------------------------- #


def test_adr_collections_are_mutable_dataclasses(collection_type):
    """ADR: mutable dataclasses; the file meta can be reassigned and edited."""
    collection = collection_type([make_part()])
    collection.meta = {"comment": "new"}
    collection.meta["copyright"] = "R&S"
    assert collection.meta == {"comment": "new", "copyright": "R&S"}
    assert collection.split()[0].meta == {"comment": "new", "copyright": "R&S"}


def test_adr_part_changes_after_construction_show_up_in_the_collection(
    collection_type,
):
    """ADR: mutable and no copies; a change to a stored part is visible in split()."""
    part = make_part(meta={"a": 1})
    collection = collection_type([part])
    part.meta["a"] = 2
    assert collection.split()[0].meta == {"a": 2}
