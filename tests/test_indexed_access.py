import collections.abc
import copy

import numpy as np
import pytest

from RsWaveform.legacy import RsWaveform
from RsWaveform.utility.indexed_access import IndexedAccessor

INVALID_KEYS = [1.5, 0.0, "0", None, np.int64(0)]
BOOL_WARNING = "bool indices are deprecated and will raise in 1.0; use an int"


class Holder:
    def __init__(self, items):
        self.items = list(items)

    @IndexedAccessor
    def value(self, index):
        return self.items[index]

    @value.setter
    def value_setter(self, index, value):
        self.items[index] = value

    @value.length
    def value_length(self):
        return len(self.items)


class HolderWithoutLength:
    def __init__(self):
        self.items = [1, 2]

    @IndexedAccessor
    def value(self, index):
        return self.items[index]


@pytest.fixture
def holder():
    return Holder([10, 20, 30])


def test_len_counts_items(holder):
    assert len(holder.value) == 3


def test_len_is_read_on_each_access(holder):
    proxy = holder.value
    holder.items.append(40)
    assert len(proxy) == 4


def test_iteration_yields_each_item(holder):
    assert list(holder.value) == [10, 20, 30]


def test_empty_holder_has_no_items():
    empty = Holder([])
    assert len(empty.value) == 0
    assert list(empty.value) == []


def test_proxy_is_a_sequence(holder):
    assert isinstance(holder.value, collections.abc.Sequence)


def test_getitem_reads_item(holder):
    assert holder.value[1] == 20


def test_negative_index_reads_from_end(holder):
    assert holder.value[-1] == 30
    assert holder.value[-3] == 10


def test_slice_read_returns_list(holder):
    assert holder.value[0:2] == [10, 20]
    assert holder.value[:] == [10, 20, 30]
    assert holder.value[::-1] == [30, 20, 10]


def test_slice_read_of_empty_range_returns_empty_list(holder):
    assert holder.value[2:2] == []


def test_setitem_writes_item(holder):
    holder.value[1] = 99
    assert holder.items == [10, 99, 30]


def test_setitem_negative_index_writes_from_end(holder):
    holder.value[-1] = 77
    assert holder.items == [10, 20, 77]


def test_slice_assignment_raises_type_error(holder):
    with pytest.raises(TypeError):
        holder.value[0:1] = [5]
    assert holder.items == [10, 20, 30]


@pytest.mark.parametrize("key", INVALID_KEYS)
def test_non_integer_key_raises_value_error_on_read(holder, key):
    with pytest.raises(ValueError, match="Just integer as keys allowed."):
        holder.value[key]


@pytest.mark.parametrize("key", INVALID_KEYS)
def test_non_integer_key_raises_value_error_on_write(holder, key):
    with pytest.raises(ValueError, match="Just integer as keys allowed."):
        holder.value[key] = 5
    assert holder.items == [10, 20, 30]


@pytest.mark.parametrize("key", [3, 10, -4])
def test_out_of_range_read_raises_index_error(holder, key):
    with pytest.raises(IndexError):
        holder.value[key]


@pytest.mark.parametrize("key", [3, -4])
def test_out_of_range_write_raises_index_error_and_keeps_items(holder, key):
    with pytest.raises(IndexError):
        holder.value[key] = 5
    assert holder.items == [10, 20, 30]


def test_empty_holder_read_raises_index_error():
    with pytest.raises(IndexError):
        Holder([]).value[0]


def test_without_length_len_raises_type_error():
    holder = HolderWithoutLength()
    with pytest.raises(TypeError):
        len(holder.value)


def test_without_length_integer_access_still_works():
    holder = HolderWithoutLength()
    assert holder.value[1] == 2


def test_without_setter_write_raises_not_implemented(holder):
    class ReadOnly:
        @IndexedAccessor
        def value(self, index):
            return index

    with pytest.raises(NotImplementedError):
        ReadOnly().value[0] = 1


@pytest.mark.parametrize(("key", "expected"), [(True, 20), (False, 10)])
def test_bool_key_reads_as_int_and_warns(holder, key, expected):
    with pytest.warns(DeprecationWarning, match=BOOL_WARNING):
        assert holder.value[key] == expected


def test_bool_key_writes_as_int_and_warns(holder):
    with pytest.warns(DeprecationWarning, match=BOOL_WARNING):
        holder.value[True] = 99
    assert holder.items == [10, 99, 30]


def test_bool_key_warning_points_at_caller(holder):
    with pytest.warns(DeprecationWarning) as record:
        holder.value[True]
    assert record[0].filename == __file__


# RsWaveform.data and RsWaveform.legacy.meta


@pytest.fixture
def wv_single(reference_waveform_file_name):
    return RsWaveform(file=reference_waveform_file_name)


@pytest.fixture
def wv_multi(reference_waveform_mwv_file_name):
    return RsWaveform(file=reference_waveform_mwv_file_name)


def test_data_and_meta_len_match_storage_count(wv_single, wv_multi):
    assert len(wv_single.data) == 1
    assert len(wv_single.meta) == 1
    assert len(wv_multi.data) == 2
    assert len(wv_multi.meta) == 2


def test_data_iteration_yields_every_storage(wv_multi):
    shapes = [segment.shape for segment in wv_multi.data]
    assert shapes == [wv_multi.data[0].shape, wv_multi.data[1].shape]


def test_meta_iteration_yields_every_storage(wv_multi):
    metas = list(wv_multi.meta)
    assert len(metas) == 2
    assert metas[1] is wv_multi.meta[1]


def test_data_negative_index_reads_last_storage(wv_multi):
    assert np.array_equal(wv_multi.data[-1], wv_multi.data[1])
    assert np.array_equal(wv_multi.data[-2], wv_multi.data[0])


def test_meta_negative_index_reads_last_storage(wv_multi):
    assert wv_multi.meta[-1] is wv_multi.meta[1]


def test_data_slice_read_returns_list_of_storages(wv_multi):
    segments = wv_multi.data[0:2]
    assert isinstance(segments, list)
    assert len(segments) == 2
    assert np.array_equal(segments[1], wv_multi.data[1])


def test_meta_slice_read_returns_list_of_storages(wv_multi):
    metas = wv_multi.meta[0:2]
    assert isinstance(metas, list)
    assert len(metas) == 2


def test_data_bool_key_reads_storage_as_int_and_warns(wv_multi):
    with pytest.warns(DeprecationWarning, match=BOOL_WARNING):
        assert np.array_equal(wv_multi.data[True], wv_multi.data[1])
    with pytest.warns(DeprecationWarning, match=BOOL_WARNING):
        assert np.array_equal(wv_multi.data[False], wv_multi.data[0])


def test_meta_bool_key_reads_storage_as_int_and_warns(wv_multi):
    with pytest.warns(DeprecationWarning, match=BOOL_WARNING):
        assert wv_multi.meta[False] is wv_multi.meta[0]


def test_data_bool_key_out_of_range_raises_index_error(wv_single):
    with pytest.warns(DeprecationWarning, match=BOOL_WARNING):
        with pytest.raises(IndexError):
            wv_single.data[True]


def test_data_slice_assignment_raises_type_error(wv_multi):
    before = wv_multi.data[0].copy()
    with pytest.raises(TypeError):
        wv_multi.data[0:1] = [np.ones(4, dtype=np.complex64)]
    assert np.array_equal(wv_multi.data[0], before)


def test_meta_slice_assignment_raises_type_error(wv_multi):
    with pytest.raises(TypeError):
        wv_multi.meta[0:1] = [copy.deepcopy(wv_multi.meta[0])]


@pytest.mark.parametrize("key", INVALID_KEYS)
def test_data_non_integer_key_raises_value_error(wv_multi, key):
    with pytest.raises(ValueError, match="Just integer as keys allowed."):
        wv_multi.data[key]
    with pytest.raises(ValueError, match="Just integer as keys allowed."):
        wv_multi.data[key] = np.ones(4, dtype=np.complex64)


@pytest.mark.parametrize("key", INVALID_KEYS)
def test_meta_non_integer_key_raises_value_error(wv_multi, key):
    with pytest.raises(ValueError, match="Just integer as keys allowed."):
        wv_multi.meta[key]
    with pytest.raises(ValueError, match="Just integer as keys allowed."):
        wv_multi.meta[key] = copy.deepcopy(wv_multi.meta[0])


def test_data_out_of_range_raises_index_error_on_single_storage(wv_single):
    with pytest.raises(IndexError):
        wv_single.data[1]
    with pytest.raises(IndexError):
        wv_single.data[-2]


def test_meta_out_of_range_raises_index_error_on_single_storage(wv_single):
    with pytest.raises(IndexError):
        wv_single.meta[1]
    with pytest.raises(IndexError):
        wv_single.meta[-2]


def test_data_setter_out_of_range_keeps_storage(wv_single):
    before = wv_single.data[0].copy()
    with pytest.raises(IndexError):
        wv_single.data[1] = np.ones(4, dtype=np.complex64)
    assert np.array_equal(wv_single.data[0], before)


def test_meta_setter_out_of_range_raises_index_error(wv_single):
    with pytest.raises(IndexError):
        wv_single.meta[1] = copy.deepcopy(wv_single.meta[0])


def test_data_setter_writes_selected_storage(wv_multi):
    samples = np.full(8, 0.5 + 0.25j, dtype=np.complex64)
    wv_multi.data[-1] = samples
    assert np.array_equal(wv_multi.data[1], samples)
    assert not np.array_equal(wv_multi.data[0], samples)


def test_meta_setter_writes_selected_storage(wv_multi):
    meta = copy.deepcopy(wv_multi.meta[0])
    meta.comment = "written through the proxy"
    wv_multi.meta[1] = meta
    assert wv_multi.meta[1].comment == "written through the proxy"


def test_data_bool_setter_writes_storage_as_int_and_warns(wv_multi):
    samples = np.full(8, 0.5 + 0.25j, dtype=np.complex64)
    with pytest.warns(DeprecationWarning, match=BOOL_WARNING):
        wv_multi.data[True] = samples
    assert np.array_equal(wv_multi.data[1], samples)


def test_meta_bool_setter_writes_storage_as_int_and_warns(wv_multi):
    meta = copy.deepcopy(wv_multi.meta[0])
    meta.comment = "written with a bool key"
    with pytest.warns(DeprecationWarning, match=BOOL_WARNING):
        wv_multi.meta[False] = meta
    assert wv_multi.meta[0].comment == "written with a bool key"


def test_item_deletion_is_not_supported(holder):
    with pytest.raises(TypeError, match="deletion is not supported"):
        del holder.value[0]
    assert holder.items == [10, 20, 30]


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        (slice(None, None, 2), [10, 30]),
        (slice(None, None, -1), [30, 20, 10]),
        (slice(-2, None), [20, 30]),
        (slice(5, 9), []),
    ],
)
def test_slices_with_steps_read_a_list(holder, key, expected):
    assert holder.value[key] == expected


def test_slice_step_zero_raises_value_error(holder):
    with pytest.raises(ValueError, match="step"):
        holder.value[::0]


def test_numpy_bool_keys_are_rejected(holder):
    with pytest.raises(ValueError, match="Just integer"):
        holder.value[np.bool_(True)]


@pytest.mark.parametrize("key", [2**70, -(2**70)])
def test_huge_integer_keys_raise_index_error(holder, key):
    with pytest.raises(IndexError):
        holder.value[key]
    with pytest.raises(IndexError):
        holder.value[key] = 0


def test_waveforms_survive_pickle_and_deepcopy(wv_multi):
    import pickle

    own_pickle = pickle.dumps(wv_multi)
    # S301: the test unpickles bytes it produced itself.
    for clone in (pickle.loads(own_pickle), copy.deepcopy(wv_multi)):  # noqa: S301
        assert len(clone.data) == len(wv_multi.data)
        for index in range(len(wv_multi.data)):
            np.testing.assert_array_equal(clone.data[index], wv_multi.data[index])
            assert clone.meta[index] == wv_multi.meta[index]


def test_length_helpers_are_not_public_attributes():
    assert not hasattr(RsWaveform, "data_length")
    assert not hasattr(RsWaveform, "meta_length")
