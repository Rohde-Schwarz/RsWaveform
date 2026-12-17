try:
    import msgpack as pickle
    import msgpack_numpy as m

    m.patch()
except ImportError:
    import pickle

from datetime import datetime

import numpy as np
import pytest

from RsWaveform.legacy.meta import Meta
from RsWaveform.legacy.parent_storage import ParentStorage
from RsWaveform.legacy.storage import Storage, encode_datetime, msgpack_import


@pytest.fixture
def reference_now() -> datetime:
    return datetime.now()


@pytest.fixture
def reference_meta() -> dict:
    return {}


@pytest.fixture
def reference_name() -> str:
    return "test.wv"


@pytest.fixture
def reference_data() -> np.ndarray:
    return np.array([1 + 1j, 1 - 1j, 1 + 0j, -1 + 1j])


@pytest.fixture
def reference_serde(
    reference_now, reference_meta, reference_data, reference_name
) -> dict:
    return {
        "data": reference_data,
        "meta": reference_meta,
        "filename": reference_name,
        "timestamp": reference_now,
    }


def test_creation():
    storage = Storage()
    assert isinstance(storage.data, np.ndarray)
    assert np.array_equal(storage.data, np.zeros((1024,), dtype=np.complex128))
    assert isinstance(storage.meta, Meta)


def test_creation_parent_storage():
    parent_storage = ParentStorage()
    assert isinstance(parent_storage.timestamp, datetime)
    assert parent_storage.timestamp.date() == datetime.now().date()


def test_create_from_serialize(
    reference_serde, reference_meta, reference_now, reference_data, reference_name
):
    if msgpack_import:
        bins = pickle.dumps(reference_serde, default=encode_datetime)  # ty: ignore[unknown-argument]
    else:
        bins = pickle.dumps(reference_serde)
    storage = Storage(bins, allow_pickle=True)
    assert np.array_equal(storage.data, reference_data)
    assert storage.meta == reference_meta


def test_serialize(
    reference_serde, reference_meta, reference_now, reference_data, reference_name
):
    storage = Storage()
    storage.data = reference_data
    storage.meta = reference_meta
    storage.filename = reference_name  # ty: ignore[missing-attribute]
    storage.timestamp = reference_now  # ty: ignore[missing-attribute]
    bins = storage.serialize()
    if msgpack_import:
        reference = pickle.dumps(reference_serde, default=encode_datetime)  # ty: ignore[unknown-argument]
    else:
        reference = pickle.dumps(reference_serde)
    assert bins == reference


def test_deserialize(
    reference_serde, reference_meta, reference_now, reference_data, reference_name
):
    if msgpack_import:
        bins = pickle.dumps(reference_serde, default=encode_datetime)  # ty: ignore[unknown-argument]
    else:
        bins = pickle.dumps(reference_serde)
    storage = Storage()
    storage.deserialize(bins, allow_pickle=True)
    assert np.array_equal(storage.data, reference_data)
    assert storage.meta == reference_meta
    assert storage.filename == reference_name  # ty: ignore[missing-attribute]
    assert storage.timestamp == reference_now  # ty: ignore[missing-attribute]


@pytest.mark.skipif(msgpack_import, reason="msgpack handles the data safely")
def test_pickled_data_are_refused_without_opt_in(reference_serde):
    with pytest.raises(ValueError, match="allow_pickle=True"):
        Storage().deserialize(pickle.dumps(reference_serde))


@pytest.mark.skipif(msgpack_import, reason="msgpack handles the data safely")
def test_missing_msgpack_error_names_the_extra(reference_serde):
    with pytest.raises(ValueError, match=r"RsWaveform\[msgpack\]"):
        Storage().deserialize(pickle.dumps(reference_serde))
