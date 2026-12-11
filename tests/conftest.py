import os

import pytest

from ._deprecated import allow_deprecated_name, allowing_deprecated_name


@pytest.fixture
def reference_waveform_file_name(request) -> str:
    dirname = os.path.dirname(__file__)
    return os.path.join(os.path.realpath(dirname), "data", "dummy.wv")


@pytest.fixture
def reference_waveform_file_name_huge() -> str:
    dirname = os.path.dirname(__file__)
    return os.path.join(os.path.realpath(dirname), "data", "huge_dummy.wv")


@pytest.fixture
def reference_waveform_mwv_file_name() -> str:
    dirname = os.path.dirname(__file__)
    return os.path.join(os.path.realpath(dirname), "data", "dummy_mwv.wv")


@pytest.fixture
def reference_iqw_file_name() -> str:
    dirname = os.path.dirname(__file__)
    return os.path.join(os.path.realpath(dirname), "data", "dummy.iqw")


@pytest.fixture
def reference_iqw_file_name_huge() -> str:
    dirname = os.path.dirname(__file__)
    return os.path.join(os.path.realpath(dirname), "data", "dummy_huge.iqw")


@pytest.fixture
def reference_iqtar_file_name() -> str:
    dirname = os.path.dirname(__file__)
    return os.path.join(os.path.realpath(dirname), "data", "dummy.iq.tar")


@pytest.fixture
def reference_iqtar_file_name_huge() -> str:
    dirname = os.path.dirname(__file__)
    return os.path.join(os.path.realpath(dirname), "data", "dummy_huge.iq.tar")


@pytest.fixture
def reference_iqtar_file_name_multi_channel() -> str:
    dirname = os.path.dirname(__file__)
    return os.path.join(os.path.realpath(dirname), "data", "dummy_multi_channel.iq.tar")


@pytest.fixture
def reference_iqtar_file_name_iso_time() -> str:
    dirname = os.path.dirname(__file__)
    return os.path.join(os.path.realpath(dirname), "data", "dummy_iso_time.iq.tar")


@pytest.fixture
def reference_npz_file_name() -> str:
    dirname = os.path.dirname(__file__)
    return os.path.join(os.path.realpath(dirname), "data", "dummy.npz")


@pytest.fixture(autouse=True)
def _forget_deprecated_names():
    """Let every test see the once-per-process warning of an old name as new.

    Without it the first test that reads an old name would use up the warning, and
    which test that is would depend on the order of the tests.
    """
    from RsWaveform import _shim_warning

    _shim_warning.reset_record()
    yield


# Two test files keep their text from the 0.6 line and read the old paths on purpose.
# They are not edited, so the opt-out for exactly the names they read sits here: at
# collection, where they import the old paths, and for each of their tests.
_OLD_PATH_FILES = {
    "test_compat_050.py": ("RsWaveform", "IqTar", "ParentStorage"),
    "test_Storage.py": (
        "meta.Meta",
        "parent_storage.ParentStorage",
        "storage.Storage",
        "storage.encode_datetime",
        "storage.msgpack_import",
    ),
}


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    names = _OLD_PATH_FILES.get(collector.path.name) if collector.path else None
    if isinstance(collector, pytest.Module) and names:
        with allowing_deprecated_name(*names):
            yield
    else:
        yield


def pytest_collection_modifyitems(items):
    for item in items:
        names = _OLD_PATH_FILES.get(item.path.name)
        if names:
            item.add_marker(allow_deprecated_name(*names))
