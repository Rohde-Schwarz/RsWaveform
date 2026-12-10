import os

import pytest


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
