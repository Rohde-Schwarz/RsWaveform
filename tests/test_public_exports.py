"""Error and warning classes are importable from the package root."""

import pytest

import RsWaveform
from RsWaveform import errors

PUBLIC_ERRORS = [
    "RsWaveformError",
    "WvParseError",
    "IqTarParseError",
    "CodecError",
    "EncryptionNotSupportedError",
    "CodecNotFoundError",
    "WvSpecWarning",
    "IqTarSpecWarning",
    "WriteManyError",
]


@pytest.mark.parametrize("name", PUBLIC_ERRORS)
def test_error_class_is_exported_from_package_root(name):
    assert name in RsWaveform.__all__
    assert getattr(RsWaveform, name) is getattr(errors, name)
