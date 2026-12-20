"""Error and warning classes are importable from the package root.

The public surface is three views that must agree: ``RsWaveform.__all__``, the names
that ``dir(RsWaveform)`` lists, and the names documented in ``docs/api.md``.
"""

import importlib
import re
from pathlib import Path

import pytest

import RsWaveform
from RsWaveform import errors

API_DOC = Path(__file__).resolve().parents[1] / "docs" / "api.md"

# Names that ``dir(RsWaveform)`` lists but that are not API: subpackages, the 0.6.0
# root names kept for old code, and imports. A new public-looking name fails the drift
# test until it is listed in ``__all__`` and ``docs/api.md``, or is added here with a
# reason.
NOT_API = frozenset(
    {
        # Subpackages and modules. Reachable, but not part of the root API.
        "bulk",
        "codecs",
        "conversion",
        "errors",
        "formats",
        "iqtar",
        "iqw",
        "legacy",
        "meta",
        "model",
        "npz",
        "parent_storage",
        "storage",
        "utility",
        "wv",
        # Names of the 0.6.0 root namespace that old code may still read.
        "io",
        "np",
        "warnings",
        # Imports and helpers of the package module.
        "PackageNotFoundError",
        "annotations",
        "raise_removed_name",
        "reject_on_read",
        "typing",
        "version",
    }
)


def documented_section(heading: str) -> str:
    """Return the text of ``docs/api.md`` below ``heading``, up to the next ``##``."""
    lines = API_DOC.read_text(encoding="utf-8").splitlines()
    start = lines.index(heading)
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")),
        len(lines),
    )
    return "\n".join(lines[start + 1 : end])


def bullet_names(section: str) -> list[str]:
    return re.findall(r"^- `([A-Za-z_]\w*)`", section, flags=re.MULTILINE)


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
    "ClippingWarning",
    "ClockNotStoredWarning",
    "ZeroedSamplesWarning",
]


@pytest.mark.parametrize("name", PUBLIC_ERRORS)
def test_error_class_is_exported_from_package_root(name):
    assert name in RsWaveform.__all__
    assert getattr(RsWaveform, name) is getattr(errors, name)


NEW_NAMES = [
    "load",
    "save",
    "Waveform",
    "MultiSegmentWaveform",
    "MultiChannelWaveform",
    "WaveformLike",
    "registry",
]

# The names of the root namespace before load and save were added.
EXISTING_NAMES = [
    "load_interface",
    "save_interface",
    "calculate_par",
    "calculate_peak",
    "calculate_rms",
    "normalize",
    "convert_to_db",
    "convert",
    "write_many",
    "read_many",
    "WaveformItem",
    "WvWriter",
    *PUBLIC_ERRORS,
    "ReadManyError",
    "BulkError",
]


@pytest.mark.parametrize("name", NEW_NAMES)
def test_new_name_is_exported_from_package_root(name):
    assert name in RsWaveform.__all__
    assert hasattr(RsWaveform, name)


@pytest.mark.parametrize("name", EXISTING_NAMES)
def test_existing_name_is_still_exported(name):
    assert name in RsWaveform.__all__
    assert hasattr(RsWaveform, name)


def test_new_names_are_the_model_objects():
    from RsWaveform.model.multi import MultiChannelWaveform, MultiSegmentWaveform
    from RsWaveform.model.protocol import WaveformLike
    from RsWaveform.model.waveform import Waveform

    assert RsWaveform.Waveform is Waveform
    assert RsWaveform.MultiSegmentWaveform is MultiSegmentWaveform
    assert RsWaveform.MultiChannelWaveform is MultiChannelWaveform
    assert RsWaveform.WaveformLike is WaveformLike


def test_load_and_save_are_functions_of_the_private_io_module():
    import importlib

    module = importlib.import_module("RsWaveform._io")

    assert RsWaveform.load is module.load
    assert RsWaveform.save is module.save
    assert callable(RsWaveform.load)
    assert callable(RsWaveform.save)


def test_all_has_no_duplicates_and_every_name_resolves():
    assert len(RsWaveform.__all__) == len(set(RsWaveform.__all__))
    for name in RsWaveform.__all__:
        assert hasattr(RsWaveform, name), name


def test_star_import_provides_the_new_names():
    namespace: dict[str, object] = {}

    exec("from RsWaveform import *", namespace)  # noqa: S102 - fixed statement

    for name in NEW_NAMES:
        assert namespace[name] is getattr(RsWaveform, name)


@pytest.mark.parametrize("name", ["RsWaveform", "Iqw", "IqTar"])
def test_removed_root_names_are_not_exported(name):
    assert name not in RsWaveform.__all__


def test_the_pickled_root_names_still_resolve_for_unpickling():
    # getattr stays silent, so 0.6.0 pickles that name these root classes load.
    assert getattr(RsWaveform, "RsWaveform") is RsWaveform.legacy.RsWaveform  # noqa: B009 - silent read
    assert getattr(RsWaveform, "Iqw") is RsWaveform.legacy.Iqw  # noqa: B009 - silent read
    assert getattr(RsWaveform, "IqTar") is RsWaveform.legacy.IqTar  # noqa: B009 - silent read
    assert RsWaveform.io is __import__("io")


@pytest.mark.parametrize("name", ["Storage", "ParentStorage", "Meta"])
def test_the_other_removed_root_names_are_not_bound(name):
    assert not hasattr(RsWaveform, name)


def test_the_public_names_are_documented():
    for name in NEW_NAMES:
        assert getattr(RsWaveform, name).__doc__, name


def test_the_documented_public_names_are_the_exported_names():
    documented = bullet_names(documented_section("## Public names"))

    assert len(documented) == len(set(documented)), "a name is documented twice"
    assert set(documented) == set(RsWaveform.__all__)


def test_dir_lists_no_public_name_beyond_all_and_the_known_set():
    public_in_dir = {name for name in dir(RsWaveform) if not name.startswith("_")}

    assert public_in_dir - set(RsWaveform.__all__) == NOT_API
    assert not NOT_API & set(RsWaveform.__all__)


def test_the_old_module_aliases_are_documented_as_legacy_until_2_0():
    aliases = documented_section("## Public names").split("### Old module aliases")[1]

    for phrase in ("AttributeError", "pickles", "removed in 2.0"):
        assert phrase in aliases, phrase


def test_the_frozen_packages_are_documented_and_importable():
    names = bullet_names(documented_section("## Frozen packages"))

    assert names == ["legacy", "codecs"]
    for name in names:
        assert importlib.import_module(f"RsWaveform.{name}") is getattr(
            RsWaveform, name
        )
