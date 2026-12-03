"""Typed metadata mapping between the legacy Meta class and the model TypedDicts.

The tests follow the API spec of ``RsWaveform.model``: the TypedDict shapes in
``meta_types`` and the two pure functions in ``meta_mapping``.
"""

import contextlib
import copy
import functools
import os
import re
import subprocess
import sys
import typing

import pytest

import RsWaveform
from RsWaveform import iqtar, iqw, npz, wv
from RsWaveform.errors import IqTarSpecWarning
from RsWaveform.meta import Meta
from RsWaveform.model.meta_mapping import meta_from_legacy, meta_to_legacy
from RsWaveform.model.meta_types import (
    CommonMeta,
    IqTarMeta,
    IqwMeta,
    NpzMeta,
    WaveformMeta,
    WvMeta,
    WvsMeta,
)

_HERE = os.path.realpath(os.path.dirname(__file__))
DATA_DIR = os.path.join(_HERE, "data")
GOLDEN_DIR = os.path.join(_HERE, "goldens")
FORMATS = ("wv", "iqtar", "iqw", "npz")
UNKNOWN_TAGS = [("FOO", b"42")]


def _data(name: str) -> str:
    return os.path.join(DATA_DIR, name)


def _golden(name: str) -> str:
    return os.path.join(GOLDEN_DIR, name)


def _expected_warning(category):
    if category is None:
        return contextlib.nullcontext()
    return pytest.warns(category)


# The multi channel iq.tar file is the only reference file that emits a warning.
# npz reference files are written by RsWaveform 0.5 and need allow_pickle=True.
ROUND_TRIP_CASES = [
    pytest.param(_data("dummy.wv"), wv.Load().load, "wv", None, id="wv-dummy"),
    pytest.param(_data("dummy_mwv.wv"), wv.Load().load, "wv", None, id="wv-dummy-mwv"),
    pytest.param(
        _data("huge_dummy.wv"), wv.Load().load, "wv", None, id="wv-huge-dummy"
    ),
    pytest.param(_golden("single.wv"), wv.Load().load, "wv", None, id="wv-single"),
    pytest.param(
        _golden("single_odd.wv"), wv.Load().load, "wv", None, id="wv-single-odd"
    ),
    pytest.param(
        _data("dummy.iq.tar"), iqtar.Load().load, "iqtar", None, id="iqtar-dummy"
    ),
    pytest.param(
        _data("dummy_multi_channel.iq.tar"),
        iqtar.Load().load,
        "iqtar",
        IqTarSpecWarning,
        id="iqtar-multi-channel",
    ),
    pytest.param(
        _data("dummy_iso_time.iq.tar"),
        iqtar.Load().load,
        "iqtar",
        None,
        id="iqtar-iso-time",
    ),
    pytest.param(
        _data("dummy_huge.iq.tar"),
        iqtar.Load().load,
        "iqtar",
        None,
        id="iqtar-huge",
    ),
    pytest.param(
        _data("dummy.npz"),
        functools.partial(npz.Load().load, allow_pickle=True),
        "npz",
        None,
        id="npz-dummy",
    ),
    pytest.param(_data("dummy.iqw"), iqw.Load().load, "iqw", None, id="iqw-dummy"),
    pytest.param(_data("dummy_huge.iqw"), iqw.Load().load, "iqw", None, id="iqw-huge"),
    # The chunk load is the only iqw path that stores metadata (the defaults).
    pytest.param(
        _data("dummy.iqw"),
        functools.partial(iqw.Load().load_in_chunks, samples=4, offset=0),
        "iqw",
        None,
        id="iqw-chunks",
    ),
]


@pytest.mark.parametrize(("path", "load", "fmt", "warning"), ROUND_TRIP_CASES)
def test_round_trip_restores_meta_of_every_storage(path, load, fmt, warning):
    with _expected_warning(warning):
        parent = load(path)
    assert parent.storages
    for storage in parent.storages:
        assert meta_to_legacy(meta_from_legacy(storage.meta, fmt)) == storage.meta


TYPED_BY_FORMAT = {"wv": WvMeta, "iqtar": IqTarMeta, "iqw": IqwMeta, "npz": NpzMeta}

# Default keys that a loaded storage holds but its format does not produce. The loaders
# merge META_WV_DEFAULTS and META_IQTAR_DEFAULTS into every Meta object, so these keys
# show up in storages of other formats. They pass through extra_items. Fixing the
# leak is later behavior work (ADR 0001).
LEAKED_DEFAULT_KEYS = {
    # iq.tar defaults: scalingfactor (not renamed for wv) and center_frequency.
    "wv": {"center_frequency", "scalingfactor"},
    "wvs": {"center_frequency", "scalingfactor"},
    # wv defaults: the wv-only keys, and rms and peak (iq.tar does not pack them).
    "iqtar": {
        "control_length",
        "control_list",
        "copyright",
        "marker",
        "peak",
        "reflevel",
        "rms",
        "type",
    },
    # Both default sets, held by the chunk load only. The full load holds no metadata.
    "iqw": {
        "center_frequency",
        "clock",
        "control_length",
        "control_list",
        "copyright",
        "marker",
        "peak",
        "reflevel",
        "rms",
        "samples",
        "scalingfactor",
        "type",
    },
    # A 0.5 storage that held the wv and iq.tar defaults. npz keeps the keys unchanged,
    # and NpzMeta does not name the keys of a single origin.
    "npz": {
        "center_frequency",
        "control_length",
        "control_list",
        "copyright",
        "marker",
        "reflevel",
        "type",
    },
}


@pytest.mark.parametrize(("path", "load", "fmt", "warning"), ROUND_TRIP_CASES)
def test_every_loaded_key_is_named_by_the_typed_model(path, load, fmt, warning):
    # Audit check: a key that a loader stores must be named by the format's TypedDict,
    # or be one of the leaked default keys listed above for that format.
    with _expected_warning(warning):
        parent = load(path)
    multi_segment = fmt == "wv" and parent.number_of_storages() > 1
    typed_fmt = "wvs" if multi_segment else fmt
    typed = WvsMeta if multi_segment else TYPED_BY_FORMAT[fmt]
    named = set(typing.get_type_hints(typed))
    leaked = LEAKED_DEFAULT_KEYS[typed_fmt]
    for storage in parent.storages:
        unnamed = set(meta_from_legacy(storage.meta, typed_fmt)) - named - leaked
        assert not unnamed, f"keys not named by {typed.__name__}: {sorted(unnamed)}"


def test_wv_meta_replaces_rms_and_peak_with_level_offs():
    meta = Meta(no_defaults=True, clock=1e6, rms=0.5, peak=1.0)
    result = meta_from_legacy(meta, "wv")
    assert result["level_offs"] == (0.5, 1.0)
    assert "rms" not in result
    assert "peak" not in result


@pytest.mark.parametrize("key", ["rms", "peak"])
def test_wv_partial_level_passes_through_unchanged(key):
    result = meta_from_legacy(Meta(no_defaults=True, **{key: 0.5}), "wv")
    assert result == {key: 0.5}


@pytest.mark.parametrize("key", ["rms", "peak"])
def test_wv_partial_level_round_trips_without_extra_key(key):
    legacy = Meta(no_defaults=True, **{key: 0.5})
    assert meta_to_legacy(meta_from_legacy(legacy, "wv")) == legacy
    assert dict(meta_to_legacy(meta_from_legacy(legacy, "wv")).items()) == {key: 0.5}


def test_iqtar_renames_scalingfactor_to_full_scale_volts_with_same_value():
    result = meta_from_legacy(Meta(no_defaults=True, scalingfactor=2.5), "iqtar")
    assert result == {"full_scale_volts": 2.5}


def test_wv_keeps_scalingfactor_as_its_own_key():
    result = meta_from_legacy(Meta(no_defaults=True, scalingfactor=2.5), "wv")
    assert result == {"scalingfactor": 2.5}


def test_meta_to_legacy_maps_full_scale_volts_back_to_scalingfactor():
    result = meta_to_legacy({"full_scale_volts": 2.5})
    assert dict(result.items()) == {"scalingfactor": 2.5}


def test_meta_to_legacy_maps_level_offs_back_to_rms_and_peak():
    result = meta_to_legacy({"level_offs": (0.5, 1.0)})
    assert dict(result.items()) == {"rms": 0.5, "peak": 1.0}


def test_meta_without_level_offs_gets_no_level_offs_or_rms_and_peak_keys():
    legacy = Meta(no_defaults=True, clock=1e6)
    mapped = meta_from_legacy(legacy, "wv")
    assert mapped == {"clock": 1e6}
    assert dict(meta_to_legacy(mapped).items()) == {"clock": 1e6}


@pytest.mark.parametrize("fmt", FORMATS)
def test_unknown_tags_pass_through_in_both_directions(fmt):
    legacy = Meta(no_defaults=True, unknown_tags=UNKNOWN_TAGS)
    mapped = meta_from_legacy(legacy, fmt)
    assert mapped["unknown_tags"] == UNKNOWN_TAGS
    assert meta_to_legacy(mapped)["unknown_tags"] == UNKNOWN_TAGS


@pytest.mark.parametrize("fmt", FORMATS)
def test_mwv_segment_modes_pass_through_in_both_directions(fmt):
    legacy = Meta(
        no_defaults=True,
        mwv_segment_clock_mode="HIGHEST",
        mwv_segment_level_mode="HIGHEST",
    )
    mapped = meta_from_legacy(legacy, fmt)
    assert mapped["mwv_segment_clock_mode"] == "HIGHEST"
    assert mapped["mwv_segment_level_mode"] == "HIGHEST"
    back = meta_to_legacy(mapped)
    assert back["mwv_segment_clock_mode"] == "HIGHEST"
    assert back["mwv_segment_level_mode"] == "HIGHEST"


def _wv_meta_with_extra_tags(tmp_path, extra_tags: bytes):
    """Load dummy.wv with ``extra_tags`` inserted after the TYPE tag."""
    with open(_data("dummy.wv"), "rb") as file:
        raw = file.read()
    type_tag = b"{TYPE:SMU-WV}"
    assert raw.startswith(type_tag)
    path = tmp_path / "extra_tags.wv"
    path.write_bytes(raw.replace(type_tag, type_tag + extra_tags, 1))
    return wv.Load().load(str(path)).storages[0].meta


def test_wv_file_round_trip_keeps_unknown_tag(tmp_path):
    meta = _wv_meta_with_extra_tags(tmp_path, b"{FOO:42}")
    assert ("FOO", b"42") in meta["unknown_tags"]
    back = meta_to_legacy(meta_from_legacy(meta, "wv"))
    assert back == meta
    assert back["unknown_tags"] == meta["unknown_tags"]


def test_wv_file_round_trip_keeps_segment_clock_mode(tmp_path):
    meta = _wv_meta_with_extra_tags(tmp_path, b"{MWV_SEGMENT_CLOCK_MODE:HIGHEST}")
    assert meta["mwv_segment_clock_mode"] == "HIGHEST"
    back = meta_to_legacy(meta_from_legacy(meta, "wv"))
    assert back == meta
    assert back["mwv_segment_clock_mode"] == "HIGHEST"


def test_wv_file_round_trip_keeps_segment_level_mode(tmp_path):
    meta = _wv_meta_with_extra_tags(tmp_path, b"{MWV_SEGMENT_LEVEL_MODE:HIGHEST}")
    assert meta["mwv_segment_level_mode"] == "HIGHEST"
    back = meta_to_legacy(meta_from_legacy(meta, "wv"))
    assert back == meta
    assert back["mwv_segment_level_mode"] == "HIGHEST"


@pytest.mark.parametrize("fmt", FORMATS)
def test_meta_from_legacy_does_not_change_its_input(fmt):
    legacy = Meta(
        no_defaults=True,
        clock=1e6,
        rms=0.5,
        peak=1.0,
        scalingfactor=2.5,
        unknown_tags=UNKNOWN_TAGS,
    )
    snapshot = copy.deepcopy(dict(legacy.items()))
    meta_from_legacy(legacy, fmt)
    assert dict(legacy.items()) == snapshot


@pytest.mark.parametrize("fmt", FORMATS)
def test_meta_from_legacy_returns_a_plain_dict(fmt):
    result = meta_from_legacy(Meta(no_defaults=True, clock=1e6), fmt)
    assert type(result) is dict


def test_meta_to_legacy_returns_meta_without_default_keys():
    result = meta_to_legacy({"clock": 1e6, "samples": 4})
    assert isinstance(result, Meta)
    assert dict(result.items()) == {"clock": 1e6, "samples": 4}


def test_meta_to_legacy_does_not_change_its_input_dict():
    source: WvMeta = {
        "clock": 1e6,
        "full_scale_volts": 2.5,
        "level_offs": (0.5, 1.0),
        "unknown_tags": UNKNOWN_TAGS,
    }
    snapshot = copy.deepcopy(source)
    meta_to_legacy(source)
    assert source == snapshot


@pytest.mark.parametrize(
    ("fmt", "legacy", "expected"),
    [
        pytest.param(
            "wv",
            {"scalingfactor": 2.5, "rms": 0.5, "peak": 1.0},
            {"scalingfactor": 2.5, "level_offs": (0.5, 1.0)},
            id="wv-with-level-offs",
        ),
        pytest.param(
            "wv",
            {"clock": 1e6},
            {"clock": 1e6},
            id="wv-without-level-offs",
        ),
        pytest.param(
            "iqtar",
            {"scalingfactor": 2.5, "rms": 0.5, "peak": 1.0},
            {"full_scale_volts": 2.5, "rms": 0.5, "peak": 1.0},
            id="iqtar-with-full-scale-volts",
        ),
        pytest.param(
            "iqtar",
            {"clock": 1e6},
            {"clock": 1e6},
            id="iqtar-without-full-scale-volts",
        ),
        pytest.param(
            "iqw",
            {"scalingfactor": 2.5, "rms": 0.5, "peak": 1.0},
            {"scalingfactor": 2.5, "rms": 0.5, "peak": 1.0},
            id="iqw-no-renames",
        ),
        pytest.param(
            "npz",
            {"scalingfactor": 2.5, "rms": 0.5, "peak": 1.0},
            {"scalingfactor": 2.5, "rms": 0.5, "peak": 1.0},
            id="npz-no-renames",
        ),
    ],
)
def test_meta_from_legacy_applies_the_rules_of_each_format(fmt, legacy, expected):
    result = meta_from_legacy(Meta(no_defaults=True, **legacy), fmt)
    assert result == expected


@pytest.mark.parametrize("fmt", ["iq.tar", "WV", "wvs ", "npy"])
def test_meta_from_legacy_rejects_an_unknown_format(fmt):
    legacy = Meta(no_defaults=True, scalingfactor=2.5)
    with pytest.raises(ValueError, match=re.escape(f"unknown format {fmt!r}")):
        meta_from_legacy(legacy, fmt)


@pytest.mark.parametrize(
    ("meta", "expected"),
    [
        pytest.param({"clock": 1e6}, {"clock": 1e6}, id="no-volts-no-level-offs"),
        pytest.param(
            {"full_scale_volts": 2.5, "clock": 1e6},
            {"scalingfactor": 2.5, "clock": 1e6},
            id="full-scale-volts-only",
        ),
        pytest.param(
            {"level_offs": (0.5, 1.0), "clock": 1e6},
            {"rms": 0.5, "peak": 1.0, "clock": 1e6},
            id="level-offs-only",
        ),
    ],
)
def test_meta_to_legacy_maps_only_the_keys_that_are_present(meta, expected):
    assert dict(meta_to_legacy(meta).items()) == expected


_WV_KEYS = {
    "comment",
    "date",
    "type",
    "copyright",
    "samples",
    "clock",
    "reflevel",
    "vector_max",
    "level_offs",
    "control_length",
    "control_list",
    "marker",
    "marker_mode_1",
    "marker_mode_2",
    "marker_mode_3",
    "marker_mode_4",
    "encryption_flag",
    "unknown_tags",
}


@pytest.mark.parametrize(
    ("typed", "keys"),
    [
        pytest.param(CommonMeta, {"comment", "date"}, id="common"),
        pytest.param(WvMeta, _WV_KEYS, id="wv"),
        pytest.param(
            WvsMeta,
            _WV_KEYS | {"mwv_segment_clock_mode", "mwv_segment_level_mode", "filename"},
            id="wvs",
        ),
        pytest.param(
            IqTarMeta,
            {
                "comment",
                "date",
                "samples",
                "clock",
                "full_scale_volts",
                "center_frequency",
                "datatype",
                "format",
                "name",
            },
            id="iqtar",
        ),
        pytest.param(IqwMeta, {"comment", "date"}, id="iqw"),
        pytest.param(
            NpzMeta,
            {"comment", "date", "samples", "clock", "scalingfactor", "rms", "peak"},
            id="npz",
        ),
    ],
)
def test_typed_dict_declares_the_keys_of_the_spec(typed, keys):
    assert set(typing.get_type_hints(typed)) == keys


def test_typed_dict_values_are_plain_dicts_at_runtime():
    value = WvMeta(type="SMU-WV", clock=1e6)
    assert type(value) is dict


def test_waveform_meta_is_the_union_of_the_four_typed_dicts():
    assert typing.get_args(WaveformMeta) == (WvMeta, IqTarMeta, IqwMeta, NpzMeta)


def test_model_and_meta_types_are_not_in_package_all():
    assert "model" not in RsWaveform.__all__
    assert "meta_types" not in RsWaveform.__all__


_IMPORT_ROOT_ONLY = (
    "import sys\n"
    "import RsWaveform\n"
    "assert 'RsWaveform.model' not in sys.modules\n"
    "assert getattr(RsWaveform, 'model', None) is None\n"
)


def test_importing_the_root_package_does_not_import_model():
    # Checked in a fresh process: importing RsWaveform.model in this test module
    # would set the package attribute and hide a regression.
    result = subprocess.run(  # noqa: S603 - fixed code, interpreter of this run
        [sys.executable, "-c", _IMPORT_ROOT_ONLY],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_renamed_key_collision_with_rename_target_raises_for_iqtar():
    legacy = Meta(no_defaults=True, scalingfactor=2.5, full_scale_volts=1.0)
    with pytest.raises(ValueError, match="'full_scale_volts'"):
        meta_from_legacy(legacy, "iqtar")


def test_level_offs_collision_on_the_way_in_raises_for_wv():
    legacy = Meta(no_defaults=True, rms=0.5, peak=1.0, level_offs=(0.0, 0.0))
    with pytest.raises(ValueError, match="'level_offs'"):
        meta_from_legacy(legacy, "wv")


def test_full_scale_volts_collision_on_the_way_out_raises():
    typed: IqTarMeta = {"full_scale_volts": 2.5, "scalingfactor": 1.0}
    with pytest.raises(ValueError, match="'scalingfactor'"):
        meta_to_legacy(typed)


def test_rms_collision_on_the_way_out_raises():
    typed: WvMeta = {"level_offs": (0.5, 1.0), "rms": 0.2}
    with pytest.raises(ValueError, match="'rms'"):
        meta_to_legacy(typed)


def test_peak_collision_on_the_way_out_raises():
    typed: WvMeta = {"level_offs": (0.5, 1.0), "peak": 0.2}
    with pytest.raises(ValueError, match="'peak'"):
        meta_to_legacy(typed)


def test_renames_differ_by_format_on_the_way_in_only():
    legacy = Meta(no_defaults=True, scalingfactor=2.5)
    assert meta_from_legacy(legacy, "npz") == {"scalingfactor": 2.5}
    typed: NpzMeta = {"full_scale_volts": 2.5}
    assert dict(meta_to_legacy(typed).items()) == {"scalingfactor": 2.5}


def test_mutable_values_are_shared_by_reference():
    marker = {"marker_list_1": [[0, 1]]}
    unknown = [("FOO", b"42")]
    legacy = Meta(no_defaults=True, marker=marker, unknown_tags=unknown)
    typed = meta_from_legacy(legacy, "wv")
    assert typed["marker"] is marker
    assert typed["unknown_tags"] is unknown
    back = meta_to_legacy(typed)
    assert back["marker"] is marker
    assert back["unknown_tags"] is unknown
