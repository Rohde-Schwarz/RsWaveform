"""The legacy classes and the typed API give the same data, metadata, clocks and bytes.

The legacy classes (``RsWaveform.legacy``) and ``RsWaveform.load`` / ``RsWaveform.save``
read and write the same files. These tests run every reference file and golden of
``tests/data`` and ``tests/goldens`` through both paths, for all four formats, and
compare the results. Since the reroute, both paths run the same codecs, so these
tests prove that the mapping layers agree (the legacy view, the metadata mapping, the
storage and collection shapes, the dtype handling). They cannot catch a change of a
shared codec or of a metadata default. Independent anchors are:

- the samples, against a decoder in this file that does not use the package (the int16
  codes of a wv file, the float32 pairs of an iqw file, the data member of an iq.tar
  archive, the arrays of an npz file); it does not cover ``dummy.npz`` (pickled) and the
  multi-channel iq.tar file;
- the payload codes of the two golden wv files, a few literal values of the reference
  files and the literal codes of the clipping test;
- the legacy metadata defaults, which the metadata test spells out as literals;
- ``tests/test_written_by_060.py``, which compares the written bytes with files that
  RsWaveform 0.6.0 made.

What the two paths hold differs in documented ways:

- A legacy ``Meta`` starts from default keys (``META_WV_DEFAULTS`` and
  ``META_IQTAR_DEFAULTS``) that a file with that format overwrites. The model holds
  only what the file holds. So the metadata of a legacy storage is the defaults of its
  format with the model metadata on top.
- The iq.tar element ``ScalingFactor`` is ``scalingfactor`` in a legacy ``Meta`` and
  ``full_scale_volts`` in the model.
- A collection keeps the metadata of its file apart; a legacy storage holds the file
  metadata and its own, with its own on top.
- An iqw file stores no clock. A legacy storage has no ``clock`` key then, and the
  model holds the default clock of 1 GHz.
"""

from __future__ import annotations

import importlib.metadata
import io
import json
import re
import tarfile
import warnings
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

import RsWaveform
from RsWaveform import (
    MultiChannelWaveform,
    MultiSegmentWaveform,
    Waveform,
    codecs,
    iqw,
    npz,
    wv,
)
from RsWaveform.errors import ClippingWarning, WaveformFileError
from RsWaveform.legacy import IqTar, Iqw, LoadInterface, SaveInterface, Storage
from RsWaveform.legacy import RsWaveform as LegacyWaveform
from RsWaveform.legacy.meta.defaults import DefaultClock

from ._wvhelp import make_wv_from_codes, payload_codes

TESTS = Path(__file__).parent
DATA = TESTS / "data"
GOLDENS = TESTS / "goldens"
FULL_SCALE = 32767
NO_SAMPLES = np.empty(0, dtype=np.complex64)

# The 0.6 files of the reference set hold a block layout that warns when it is read.
pytestmark = pytest.mark.filterwarnings("ignore::RsWaveform.errors.IqTarSpecWarning")


def _legacy_wv() -> LegacyWaveform:
    return LegacyWaveform()


def _legacy_npz() -> LegacyWaveform:
    return LegacyWaveform(load=npz.Load, save=npz.Save)


@dataclass(frozen=True)
class Reference:
    """A file that both paths read, and how to open it with the legacy classes."""

    name: str
    format: str
    legacy: Callable[[], LegacyWaveform]
    path: Path | None = None
    options: Mapping[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return self.name


# Every reference file carries a date. Without one, the writers would stamp the time of
# the call and the byte comparisons below could fail at a second boundary, so
# ``test_every_reference_file_carries_a_date`` guards it.
# Files with two samples only, and the files that hold several segments or channels.
SMALL = ("dummy.wv", "dummy.iqw", "dummy.iq.tar", "dummy_iso_time.iq.tar")
MULTI = ("dummy_mwv.wv", "dummy_multi_channel.iq.tar")

STATIC = [
    Reference("dummy.wv", "wv", _legacy_wv, DATA / "dummy.wv"),
    Reference("dummy_mwv.wv", "wv", _legacy_wv, DATA / "dummy_mwv.wv"),
    Reference("huge_dummy.wv", "wv", _legacy_wv, DATA / "huge_dummy.wv"),
    Reference("golden single.wv", "wv", _legacy_wv, GOLDENS / "single.wv"),
    Reference("golden single_odd.wv", "wv", _legacy_wv, GOLDENS / "single_odd.wv"),
    Reference("dummy.iqw", "iqw", Iqw, DATA / "dummy.iqw"),
    Reference("dummy_huge.iqw", "iqw", Iqw, DATA / "dummy_huge.iqw"),
    Reference("dummy.iq.tar", "iqtar", IqTar, DATA / "dummy.iq.tar"),
    Reference("dummy_iso_time.iq.tar", "iqtar", IqTar, DATA / "dummy_iso_time.iq.tar"),
    Reference(
        "dummy_multi_channel.iq.tar",
        "iqtar",
        IqTar,
        DATA / "dummy_multi_channel.iq.tar",
    ),
    Reference("dummy_huge.iq.tar", "iqtar", IqTar, DATA / "dummy_huge.iq.tar"),
    Reference(
        "dummy.npz", "npz", _legacy_npz, DATA / "dummy.npz", {"allow_pickle": True}
    ),
]
# Two npz files that the legacy writer makes in the tests: one entry, and two entries
# that differ in length and clock. The package ships no npz file of the current layout.
GENERATED = [
    Reference("generated one-entry.npz", "npz", _legacy_npz),
    Reference("generated two-entry.npz", "npz", _legacy_npz),
]
REFERENCES = STATIC + GENERATED


def _write_generated_npz(path: Path, entries: int) -> None:
    """Write an npz file of ``entries`` entries with the legacy writer; seeded."""
    rng = np.random.default_rng(entries)
    wf = _legacy_npz()
    for index in range(entries):
        length = 40 + 25 * index
        samples = rng.uniform(-1, 1, (length, 2)).astype(np.float32)
        storage = wf.parent_storage.storages[0] if index == 0 else Storage()
        if index:
            wf.parent_storage.add_storage(storage)
        storage.data = (samples[:, 0] + 1j * samples[:, 1]).astype(np.complex64)
        storage.meta.update(
            clock=1e6 * (index + 1),
            comment=f"entry {index}",
            date=datetime(2024, 5, 6, 7, 8, index),
            tags=("a", index),
            weights=np.array([0.5, 1.5, 2.5]),
        )
    wf.save(str(path))


@pytest.fixture(scope="module")
def generated_files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    folder = tmp_path_factory.mktemp("generated")
    files = {
        "generated one-entry.npz": folder / "one.npz",
        "generated two-entry.npz": folder / "two.npz",
    }
    _write_generated_npz(files["generated one-entry.npz"], 1)
    _write_generated_npz(files["generated two-entry.npz"], 2)
    return files


@dataclass(frozen=True)
class Opened:
    """A reference with the path that exists on disk."""

    reference: Reference
    path: Path

    def __str__(self) -> str:
        return self.reference.name

    @property
    def format(self) -> str:
        return self.reference.format

    @property
    def options(self) -> Mapping[str, Any]:
        return self.reference.options

    def legacy_load(self, **options: Any) -> LegacyWaveform:
        """Return the legacy object that has loaded the file."""
        wf = self.reference.legacy()
        wf.load(str(self.path), **{**self.options, **options})
        return wf

    def model_load(self, **options: Any) -> Any:
        """Return what ``RsWaveform.load`` makes of the file."""
        return RsWaveform.load(self.path, **{**self.options, **options})


def references(*formats: str, exclude: tuple[str, ...] = ()) -> list[Reference]:
    """Return the references of the given formats (all if none) except ``exclude``."""
    return [
        r
        for r in REFERENCES
        if (not formats or r.format in formats) and r.name not in exclude
    ]


def opened_fixture(selected: list[Reference]) -> Any:
    """Return a fixture that runs a test once for each of the ``selected`` files."""

    @pytest.fixture(params=selected, ids=str)
    def opened_file(
        request: pytest.FixtureRequest, generated_files: dict[str, Path]
    ) -> Opened:
        reference: Reference = request.param
        return Opened(reference, reference.path or generated_files[reference.name])

    return opened_file


# The files that hold one segment or channel, and are big enough for a window.
WINDOW_FILES = references("wv", "iqw", "iqtar", exclude=SMALL + MULTI)
opened = opened_fixture(REFERENCES)
opened_window = opened_fixture(WINDOW_FILES)
opened_multi = opened_fixture([r for r in REFERENCES if r.name in MULTI])
opened_single_part = opened_fixture(references("wv", "iqw", "iqtar", exclude=MULTI))
opened_wv_iqw = opened_fixture(references("wv", "iqw"))
opened_iqtar = opened_fixture(references("iqtar"))
opened_saved = opened_fixture(references(exclude=("dummy.npz",)))
opened_dated = opened_fixture(references("wv", "iqtar", "npz"))  # an iqw file has none


# -- helpers ---------------------------------------------------------------------


def waveform_of(iq: np.ndarray, clock: float, meta: Mapping[str, Any]) -> Waveform:
    """Return a ``Waveform``; the metadata keys are the caller's, not the typed ones."""
    return Waveform(iq, clock, cast("Any", dict(meta)))


def same_meta(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    """Compare two metadata mappings by value, with arrays and NaN handled."""
    return waveform_of(NO_SAMPLES, 1.0, left) == waveform_of(NO_SAMPLES, 1.0, right)


def load_waveform(source: Any, **options: Any) -> Waveform:
    """Load a file that holds one waveform as a typed ``Waveform``."""
    return Waveform.load(source, **options)


# The keys that a legacy ``Meta`` holds before a file is loaded, as 0.6.0 had them
# (without ``clock``, which every file or storage sets). Spelled out on purpose: a
# changed default must fail the metadata test.
LEGACY_META_DEFAULTS: dict[str, Any] = {
    "type": ("SMU-WV", 0),
    "copyright": "Rohde & Schwarz",
    "comment": "Created with RsWaveform",
    "marker": {},
    "control_length": None,
    "control_list": None,
    "rms": None,
    "peak": None,
    "samples": None,
    "reflevel": None,
    "date": None,
    "center_frequency": 1e9,
    "scalingfactor": 1,
}


def legacy_meta_expected(format: str, model: Any, index: int) -> dict[str, Any]:
    """Return the metadata that a legacy storage holds for part ``index`` of ``model``.

    The defaults of the format come first, then the file metadata of a collection,
    then the metadata of the part, then the clock of the part.
    """
    part = model.parts[index]
    file_meta = {} if isinstance(model, Waveform) else model.meta
    merged = {**file_meta, **part.meta}
    if format == "iqtar":
        merged = {
            ("scalingfactor" if key == "full_scale_volts" else key): value
            for key, value in merged.items()
        }
    if format in ("wv", "iqtar"):
        merged = {**LEGACY_META_DEFAULTS, **merged}
    if format != "iqw":  # an iqw file has no clock; the legacy meta has no such key
        merged["clock"] = part.clock
    return merged


def storages_of(wf: LegacyWaveform) -> list[Storage]:
    return wf.parent_storage.storages


def independent_samples(opened: Opened) -> np.ndarray | None:
    """Decode the file without the package: all parts one after the other.

    Returns None for a file whose layout this decoder does not know (several iq.tar
    channels, or an iq.tar file that does not hold float32).
    """
    path = opened.path
    if opened.format == "wv":
        codes = payload_codes(path.read_bytes()).astype(np.float64)
        return (codes[:, 0] + 1j * codes[:, 1]) / FULL_SCALE
    if opened.format == "iqw":
        pairs = np.fromfile(path, dtype="<f4").reshape(-1, 2)
        return pairs[:, 0] + 1j * pairs[:, 1]
    if opened.format == "npz":
        if opened.options.get("allow_pickle"):
            return None  # the arrays of an old file are pickled objects
        with np.load(path) as archive:
            return np.concatenate([archive[f"iq_{n}"] for n in range(archive["count"])])
    return _iqtar_samples(path)


def _iqtar_samples(path: Path) -> np.ndarray | None:
    with tarfile.open(path) as archive:
        members = {}
        for member in archive.getmembers():
            handle = archive.extractfile(member)
            assert handle is not None
            members[member.name] = handle.read()
    xml = next(text for name, text in members.items() if name.endswith(".xml")).decode()
    data = next(raw for name, raw in members.items() if not name.endswith(".xml"))

    def element(name: str, default: str | None = None) -> str:
        found = re.search(rf"<{name}[^>]*>([^<]*)</{name}>", xml)
        if found is None and default is not None:
            return default
        assert found, name
        return found.group(1)

    if element("NumberOfChannels", "1") != "1" or element("DataType") != "float32":
        return None
    pairs = np.frombuffer(data, dtype="<f4").reshape(-1, 2) * float(
        element("ScalingFactor")
    )
    return pairs[:, 0] + 1j * pairs[:, 1]


def concatenated(parts: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def model_of(opened: Opened) -> Any:
    """Return the model object that a legacy-loaded file maps to, built by hand.

    The mapping is the one of the legacy classes' save: each storage becomes a part
    with its clock, and its metadata minus ``clock``, with ``scalingfactor`` as
    ``full_scale_volts`` for iq.tar. It does not use the legacy view of the package.
    """
    storages = storages_of(opened.legacy_load())
    renames = {"scalingfactor": "full_scale_volts"} if opened.format == "iqtar" else {}
    parts = [
        waveform_of(
            s.data,
            s.meta.get("clock", DefaultClock(1e9)),
            {renames.get(k, k): v for k, v in s.meta.items() if k != "clock"},
        )
        for s in storages
    ]
    if len(parts) == 1:
        return parts[0]
    if opened.format == "iqtar":
        return MultiChannelWaveform(parts)
    return MultiSegmentWaveform(parts)


# -- the reference list ------------------------------------------------------------


def test_the_reference_list_holds_every_waveform_file_of_the_data_folders():
    patterns = ("*.wv", "*.iqw", "*.iq.tar", "*.npz")
    on_disk = {
        path
        for folder in (DATA, GOLDENS)
        for pattern in patterns
        for path in folder.glob(pattern)
    }

    assert on_disk == {reference.path for reference in STATIC}


def test_every_reference_file_carries_a_date(opened_dated):
    for storage in storages_of(opened_dated.legacy_load()):
        assert storage.meta["date"] is not None


# -- load: samples ---------------------------------------------------------------


def test_samples_equal_in_both_paths_and_the_independent_decoder(opened):
    legacy = [s.data for s in storages_of(opened.legacy_load())]
    model = [part.iq for part in opened.model_load().parts]

    assert len(model) == len(legacy)
    for left, right in zip(legacy, model, strict=True):
        assert left.dtype == right.dtype == np.complex64
        np.testing.assert_array_equal(left, right)
    expected = independent_samples(opened)
    if expected is not None:
        np.testing.assert_allclose(concatenated(model), expected, rtol=0, atol=1e-6)
        assert sum(len(part) for part in model) == len(expected)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_requested_dtype_gives_the_same_samples(opened, dtype):
    legacy = storages_of(opened.legacy_load(dtype=dtype))
    model = opened.model_load(dtype=dtype).parts

    for left, right in zip(legacy, model, strict=True):
        assert left.data.dtype == right.iq.dtype == dtype
        np.testing.assert_array_equal(left.data, right.iq)


# -- load: clocks and metadata ---------------------------------------------------


def test_clocks_equal_in_both_paths(opened):
    legacy = storages_of(opened.legacy_load())
    model = opened.model_load().parts

    for storage, part in zip(legacy, model, strict=True):
        if opened.format == "iqw":
            assert "clock" not in storage.meta
            assert type(part.clock) is DefaultClock and part.clock == 1e9
        else:
            assert float(storage.meta["clock"]) == float(part.clock) > 0
            assert type(storage.meta["clock"]) is type(part.clock)


def test_metadata_is_the_format_defaults_with_the_model_metadata_on_top(opened):
    legacy = storages_of(opened.legacy_load())
    model = opened.model_load()

    assert len(legacy) == len(model.parts)
    for index, storage in enumerate(legacy):
        expected = legacy_meta_expected(opened.format, model, index)
        assert same_meta(dict(storage.meta.items()), expected), (
            f"{dict(storage.meta.items())!r} != {expected!r}"
        )


def test_known_values_of_the_reference_files():
    wv_file = RsWaveform.load(DATA / "dummy.wv")
    assert isinstance(wv_file, Waveform) and wv_file.clock == 100e6
    assert wv_file.meta["comment"] == "Test waveform file"
    segments = RsWaveform.load(DATA / "dummy_mwv.wv")
    assert isinstance(segments, MultiSegmentWaveform)
    assert [part.clock for part in segments.parts] == [200e6, 200e6]
    tar = RsWaveform.load(DATA / "dummy.iq.tar")
    assert isinstance(tar, Waveform) and tar.clock == 10e3
    assert tar.meta["full_scale_volts"] == 1.0
    channels = RsWaveform.load(DATA / "dummy_multi_channel.iq.tar")
    assert isinstance(channels, MultiChannelWaveform) and len(channels) == 2


def test_the_type_that_the_model_returns_follows_the_legacy_storage_count(opened):
    model = opened.model_load()
    count = len(storages_of(opened.legacy_load()))

    assert isinstance(model, Waveform) == (count == 1)
    assert len(model.parts) == count


# -- load: windows ---------------------------------------------------------------

WINDOWS = [(0, 10), (7, 33), (100, 1), (0, 100_000), (99_990, 100), (100_020, 50)]


def test_window_of_a_file_with_several_parts_is_refused_in_both_paths(opened_multi):
    with pytest.raises(ValueError):
        opened_multi.reference.legacy().load_in_chunks(str(opened_multi.path), 5, 1)
    with pytest.raises(ValueError):
        RsWaveform.load(opened_multi.path, offset=1, count=5)


@pytest.mark.parametrize(("offset", "count"), WINDOWS)
def test_window_gives_the_same_samples_in_both_paths(opened_window, offset, count):
    wf = opened_window.reference.legacy()
    wf.load_in_chunks(str(opened_window.path), count, offset)
    model = RsWaveform.load(opened_window.path, offset=offset, count=count)

    legacy = storages_of(wf)
    assert len(legacy) == len(model.parts)
    for storage, part in zip(legacy, model.parts, strict=True):
        np.testing.assert_array_equal(storage.data, part.iq)
        assert storage.data.dtype == part.iq.dtype


def test_window_equals_the_slice_of_the_whole_file(opened_single_part):
    whole = opened_single_part.model_load()
    window = RsWaveform.load(opened_single_part.path, offset=1, count=1)

    for part, win in zip(whole.parts, window.parts, strict=True):
        np.testing.assert_array_equal(win.iq, part.iq[1:2])


# -- load: errors ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("format", "legacy", "content"),
    [
        ("wv", _legacy_wv, b"{TYPE: SMU-WV,0}{CLOCK: 1e6}{WAVEFORM-9:#abc"),
        ("wv", _legacy_wv, b"not a waveform file"),
        ("iqtar", IqTar, b"this is not a tar archive"),
    ],
    ids=["wv-truncated", "wv-garbage", "iqtar-garbage"],
)
@pytest.mark.filterwarnings("ignore::RsWaveform.errors.WvSpecWarning")
def test_damaged_file_fails_with_the_same_error_in_both_paths(format, legacy, content):
    with pytest.raises(Exception) as legacy_error:  # noqa: B017 - the class is the point
        legacy().load(io.BytesIO(content))
    with pytest.raises(ValueError) as model_error:
        RsWaveform.load(io.BytesIO(content), format=format)

    # The model path wraps an error of a third-party decoder in a WaveformFileError
    # that names the format and keeps the original as its cause; a parse error of the
    # package passes through as it is.
    model = model_error.value
    if type(model) is WaveformFileError:
        model = model.__cause__
    assert type(model) is type(legacy_error.value)


# -- save: bytes -----------------------------------------------------------------

SAVE_OPTIONS = {
    "wv": [
        {},
        {"gain": 0.5},
        {"rounding": "half_even"},
        {"rounding": "half_up"},
        {"scale": 32768, "rounding": "half_even"},
    ],
    "iqw": [{}],
    "iqtar": [{}, {"scale": 0.5}, {"legacy_block_layout": True}],
    "npz": [{}],
}
# The pickled npz file is no output of any writer of this version.
SAVE_CASES = [
    pytest.param(reference, options, id=f"{reference.name}-{sorted(options)}")
    for reference in references(exclude=("dummy.npz",))
    for options in SAVE_OPTIONS[reference.format]
]


def written(save: Callable[[io.BytesIO], None]) -> bytes:
    buffer = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        save(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize(("reference", "options"), SAVE_CASES)
def test_save_writes_the_same_bytes_in_both_paths(reference, options, generated_files):
    opened = Opened(reference, reference.path or generated_files[reference.name])
    legacy = opened.legacy_load()
    model = model_of(opened)

    legacy_bytes = written(lambda buffer: legacy.save(buffer, **options))
    model_bytes = written(
        lambda buffer: RsWaveform.save(model, buffer, format=opened.format, **options)
    )

    if opened.format == "npz":
        assert_npz_equal_but_for_the_layout_members(
            legacy_bytes, model_bytes, extra_members=not isinstance(model, Waveform)
        )
    else:
        assert model_bytes == legacy_bytes


def assert_member_equal(name: str, old: np.ndarray, new: np.ndarray) -> None:
    """Compare an npz member; the JSON text of the metadata is compared as data.

    The legacy loader keeps the ``clock`` key where the file had it, and the model
    writes it last, so the text of ``meta_<n>`` can differ in the order of its keys.
    """
    if name.startswith("meta_"):
        assert json.loads(str(new)) == json.loads(str(old)), name
    else:
        assert new.tobytes() == old.tobytes(), name


def assert_npz_equal_but_for_the_layout_members(
    legacy: bytes, model: bytes, *, extra_members: bool
) -> None:
    """The model npz file of a collection adds ``layout`` and ``file_meta`` only."""
    with np.load(io.BytesIO(legacy)) as old, np.load(io.BytesIO(model)) as new:
        added = {"layout", "file_meta"} if extra_members else set()
        assert set(new.files) - set(old.files) == added
        for name in old.files:
            assert new[name].dtype == old[name].dtype
            assert_member_equal(name, old[name], new[name])


def test_loaded_wv_and_iqw_files_are_saved_to_the_same_bytes_in_both_paths(
    opened_wv_iqw,
):
    legacy = written(lambda buffer: opened_wv_iqw.legacy_load().save(buffer))
    model = written(
        lambda buffer: RsWaveform.save(
            opened_wv_iqw.model_load(), buffer, format=opened_wv_iqw.format
        )
    )

    assert model == legacy


def test_iqtar_model_save_leaves_out_the_center_frequency_that_it_never_read(
    opened_iqtar,
):
    opened = opened_iqtar
    loaded = opened.model_load()
    assert "center_frequency" not in loaded.meta
    legacy = written(lambda buffer: opened.legacy_load().save(buffer))
    model = written(lambda buffer: RsWaveform.save(loaded, buffer, format="iqtar"))

    assert b"CenterFrequency" in legacy
    assert b"CenterFrequency" not in model


@pytest.mark.parametrize("name", ["single", "single_odd"])
def test_golden_payload_survives_a_load_and_save_in_both_paths(name):
    codes = np.load(GOLDENS / f"{name}.codes.npy")
    path = GOLDENS / f"{name}.wv"
    legacy = LegacyWaveform(file=str(path))
    model = load_waveform(path)

    from_legacy = written(lambda buffer: legacy.save(buffer))
    from_model = written(lambda buffer: RsWaveform.save(model, buffer, format="wv"))

    np.testing.assert_array_equal(payload_codes(from_legacy), codes)
    np.testing.assert_array_equal(payload_codes(from_model), codes)
    assert from_model == from_legacy


# -- save: warnings --------------------------------------------------------------


def clipped_waveform() -> Waveform:
    iq = np.array([0.5 + 0.5j, 1.5 - 0.25j, -2.0 + 0j], dtype=np.complex64)
    return waveform_of(iq, 1e6, {"date": datetime(2020, 1, 2, 3, 4, 5)})


def test_clipping_warns_with_the_same_message_in_both_paths():
    model = clipped_waveform()
    legacy = LegacyWaveform()
    legacy.data[0] = model.iq
    legacy.meta[0].update(clock=1e6, date=model.meta["date"])

    with pytest.warns(ClippingWarning) as legacy_record:
        legacy_bytes = written(lambda buffer: legacy.save(buffer))
    with pytest.warns(ClippingWarning) as model_record:
        model_bytes = written(lambda buffer: model.save(buffer, format="wv"))

    assert str(legacy_record[0].message) == str(model_record[0].message)
    assert legacy_bytes == model_bytes
    np.testing.assert_array_equal(
        payload_codes(model_bytes), [[16384, 16384], [32767, -8192], [-32768, 0]]
    )


# -- hooks of the legacy classes -------------------------------------------------

CODES = np.arange(-8, 8, dtype="<i2").reshape(-1, 2) * 1000
HOOK_DATE = datetime(2021, 3, 4, 5, 6, 7)


class DelegatingWvSave(wv.Save):
    """An override of the quantizer that calls the stock one."""

    calls = 0

    @staticmethod
    def _prepare_data(data, scale=FULL_SCALE, rounding="half_away"):
        DelegatingWvSave.calls += 1
        return wv.Save._prepare_data(data, scale, rounding)


class NegatingWvSave(wv.Save):
    """An override of the quantizer that flips every code."""

    @staticmethod
    def _prepare_data(data, scale=FULL_SCALE, rounding="half_away"):
        return -wv.Save._prepare_data(data, scale, rounding)


class DelegatingWvLoad(wv.Load):
    """An override of the decoder that calls the stock one."""

    calls = 0

    @staticmethod
    def _extract_iq(tags, dtype=np.complex64):
        DelegatingWvLoad.calls += 1
        return wv.Load._extract_iq(tags, dtype)


class HalvingWvLoad(wv.Load):
    """An override of the decoder that halves every sample."""

    @staticmethod
    def _extract_iq(tags, dtype=np.complex64):
        return wv.Load._extract_iq(tags, dtype) * 0.5


class DelegatingIqwSave(iqw.Save):
    @staticmethod
    def _prepare_data(iq_samples):
        return iqw.Save._prepare_data(iq_samples)


class NegatingIqwSave(iqw.Save):
    @staticmethod
    def _prepare_data(iq_samples):
        return -iqw.Save._prepare_data(iq_samples)


class DelegatingIqwLoad(iqw.Load):
    def _extract_iq(self, content):
        return super()._extract_iq(content)


class HalvingIqwLoad(iqw.Load):
    def _extract_iq(self, content):
        return super()._extract_iq(content) * 0.5


def hook_waveform() -> Waveform:
    rng = np.random.default_rng(11)
    pairs = rng.uniform(-0.9, 0.9, (24, 2)).astype(np.float32)
    meta = {"date": HOOK_DATE, "comment": "hooks"}
    iq = (pairs[:, 0] + 1j * pairs[:, 1]).astype(np.complex64)
    return waveform_of(iq, 2e6, meta)


def legacy_from(
    model: Waveform, save: type[SaveInterface], load: type[LoadInterface]
) -> LegacyWaveform:
    wf = LegacyWaveform(load=load, save=save)
    wf.data[0] = model.iq
    wf.meta[0].update(model.meta)
    wf.meta[0]["clock"] = model.clock
    return wf


def test_wv_save_override_that_delegates_writes_the_bytes_of_the_model_path():
    model = hook_waveform()
    DelegatingWvSave.calls = 0

    hooked = written(lambda b: legacy_from(model, DelegatingWvSave, wv.Load).save(b))

    assert DelegatingWvSave.calls == 1
    assert hooked == written(lambda b: model.save(b, format="wv"))


def test_wv_save_override_that_changes_the_codes_is_not_the_model_path():
    model = hook_waveform()
    stock = payload_codes(written(lambda b: model.save(b, format="wv")))

    hooked = payload_codes(
        written(lambda b: legacy_from(model, NegatingWvSave, wv.Load).save(b))
    )

    np.testing.assert_array_equal(hooked, -stock)
    assert np.any(stock)


def test_wv_load_override_that_delegates_reads_what_the_model_path_reads():
    content = make_wv_from_codes(CODES, 1e6)
    DelegatingWvLoad.calls = 0
    wf = LegacyWaveform(load=DelegatingWvLoad)
    wf.frombytes(content)

    assert DelegatingWvLoad.calls == 1
    model = load_waveform(io.BytesIO(content), format="wv")
    np.testing.assert_array_equal(wf.data[0], model.iq)


def test_wv_load_override_that_changes_the_samples_is_not_the_model_path():
    content = make_wv_from_codes(CODES, 1e6)
    wf = LegacyWaveform(load=HalvingWvLoad)
    wf.frombytes(content)

    model = load_waveform(io.BytesIO(content), format="wv")
    np.testing.assert_allclose(wf.data[0], 0.5 * model.iq, rtol=0, atol=1e-7)
    assert np.any(model.iq)


def test_iqw_save_override_that_delegates_writes_the_bytes_of_the_model_path():
    model = hook_waveform()
    model = Waveform(model.iq, DefaultClock(1e9))

    hooked = written(lambda b: legacy_from(model, DelegatingIqwSave, iqw.Load).save(b))

    assert hooked == written(lambda b: model.save(b, format="iqw"))


def test_iqw_save_override_that_changes_the_values_is_not_the_model_path():
    model = Waveform(hook_waveform().iq, DefaultClock(1e9))
    stock = written(lambda b: model.save(b, format="iqw"))

    hooked = written(lambda b: legacy_from(model, NegatingIqwSave, iqw.Load).save(b))

    np.testing.assert_array_equal(
        np.frombuffer(hooked, "<f4"), -np.frombuffer(stock, "<f4")
    )


def test_iqw_load_overrides_read_what_the_model_path_reads_or_halve_it():
    # Only the windowed load calls the hook, as in 0.6.
    model = Waveform(hook_waveform().iq, DefaultClock(1e9))
    content = written(lambda b: model.save(b, format="iqw"))
    window = load_waveform(io.BytesIO(content), format="iqw", offset=2, count=9)

    same = LegacyWaveform(load=DelegatingIqwLoad)
    same.load_in_chunks(io.BytesIO(content), 9, 2)
    half = LegacyWaveform(load=HalvingIqwLoad)
    half.load_in_chunks(io.BytesIO(content), 9, 2)

    np.testing.assert_array_equal(same.data[0], window.iq)
    np.testing.assert_array_equal(half.data[0], 0.5 * window.iq)
    assert np.any(window.iq)


# -- payload codec through an entry point ----------------------------------------


class MaskCodec:
    """A codec of a plugin: the stored bytes are XOR-masked."""

    tags = ("WWAVEFORM",)
    api_version = 1

    def decode(self, payload, tags):
        return bytes(byte ^ 0x5A for byte in payload)

    encode = decode


@pytest.fixture
def mask_entry_point(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Make ``MaskCodec`` an installed ``rswaveform.codecs`` entry point."""
    entry = importlib.metadata.EntryPoint(
        name="mask", value=f"{__name__}:MaskCodec", group=codecs.ENTRY_POINT_GROUP
    )
    entries = importlib.metadata.EntryPoints([entry])
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: entries)
    codecs.clear_codec_cache()
    yield
    codecs.clear_codec_cache()


def masked_file(codes: np.ndarray) -> bytes:
    plain = make_wv_from_codes(codes, 1e6)
    header = plain.split(b"{WAVEFORM-", 1)[0]
    body = MaskCodec().encode(np.ascontiguousarray(codes, "<i2").tobytes(), {})
    return header + f"{{WWAVEFORM-{len(body) + 1}: #".encode() + body + b"}"


def test_masked_file_decodes_to_the_samples_of_the_plain_file_in_both_paths(
    mask_entry_point,
):
    plain = load_waveform(io.BytesIO(make_wv_from_codes(CODES, 1e6)), format="wv")
    content = masked_file(CODES)
    legacy = LegacyWaveform()
    legacy.frombytes(content)

    model = load_waveform(io.BytesIO(content), format="wv")

    np.testing.assert_array_equal(model.iq, plain.iq)
    np.testing.assert_array_equal(legacy.data[0], plain.iq)
    assert model.meta["encryption_flag"] is True


def test_flagged_model_save_masks_the_payload_and_reloads(mask_entry_point):
    waveform = hook_waveform()
    waveform.meta["encryption_flag"] = True
    legacy = legacy_from(waveform, wv.Save, wv.Load)

    from_model = written(lambda b: waveform.save(b, format="wv"))
    from_legacy = written(lambda b: legacy.save(b))

    assert b"{WWAVEFORM-" in from_model and b"{WAVEFORM-" not in from_model
    assert from_model == from_legacy
    reloaded = load_waveform(io.BytesIO(from_model), format="wv")
    plain = load_waveform(
        io.BytesIO(written(lambda b: hook_waveform().save(b, format="wv"))),
        format="wv",
    )
    np.testing.assert_array_equal(reloaded.iq, plain.iq)


# -- integer iq.tar files, which only other writers produce ------------------------


def integer_iqtar(path: Path, codes: np.ndarray, data_type: str, factor: float) -> None:
    """Write a one-channel iq.tar file that holds integer I and Q codes."""
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<RS_IQ_TAR_FileFormat fileFormatVersion="2">\n'
        f"<Samples>{len(codes)}</Samples>\n"
        '<Clock unit="Hz">1000000.0</Clock>\n'
        "<Format>complex</Format>\n"
        f"<DataType>{data_type}</DataType>\n"
        f'<ScalingFactor unit="V">{factor}</ScalingFactor>\n'
        "<NumberOfChannels>1</NumberOfChannels>\n"
        f"<DataFilename>data.complex.1ch.{data_type}</DataFilename>\n"
        "</RS_IQ_TAR_FileFormat>\n"
    ).encode()
    payload = codes.astype("<i2" if data_type == "int16" else "i1").tobytes()
    with tarfile.open(path, "w") as archive:
        for name, content in (
            (f"data.complex.1ch.{data_type}", payload),
            ("data.xml", xml),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))


@pytest.mark.parametrize(
    ("data_type", "bits"), [("int16", 16), ("int8", 8)], ids=["int16", "int8"]
)
@pytest.mark.parametrize("factor", [1.0, 0.5])
def test_integer_iqtar_codes_are_divided_by_full_scale_in_both_paths(
    tmp_path, data_type, bits, factor
):
    rng = np.random.default_rng(5)
    limit = 2 ** (bits - 1)
    codes = rng.integers(-limit, limit, size=(40, 2))
    path = tmp_path / "ints.iq.tar"
    integer_iqtar(path, codes, data_type, factor)
    expected = (codes[:, 0] + 1j * codes[:, 1]) / limit * factor

    model = load_waveform(path)
    legacy = IqTar(file=str(path))

    np.testing.assert_allclose(model.iq, expected, rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(storages_of(legacy)[0].data, model.iq)
