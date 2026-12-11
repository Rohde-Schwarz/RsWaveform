"""The current writers give what RsWaveform 0.6.0 wrote for the same input.

``tests/data/from_060`` holds small files that 0.6.0 made of the input defined below
(``tools/make_060_fixtures.py`` documents how). That release has no typed API, so these
files do not depend on any code of this version. Both the current legacy classes and
``RsWaveform.save`` must write the same bytes (wv, iqw), the same archive members
(iq.tar) or the same arrays and metadata (npz). The input is repeated here as literal
values on purpose: the tests do not read it from the generator or from the fixtures.

What this pins down: the wv header and payload bytes with every rounding mode and with
a gain, the iqw bytes, the iq.tar XML and sample members with a scale factor and with
two channels, and the npz members with their metadata. What it does not pin down: the
tar container (its header format depends on the Python version, so the members are
compared), the compression of an npz file (so its members are compared), and any
behavior that these fourteen small files do not exercise.
"""

from __future__ import annotations

import io
import json
import re
import tarfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

import RsWaveform
from RsWaveform import MultiChannelWaveform, MultiSegmentWaveform, Waveform, npz
from RsWaveform.legacy import IqTar, Iqw, Storage
from RsWaveform.legacy import RsWaveform as LegacyWaveform

from ._wvhelp import payload_codes

FIXTURES = Path(__file__).parent / "data" / "from_060"
DATE = datetime(2024, 5, 6, 7, 8, 9)
# The +-0.5 entries are exact rounding ties at the wv full scale (16383.5); +-1.0 reach
# full scale.
SAMPLES_A = np.array(
    [0.5 + 0.5j, -0.5 - 0.5j, 0.25 + 0.125j, -0.75 + 0.0j, 1.0 - 1.0j, 0.0 + 0.0j],
    dtype=np.complex64,
)
SAMPLES_B = np.array([0.125 - 0.5j, -0.25 + 0.75j, 0.5 + 0.0j], dtype=np.complex64)
# Exact rounding ties at the wv full scale: every value times 32767 ends in .5.
TIES = (
    np.array([2.5, -2.5, 3.5, -3.5, 4.5, -4.5]) / 32767
    + 1j * np.array([0.5, -0.5, 1.5, -1.5, 2.5, -2.5]) / 32767
)

# The metadata that a 0.6.0 npz file holds for a storage, as literal JSON values.
NPZ_META = {
    "type": {"__tuple__": ["SMU-WV", 0]},
    "copyright": "Rohde & Schwarz",
    "comment": "made by 0.6.0",
    "marker": {},
    "control_length": None,
    "control_list": None,
    "rms": None,
    "peak": None,
    "samples": None,
    "reflevel": None,
    "date": {"__datetime__": "2024-05-06T07:08:09"},
    "center_frequency": 1000000000.0,
    "scalingfactor": 1,
}


def storage(samples: np.ndarray, clock: float, **meta: Any) -> Storage:
    made = Storage()
    made.data = samples
    made.meta.update(clock=clock, **meta)
    return made


def legacy(wf: Any, *storages: Storage) -> Any:
    wf.parent_storage.storages = []
    for one in storages:
        wf.parent_storage.add_storage(one)
    return wf


def typed_wv_meta() -> dict[str, Any]:
    return {"comment": "made by 0.6.0", "date": DATE}


def iqtar_meta() -> dict[str, Any]:
    return {
        "name": "fixture",
        "comment": "made by 0.6.0",
        "date": DATE,
        "center_frequency": 1e9,
    }


def npz_typed_meta() -> dict[str, Any]:
    """The full metadata of a 0.6.0 npz entry as the typed API holds it."""
    return {
        "type": ("SMU-WV", 0),
        "copyright": "Rohde & Schwarz",
        "comment": "made by 0.6.0",
        "marker": {},
        "control_length": None,
        "control_list": None,
        "rms": None,
        "peak": None,
        "samples": None,
        "reflevel": None,
        "date": DATE,
        "center_frequency": 1e9,
        "scalingfactor": 1,
    }


def waveform(samples: np.ndarray, clock: float, meta: dict[str, Any]) -> Waveform:
    return Waveform(samples, clock, cast("Any", meta))


@dataclass(frozen=True)
class Case:
    """One fixture: how both current paths build its input, and the save options."""

    name: str
    format: str
    legacy: Callable[[], Any]
    typed: Callable[[], Any]
    options: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return self.name


def _wv_legacy() -> Any:
    return legacy(LegacyWaveform(), storage(SAMPLES_A, 1e6, **typed_wv_meta()))


def _wv_typed() -> Waveform:
    return waveform(SAMPLES_A, 1e6, typed_wv_meta())


def _ties_legacy() -> Any:
    return legacy(LegacyWaveform(), storage(TIES, 1e6, **typed_wv_meta()))


def _ties_typed() -> Waveform:
    return waveform(TIES, 1e6, typed_wv_meta())


def _segments_legacy() -> Any:
    return legacy(
        LegacyWaveform(),
        storage(SAMPLES_A, 1e6, **typed_wv_meta()),
        storage(SAMPLES_B, 2e6, **typed_wv_meta()),
    )


def _segments_typed() -> MultiSegmentWaveform:
    return MultiSegmentWaveform(
        [
            waveform(SAMPLES_A, 1e6, typed_wv_meta()),
            waveform(SAMPLES_B, 2e6, typed_wv_meta()),
        ]
    )


def _iqtar_legacy() -> Any:
    return legacy(IqTar(), storage(SAMPLES_A, 1e6, **iqtar_meta()))


def _iqtar_typed() -> Waveform:
    return waveform(SAMPLES_A, 1e6, iqtar_meta())


def _channels_legacy() -> Any:
    other = SAMPLES_A[::-1].copy()
    return legacy(
        IqTar(),
        storage(SAMPLES_A, 1e6, **iqtar_meta()),
        storage(other, 1e6, **iqtar_meta()),
    )


def _channels_typed() -> MultiChannelWaveform:
    other = SAMPLES_A[::-1].copy()
    return MultiChannelWaveform(
        [waveform(SAMPLES_A, 1e6, {}), waveform(other, 1e6, {})],
        cast("Any", iqtar_meta()),
    )


def _npz_legacy(*storages: Storage) -> Any:
    return legacy(LegacyWaveform(load=npz.Load, save=npz.Save), *storages)


CASES = [
    Case("wv_single.wv", "wv", _wv_legacy, _wv_typed),
    Case("wv_half_even.wv", "wv", _wv_legacy, _wv_typed, {"rounding": "half_even"}),
    Case("wv_half_up.wv", "wv", _wv_legacy, _wv_typed, {"rounding": "half_up"}),
    Case("wv_gain_half.wv", "wv", _wv_legacy, _wv_typed, {"gain": 0.5}),
    Case("wv_ties.wv", "wv", _ties_legacy, _ties_typed),
    Case(
        "wv_ties_half_even.wv",
        "wv",
        _ties_legacy,
        _ties_typed,
        {"rounding": "half_even"},
    ),
    Case(
        "wv_ties_half_up.wv", "wv", _ties_legacy, _ties_typed, {"rounding": "half_up"}
    ),
    Case("wv_segments.wv", "wv", _segments_legacy, _segments_typed),
    Case(
        "iqw_single.iqw",
        "iqw",
        lambda: legacy(Iqw(), storage(SAMPLES_A, 1e9)),
        lambda: Waveform(SAMPLES_A, 1e9),
    ),
    Case("iqtar_single.iq.tar", "iqtar", _iqtar_legacy, _iqtar_typed),
    Case(
        "iqtar_scale_half.iq.tar",
        "iqtar",
        _iqtar_legacy,
        _iqtar_typed,
        {"scale": 0.5},
    ),
    Case("iqtar_two_channels.iq.tar", "iqtar", _channels_legacy, _channels_typed),
    Case(
        "npz_single.npz",
        "npz",
        lambda: _npz_legacy(storage(SAMPLES_A, 1e6, **typed_wv_meta())),
        lambda: waveform(SAMPLES_A, 1e6, npz_typed_meta()),
    ),
    Case(
        "npz_two_entries.npz",
        "npz",
        lambda: _npz_legacy(
            storage(SAMPLES_A, 1e6, **typed_wv_meta()),
            storage(SAMPLES_B, 2e6, **typed_wv_meta()),
        ),
        lambda: MultiSegmentWaveform(
            [
                waveform(SAMPLES_A, 1e6, npz_typed_meta()),
                waveform(SAMPLES_B, 2e6, npz_typed_meta()),
            ]
        ),
    ),
]


def fixture_bytes(case: Case) -> bytes:
    return (FIXTURES / case.name).read_bytes()


def tar_members(raw: bytes) -> dict[str, bytes]:
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        members = {}
        for member in archive.getmembers():
            handle = archive.extractfile(member)
            assert handle is not None
            members[member.name] = handle.read()
        return members


def npz_members(raw: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(raw)) as archive:
        return {name: archive[name] for name in archive.files}


def meta_text(array: np.ndarray) -> dict[str, Any]:
    return json.loads(str(array))


def written_by(case: Case, who: str, tmp_path: Path) -> bytes:
    """Return the bytes that the legacy class or the typed API write for the case.

    A file path is used for every format, because 0.6.0 names the members of an iq.tar
    archive after the file.
    """
    target = tmp_path / case.name
    if who == "legacy":
        case.legacy().save(str(target), **case.options)
    else:
        RsWaveform.save(case.typed(), target, format=case.format, **case.options)
    return target.read_bytes()


def wv_header_and_rest(raw: bytes) -> tuple[dict[bytes, bytes], bytes]:
    """Split a wv file into its header tags (without padding) and the rest."""
    head, _, rest = raw.partition(b"{WAVEFORM-")
    tags = dict(re.findall(rb"\{([^:{}]+):([^{}]*)\}", head))
    return {k: v for k, v in tags.items() if not k.startswith(b"EMPTYTAG")}, rest


def assert_same_wv(raw: bytes, expected: bytes) -> None:
    """Assert the same bytes, except for the last digit of computed level offsets.

    The level offsets of a multi-segment file are logarithms. The last digit of
    such a number depends on the math library of the platform (2.041199721226769 on
    one system, 2.0411997212267687 on another), and the length of the header padding
    follows the length of that text. A tag that differs must hold numbers that agree
    to 12 digits; the sample payload must be identical.
    """
    if raw == expected:
        return
    new, old = wv_header_and_rest(raw), wv_header_and_rest(expected)
    assert new[0].keys() == old[0].keys()
    assert new[1] == old[1], "the payload differs"
    different = [key for key in old[0] if new[0][key] != old[0][key]]
    assert different, "only the header padding differs"
    for key in different:
        new_numbers = [float(x) for x in new[0][key].split(b",")]
        old_numbers = [float(x) for x in old[0][key].split(b",")]
        np.testing.assert_allclose(
            new_numbers, old_numbers, rtol=1e-12, err_msg=str(key)
        )


def assert_same_as_060(case: Case, raw: bytes, *, typed_collection: bool) -> None:
    expected = fixture_bytes(case)
    if case.format == "wv":
        assert_same_wv(raw, expected)
    elif case.format == "iqw":
        assert raw == expected
    elif case.format == "iqtar":
        assert tar_members(raw) == tar_members(expected)
    else:
        old, new = npz_members(expected), npz_members(raw)
        # The typed writer names the layout of a collection; 0.6.0 did not.
        added = {"layout", "file_meta"} if typed_collection else set()
        assert set(new) - set(old) == added
        for name, value in old.items():
            if name.startswith("meta_"):
                assert meta_text(new[name]) == meta_text(value), name
            else:
                assert new[name].dtype == value.dtype, name
                np.testing.assert_array_equal(new[name], value, err_msg=name)


@pytest.mark.parametrize("case", CASES, ids=str)
@pytest.mark.parametrize("who", ["legacy", "typed"])
def test_current_writers_give_what_060_wrote(case, who, tmp_path):
    collection = who == "typed" and not isinstance(case.typed(), Waveform)

    assert_same_as_060(
        case, written_by(case, who, tmp_path), typed_collection=collection
    )


# -- the fixtures themselves, against codes that were worked out by hand ---------------

# Code = rounded sample * 32767. The ties at +-0.5 are 16383.5 and -16383.5: half away
# from zero gives +-16384, half up gives 16384 and -16383.
CODES_AWAY = np.array(
    [
        [16384, 16384],
        [-16384, -16384],
        [8192, 4096],
        [-24575, 0],
        [32767, -32767],
        [0, 0],
    ]
)
CODES_HALF_UP = CODES_AWAY.copy()
CODES_HALF_UP[1] = [-16383, -16383]
# The ties above: the real parts are 2.5, -2.5, 3.5, -3.5, 4.5, -4.5 and the imaginary
# parts 0.5, -0.5, 1.5, -1.5, 2.5, -2.5 (in codes). Half away from zero moves every one
# away from 0; half even goes to the even neighbor; half up goes toward +infinity.
TIES_AWAY = np.array([[3, 1], [-3, -1], [4, 2], [-4, -2], [5, 3], [-5, -3]])
TIES_EVEN = np.array([[2, 0], [-2, 0], [4, 2], [-4, -2], [4, 2], [-4, -2]])
TIES_UP = np.array([[3, 1], [-2, 0], [4, 2], [-3, -1], [5, 3], [-4, -2]])
# The gain 0.5 halves the samples before the rounding: 0.25 * 32767 = 8191.75 and so on.
CODES_GAIN = np.array(
    [
        [8192, 8192],
        [-8192, -8192],
        [4096, 2048],
        [-12288, 0],
        [16384, -16384],
        [0, 0],
    ]
)


@pytest.mark.parametrize(
    ("name", "codes"),
    [
        ("wv_single.wv", CODES_AWAY),
        ("wv_half_even.wv", CODES_AWAY),
        ("wv_half_up.wv", CODES_HALF_UP),
        ("wv_gain_half.wv", CODES_GAIN),
        ("wv_ties.wv", TIES_AWAY),
        ("wv_ties_half_even.wv", TIES_EVEN),
        ("wv_ties_half_up.wv", TIES_UP),
    ],
)
def test_the_wv_fixtures_hold_the_hand_computed_codes(name, codes):
    np.testing.assert_array_equal(payload_codes((FIXTURES / name).read_bytes()), codes)


def test_the_iqw_fixture_holds_the_float32_pairs_of_the_input():
    pairs = np.frombuffer((FIXTURES / "iqw_single.iqw").read_bytes(), dtype="<f4")

    np.testing.assert_array_equal(pairs[0::2], SAMPLES_A.real)
    np.testing.assert_array_equal(pairs[1::2], SAMPLES_A.imag)


def test_the_iqtar_fixtures_hold_the_input_and_the_scale_factor():
    for name, factor in (
        ("iqtar_single.iq.tar", b">1<"),
        ("iqtar_scale_half.iq.tar", b">0.5<"),
    ):
        members = tar_members((FIXTURES / name).read_bytes())
        xml = next(raw for key, raw in members.items() if key.endswith(".xml"))
        data = next(raw for key, raw in members.items() if not key.endswith(".xml"))
        assert b'<ScalingFactor unit="V"' + factor in xml
        pairs = np.frombuffer(data, dtype="<f4")
        np.testing.assert_array_equal(pairs[0::2], SAMPLES_A.real)
        np.testing.assert_array_equal(pairs[1::2], SAMPLES_A.imag)


def test_the_npz_fixtures_hold_the_input_and_the_literal_metadata():
    old = npz_members((FIXTURES / "npz_two_entries.npz").read_bytes())

    np.testing.assert_array_equal(old["iq_0"], SAMPLES_A)
    np.testing.assert_array_equal(old["iq_1"], SAMPLES_B)
    assert meta_text(old["meta_0"]) == {**NPZ_META, "clock": 1e6}
    assert meta_text(old["meta_1"]) == {**NPZ_META, "clock": 2e6}


def test_every_fixture_file_belongs_to_a_case():
    on_disk = {path.name for path in FIXTURES.iterdir()}

    assert on_disk == {case.name for case in CASES}


def test_a_last_digit_difference_of_a_level_offset_is_tolerated_and_nothing_else():
    expected = (FIXTURES / "wv_segments.wv").read_bytes()
    assert b"2.041199721226769}" in expected
    assert b"{EMPTYTAG-2:# }" in expected

    assert_same_wv(
        expected.replace(b"2.041199721226769}", b"2.0411997212267687}"), expected
    )
    for broken in (
        expected.replace(b"2.041199721226769}", b"2.041299721226769}"),
        expected.replace(b"{EMPTYTAG-2:# }", b"{EMPTYTAG-2:#  }"),
        expected.replace(b"{CLOCK:2000000.0}", b"{CLOCK:2000000.1}"),
        expected[:-3] + b"\x01" + expected[-2:],
    ):
        assert broken != expected
        with pytest.raises(AssertionError):
            assert_same_wv(broken, expected)
