"""The public ``save`` reports all three warnings at the line of the caller.

``RsWaveform.save`` and the ``save`` methods of the model classes reach the encoders
through several library frames. The warnings must still point at the user's code, with
every kind of target, and a filter that makes a warning an error must leave no file.
"""

from __future__ import annotations

import io
import subprocess
import sys
import textwrap
import warnings
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

import RsWaveform
from RsWaveform import (
    MultiChannelWaveform,
    MultiSegmentWaveform,
    Waveform,
)
from RsWaveform.errors import (
    ClippingWarning,
    ClockNotStoredWarning,
    ZeroedSamplesWarning,
)

THIS_FILE = Path(__file__).resolve()
LOUD = np.array([1.5 + 0.0j, 0.2 + 2.0j, -0.1 - 0.1j], dtype=np.complex64)
QUIET = np.array([0.5 + 0.25j, -0.5 - 0.25j], dtype=np.complex64)


def loud() -> Waveform:
    return Waveform(LOUD, 1e6)


def slow_clock() -> Waveform:
    return Waveform(QUIET, 2e6)


def zeroed() -> Waveform:
    return Waveform(
        np.array([1e-20 + 1j], dtype=np.complex64),
        1e6,
        {"full_scale_volts": 1e30},
    )


def where(warning: warnings.WarningMessage) -> tuple[Path, int]:
    return Path(warning.filename).resolve(), warning.lineno


def caught_from(call: Callable[[], object]) -> list[warnings.WarningMessage]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return caught


def of(category: type[Warning], caught: list[warnings.WarningMessage]):
    return [w for w in caught if issubclass(w.category, category)]


def line_of_next_statement() -> int:
    return sys._getframe(1).f_lineno + 1  # noqa: SLF001


def via_function(lines: list[int], waveform, target, **options) -> None:
    lines.append(line_of_next_statement())
    RsWaveform.save(waveform, target, **options)


def via_method(lines: list[int], waveform, target, **options) -> None:
    lines.append(line_of_next_statement())
    waveform.save(target, **options)


ENTRY_POINTS = [("function", via_function), ("method", via_method)]


def save_to(kind: str, tmp_path: Path, name: str):
    """Return ``(target, options)`` for a path or a stream."""
    if kind == "path":
        return str(tmp_path / name), {}
    return io.BytesIO(), {"format": name.rsplit(".", 1)[-1]}


@pytest.mark.parametrize("kind", ["path", "stream", "pathlike"])
@pytest.mark.parametrize(
    "entry", [e for _, e in ENTRY_POINTS], ids=[n for n, _ in ENTRY_POINTS]
)
def test_clipping_points_at_the_caller_of_a_public_save(tmp_path, entry, kind):
    if kind == "pathlike":
        target, options = tmp_path / "loud.wv", {}
    else:
        target, options = save_to(kind, tmp_path, "loud.wv")
    lines: list[int] = []

    def call():
        entry(lines, loud(), target, **options)

    (warning,) = of(ClippingWarning, caught_from(call))
    assert where(warning) == (THIS_FILE, lines[0])


@pytest.mark.parametrize("kind", ["path", "stream"])
@pytest.mark.parametrize(
    "entry", [e for _, e in ENTRY_POINTS], ids=[n for n, _ in ENTRY_POINTS]
)
def test_the_clock_warning_points_at_the_caller_of_a_public_save(tmp_path, entry, kind):
    target, options = save_to(kind, tmp_path, "slow.iqw")
    lines: list[int] = []

    def call():
        entry(lines, slow_clock(), target, **options)

    (warning,) = of(ClockNotStoredWarning, caught_from(call))
    assert where(warning) == (THIS_FILE, lines[0])


@pytest.mark.parametrize("kind", ["path", "stream"])
@pytest.mark.parametrize(
    "entry", [e for _, e in ENTRY_POINTS], ids=[n for n, _ in ENTRY_POINTS]
)
def test_the_zeroed_warning_points_at_the_caller_of_a_public_save(
    tmp_path, entry, kind
):
    if kind == "path":
        target, options = str(tmp_path / "zeroed.iq.tar"), {}
    else:
        target, options = io.BytesIO(), {"format": "iqtar"}
    lines: list[int] = []

    def call():
        entry(lines, zeroed(), target, **options)

    (warning,) = of(ZeroedSamplesWarning, caught_from(call))
    assert where(warning) == (THIS_FILE, lines[0])


@pytest.mark.parametrize("kind", ["path", "stream"])
def test_a_multi_segment_save_warns_at_the_caller(tmp_path, kind):
    segments = MultiSegmentWaveform([loud(), Waveform(LOUD * 2, 1e6)])
    target, options = save_to(kind, tmp_path, "segments.wv")
    lines: list[int] = []

    def call():
        lines.append(line_of_next_statement())
        segments.save(target, **options)

    (warning,) = of(ClippingWarning, caught_from(call))
    assert where(warning) == (THIS_FILE, lines[0])
    assert "clipped 4 values" in str(warning.message)


def test_a_multi_segment_save_through_the_function_warns_at_the_caller(tmp_path):
    segments = MultiSegmentWaveform([loud(), loud()])
    lines: list[int] = []

    def call():
        lines.append(line_of_next_statement())
        RsWaveform.save(segments, tmp_path / "segments.wv")

    (warning,) = of(ClippingWarning, caught_from(call))
    assert where(warning) == (THIS_FILE, lines[0])


def test_the_channels_of_npz_and_iqtar_do_not_warn(tmp_path):
    channels = MultiChannelWaveform([loud(), loud()])
    for name in ("c.npz", "c.iq.tar"):
        caught = caught_from(lambda path=tmp_path / name: channels.save(path))
        assert of(ClippingWarning, caught) == []
        assert of(ClockNotStoredWarning, caught) == []


def test_a_subclass_wrapper_of_the_caller_is_the_location(tmp_path):
    lines: list[int] = []

    def wrapper(waveform: Waveform, target: Path):
        lines.append(line_of_next_statement())
        waveform.save(target)

    (warning,) = of(
        ClippingWarning, caught_from(lambda: wrapper(loud(), tmp_path / "w.wv"))
    )
    assert where(warning) == (THIS_FILE, lines[0])


@pytest.mark.parametrize(
    "entry", [e for _, e in ENTRY_POINTS], ids=[n for n, _ in ENTRY_POINTS]
)
def test_an_error_filter_leaves_no_file_and_no_staging_directory(tmp_path, entry):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ClippingWarning):
            entry([], loud(), tmp_path / "loud.wv")
        with pytest.raises(ClockNotStoredWarning):
            entry([], slow_clock(), tmp_path / "slow.iqw")
        with pytest.raises(ZeroedSamplesWarning):
            entry([], zeroed(), tmp_path / "zeroed.iq.tar")
    assert list(tmp_path.iterdir()) == []


def test_an_error_filter_keeps_the_content_of_an_existing_file(tmp_path):
    target = tmp_path / "loud.wv"
    Waveform(QUIET, 1e6).save(target)
    before = target.read_bytes()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ClippingWarning):
            loud().save(target)
    assert target.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["loud.wv"]


def test_a_script_sees_each_line_of_the_public_save_under_the_default_filters():
    script = textwrap.dedent(
        """
        import io
        import numpy as np
        import RsWaveform

        loud = RsWaveform.Waveform(np.array([2.0 + 0j]), 1e6)
        slow = RsWaveform.Waveform(np.array([0.5 + 0j]), 2e6)
        loud.save(io.BytesIO(), format="wv")
        loud.save(io.BytesIO(), format="wv")
        RsWaveform.save(slow, io.BytesIO(), format="iqw")
        RsWaveform.save(slow, io.BytesIO(), format="iqw")
        """
    )
    result = subprocess.run(  # noqa: S603 - the interpreter running the tests
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    lines = [x for x in result.stderr.splitlines() if "Warning:" in x]
    assert len(lines) == 4
    assert all(x.startswith("<string>:") for x in lines)
    assert [x.split(":")[1] for x in lines] == ["8", "9", "10", "11"]


def test_bytes_do_not_depend_on_the_warnings(tmp_path):
    def dated() -> Waveform:
        return Waveform(LOUD, 1e6, {"date": datetime(2026, 3, 4, 5, 6, 7)})

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dated().save(tmp_path / "a.wv")
        buffer = io.BytesIO()
        dated().save(buffer, format="wv")
    assert (tmp_path / "a.wv").read_bytes() == buffer.getvalue()
