"""Saving to iqw warns when the clock is lost, and stays silent for a lossless save.

iqw stores no clock, and a loaded iqw file gets the default clock of 1 GHz. A save
loses the clock exactly when the waveform has another clock than that default.
"""

from __future__ import annotations

import io
import subprocess
import sys
import textwrap
import warnings
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import RsWaveform
from RsWaveform import WaveformItem, errors, iqw
from RsWaveform.conversion import convert, wv2iqw
from RsWaveform.errors import ClockNotStoredWarning
from RsWaveform.iqw import _model
from RsWaveform.legacy import Iqw, ParentStorage, Storage
from RsWaveform.legacy.meta.defaults import DEFAULT_CLOCK_HZ, DefaultClock
from RsWaveform.model.waveform import Waveform

THIS_FILE = Path(__file__).resolve()
SAMPLES = (np.arange(8) + 1j * np.arange(8)).astype(np.complex64) / 16


def where(warning: warnings.WarningMessage) -> Path:
    return Path(warning.filename).resolve()


def clock_warnings_from(call) -> list[warnings.WarningMessage]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [w for w in caught if issubclass(w.category, ClockNotStoredWarning)]


def silent(call):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return call()


def parent_with(clock) -> ParentStorage:
    storage = Storage()
    storage.data = SAMPLES
    if clock is None:
        storage.meta.pop("clock", None)
    else:
        storage.meta["clock"] = clock
    parent = ParentStorage()
    parent.storages = [storage]
    return parent


def save_legacy(parent: ParentStorage) -> bytes:
    buffer = io.BytesIO()
    iqw.Save().save(buffer, parent)
    return buffer.getvalue()


# -- the default is one constant -------------------------------------------------------


def test_the_default_clock_is_one_gigahertz():
    assert DEFAULT_CLOCK_HZ == 1e9


def test_a_loaded_iqw_has_the_default_clock():
    waveform = _model.decode(io.BytesIO(save_legacy(parent_with(None))))
    assert waveform.clock == DEFAULT_CLOCK_HZ
    assert isinstance(waveform.clock, DefaultClock)


def test_the_meta_defaults_use_the_same_constant():
    from RsWaveform.legacy.meta.defaults import META_IQTAR_DEFAULTS, META_WV_DEFAULTS

    assert META_WV_DEFAULTS["clock"] == DEFAULT_CLOCK_HZ
    assert META_IQTAR_DEFAULTS["clock"] == DEFAULT_CLOCK_HZ


def test_the_warning_class_is_a_user_warning_that_the_root_exports():
    assert issubclass(ClockNotStoredWarning, UserWarning)
    assert RsWaveform.ClockNotStoredWarning is errors.ClockNotStoredWarning


# -- the rule on the legacy saver ------------------------------------------------------


@pytest.mark.parametrize("clock", [1e6, 2e9, 1e9 + 1, 61.44e6, np.float32(1e6), 5])
def test_a_clock_other_than_the_default_warns_once_at_the_caller(clock):
    (warning,) = clock_warnings_from(lambda: save_legacy(parent_with(clock)))
    assert where(warning) == THIS_FILE


def test_the_message_says_what_is_lost_names_the_clock_and_suggests_formats():
    (warning,) = clock_warnings_from(lambda: save_legacy(parent_with(61.44e6)))
    text = str(warning.message)
    assert "iqw stores no clock" in text
    assert "61440000 Hz" in text
    assert "iq.tar" in text
    assert "npz" in text
    assert issubclass(warning.category, UserWarning)


@pytest.mark.parametrize(
    "clock",
    [None, DefaultClock(1e9), 1e9, 1_000_000_000, np.float64(1e9)],
    ids=["no clock key", "default clock", "float", "int", "numpy float"],
)
def test_the_default_clock_is_silent(clock):
    silent(lambda: save_legacy(parent_with(clock)))


def test_a_new_storage_is_silent():
    parent = ParentStorage()
    parent.storages[0].data = SAMPLES
    silent(lambda: save_legacy(parent))


def test_a_lossless_round_trip_is_silent(tmp_path):
    path = tmp_path / "samples.iqw"
    iqw.Save().save(str(path), parent_with(None))
    loaded = iqw.Load().load(str(path))
    again = tmp_path / "again.iqw"
    silent(lambda: iqw.Save().save(str(again), loaded))
    assert again.read_bytes() == path.read_bytes()


def test_a_round_trip_through_the_legacy_class_is_silent(tmp_path):
    path = tmp_path / "samples.iqw"
    iqw.Save().save(str(path), parent_with(None))
    waveform = Iqw(file=str(path))
    silent(lambda: waveform.save(str(tmp_path / "again.iqw")))


def test_the_bytes_do_not_depend_on_the_clock():
    expected = save_legacy(parent_with(None))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert save_legacy(parent_with(1e6)) == expected
        assert save_legacy(parent_with(3.5e9)) == expected


# Rule for the type of the clock: ``float(clock)`` decides. Any object that float()
# converts to a finite number is compared with the default; bool, str and bytes are
# no clocks and stay silent on purpose, as does everything float() cannot convert.


@pytest.mark.parametrize(
    ("clock", "shown"),
    [
        (np.float32(61.44e6), "61440000 Hz"),
        (np.int64(2_000_000_000), "2000000000 Hz"),
        (np.float16(1000), "1000 Hz"),
        (np.array(5e6), "5000000 Hz"),
        (Fraction(3, 2), "1.5 Hz"),
        (Decimal("2.5E6"), "2500000 Hz"),
        (2_000_000_000, "2000000000 Hz"),
        (-5.0, "-5 Hz"),
        (0.0, "0 Hz"),
    ],
    ids=[
        "numpy float32",
        "numpy int",
        "numpy float16",
        "0-d array",
        "Fraction",
        "Decimal",
        "int",
        "negative",
        "zero",
    ],
)
def test_any_object_that_float_converts_is_compared_with_the_default(clock, shown):
    (warning,) = clock_warnings_from(lambda: save_legacy(parent_with(clock)))
    assert shown in str(warning.message)


@pytest.mark.parametrize(
    "clock",
    [Fraction(1_000_000_000), Decimal("1E9"), np.float32(1e9), np.array(1e9)],
    ids=["Fraction", "Decimal", "numpy float32", "0-d array"],
)
def test_such_an_object_that_equals_the_default_is_silent(clock):
    silent(lambda: save_legacy(parent_with(clock)))


@pytest.mark.parametrize(
    "clock",
    [
        float("nan"),
        float("inf"),
        -float("inf"),
        np.float64("nan"),
        np.float32("inf"),
        Decimal("NaN"),
        Decimal("Infinity"),
    ],
    ids=[
        "nan",
        "inf",
        "-inf",
        "numpy nan",
        "numpy float32 inf",
        "Decimal NaN",
        "Decimal inf",
    ],
)
def test_a_clock_that_is_not_finite_is_silent(clock):
    silent(lambda: save_legacy(parent_with(clock)))


@pytest.mark.parametrize(
    "clock",
    [
        True,
        False,
        np.True_,
        "1e6",
        "not a number",
        b"1e6",
        10**400,
        np.array([1e6, 2e6]),
        np.array([1e6]),
        complex(1e6, 0),
        np.complex128(1e6),
        np.complex64(2e6),
        np.array(1e6 + 0j),
        np.array(True),
        np.array(5e6, dtype=object),
        np.array("5e6"),
        object(),
        [1e6],
    ],
    ids=[
        "True",
        "False",
        "numpy bool",
        "numeric string",
        "string",
        "bytes",
        "int beyond float",
        "array of two",
        "array of one",
        "complex",
        "numpy complex128",
        "numpy complex64",
        "0-d complex array",
        "0-d bool array",
        "0-d object array",
        "0-d string array",
        "object",
        "list",
    ],
)
def test_a_value_that_is_no_clock_is_silent_and_the_save_still_works(clock):
    expected = save_legacy(parent_with(None))
    assert silent(lambda: save_legacy(parent_with(clock))) == expected


@pytest.mark.parametrize(
    "error",
    [ValueError, TypeError, OverflowError, RuntimeError, KeyError, ZeroDivisionError],
)
def test_a_clock_that_raises_anything_in_float_is_silent(error):
    class Broken:
        def __float__(self):
            raise error("no float")

    silent(lambda: save_legacy(parent_with(Broken())))


def test_a_clock_whose_float_warns_does_not_leak_the_warning():
    class Noisy:
        def __float__(self):
            return 7e6

    (warning,) = clock_warnings_from(lambda: save_legacy(parent_with(Noisy())))
    assert "7000000 Hz" in str(warning.message)


def test_a_complex_clock_does_not_emit_a_complex_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        save_legacy(parent_with(np.complex128(1e6)))
    assert caught == []


def test_a_finite_clock_next_to_a_non_finite_one_is_named_alone(tmp_path):
    items: list[tuple[Path, WaveformItem]] = [
        (tmp_path / "a.iqw", {"data": SAMPLES, "meta": {"clock": float("nan")}}),
        (tmp_path / "b.iqw", {"data": SAMPLES, "meta": {"clock": 7e6}}),
        (tmp_path / "c.iqw", {"data": SAMPLES, "meta": {"clock": float("inf")}}),
    ]
    (warning,) = clock_warnings_from(lambda: RsWaveform.write_many(items))
    text = str(warning.message)
    assert "7000000 Hz" in text
    assert "nan" not in text
    assert "inf" not in text


def test_the_warning_comes_before_the_file_is_written(tmp_path):
    target = tmp_path / "lost.iqw"
    with warnings.catch_warnings():
        warnings.simplefilter("error", ClockNotStoredWarning)
        with pytest.raises(ClockNotStoredWarning):
            iqw.Save().save(str(target), parent_with(1e6))
    assert not target.exists()


def test_the_warning_can_be_silenced_with_the_filter_of_the_class():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", category=ClockNotStoredWarning)
        save_legacy(parent_with(1e6))


def test_a_subclass_that_wraps_save_is_the_location():
    lines: list[int] = []

    class Wrapping(iqw.Save):
        def save(self, *args, **kwargs):
            lines.append(sys._getframe().f_lineno + 1)  # noqa: SLF001
            return super().save(*args, **kwargs)

    (warning,) = clock_warnings_from(
        lambda: Wrapping().save(io.BytesIO(), parent_with(1e6))
    )
    assert warning.lineno == lines[0]


def test_a_subclass_that_overrides_the_write_warns_too():
    class Overriding(iqw.Save):
        def _write(self, file, data):
            file.write(b"")

    (warning,) = clock_warnings_from(
        lambda: Overriding().save(io.BytesIO(), parent_with(1e6))
    )
    assert where(warning) == THIS_FILE


# -- the adapter -----------------------------------------------------------------------


def waveform_with(clock) -> Waveform:
    return Waveform(SAMPLES, clock, {})


def test_the_adapter_warns_at_its_caller():
    (warning,) = clock_warnings_from(
        lambda: _model.encode(io.BytesIO(), waveform_with(1e6))
    )
    assert where(warning) == THIS_FILE
    assert "1000000 Hz" in str(warning.message)


@pytest.mark.parametrize("clock", [DefaultClock(1e9), 1e9, 1_000_000_000])
def test_the_adapter_is_silent_for_the_default_clock(clock):
    silent(lambda: _model.encode(io.BytesIO(), waveform_with(clock)))


def test_the_adapter_round_trip_is_silent():
    loaded = _model.decode(io.BytesIO(save_legacy(parent_with(None))))
    silent(lambda: _model.encode(io.BytesIO(), loaded))


def test_a_clock_given_to_the_loader_warns_when_it_is_saved_again():
    loaded = _model.decode(io.BytesIO(save_legacy(parent_with(None))), clock=2e6)
    (warning,) = clock_warnings_from(lambda: _model.encode(io.BytesIO(), loaded))
    assert "2000000 Hz" in str(warning.message)


def test_the_adapter_leaves_no_file_with_an_error_filter(tmp_path):
    target = tmp_path / "x.iqw"
    with warnings.catch_warnings():
        warnings.simplefilter("error", ClockNotStoredWarning)
        with pytest.raises(ClockNotStoredWarning):
            _model.encode(str(target), waveform_with(1e6))
    assert not target.exists()


# -- the other public paths ------------------------------------------------------------


def test_the_legacy_class_warns_at_the_caller_of_save(tmp_path):
    waveform = Iqw()
    waveform.data[0] = SAMPLES
    waveform.meta[0]["clock"] = 1e6
    (warning,) = clock_warnings_from(lambda: waveform.save(str(tmp_path / "a.iqw")))
    assert where(warning) == THIS_FILE


def test_the_legacy_class_tobytes_warns_at_its_caller():
    waveform = RsWaveform.legacy.RsWaveform(save=iqw.Save)
    waveform.data[0] = SAMPLES
    waveform.meta[0]["clock"] = 1e6
    (warning,) = clock_warnings_from(waveform.tobytes)
    assert where(warning) == THIS_FILE


def item(clock: float) -> WaveformItem:
    return {"data": SAMPLES, "meta": {"clock": clock}}


@pytest.mark.parametrize("workers", [1, 3])
def test_write_many_warns_once_per_clock_at_its_caller(tmp_path, workers):
    items = [
        (tmp_path / "a.iqw", item(1e6)),
        (tmp_path / "b.iqw", item(1e6)),
        (tmp_path / "c.iqw", item(2e6)),
        (tmp_path / "d.iqw", item(1e9)),
        (tmp_path / "e.wv", item(1e6)),
    ]
    warns = clock_warnings_from(lambda: RsWaveform.write_many(items, workers=workers))
    assert sorted(str(w.message).split("clock of ")[1][:7] for w in warns) == [
        "1000000",
        "2000000",
    ]
    assert {where(w) for w in warns} == {THIS_FILE}
    assert all(path.exists() for path, _ in items)


def test_write_many_with_the_default_clock_is_silent(tmp_path):
    silent(lambda: RsWaveform.write_many([(tmp_path / "a.iqw", item(1e9))]))


def test_the_wv_alias_of_write_many_does_not_warn_about_the_clock(tmp_path):
    assert (
        clock_warnings_from(
            lambda: RsWaveform.wv.write_many([(tmp_path / "a.wv", item(1e6))])
        )
        == []
    )


def test_convert_to_iqw_warns_once_at_its_caller(tmp_path):
    source = tmp_path / "source.wv"
    RsWaveform.write_many([(source, item(1e6))])
    (warning,) = clock_warnings_from(lambda: convert(source, tmp_path / "t.iqw"))
    assert where(warning) == THIS_FILE


def test_the_shortcut_of_convert_points_at_its_caller(tmp_path):
    source = tmp_path / "source.wv"
    RsWaveform.write_many([(source, item(1e6))])
    (warning,) = clock_warnings_from(lambda: wv2iqw(source, tmp_path / "t.iqw"))
    assert where(warning) == THIS_FILE


def test_convert_of_a_default_clock_is_silent(tmp_path):
    source = tmp_path / "source.wv"
    RsWaveform.write_many([(source, item(1e9))])
    silent(lambda: convert(source, tmp_path / "t.iqw"))


def test_convert_from_iqw_to_wv_is_silent(tmp_path):
    source = tmp_path / "source.iqw"
    iqw.Save().save(str(source), parent_with(None))
    silent(lambda: convert(source, tmp_path / "t.wv", clock=1e6))


# -- what a script sees ----------------------------------------------------------------


def run_script(body: str) -> str:
    result = subprocess.run(  # noqa: S603 - runs the interpreter of the tests
        [sys.executable, "-c", textwrap.dedent(body)],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    return result.stderr


def test_a_script_sees_the_warning_with_the_default_filters():
    stderr = run_script(
        """
        import io
        import numpy as np
        from RsWaveform import iqw
        from RsWaveform.legacy import ParentStorage

        parent = ParentStorage()
        parent.storages[0].data = np.zeros(4, dtype=np.complex64)
        parent.storages[0].meta["clock"] = 1e6
        iqw.Save().save(io.BytesIO(), parent)
        """
    )
    assert "ClockNotStoredWarning" in stderr
    assert "iqw stores no clock" in stderr
    assert "<string>:" in stderr


def test_a_script_can_silence_the_warning():
    stderr = run_script(
        """
        import io
        import warnings
        import numpy as np
        from RsWaveform import ClockNotStoredWarning, iqw
        from RsWaveform.legacy import ParentStorage

        warnings.filterwarnings("ignore", category=ClockNotStoredWarning)
        parent = ParentStorage()
        parent.storages[0].data = np.zeros(4, dtype=np.complex64)
        parent.storages[0].meta["clock"] = 1e6
        iqw.Save().save(io.BytesIO(), parent)
        """
    )
    assert "ClockNotStoredWarning" not in stderr
