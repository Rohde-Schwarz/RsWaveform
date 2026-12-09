"""The warnings of the wv ``Load`` and ``Save`` point at the code that called them.

Python shows a ``DeprecationWarning`` by default only when it points at ``__main__``,
so a warning that points into the library is hidden from the scripts that cause it.
"""

from __future__ import annotations

import io
import subprocess
import sys
import textwrap
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from RsWaveform import wv
from RsWaveform.errors import WvSpecWarning
from RsWaveform.legacy import ParentStorage, Storage
from RsWaveform.wv import _model

from ._wvhelp import make_wv_from_codes

CODES = np.arange(40, dtype="<i2").reshape(-1, 2) * 37
THIS_FILE = Path(__file__).resolve()
WV_PACKAGE = Path(wv.__file__).resolve().parent


def caught_from(call) -> list[warnings.WarningMessage]:
    """Return the warnings that ``call`` raises, whatever the filters say."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return caught


def where(warning: warnings.WarningMessage) -> Path:
    return Path(warning.filename).resolve()


def single_parent(clock: float | None = 1e6) -> ParentStorage:
    item = Storage()
    item.data = np.linspace(-0.4, 0.4, 12).astype(np.complex64)
    item.meta["date"] = datetime(2020, 1, 2, 3, 4, 5)
    if clock is not None:
        item.meta["clock"] = clock
    parent = ParentStorage()
    parent.storages = [item]
    return parent


def multi_parent(clock: float | None = 1e6) -> ParentStorage:
    parent = single_parent(clock)
    second = Storage()
    second.data = np.linspace(-0.2, 0.2, 5).astype(np.complex64)
    second.meta["clock"] = 2e6
    parent.storages.append(second)
    return parent


def wv_file(*edits: tuple[bytes, bytes]) -> bytes:
    """Return a wv file of 20 samples with the ``(old, new)`` edits applied."""
    content = make_wv_from_codes(CODES, 1e6)
    for old, new in edits:
        assert old in content
        content = content.replace(old, new)
    return content


def multi_file(lengths: bytes = b"12,8") -> bytes:
    raw = np.ascontiguousarray(CODES, dtype="<i2").tobytes()
    header = (
        b"{TYPE: SMU-MWV}{SAMPLES: 20}{CLOCK: 2000000.0}{MWV_SEGMENT_COUNT: 2}"
        b"{MWV_SEGMENT_LENGTH: " + lengths + b"}"
        b"{MWV_SEGMENT_CLOCK: 1000000.0,2000000.0}"
        b"{MWV_SEGMENT_LEVEL_OFFS: -1.0,-2.0,-3.0,-4.0}"
    )
    return header + f"{{WAVEFORM-{len(raw) + 1}:#".encode() + raw + b"}"


# -- the deprecated scale argument ---------------------------------------------------


@pytest.mark.parametrize("parent", [single_parent, multi_parent])
def test_the_scale_warning_points_at_the_caller_of_save(parent):
    caught = caught_from(
        lambda: wv.Save().save(io.BytesIO(), parent(), scale=32768),
    )
    (warning,) = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert "scale argument is deprecated" in str(warning.message)
    assert where(warning) == THIS_FILE


def test_the_scale_warning_of_a_subclass_points_at_its_caller():
    class Quiet(wv.Save):
        pass

    caught = caught_from(lambda: Quiet().save(io.BytesIO(), single_parent(), scale=1))
    (warning,) = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert where(warning) == THIS_FILE


def test_the_scale_warning_of_the_adapter_points_at_its_caller():
    waveform = _model.decode(io.BytesIO(wv_file()))
    caught = caught_from(lambda: _model.encode(io.BytesIO(), waveform, scale=32768))
    (warning,) = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert where(warning) == THIS_FILE


def test_a_script_sees_the_scale_warning_with_the_default_filters():
    script = textwrap.dedent(
        """
        import io
        import numpy as np
        from RsWaveform import wv
        from RsWaveform.legacy import ParentStorage

        parent = ParentStorage()
        parent.storages[0].data = np.zeros(4, dtype=np.complex64)
        parent.storages[0].meta["clock"] = 1e6
        wv.Save().save(io.BytesIO(), parent, scale=32768)
        """
    )
    result = subprocess.run(  # noqa: S603 - runs the interpreter of the tests
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert "the scale argument is deprecated" in result.stderr


# -- the specification warnings of the loader ---------------------------------------

HEADER_DEVIATIONS = {
    "missing clock": lambda: wv_file((b"{CLOCK: 1000000.0}", b"")),
    "missing samples": lambda: wv_file((b"{SAMPLES: 20}", b"")),
    "missing level": lambda: wv_file((b"{LEVEL OFFS: 0.000000,0.000000}", b"")),
    "type not first": lambda: wv_file(
        (b"{TYPE: SMU-WV,0}", b""),
        (b"{COPYRIGHT: test}", b"{COPYRIGHT: test}{TYPE: SMU-WV,0}"),
    ),
}


@pytest.mark.parametrize("name", list(HEADER_DEVIATIONS))
def test_load_warns_at_its_caller(name):
    content = HEADER_DEVIATIONS[name]()
    caught = caught_from(lambda: wv.Load().load(io.BytesIO(content)))
    specs = [w for w in caught if issubclass(w.category, WvSpecWarning)]
    assert specs
    assert {where(w) for w in specs} == {THIS_FILE}


@pytest.mark.parametrize("name", list(HEADER_DEVIATIONS))
def test_load_in_chunks_warns_at_its_caller(name):
    content = HEADER_DEVIATIONS[name]()
    caught = caught_from(lambda: wv.Load().load_in_chunks(io.BytesIO(content), 4, 1))
    specs = [w for w in caught if issubclass(w.category, WvSpecWarning)]
    assert specs
    assert {where(w) for w in specs} == {THIS_FILE}


def test_load_warns_about_bytes_between_tags_at_its_caller():
    content = wv_file((b"{CLOCK: 1000000.0}", b"{CLOCK: 1000000.0}junk"))
    caught = caught_from(lambda: wv.Load().load(io.BytesIO(content)))
    (warning,) = [w for w in caught if "unexpected bytes" in str(w.message)]
    assert where(warning) == THIS_FILE


def test_load_warns_about_a_segment_list_that_does_not_fit_at_its_caller():
    caught = caught_from(lambda: wv.Load().load(io.BytesIO(multi_file(b"12,8,3"))))
    (warning,) = [w for w in caught if "MWV_SEGMENT_LENGTH lists" in str(w.message)]
    assert where(warning) == THIS_FILE


def test_load_warns_about_a_sample_count_that_does_not_fit_at_its_caller():
    content = wv_file((b"{SAMPLES: 20}", b"{SAMPLES: 21}"))
    caught = caught_from(lambda: wv.Load().load(io.BytesIO(content)))
    (warning,) = [w for w in caught if "SAMPLES tag" in str(w.message)]
    assert where(warning) == THIS_FILE


def test_the_adapter_warns_at_its_caller():
    content = HEADER_DEVIATIONS["missing clock"]()
    caught = caught_from(lambda: _model.decode(io.BytesIO(content)))
    specs = [w for w in caught if issubclass(w.category, WvSpecWarning)]
    assert specs
    assert {where(w) for w in specs} == {THIS_FILE}


def test_a_warning_of_a_helper_that_a_subclass_calls_points_at_the_loader():
    class Calling(wv.Load):
        @staticmethod
        def _validate_header(tag_list, tags, strict):
            return wv.Load._validate_header(tag_list, tags, strict)

    content = HEADER_DEVIATIONS["missing clock"]()
    caught = caught_from(lambda: Calling().load(io.BytesIO(content)))
    (warning,) = [w for w in caught if issubclass(w.category, WvSpecWarning)]
    assert where(warning) == WV_PACKAGE / "load.py"


# -- the warning about the unset clock ------------------------------------------------


@pytest.mark.parametrize("parent", [single_parent, multi_parent])
def test_the_default_clock_warning_points_at_save(parent):
    caught = caught_from(lambda: wv.Save().save(io.BytesIO(), parent(None)))
    (warning,) = [w for w in caught if issubclass(w.category, UserWarning)]
    assert where(warning) == WV_PACKAGE / "save.py"


# -- the deprecated hook ------------------------------------------------------------


def test_the_deprecated_chunk_hook_points_at_its_caller():
    raw = np.arange(-4, 4, dtype="<i2").tobytes()
    caught = caught_from(lambda: wv.Load._extract_iq_chunks({"waveform": raw}, 2, 1))
    (warning,) = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert where(warning) == THIS_FILE


def test_the_logical_stack_level_falls_back_to_the_level_when_the_stack_is_shorter():
    from RsWaveform.wv._validate import logical_stacklevel

    assert logical_stacklevel(10_000) == 10_000


def test_a_transparent_frame_is_not_counted_in_the_stack_level():
    from RsWaveform.wv._validate import logical_stacklevel, transparent

    @transparent
    def pass_through(level):
        return logical_stacklevel(level)

    def caller(level):
        return pass_through(level)

    # level 1 is the frame of ``pass_through``'s caller, so ``caller`` itself is two
    # physical frames up and the transparent frame is skipped without counting.
    assert caller(1) == 2
    assert caller(2) == 3


def test_the_adapter_refuses_a_loader_together_with_hooks():
    content = make_wv_from_codes(CODES, 1e6)
    with pytest.raises(TypeError, match="not both"):
        _model.decode(
            io.BytesIO(content),
            extract_iq=lambda tags: np.zeros(1, np.complex64),
            _loader=wv.Load(),
        )


def test_the_adapter_refuses_a_saver_together_with_a_hook():
    waveform = _model.decode(io.BytesIO(make_wv_from_codes(CODES, 1e6)))
    with pytest.raises(TypeError, match="not both"):
        _model.encode(
            io.BytesIO(), waveform, prepare_data=lambda *args: None, _saver=wv.Save()
        )


# -- frames that the caller adds -----------------------------------------------------


def test_a_subclass_that_wraps_load_is_the_location_of_a_load_warning():
    content = HEADER_DEVIATIONS["missing clock"]()
    lines: list[int] = []

    class Wrapping(wv.Load):
        def load(self, file, **kwargs):
            lines.append(sys._getframe().f_lineno + 1)  # noqa: SLF001
            return super().load(file, **kwargs)

    caught = caught_from(lambda: Wrapping().load(io.BytesIO(content)))
    (warning,) = [w for w in caught if issubclass(w.category, WvSpecWarning)]
    assert where(warning) == THIS_FILE
    assert warning.lineno == lines[0]


def test_a_subclass_that_wraps_save_is_the_location_of_the_scale_warning():
    lines: list[int] = []

    class Wrapping(wv.Save):
        def save(self, *args, **kwargs):
            lines.append(sys._getframe().f_lineno + 1)  # noqa: SLF001
            return super().save(*args, **kwargs)

    caught = caught_from(
        lambda: Wrapping().save(io.BytesIO(), single_parent(), scale=32768)
    )
    (warning,) = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert warning.lineno == lines[0]


def test_nested_wrappers_of_the_caller_point_at_the_innermost_one():
    def inner(lines: list[int]):
        lines.append(sys._getframe().f_lineno + 1)  # noqa: SLF001
        wv.Save().save(io.BytesIO(), single_parent(), scale=32768)

    def outer(lines: list[int]):
        inner(lines)

    lines: list[int] = []
    caught = caught_from(lambda: outer(lines))
    (warning,) = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert warning.lineno == lines[0]


def test_the_pass_through_functions_of_the_library_are_pinned():
    from RsWaveform.wv import _decode, _encode, _validate, bulk  # noqa: F401

    marked = sorted(
        (Path(code.co_filename).name, code.co_name)
        for code in _validate._TRANSPARENT
        if Path(code.co_filename).resolve().parent == WV_PACKAGE
    )
    assert marked == [
        ("_decode.py", "decode_chunk"),
        ("_decode.py", "decode_waveform"),
        ("_decode.py", "read_meta_parent"),
        ("_decode.py", "read_parent"),
        ("_decode.py", "read_window_parent"),
        ("_decode.py", "stock_extract_iq_chunks"),
        ("_encode.py", "prepare"),
        ("_encode.py", "write_multi"),
        ("_encode.py", "write_single"),
        ("_model.py", "load_meta_parent"),
        ("_model.py", "load_parent"),
        ("_model.py", "load_window_parent"),
        ("_model.py", "save_parent"),
        ("bulk.py", "write_many"),
    ]
