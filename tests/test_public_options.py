"""The options of the public load and save: public ones only, values checked early.

The adapters take internal parameters (hooks and handles that the legacy classes
pass). The public functions neither accept nor list them. The legacy classes and
direct calls of the adapter functions keep passing them.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import RsWaveform
from RsWaveform import _io, _registry, iqtar, iqw, wv
from RsWaveform._window import checked_complex_dtype
from RsWaveform.errors import WaveformFileError, WvParseError
from RsWaveform.iqw import _model as iqw_model
from RsWaveform.legacy.meta.defaults import DEFAULT_CLOCK_HZ
from RsWaveform.model.waveform import Waveform

DATA = Path(__file__).parent / "data"
SINGLE_WV = DATA / "dummy.wv"
SINGLE_IQTAR = DATA / "dummy.iq.tar"
SINGLE_IQW = DATA / "dummy.iqw"
FILES = {"wv": SINGLE_WV, "iqtar": SINGLE_IQTAR, "iqw": SINGLE_IQW}

# The public options that each format documents, in the order of the message.
LOAD_OPTIONS = {
    "wv": "dtype, strict",
    "iqw": "dtype, clock",
    "iqtar": "strict, legacy_block_layout, dtype",
    "npz": "allow_pickle, dtype",
}
SAVE_OPTIONS = {
    "wv": "scale, gain, rounding",
    "iqw": "scale, gain",
    "iqtar": "scale, legacy_block_layout",
    "npz": "scale, gain, dtype",
}

# Every internal name of each adapter function, per verb.
INTERNAL_LOAD = {
    "wv": ["extract_iq", "extract_iq_chunks", "_loader", "_other"],
    "iqw": ["extract_iq", "_other"],
    "iqtar": ["_loader", "_from_legacy", "_other"],
    "npz": ["_other"],
}
INTERNAL_SAVE = {
    "wv": ["prepare_data", "_saver", "_other"],
    "iqw": ["prepare_data", "_other"],
    "iqtar": ["_saver", "_other"],
    "npz": ["_other"],
}


def _waveform(count: int = 16, clock: float = 2e6) -> Waveform:
    rng = np.random.default_rng(5)
    values = rng.uniform(-0.5, 0.5, count) + 1j * rng.uniform(-0.5, 0.5, count)
    return Waveform(values.astype(np.complex64), clock)


def _saved(format_: str) -> bytes:
    """Return a file of ``format_``; an iqw file has the clock that it loads with."""
    buffer = io.BytesIO()
    clock = DEFAULT_CLOCK_HZ if format_ == "iqw" else 2e6
    _waveform(clock=clock).save(buffer, format=format_)
    return buffer.getvalue()


def _cases(names: dict[str, list[str]]) -> list[tuple[str, str]]:
    return [(format_, name) for format_, items in names.items() for name in items]


class TestInternalNamesAreNotPublicOptions:
    @pytest.mark.parametrize(("format_", "name"), _cases(INTERNAL_LOAD))
    def test_load_rejects_and_does_not_list_them(self, format_, name):
        data = _saved(format_)

        with pytest.raises(TypeError) as caught:
            RsWaveform.load(io.BytesIO(data), format=format_, **{name: None})

        assert str(caught.value) == (
            f"{format_} load does not take {name!r}; options: {LOAD_OPTIONS[format_]}"
        )

    @pytest.mark.parametrize(("format_", "name"), _cases(INTERNAL_SAVE))
    def test_save_rejects_and_does_not_list_them(self, format_, name):
        with pytest.raises(TypeError) as caught:
            _waveform().save(io.BytesIO(), format=format_, **{name: None})

        assert str(caught.value) == (
            f"{format_} save does not take {name!r}; options: {SAVE_OPTIONS[format_]}"
        )

    @pytest.mark.parametrize(
        "name", ["_loader", "_saver", "_from_legacy", "extract_iq", "prepare_data"]
    )
    def test_the_classmethods_reject_them_too(self, name):
        with pytest.raises(TypeError, match=f"does not take '{name}'"):
            Waveform.load(SINGLE_WV, **{name: None})
        with pytest.raises(TypeError, match=f"does not take '{name}'"):
            _waveform().save(io.BytesIO(), format="wv", **{name: None})

    def test_a_rejected_save_writes_nothing(self, tmp_path):
        target = tmp_path / "out.wv"

        with pytest.raises(TypeError):
            _waveform().save(target, prepare_data=lambda samples: samples)

        assert not target.exists()

    def test_the_legacy_save_still_passes_the_hooks(self, tmp_path):
        calls: list[int] = []

        class Hooked(iqw.Save):
            @staticmethod
            def _prepare_data(iq_samples: np.ndarray) -> np.ndarray:
                calls.append(len(iq_samples))
                return iqw.Save._prepare_data(iq_samples)

        target = tmp_path / "hooked.iqw"
        storage = Waveform.load(SINGLE_IQW)
        parent = iqw.Load().load(str(SINGLE_IQW))

        Hooked().save(str(target), parent)

        assert calls == [len(storage.iq)]
        np.testing.assert_array_equal(Waveform.load(target).iq, storage.iq)

    def test_the_legacy_load_still_passes_the_hooks(self):
        calls: list[int] = []

        class Hooked(iqw.Load):
            def _extract_iq(self, content: bytes) -> np.ndarray:
                calls.append(len(content))
                return super()._extract_iq(content)

        parent = Hooked().load_in_chunks(str(SINGLE_IQW), 4, 2)

        assert len(calls) == 1
        np.testing.assert_array_equal(
            parent.storages[0].data, Waveform.load(SINGLE_IQW).iq[2:6]
        )

    def test_the_legacy_wv_and_iqtar_classes_still_work(self, tmp_path):
        parent = wv.Load().load(str(SINGLE_WV))
        wv.Save().save(str(tmp_path / "a.wv"), parent)
        tar = iqtar.Load().load(str(SINGLE_IQTAR))
        iqtar.Save().save(str(tmp_path / "a.iq.tar"), tar)

        np.testing.assert_array_equal(
            Waveform.load(tmp_path / "a.wv").iq, Waveform.load(SINGLE_WV).iq
        )
        assert (tmp_path / "a.iq.tar").is_file()

    def test_a_direct_adapter_call_takes_the_internal_parameters(self):
        hooked: list[int] = []

        def extract_iq(content: bytes) -> np.ndarray:
            hooked.append(len(content))
            return np.zeros(4, np.complex64)

        decoded = iqw_model.ADAPTER.decode(SINGLE_IQW, extract_iq=extract_iq)

        assert hooked
        assert len(decoded.iq) == 4

    @pytest.mark.parametrize("format_", ["wv", "iqw", "iqtar", "npz"])
    def test_each_built_in_adapter_declares_what_the_legacy_layer_passes(self, format_):
        adapter = _io._adapter(format_)

        assert isinstance(adapter.internal_options, frozenset)
        for name in adapter.internal_options:
            assert not name.startswith("_")

    def test_an_adapter_can_declare_its_own_internal_option(self, registry_state):
        adapter = _registry.FormatAdapter(
            "fake",
            (Waveform,),
            lambda source, *, shown=1, hook=None: _waveform(),
            lambda target, waveform, *, shown=1, hook=None: None,
            lambda source, **options: {},
            internal_options=frozenset({"hook"}),
        )
        _registry.register_adapter(adapter)

        assert isinstance(
            RsWaveform.load(io.BytesIO(), format="fake", shown=2), Waveform
        )
        with pytest.raises(TypeError) as caught:
            RsWaveform.load(io.BytesIO(), format="fake", hook=print)

        assert str(caught.value) == "fake load does not take 'hook'; options: shown"


@pytest.fixture
def registry_state():
    saved = dict(_registry._ADAPTERS)
    yield
    _registry._ADAPTERS.clear()
    _registry._ADAPTERS.update(saved)


class TestOptionValuesAreCheckedBeforeDecoding:
    @pytest.mark.parametrize("format_", ["wv", "iqw", "iqtar", "npz"])
    @pytest.mark.parametrize(
        ("options", "error"),
        [
            ({"offset": -1}, ValueError),
            ({"count": -1}, ValueError),
            ({"offset": 1.5}, TypeError),
            ({"count": 2.5}, TypeError),
            ({"offset": True}, TypeError),
            ({"dtype": "int8"}, ValueError),
            ({"dtype": "foo"}, TypeError),
        ],
    )
    def test_a_bad_value_keeps_its_type_and_is_not_an_unreadable_file(
        self, format_, options, error
    ):
        data = _saved(format_)

        with pytest.raises(error) as caught:
            RsWaveform.load(io.BytesIO(data), format=format_, **options)

        assert not isinstance(caught.value, WaveformFileError)
        assert "cannot read" not in str(caught.value)

    @pytest.mark.parametrize("format_", ["wv", "iqw", "iqtar", "npz"])
    def test_a_bad_value_is_reported_before_the_source_is_read(self, format_):
        class Unreadable(io.RawIOBase):
            def readable(self) -> bool:
                return True

            def read(self, size: int = -1) -> bytes:
                raise AssertionError("the source must not be read")

            def readinto(self, buffer: Any) -> int:
                raise AssertionError("the source must not be read")

        with pytest.raises(ValueError, match="offset must not be negative"):
            RsWaveform.load(io.BufferedReader(Unreadable()), format=format_, offset=-1)

    def test_wv_checks_the_dtype_of_a_window(self):
        data = _saved("wv")

        with pytest.raises(ValueError, match="complex64 only"):
            RsWaveform.load(io.BytesIO(data), format="wv", count=4, dtype=np.complex128)

    def test_iqw_checks_that_the_window_fits(self):
        data = _saved("iqw")

        with pytest.raises(ValueError) as caught:
            RsWaveform.load(io.BytesIO(data), format="iqw", offset=2**80)

        assert not isinstance(caught.value, WaveformFileError)

    @pytest.mark.parametrize("format_", ["wv", "iqw", "iqtar", "npz"])
    def test_good_values_still_load(self, format_):
        data = _saved(format_)

        loaded = Waveform.load(
            io.BytesIO(data), format=format_, offset=2, count=4, dtype="complex64"
        )

        assert len(loaded.iq) == 4

    @pytest.mark.parametrize("format_", ["wv", "iqw", "iqtar", "npz"])
    def test_a_damaged_file_is_still_a_file_error(self, format_):
        data = _saved(format_)
        damaged = b"junk" * 40 if format_ in {"iqtar", "npz"} else data[:7]

        with pytest.raises((WaveformFileError, WvParseError)):
            RsWaveform.load(io.BytesIO(damaged), format=format_)


class TestCheckedComplexDtype:
    @pytest.mark.parametrize("dtype", [np.complex64, "complex128", np.dtype("c8")])
    def test_a_complex_dtype_passes(self, dtype):
        checked_complex_dtype(dtype)

    @pytest.mark.parametrize("dtype", ["int8", np.float32, "float64", bool])
    def test_another_dtype_raises_value_error(self, dtype):
        with pytest.raises(ValueError, match="complex64 or complex128"):
            checked_complex_dtype(dtype)

    def test_an_unknown_name_raises_type_error(self):
        with pytest.raises(TypeError):
            checked_complex_dtype("foo")

    def test_none_passes_only_when_allowed(self):
        checked_complex_dtype(None, allow_none=True)
        with pytest.raises(ValueError):
            checked_complex_dtype(None)


class TestAdapterFields:
    def _adapter(self, **fields: Any) -> _registry.FormatAdapter:
        def unused(*args: Any, **options: Any) -> Any:
            return None

        return _registry.FormatAdapter(
            "x", (Waveform,), unused, unused, unused, **fields
        )

    def test_the_defaults_declare_nothing(self):
        adapter = self._adapter()

        assert adapter.internal_options == frozenset()
        assert adapter.check_load is None

    def test_internal_options_become_a_frozenset(self):
        adapter = self._adapter(internal_options=["b", "a", "a"])

        assert adapter.internal_options == frozenset({"a", "b"})

    def test_a_string_is_not_a_collection_of_names(self):
        with pytest.raises(TypeError, match="not a str"):
            self._adapter(internal_options="hook")

    def test_check_load_must_be_callable(self):
        with pytest.raises(TypeError, match="check_load must be callable"):
            self._adapter(check_load="no")

    def test_a_check_load_callback_runs_before_the_decoder(self, registry_state):
        order: list[str] = []

        def check(**options: Any) -> None:
            order.append("check")
            raise ValueError("bad value")

        def decode(source: Any, **options: Any) -> Waveform:
            order.append("decode")
            return _waveform()

        _registry.register_adapter(
            _registry.FormatAdapter(
                "checked",
                (Waveform,),
                decode,
                lambda target, waveform, **options: None,
                lambda source, **options: {},
                check_load=check,
            )
        )

        with pytest.raises(ValueError, match="bad value"):
            RsWaveform.load(io.BytesIO(), format="checked")
        assert order == ["check"]
