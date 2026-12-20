"""Behavior of ``RsWaveform.registry.register_format``, the public format registry.

A third-party format is defined in this file with the public API only: a text file
with a ``clock`` line and one ``real imag`` line per sample. It must round-trip through
``RsWaveform.load``, ``RsWaveform.save`` and ``convert``. Each test removes the formats
it registered, so the other tests see the built-in formats only.
"""

import contextlib
import inspect
import pathlib
import subprocess
import sys
from collections.abc import Generator
from typing import Any

import numpy as np
import pytest

import RsWaveform
from RsWaveform import _registry, registry
from RsWaveform.conversion import convert
from RsWaveform.errors import ClippingWarning, WaveformFileError
from RsWaveform.model.multi import MultiSegmentWaveform
from RsWaveform.model.waveform import Waveform

FORMAT = "samples"
DUMMY_WV = pathlib.Path(__file__).parent / "data" / "dummy.wv"


def _decode(source: str) -> Waveform:
    with open(source, encoding="utf-8") as file:
        header, *lines = file.read().splitlines()
    clock = float(header.removeprefix("clock "))
    iq = [complex(*map(float, line.split())) for line in lines]
    return Waveform(np.array(iq, dtype=np.complex128), clock)


def _encode(target: str, waveform: Waveform) -> None:
    lines = [f"clock {float(waveform.clock)!r}"]
    lines += [f"{float(value.real)!r} {float(value.imag)!r}" for value in waveform.iq]
    with open(target, "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


def _register_samples(**overrides: Any) -> None:
    arguments: dict[str, Any] = {
        "accepted_types": (Waveform,),
        "decode": _decode,
        "encode": _encode,
    }
    arguments.update(overrides)
    registry.register_format(FORMAT, **arguments)


@contextlib.contextmanager
def _restored_registry() -> Generator[tuple[str, ...]]:
    """Yield the names that are registered now; restore the registry on exit.

    An added, a replaced and a removed format are all undone, in their old order.
    """
    with _registry._LOCK:
        before = dict(_registry._ADAPTERS)
    try:
        yield tuple(before)
    finally:
        with _registry._LOCK:
            _registry._ADAPTERS.clear()
            _registry._ADAPTERS.update(before)


@pytest.fixture
def formats() -> Generator[tuple[str, ...]]:
    """Give the names registered before the test; restore the registry afterwards."""
    with _restored_registry() as before:
        yield before


@pytest.fixture
def samples(formats: None) -> None:
    _register_samples()


def _waveform(clock: float = 2e6) -> Waveform:
    """Return 32 seeded samples that stay inside full scale, so wv does not clip."""
    rng = np.random.default_rng(7)
    iq = 0.25 * (rng.standard_normal(32) + 1j * rng.standard_normal(32))
    return Waveform(iq.astype(np.complex128), clock)


# Public surface ######################################################################


def test_the_registry_module_is_public_and_documented():
    assert registry.__all__ == ["register_format"]
    assert registry.__doc__
    assert registry.register_format.__doc__


def test_the_name_is_positional_only():
    parameters = inspect.signature(registry.register_format).parameters

    assert parameters["name"].kind is inspect.Parameter.POSITIONAL_ONLY
    with pytest.raises(TypeError, match="name"):
        registry.register_format(
            name=FORMAT,  # ty: ignore[positional-only-parameter-as-kwarg]
            accepted_types=(Waveform,),
            decode=_decode,
            encode=_encode,
        )


def test_register_format_takes_the_format_by_keyword_except_its_name():
    parameters = inspect.signature(registry.register_format).parameters

    assert list(parameters) == [
        "name",
        "accepted_types",
        "decode",
        "encode",
        "replace",
    ]
    assert parameters["replace"].default is False
    for name in list(parameters)[1:]:
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY, name


def test_read_meta_is_not_a_parameter_of_register_format(formats):
    with pytest.raises(TypeError, match="read_meta"):
        _register_samples(read_meta=lambda source: {})

    assert FORMAT not in _registry.adapter_names()


def test_a_registered_format_has_no_metadata_reader(samples):
    adapter = _registry.get_adapter(FORMAT)

    with pytest.raises(NotImplementedError, match="no metadata reader"):
        adapter.read_meta("tone.samples")


def test_the_private_adapter_and_its_lookup_are_not_public():
    for name in ("FormatAdapter", "get_adapter", "unregister_adapter", "adapter_names"):
        assert not hasattr(registry, name), name


def test_the_registry_is_exported_by_the_package_root():
    assert "registry" in RsWaveform.__all__
    assert RsWaveform.registry is registry
    assert "registry" in dir(RsWaveform)


def test_importing_the_package_does_not_import_the_registry():
    code = (
        "import sys\n"
        "import RsWaveform\n"
        "assert 'RsWaveform.registry' not in sys.modules\n"
        "assert 'RsWaveform._registry' not in sys.modules\n"
        "from RsWaveform import registry\n"
        "assert callable(registry.register_format)\n"
    )
    result = subprocess.run(  # noqa: S603 - fixed code, interpreter of this run
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_convert_does_not_import_the_registry_when_no_format_was_registered(tmp_path):
    # The check of the format names comes before any loader is built, and the loaders
    # of the built-in formats import the typed model themselves, so the call stops at
    # an unknown name to show what the check alone imports.
    code = (
        "import sys\n"
        "import RsWaveform\n"
        "try:\n"
        f"    RsWaveform.convert({str(DUMMY_WV)!r}, 'out.bin', target_format='nope')\n"
        "except ValueError as error:\n"
        "    assert 'unknown format' in str(error), error\n"
        "else:\n"
        "    raise SystemExit('convert accepted an unknown format')\n"
        "loaded = [name for name in ('RsWaveform._registry', 'RsWaveform.registry',\n"
        "                            'RsWaveform.model', 'RsWaveform._io')\n"
        "          if name in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    result = subprocess.run(  # noqa: S603 - fixed code, interpreter of this run
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "out.bin").exists()


# Round trips ##########################################################################


def test_a_third_party_format_round_trips_through_load_and_save(tmp_path, samples):
    path = tmp_path / "tone.samples"
    original = _waveform()

    original.save(path, format=FORMAT)
    loaded = RsWaveform.load(path, format=FORMAT, as_type=Waveform)

    assert type(loaded) is Waveform
    assert loaded.clock == original.clock
    assert np.array_equal(loaded.iq, original.iq)


def test_a_third_party_format_is_written_only_for_the_types_it_accepts(
    tmp_path, samples
):
    path = tmp_path / "segments.samples"
    segments = MultiSegmentWaveform([_waveform(), _waveform(1e6)])

    with pytest.raises(TypeError, match="samples files cannot hold"):
        RsWaveform.save(segments, path, format=FORMAT)

    assert not path.exists()


def test_an_option_the_third_party_format_does_not_take_is_refused(tmp_path, samples):
    path = tmp_path / "tone.samples"

    with pytest.raises(TypeError, match="samples save does not take 'gain'"):
        RsWaveform.save(_waveform(), path, format=FORMAT, gain=0.5)


# convert ##############################################################################


def test_convert_moves_samples_from_a_built_in_format_and_back(tmp_path, samples):
    wv_path = tmp_path / "tone.wv"
    samples_path = tmp_path / "tone.samples"
    back_path = tmp_path / "back.wv"
    Waveform(_waveform().iq.astype(np.complex64), 1e6).save(wv_path)
    expected = RsWaveform.load(wv_path, as_type=Waveform)

    convert(wv_path, samples_path, target_format=FORMAT)
    via_samples = RsWaveform.load(samples_path, format=FORMAT, as_type=Waveform)
    convert(samples_path, back_path, source_format=FORMAT, target_format="wv")
    back = RsWaveform.load(back_path, as_type=Waveform)

    assert via_samples.clock == expected.clock
    assert np.array_equal(via_samples.iq, expected.iq)
    assert back.clock == expected.clock
    assert np.allclose(back.iq, expected.iq, atol=1e-4, rtol=0)


def test_convert_applies_its_metadata_to_a_built_in_target(tmp_path, samples):
    samples_path = tmp_path / "tone.samples"
    wv_path = tmp_path / "tone.wv"
    _waveform().save(samples_path, format=FORMAT)

    convert(
        samples_path,
        wv_path,
        source_format=FORMAT,
        target_format="wv",
        comment="converted",
    )

    assert RsWaveform.load(wv_path, as_type=Waveform).meta["comment"] == "converted"


def test_convert_refuses_a_wv_scale_for_a_registered_source_before_it_loads(
    tmp_path, samples
):
    wv_path = tmp_path / "out.wv"

    with pytest.raises(TypeError, match="scale is removed for wv"):
        convert(
            tmp_path / "missing.samples",
            wv_path,
            source_format=FORMAT,
            target_format="wv",
            save_options={"scale": 1},
        )

    assert not wv_path.exists()


def test_convert_warns_at_the_caller_for_a_clipped_built_in_target(tmp_path, samples):
    samples_path = tmp_path / "loud.samples"
    wv_path = tmp_path / "loud.wv"
    _encode(str(samples_path), Waveform(np.full(4, 3 + 0j, dtype=np.complex128), 1e6))

    with pytest.warns(ClippingWarning) as caught:
        convert(samples_path, wv_path, source_format=FORMAT, target_format="wv")

    assert caught[0].filename == __file__


def test_convert_clock_sets_the_clock_of_an_iqw_source_for_a_registered_target(
    tmp_path, samples
):
    iqw_path = tmp_path / "tone.iqw"
    samples_path = tmp_path / "tone.samples"
    Waveform(_waveform().iq.astype(np.complex64), 1e9).save(iqw_path)

    convert(iqw_path, samples_path, target_format=FORMAT, clock=1e6)

    loaded = RsWaveform.load(samples_path, format=FORMAT, as_type=Waveform)
    assert loaded.clock == 1e6
    assert "clock" not in loaded.meta


def test_convert_clock_sets_the_clock_of_a_registered_source_for_a_built_in_target(
    tmp_path, samples
):
    samples_path = tmp_path / "tone.samples"
    wv_path = tmp_path / "tone.wv"
    _waveform(2e6).save(samples_path, format=FORMAT)

    convert(samples_path, wv_path, source_format=FORMAT, target_format="wv", clock=5e6)

    loaded = RsWaveform.load(wv_path, as_type=Waveform)
    assert loaded.clock == 5e6
    assert "clock" not in loaded.meta


def test_convert_clock_applies_to_every_part_of_a_collection(tmp_path, formats):
    written: list[MultiSegmentWaveform] = []

    def decode(source: str) -> MultiSegmentWaveform:
        return MultiSegmentWaveform([_waveform(1e6), _waveform(2e6)])

    def encode(target: str, waveform: MultiSegmentWaveform) -> None:
        written.append(waveform)
        open(target, "wb").close()

    registry.register_format(
        "segments",
        accepted_types=(MultiSegmentWaveform,),
        decode=decode,
        encode=encode,
    )
    source = tmp_path / "in.bin"
    source.write_bytes(b"")

    convert(
        source,
        tmp_path / "out.bin",
        source_format="segments",
        target_format="segments",
        clock=4e6,
    )

    assert [part.clock for part in written[0].parts] == [4e6, 4e6]
    assert all("clock" not in part.meta for part in written[0].parts)


@pytest.mark.parametrize("clock", [0, -1.0, float("nan"), float("inf"), "1e6", None])
def test_convert_refuses_an_invalid_clock_and_writes_nothing(tmp_path, samples, clock):
    samples_path = tmp_path / "tone.samples"
    wv_path = tmp_path / "tone.wv"
    _waveform().save(samples_path, format=FORMAT)

    with pytest.raises(ValueError, match="clock"):
        convert(
            samples_path,
            wv_path,
            source_format=FORMAT,
            target_format="wv",
            clock=clock,
        )

    assert not wv_path.exists()


def test_convert_without_a_registered_format_still_needs_a_clock_for_iqw_to_wv(
    tmp_path,
):
    iqw_path = tmp_path / "tone.iqw"
    Waveform(_waveform().iq.astype(np.complex64), 1e9).save(iqw_path)

    with pytest.raises(ValueError, match="(?i)clock"):
        convert(iqw_path, tmp_path / "tone.wv")

    assert not (tmp_path / "tone.wv").exists()


def _failing_format(name: str, *, decode_error=None, encode_error=None) -> None:
    """Register a format whose decoder or encoder writes or reads, then raises."""

    def decode(source: str) -> Waveform:
        if decode_error is not None:
            raise decode_error
        return _decode(source)

    def encode(target: str, waveform: Waveform) -> None:
        _encode(target, waveform)  # a partial file exists when the error comes
        if encode_error is not None:
            raise encode_error

    registry.register_format(
        name, accepted_types=(Waveform,), decode=decode, encode=encode
    )


def _files(folder) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


def test_convert_leaves_the_target_alone_when_the_decoder_raises(tmp_path, formats):
    _failing_format("brokensrc", decode_error=RuntimeError("cannot decode"))
    source = tmp_path / "in.bin"
    target = tmp_path / "out.wv"
    source.write_bytes(b"data")
    target.write_bytes(b"old content")

    with pytest.raises(RuntimeError, match="cannot decode"):
        convert(source, target, source_format="brokensrc", target_format="wv")

    assert target.read_bytes() == b"old content"
    assert _files(tmp_path) == ["in.bin", "out.wv"]


def test_convert_reports_a_decoder_that_rejects_the_content_as_a_file_error(
    tmp_path, formats
):
    _failing_format("brokensrc", decode_error=ValueError("not a samples file"))
    source = tmp_path / "in.bin"
    source.write_bytes(b"data")

    with pytest.raises(WaveformFileError, match="brokensrc.*not a samples file"):
        convert(
            source, tmp_path / "out.wv", source_format="brokensrc", target_format="wv"
        )

    assert _files(tmp_path) == ["in.bin"]


def test_convert_keeps_an_existing_target_and_leaves_no_file_when_the_encoder_raises(
    tmp_path, formats
):
    _failing_format("brokendst", encode_error=RuntimeError("cannot encode"))
    source = tmp_path / "tone.wv"
    target = tmp_path / "out.bin"
    Waveform(_waveform().iq.astype(np.complex64), 1e6).save(source)
    target.write_bytes(b"old content")

    with pytest.raises(RuntimeError, match="cannot encode"):
        convert(source, target, target_format="brokendst")

    assert target.read_bytes() == b"old content"
    assert _files(tmp_path) == ["out.bin", "tone.wv"]


def test_convert_writes_no_partial_file_when_the_encoder_raises(tmp_path, formats):
    _failing_format("brokendst", encode_error=RuntimeError("cannot encode"))
    source = tmp_path / "tone.wv"
    Waveform(_waveform().iq.astype(np.complex64), 1e6).save(source)

    with pytest.raises(RuntimeError, match="cannot encode"):
        convert(source, tmp_path / "out.bin", target_format="brokendst")

    assert _files(tmp_path) == ["tone.wv"]


def test_convert_still_refuses_a_name_that_is_neither_built_in_nor_registered(
    tmp_path, samples
):
    samples_path = tmp_path / "tone.samples"
    out_path = tmp_path / "out.bin"
    _waveform().save(samples_path, format=FORMAT)

    with pytest.raises(ValueError, match="unknown format 'nope'"):
        convert(samples_path, out_path, source_format=FORMAT, target_format="nope")

    assert not out_path.exists()


# Registration errors and replacement ##################################################


def test_a_taken_name_raises_and_keeps_the_first_format(tmp_path, samples):
    path = tmp_path / "tone.samples"
    original = _waveform()
    original.save(path, format=FORMAT)

    with pytest.raises(
        ValueError, match="'samples' is already registered.*replace=True"
    ):
        _register_samples(decode=lambda source: Waveform(np.zeros(1), 1.0))

    loaded = RsWaveform.load(path, format=FORMAT, as_type=Waveform)
    assert np.array_equal(loaded.iq, original.iq)


def test_replace_swaps_the_decoder_of_a_taken_name(tmp_path, samples):
    path = tmp_path / "tone.samples"
    _waveform().save(path, format=FORMAT)

    _register_samples(
        decode=lambda source: Waveform(np.zeros(3, dtype=np.complex128), 5.0),
        replace=True,
    )

    loaded = RsWaveform.load(path, format=FORMAT, as_type=Waveform)
    assert loaded.clock == 5.0
    assert len(loaded.iq) == 3


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("name", ["wv", "iqw", "iqtar", "npz"])
def test_a_built_in_name_cannot_be_registered_even_with_replace(
    tmp_path, formats, name, replace
):
    wv_path = tmp_path / "tone.wv"
    Waveform(_waveform().iq.astype(np.complex64), 1e6).save(wv_path)
    before = RsWaveform.load(wv_path, as_type=Waveform)

    with pytest.raises(ValueError, match=f"'{name}' is a built-in format"):
        registry.register_format(
            name,
            accepted_types=(Waveform,),
            decode=lambda source: Waveform(np.zeros(2, dtype=np.complex64), 7.0),
            encode=_encode,
            replace=replace,
        )

    assert name not in _registry.adapter_names()
    after = RsWaveform.load(wv_path, format="wv", as_type=Waveform)
    assert after.clock == before.clock
    assert np.array_equal(after.iq, before.iq)


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("name", ["WV", "Wv", "IQW", "IqTar", "NPZ"])
def test_a_built_in_name_in_another_letter_case_is_refused_and_not_selected(
    tmp_path, formats, name, replace
):
    wv_path = tmp_path / "tone.wv"
    Waveform(_waveform().iq.astype(np.complex64), 1e6).save(wv_path)

    with pytest.raises(ValueError, match="lowercase|built-in"):
        registry.register_format(
            name,
            accepted_types=(Waveform,),
            decode=lambda source: Waveform(np.zeros(2, dtype=np.complex64), 7.0),
            encode=_encode,
            replace=replace,
        )

    assert _registry.adapter_names() == formats
    assert RsWaveform.load(wv_path, format="WV", as_type=Waveform).clock == 1e6


def test_replace_does_not_make_a_missing_name_an_error(formats):
    _register_samples(replace=True)

    assert FORMAT in _registry.adapter_names()


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        ({"decode": "not callable"}, TypeError, "decode must be callable"),
        ({"encode": None}, TypeError, "encode must be callable"),
        ({"accepted_types": ()}, ValueError, "accepted_types must not be empty"),
        ({"accepted_types": (int,)}, TypeError, "accepted_types must hold model types"),
        ({"accepted_types": Waveform}, TypeError, "accepted_types must be"),
    ],
    ids=["decode", "encode", "empty", "not-model", "bare-class"],
)
def test_an_invalid_format_is_refused_and_not_registered(
    formats, arguments, error, message
):
    with pytest.raises(error, match=message):
        _register_samples(**arguments)

    assert FORMAT not in _registry.adapter_names()


@pytest.mark.parametrize("name", ["", "  ", " samples", "samples ", "\tsamples\n"])
def test_a_blank_or_padded_name_is_refused(formats, name):
    with pytest.raises(ValueError, match="name"):
        registry.register_format(
            name,
            accepted_types=(Waveform,),
            decode=_decode,
            encode=_encode,
        )

    assert _registry.adapter_names() == formats


@pytest.mark.parametrize("name", ["Samples", "SAMPLES", "sAmples", "my-Format"])
def test_a_name_with_an_uppercase_letter_is_refused_with_a_hint(formats, name):
    with pytest.raises(ValueError, match="lowercase") as caught:
        registry.register_format(
            name,
            accepted_types=(Waveform,),
            decode=_decode,
            encode=_encode,
        )

    assert repr(name) in str(caught.value)
    assert _registry.adapter_names() == formats


def test_a_padded_name_is_refused_with_the_lowercase_hint(formats):
    with pytest.raises(ValueError, match="lowercase"):
        registry.register_format(
            " samples",
            accepted_types=(Waveform,),
            decode=_decode,
            encode=_encode,
        )


def test_the_registry_restore_undoes_an_added_a_replaced_and_a_removed_format(formats):
    with _restored_registry():
        _register_samples()
    assert _registry.adapter_names() == formats

    _register_samples()
    kept = _registry.get_adapter(FORMAT)
    with _restored_registry():
        _register_samples(
            decode=lambda source: Waveform(np.zeros(1), 1.0), replace=True
        )
        assert _registry.get_adapter(FORMAT) is not kept
    assert _registry.get_adapter(FORMAT) is kept

    with _restored_registry():
        _registry.unregister_adapter(FORMAT)
    assert _registry.get_adapter(FORMAT) is kept
    assert _registry.adapter_names() == (*formats, FORMAT)


# Names are matched in lowercase by load, save and convert #############################


def test_load_save_and_convert_match_a_registered_name_in_lowercase(tmp_path, samples):
    path = tmp_path / "tone.samples"
    back = tmp_path / "back.wv"
    original = _waveform()

    RsWaveform.save(original, path, format="SAMPLES")
    loaded = RsWaveform.load(path, format="Samples", as_type=Waveform)
    convert(path, back, source_format="SAMPLES", target_format="wv")
    again = tmp_path / "again.samples"
    convert(back, again, source_format="wv", target_format="Samples")

    assert np.array_equal(loaded.iq, original.iq)
    assert RsWaveform.load(back, as_type=Waveform).clock == original.clock
    assert RsWaveform.load(again, format=FORMAT, as_type=Waveform).clock == 2e6


# Bulk functions support the built-in formats only #####################################


@pytest.mark.parametrize("name", [FORMAT, "Samples"])
@pytest.mark.parametrize("as_type", [None, "auto", Waveform])
def test_read_many_refuses_a_registered_format_and_reads_nothing(
    tmp_path, samples, name, as_type
):
    path = tmp_path / "tone.samples"
    _waveform().save(path, format=FORMAT)
    options = {} if as_type is None else {"as_type": as_type}

    with pytest.raises(ValueError, match="'" + name + "'.*built-in formats only"):
        RsWaveform.read_many([path], target_format=name, **options)


@pytest.mark.parametrize("name", [FORMAT, "Samples"])
def test_write_many_refuses_a_registered_format_and_writes_nothing(
    tmp_path, samples, name
):
    path = tmp_path / "tone.bin"

    with pytest.raises(ValueError, match="'" + name + "'.*built-in formats only"):
        RsWaveform.write_many([(path, _waveform())], target_format=name)

    assert not path.exists()


def test_the_bulk_functions_still_refuse_an_unknown_name_as_unknown(tmp_path, samples):
    with pytest.raises(ValueError, match="unknown format 'nope'"):
        RsWaveform.write_many([(tmp_path / "a.bin", _waveform())], target_format="nope")
    with pytest.raises(ValueError, match="unknown format 'nope'"):
        RsWaveform.read_many([tmp_path / "a.bin"], target_format="nope")


def test_the_bulk_functions_still_write_and_read_built_in_formats(tmp_path, samples):
    path = tmp_path / "tone.wv"

    RsWaveform.write_many([(path, _waveform())])
    loaded = RsWaveform.read_many([path], as_type=Waveform)

    assert loaded[0].clock == 2e6


@pytest.mark.parametrize("name", ["WV", "Wv"])
def test_load_save_and_convert_match_a_built_in_name_in_lowercase(tmp_path, name):
    path = tmp_path / "tone.wv"
    RsWaveform.save(_waveform(), path, format=name)
    target = tmp_path / "out.wv"

    loaded = RsWaveform.load(path, format=name, as_type=Waveform)
    convert(path, target, source_format=name, target_format=name)

    assert loaded.clock == 2e6
    assert RsWaveform.load(target, as_type=Waveform).clock == 2e6


def test_convert_still_refuses_an_unknown_name_in_upper_case(tmp_path, samples):
    path = tmp_path / "tone.samples"
    _waveform().save(path, format=FORMAT)

    with pytest.raises(ValueError, match="unknown format 'NOPE'"):
        convert(path, tmp_path / "out.wv", source_format=FORMAT, target_format="NOPE")
