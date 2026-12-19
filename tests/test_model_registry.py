"""Behavior of the private format adapter registry.

The contract: a ``FormatAdapter`` bundles the three operations of one file format
(``decode``, ``encode`` and ``read_meta``) with the model types that the format can
hold. The registry maps a format name to its adapter. Looking up a name that is not
registered raises the same error as the format lookup of ``convert()``. The registry
is private; the public ``load`` and ``save`` look an adapter up in it first.
"""

import contextlib
import dataclasses
import threading
import time
from collections.abc import Generator
from typing import Any

import numpy as np
import pytest

import RsWaveform
from RsWaveform import _registry
from RsWaveform._registry import (
    FormatAdapter,
    adapter_names,
    get_adapter,
    register_adapter,
    unregister_adapter,
)
from RsWaveform.conversion import _FORMATS, convert
from RsWaveform.model.multi import MultiChannelWaveform, MultiSegmentWaveform
from RsWaveform.model.waveform import Waveform


def _decode(source: Any, **options: Any) -> Waveform:
    return Waveform(np.zeros(2, dtype=np.complex64), 1e6, {"source": source, **options})


def _encode(target: Any, waveform: Any, **options: Any) -> None:
    target.append((waveform, options))


def _read_meta(source: Any, **options: Any) -> dict[str, Any]:
    return {"source": source, **options}


def _adapter(name: str = "fake", accepted_types: Any = (Waveform,)) -> FormatAdapter:
    return FormatAdapter(
        name=name,
        accepted_types=accepted_types,
        decode=_decode,
        encode=_encode,
        read_meta=_read_meta,
    )


@contextlib.contextmanager
def _registry_snapshot() -> Generator[None]:
    """Put the registry back as it was: added, replaced and removed adapters."""
    saved = dict(_registry._ADAPTERS)
    try:
        yield
    finally:
        _registry._ADAPTERS.clear()
        _registry._ADAPTERS.update(saved)


@pytest.fixture(autouse=True)
def _restore_registry():
    with _registry_snapshot():
        yield


def test_the_snapshot_restores_added_replaced_and_removed_adapters():
    original, other = _adapter("kept"), _adapter("gone")
    register_adapter(original)
    register_adapter(other)
    names = adapter_names()

    with _registry_snapshot():
        register_adapter(_adapter("kept"), replace=True)
        unregister_adapter("gone")
        register_adapter(_adapter("added"))

    assert adapter_names() == names
    assert get_adapter("kept") is original
    assert get_adapter("gone") is other


class _SlowLookupDict(dict):
    """A dict whose membership test looks up, then waits before it answers.

    The wait opens the window between the check and the insert in
    ``register_adapter``, so a missing lock lets every thread pass the check.
    """

    def __contains__(self, key: object) -> bool:
        found = super().__contains__(key)
        time.sleep(0.01)
        return found


# --------------------------------------------------------------------------- #
# Registering and looking up
# --------------------------------------------------------------------------- #


def test_a_registered_adapter_is_found_by_its_name():
    adapter = _adapter("fake")

    register_adapter(adapter)

    assert get_adapter("fake") is adapter


def test_an_unknown_format_raises_value_error_naming_the_format():
    with pytest.raises(ValueError, match="unknown format 'nope'"):
        get_adapter("nope")


def test_an_unknown_format_fails_like_the_lookup_of_convert(tmp_path):
    with pytest.raises(ValueError) as from_convert:
        convert(tmp_path / "a.wv", tmp_path / "b.wv", source_format="nope")

    with pytest.raises(ValueError) as from_registry:
        get_adapter("nope")

    assert type(from_registry.value) is type(from_convert.value)
    assert str(from_registry.value) == str(from_convert.value)


def test_format_names_are_case_sensitive_like_the_convert_lookup():
    adapter = _adapter("Fake")
    register_adapter(adapter)

    assert get_adapter("Fake") is adapter
    for other in ("fake", "FAKE"):
        with pytest.raises(ValueError, match=f"unknown format '{other}'"):
            get_adapter(other)
    assert "Fake" in adapter_names()


def test_names_that_differ_only_in_case_are_two_formats():
    lower, mixed = _adapter("fake"), _adapter("Fake")

    register_adapter(lower)
    register_adapter(mixed)

    assert get_adapter("fake") is lower
    assert get_adapter("Fake") is mixed


def test_registering_a_taken_name_raises_value_error_and_keeps_the_first_adapter():
    first = _adapter("fake")
    register_adapter(first)

    with pytest.raises(ValueError, match="'fake' is already registered"):
        register_adapter(_adapter("fake"))

    assert get_adapter("fake") is first


def test_replace_swaps_the_adapter_of_a_taken_name():
    register_adapter(_adapter("fake"))
    second = _adapter("fake", accepted_types=(Waveform, MultiSegmentWaveform))

    register_adapter(second, replace=True)

    assert get_adapter("fake") is second


def test_replace_registers_a_new_name_too():
    adapter = _adapter("fake")

    register_adapter(adapter, replace=True)

    assert get_adapter("fake") is adapter


def test_register_rejects_an_object_that_is_not_an_adapter():
    with pytest.raises(TypeError, match="FormatAdapter"):
        register_adapter("fake")  # ty: ignore[invalid-argument-type]


def test_names_list_the_adapters_in_registration_order():
    before = adapter_names()

    register_adapter(_adapter("zeta"))
    register_adapter(_adapter("alpha"))

    assert adapter_names() == (*before, "zeta", "alpha")


def test_a_replaced_adapter_keeps_its_place_in_the_name_order():
    before = adapter_names()
    register_adapter(_adapter("first"))
    register_adapter(_adapter("second"))

    register_adapter(_adapter("first"), replace=True)

    assert adapter_names() == (*before, "first", "second")


def test_unregistering_removes_the_adapter():
    register_adapter(_adapter("fake"))

    unregister_adapter("fake")

    assert "fake" not in adapter_names()
    with pytest.raises(ValueError, match="unknown format 'fake'"):
        get_adapter("fake")


def test_unregistering_an_unknown_format_raises_the_lookup_error():
    with pytest.raises(ValueError, match="unknown format 'nope'"):
        unregister_adapter("nope")


def test_a_name_can_be_registered_again_after_unregistering():
    register_adapter(_adapter("fake"))
    unregister_adapter("fake")
    again = _adapter("fake")

    register_adapter(again)

    assert get_adapter("fake") is again


def test_concurrent_registration_of_one_name_has_exactly_one_winner(monkeypatch):
    attempts = 8
    slow = _SlowLookupDict(_registry._ADAPTERS)
    monkeypatch.setattr(_registry, "_ADAPTERS", slow)
    barrier = threading.Barrier(attempts)
    outcomes: list[str] = []

    def register() -> None:
        barrier.wait(timeout=120)
        try:
            register_adapter(_adapter("race"))
        except ValueError:
            outcomes.append("rejected")
        else:
            outcomes.append("registered")

    threads = [threading.Thread(target=register) for _ in range(attempts)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)

    assert not any(thread.is_alive() for thread in threads)
    assert _registry._ADAPTERS is slow
    assert sorted(outcomes) == ["registered"] + ["rejected"] * (attempts - 1)


# --------------------------------------------------------------------------- #
# The adapter: the three operations are passed through unchanged
# --------------------------------------------------------------------------- #


def test_decode_is_the_given_function_and_gets_source_and_options():
    adapter = _adapter()

    decoded = adapter.decode("file", offset=3, count=5)

    assert isinstance(decoded, Waveform)
    assert decoded.meta == {"source": "file", "offset": 3, "count": 5}


def test_encode_is_the_given_function_and_gets_target_waveform_and_options():
    adapter = _adapter()
    sink: list[Any] = []
    waveform = _decode("file")

    adapter.encode(sink, waveform, gain=0.5)

    assert sink == [(waveform, {"gain": 0.5})]


def test_read_meta_is_the_given_function_and_gets_source_and_options():
    adapter = _adapter()

    assert adapter.read_meta("file", strict=True) == {"source": "file", "strict": True}


def test_the_adapter_keeps_the_given_functions_without_wrapping_them():
    adapter = _adapter()

    assert adapter.decode is _decode
    assert adapter.encode is _encode
    assert adapter.read_meta is _read_meta


def test_the_adapter_is_immutable():
    adapter = _adapter()

    with pytest.raises(dataclasses.FrozenInstanceError):
        adapter.name = "other"  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize("field", ["decode", "encode", "read_meta"])
def test_an_operation_that_is_not_callable_raises_type_error(field):
    arguments: dict[str, Any] = {
        "name": "fake",
        "accepted_types": (Waveform,),
        "decode": _decode,
        "encode": _encode,
        "read_meta": _read_meta,
    }
    arguments[field] = "not callable"

    with pytest.raises(TypeError, match=field):
        FormatAdapter(**arguments)


@pytest.mark.parametrize("name", ["", "   "])
def test_a_blank_name_raises_value_error(name):
    with pytest.raises(ValueError, match="name"):
        _adapter(name)


@pytest.mark.parametrize("name", [" wv", "wv ", "\twv", "wv\n", " wv "])
def test_a_name_with_surrounding_whitespace_raises_value_error(name):
    with pytest.raises(ValueError, match="name.*whitespace"):
        _adapter(name)


def test_a_name_with_inner_whitespace_is_accepted():
    assert _adapter("iq tar").name == "iq tar"


@pytest.mark.parametrize("name", [None, 1, b"wv"])
def test_a_name_that_is_not_a_string_raises_type_error(name):
    with pytest.raises(TypeError, match="name"):
        _adapter(name)


# --------------------------------------------------------------------------- #
# Accepted types
# --------------------------------------------------------------------------- #


def test_a_tuple_of_types_is_accepted_by_typed_code():
    types: tuple[type, ...] = (Waveform, MultiSegmentWaveform)

    adapter = FormatAdapter(
        name="typed",
        accepted_types=types,
        decode=_decode,
        encode=_encode,
        read_meta=_read_meta,
    )

    assert adapter.accepted_types == types


@pytest.mark.parametrize(
    "container",
    [list, set, frozenset, iter, lambda items: (kind for kind in items)],
    ids=["list", "set", "frozenset", "iterator", "generator"],
)
def test_any_iterable_of_types_is_accepted_at_run_time(container):
    adapter = _adapter(accepted_types=container([Waveform]))

    assert adapter.accepted_types == (Waveform,)


def test_accepted_types_are_stored_as_a_tuple():
    adapter = _adapter(accepted_types=[Waveform, MultiChannelWaveform])

    assert adapter.accepted_types == (Waveform, MultiChannelWaveform)


def test_accepted_types_drop_duplicates_and_keep_the_order():
    adapter = _adapter(
        accepted_types=[MultiSegmentWaveform, Waveform, MultiSegmentWaveform]
    )

    assert adapter.accepted_types == (MultiSegmentWaveform, Waveform)


def test_no_accepted_types_raises_value_error():
    with pytest.raises(ValueError, match="accepted_types"):
        _adapter(accepted_types=())


@pytest.mark.parametrize("entry", [int, np.ndarray, "Waveform", None, 3])
def test_an_accepted_type_that_is_not_a_model_type_raises_type_error(entry):
    with pytest.raises(TypeError, match="accepted_types"):
        _adapter(accepted_types=(entry,))


def test_accepted_types_given_as_a_single_class_raises_type_error():
    with pytest.raises(TypeError, match="accepted_types"):
        _adapter(accepted_types=Waveform)


def test_a_subclass_of_a_model_type_is_a_valid_accepted_type():
    class Tagged(Waveform):
        pass

    adapter = _adapter(accepted_types=(Tagged,))

    assert adapter.accepted_types == (Tagged,)


@pytest.mark.parametrize(
    "waveform",
    [
        Waveform(np.zeros(2, dtype=np.complex64), 1e6),
        MultiSegmentWaveform([Waveform(np.zeros(2, dtype=np.complex64), 1e6)]),
        MultiChannelWaveform([Waveform(np.zeros(2, dtype=np.complex64), 1e6)]),
    ],
    ids=["Waveform", "MultiSegmentWaveform", "MultiChannelWaveform"],
)
def test_check_accepts_passes_each_type_the_adapter_accepts(waveform):
    adapter = _adapter(
        accepted_types=(Waveform, MultiSegmentWaveform, MultiChannelWaveform)
    )

    adapter.check_accepts(waveform)


def test_check_accepts_passes_a_subclass_of_an_accepted_type():
    class Tagged(Waveform):
        pass

    _adapter(accepted_types=(Waveform,)).check_accepts(
        Tagged(np.zeros(2, dtype=np.complex64), 1e6)
    )


def test_check_accepts_raises_type_error_naming_the_format_and_the_accepted_types():
    adapter = _adapter("iqw", accepted_types=(Waveform,))
    channels = MultiChannelWaveform([Waveform(np.zeros(2, dtype=np.complex64), 1e6)])

    with pytest.raises(TypeError) as raised:
        adapter.check_accepts(channels)

    message = str(raised.value)
    assert "iqw" in message
    assert "MultiChannelWaveform" in message
    assert "accepted types: Waveform" in message


@pytest.mark.parametrize(
    ("value", "type_name"),
    [(np.zeros(2), "ndarray"), (3, "int"), (None, "NoneType"), ("x", "str")],
)
def test_check_accepts_names_the_given_type_without_an_article(value, type_name):
    with pytest.raises(TypeError) as raised:
        _adapter("iqw").check_accepts(value)

    assert f"iqw files cannot hold {type_name}; accepted types: Waveform" in str(
        raised.value
    )


def test_check_accepts_lists_every_accepted_type_in_the_message():
    adapter = _adapter(accepted_types=(Waveform, MultiSegmentWaveform))

    with pytest.raises(TypeError) as raised:
        adapter.check_accepts(np.zeros(2, dtype=np.complex64))

    message = str(raised.value)
    assert "ndarray" in message
    assert "accepted types: Waveform, MultiSegmentWaveform" in message


def test_a_multi_segment_waveform_is_not_accepted_where_only_waveform_is():
    segments = MultiSegmentWaveform([Waveform(np.zeros(2, dtype=np.complex64), 1e6)])

    with pytest.raises(TypeError):
        _adapter(accepted_types=(Waveform,)).check_accepts(segments)


# --------------------------------------------------------------------------- #
# Scope: private and independent of the existing format lookup
# --------------------------------------------------------------------------- #


def test_the_private_adapter_is_not_part_of_the_public_api():
    # The public module RsWaveform.registry exposes register_format only; see
    # tests/test_public_registry.py.
    assert not hasattr(RsWaveform, "FormatAdapter")
    assert "FormatAdapter" not in RsWaveform.__all__
    assert not hasattr(RsWaveform.registry, "FormatAdapter")


def test_registering_an_adapter_leaves_the_convert_formats_unchanged():
    names = set(_FORMATS)

    register_adapter(_adapter("fake"))

    assert set(_FORMATS) == names
    assert "fake" not in _FORMATS
