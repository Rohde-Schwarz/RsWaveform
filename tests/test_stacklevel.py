"""The frame counting of ``logical_stacklevel`` and its fallback."""

from __future__ import annotations

import pytest

from RsWaveform.utility import stacklevel
from RsWaveform.utility.stacklevel import logical_stacklevel, transparent


@transparent
def _passes_through(level: int) -> int:
    return logical_stacklevel(level)


def _plain(level: int) -> int:
    return logical_stacklevel(level)


def test_without_a_transparent_frame_the_level_is_the_physical_one():
    assert _plain(2) == 2


def test_a_transparent_frame_is_not_counted():
    def caller() -> int:
        return _passes_through(3)

    # The transparent function adds a frame, so the physical level is one higher.
    assert caller() == 4


@pytest.mark.parametrize("error", [AttributeError, ValueError])
def test_a_runtime_without_frame_access_returns_the_level_unchanged(monkeypatch, error):
    def no_frame(depth: int = 0):
        raise error("no frame")

    monkeypatch.setattr(stacklevel.sys, "_getframe", no_frame)
    assert _passes_through(5) == 5


def test_a_level_beyond_the_stack_returns_the_level_unchanged():
    assert _plain(10_000) == 10_000
