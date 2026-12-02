"""Package classifiers list the supported Python versions, 3.10 to 3.15."""

from __future__ import annotations

import pathlib
import re

PYPROJECT = pathlib.Path(__file__).resolve().parent.parent / "pyproject.toml"


def _classifier_versions() -> list[str]:
    text = PYPROJECT.read_text(encoding="utf-8")
    return re.findall(r'"Programming Language :: Python :: (\d+\.\d+)"', text)


def test_classifiers_list_python_3_10_to_3_13():
    assert _classifier_versions() == ["3.10", "3.11", "3.12", "3.13", "3.14", "3.15"]
