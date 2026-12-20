"""The 1.0 package metadata declares a stable release and no numba extra.

numba is no longer used, so the ``jit`` extra and the type checker allowance for numba
are gone. The changelog records the removal of the extra.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
TOX = (ROOT / "tox.ini").read_text(encoding="utf-8")
CHANGELOG = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")


def test_the_package_is_classified_as_production_stable():
    assert '"Development Status :: 5 - Production/Stable"' in PYPROJECT
    assert "Development Status :: 4 - Beta" not in PYPROJECT


def test_the_jit_extra_and_the_numba_type_checker_allowance_are_removed():
    assert "jit = [" not in PYPROJECT
    assert "numba" not in PYPROJECT


def test_tox_does_not_request_the_jit_extra():
    assert not re.search(r"^\s+jit$", TOX, flags=re.MULTILINE)
    assert "numba" not in TOX


def test_the_changelog_records_the_removal_of_the_jit_extra():
    assert "`jit` extra is removed" in CHANGELOG
