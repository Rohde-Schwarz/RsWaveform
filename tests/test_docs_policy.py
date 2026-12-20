"""The release documents keep their structure: changelog, migration guide and policy.

The changelog follows Keep a Changelog: ``## [Unreleased]`` first, a blank line after
every version heading, and a compare link for ``[Unreleased]`` that starts at the last
release. The 1.0 summary of breaking changes names only what the removal list names,
and each line points to the migration guide. The policy document names the public
surface and the deprecation rules, and the README and the docs index link to it.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHANGELOG = ROOT / "CHANGELOG.md"
MIGRATION = ROOT / "MIGRATION.md"
README = ROOT / "README.md"
POLICY = ROOT / "docs" / "policy.md"
DOCS_INDEX = ROOT / "docs" / "index.md"

MIGRATION_URL = "https://github.com/Rohde-Schwarz/RsWaveform/blob/main/MIGRATION.md"
POLICY_URL = "https://github.com/Rohde-Schwarz/RsWaveform/blob/main/docs/policy.md"
CODE_SPAN = re.compile(r"`([^`\n]+)`")


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def section(text: str, heading: str, level: int) -> str:
    """Return the lines below ``heading``, up to the next heading of ``level``."""
    lines = text.splitlines()
    start = lines.index(heading)
    end = next(
        (
            i
            for i in range(start + 1, len(lines))
            if lines[i].startswith("#")
            and len(lines[i]) - len(lines[i].lstrip("#")) <= level
        ),
        len(lines),
    )
    return "\n".join(lines[start + 1 : end])


def bullets(text: str) -> list[str]:
    """Return the bullets of ``text``, with their indented continuation lines joined."""
    items: list[str] = []
    for line in text.splitlines():
        if line.startswith("- "):
            items.append(line)
        elif line.startswith("  ") and items:
            items[-1] += " " + line.strip()
    return items


def test_the_changelog_has_no_quote_marker_and_a_blank_line_after_each_version():
    lines = read(CHANGELOG).splitlines()

    assert not [line for line in lines if line.startswith(">")]
    for index, line in enumerate(lines):
        if line.startswith("## ["):
            assert lines[index + 1] == "", line


def test_unreleased_comes_first_and_1_0_0_has_no_version_or_date_yet():
    headings = [
        line for line in read(CHANGELOG).splitlines() if line.startswith("## [")
    ]

    assert headings[0] == "## [Unreleased]"
    assert not [heading for heading in headings if heading.startswith("## [1.0.0]")]


def test_the_unreleased_compare_link_starts_at_the_last_release():
    text = read(CHANGELOG)
    link = re.search(r"^\[Unreleased\]: \S+/compare/(\S+)\.\.\.HEAD$", text, re.M)
    last_release = re.search(r"^## \[(\d+\.\d+\.\d+)\] - ", text, re.M)

    assert link is not None
    assert last_release is not None
    assert link.group(1) == last_release.group(1)


def test_the_breaking_changes_summary_is_the_first_unreleased_subsection():
    unreleased = section(read(CHANGELOG), "## [Unreleased]", level=2)
    subsections = [line for line in unreleased.splitlines() if line.startswith("### ")]

    assert subsections[0] == "### Breaking changes"


def test_the_summary_has_one_line_per_breaking_removal_with_a_migration_link():
    text = read(CHANGELOG)
    summary = bullets(section(text, "### Breaking changes", level=3))
    removed = section(text, "### Removed", level=3)
    breaking_removals = [
        line for line in bullets(removed) if "**Breaking change:**" in line
    ]

    assert len(summary) == len(breaking_removals)
    for line in summary:
        assert "[MIGRATION.md][migration]" in line, line
        assert re.search(r"(?i)\buse\b|\breplace|\bnothing\b", line), line


def test_the_summary_names_no_name_that_the_removal_list_or_the_guide_lacks():
    text = read(CHANGELOG)
    summary = section(text, "### Breaking changes", level=3)
    known = section(text, "### Removed", level=3) + read(MIGRATION)

    for span in CODE_SPAN.findall(summary):
        assert span in known, span


def test_the_type_checker_line_is_a_breaking_change_with_a_summary_line():
    text = read(CHANGELOG)
    removed = bullets(section(text, "### Removed", level=3))
    summary = bullets(section(text, "### Breaking changes", level=3))

    assert any(
        line.startswith("- **Breaking change:** Type checkers reject")
        for line in removed
    )
    assert any("Type checkers reject" in line for line in summary)


def test_the_registry_entry_says_the_bulk_functions_refuse_registered_formats():
    added = bullets(section(read(CHANGELOG), "### Added", level=3))
    registry = next(line for line in added if "register_format" in line)

    assert "`read_many` and `write_many` reject registered formats" in registry


def test_the_changelog_links_the_upgrade_guide_by_its_section():
    text = read(CHANGELOG)
    summary = section(text, "### Breaking changes", level=3)

    assert "0.7 to 1.0" in summary
    assert f"[migration]: {MIGRATION_URL}" in text


def test_the_migration_guide_opens_with_the_07_to_10_section():
    lines = read(MIGRATION).splitlines()

    assert lines.index("## 0.7 to 1.0") < lines.index("## 0.6 to 0.7")


def test_the_guide_covers_the_upgrades_from_06_to_10():
    intro = read(MIGRATION).split("## 0.7 to 1.0")[0]

    assert "0.6 to 1.0" in intro


def test_the_upgrade_section_says_what_hasattr_and_the_warning_flag_do():
    upgrade = section(read(MIGRATION), "## 0.7 to 1.0", level=2)

    assert "`hasattr(RsWaveform, name)`" in upgrade
    assert "`RsWaveform`, `Iqw` and `IqTar`" in upgrade
    assert "before you upgrade" in upgrade.lower()
    assert "has no effect on 1.0" in upgrade


def test_the_upgrade_section_has_runnable_examples_and_a_replacement_table():
    text = read(MIGRATION)
    upgrade = section(text, "## 0.7 to 1.0", level=2)
    examples = re.findall(r"^```python$", upgrade, flags=re.MULTILINE)

    assert len(examples) >= 5
    assert "| Your 0.7 code |" in upgrade


def test_the_guide_does_not_describe_the_07_warnings_as_current_behavior():
    text = read(MIGRATION)

    assert "now emit" not in text
    assert "Do this before you update to 1.0" not in text


POLICY_TERMS = (
    "`__all__`",
    "`RsWaveform.registry`",
    "`RsWaveform.legacy`",
    "`PayloadCodec`",
    "`api_version = 1`",
    "`rswaveform.codecs`",
    "`_extract_iq`",
    "`_prepare_data`",
    "DeprecationWarning",
    "minor release",
    "major release",
    "2.0",
)


def test_the_policy_states_the_public_surface_and_the_deprecation_rules():
    text = read(POLICY)

    for term in POLICY_TERMS:
        assert term in text, term


def paragraph_with(text: str, needle: str) -> str:
    """Return the first paragraph of ``text`` that contains ``needle``."""
    return next(p for p in text.split("\n\n") if needle in p)


def test_the_policy_says_what_the_format_packages_and_the_old_aliases_promise():
    text = read(POLICY)

    assert "docs/api.md" in paragraph_with(text, "`RsWaveform.wv`")
    aliases = paragraph_with(text, "`load_interface`")
    assert "AttributeError" in aliases
    assert "2.0" in aliases


def test_the_policy_is_linked_from_the_readme_and_the_docs_index():
    index_toctree = read(DOCS_INDEX)

    assert POLICY_URL in read(README)
    assert "policy.md" in index_toctree
