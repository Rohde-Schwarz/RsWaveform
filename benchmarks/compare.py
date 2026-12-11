"""Compare two benchmark result files and judge every scenario against a limit.

Usage::

    python benchmarks/compare.py results/0.6.json results/0.7.json
        [--focused-base results/0.6-focused.json --focused-new results/0.7-focused.json]
        [--limit 5]

The rule (also in ``benchmarks/README.md``): a scenario passes if its best time in the
new file is at most ``--limit`` percent slower than in the base file. A scenario that
is over the limit in that full comparison is judged again by the focused files, which
hold a rerun of only these scenarios (more alternating runs of both builds in one
session). The focused best times then decide. A scenario that is over the limit and
has no focused result fails.

Exit status: 0 if every scenario passes, 1 if one fails (slower than the limit, or
missing from the new file), 2 if the files cannot be compared (different sample count,
Python, NumPy, platform or processor), because the numbers would mean nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_LIMIT_PERCENT = 5.0
# Result files are comparable only if they were made with the same workload on the
# same machine and interpreter.
MUST_MATCH = ("samples", "python", "numpy", "platform", "processor")


@dataclass(frozen=True)
class Row:
    """The timings of one scenario in two result files."""

    name: str
    base_seconds: float
    new_seconds: float
    base_median: float | None = None
    new_median: float | None = None

    @property
    def change_percent(self) -> float:
        """Return how much slower the new timing is; negative means faster."""
        return (self.new_seconds / self.base_seconds - 1.0) * 100.0

    @property
    def median_change_percent(self) -> float | None:
        """Return the same change for the medians, or None if a file has none."""
        if self.base_median is None or self.new_median is None:
            return None
        return (self.new_median / self.base_median - 1.0) * 100.0


@dataclass(frozen=True)
class Verdict:
    """The result for one scenario under the rule in the module docstring."""

    row: Row
    judged_by: str  # "full", "focused" or "none"
    judged_change: float | None
    passed: bool

    @property
    def direction(self) -> str:
        """Return "slower", "faster" or "equal" for the judged change."""
        change = self.judged_change
        if change is None or change == 0:
            return "equal"
        return "slower" if change > 0 else "faster"


def incomparable(base: dict, new: dict) -> list[str]:
    """Return what differs between two result files that must not.

    Args:
        base: The parsed baseline result file.
        new: The parsed result file to judge.

    Returns:
        One line for each of ``MUST_MATCH`` whose value differs; empty if the files
        can be compared.
    """
    return [
        f"{key}: {base.get(key)!r} against {new.get(key)!r}"
        for key in MUST_MATCH
        if base.get(key) != new.get(key)
    ]


def compare(base: dict, new: dict) -> list[Row]:
    """Return one row for each scenario that both result dicts hold.

    Args:
        base: The parsed baseline result file.
        new: The parsed result file to judge.

    Returns:
        The rows in the order of the baseline.
    """
    base_seconds, new_seconds = base["seconds"], new["seconds"]
    base_median = base.get("median_seconds", {})
    new_median = new.get("median_seconds", {})
    return [
        Row(
            name,
            seconds,
            new_seconds[name],
            base_median.get(name),
            new_median.get(name),
        )
        for name, seconds in base_seconds.items()
        if name in new_seconds
    ]


def missing_in_new(base: dict, new: dict) -> list[str]:
    """Return the scenarios of the base file that the new file lacks."""
    return [name for name in base["seconds"] if name not in new["seconds"]]


def only_in_new(base: dict, new: dict) -> list[str]:
    """Return the scenarios of the new file that the base file lacks."""
    return [name for name in new["seconds"] if name not in base["seconds"]]


def judge(rows: list[Row], focused: list[Row], limit_percent: float) -> list[Verdict]:
    """Apply the rule to every row.

    Args:
        rows: The rows of the full comparison.
        focused: The rows of the focused comparison; may be empty.
        limit_percent: How much slower than the base a scenario may be.

    Returns:
        One verdict for each row, in the order of ``rows``.
    """
    by_name = {row.name: row for row in focused}
    verdicts = []
    for row in rows:
        if row.change_percent <= limit_percent:
            verdicts.append(Verdict(row, "full", row.change_percent, True))
        elif row.name in by_name:
            rerun = by_name[row.name].change_percent
            verdicts.append(Verdict(row, "focused", rerun, rerun <= limit_percent))
        else:
            verdicts.append(Verdict(row, "none", None, False))
    return verdicts


def format_verdicts(verdicts: list[Verdict], limit_percent: float) -> str:
    """Return the verdicts as a text table, one line for each scenario."""
    head = (
        f"{'scenario':16s} {'base ms':>10s} {'new ms':>10s} {'full':>8s} "
        f"{'median':>8s}  {'judged by':9s} {'judged':>8s}  {'direction':9s} result"
    )
    lines = [head]
    for verdict in verdicts:
        row = verdict.row
        median = row.median_change_percent
        median_text = f"{median:+7.1f}%" if median is not None else f"{'n/a':>8s}"
        judged = verdict.judged_change
        judged_text = f"{judged:+7.1f}%" if judged is not None else f"{'-':>8s}"
        result = "PASS" if verdict.passed else "FAIL"
        if verdict.judged_by == "none":
            result += f" (over {limit_percent:g}% and no focused rerun)"
        elif verdict.judged_by == "focused":
            result += f" (full run over {limit_percent:g}%, focused rerun decides)"
        lines.append(
            f"{row.name:16s} {row.base_seconds * 1000:10.3f} "
            f"{row.new_seconds * 1000:10.3f} {row.change_percent:+7.1f}% "
            f"{median_text}  {verdict.judged_by:9s} {judged_text}  "
            f"{verdict.direction:9s} {result}"
        )
    return "\n".join(lines)


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    """Print the verdict of every scenario and return the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("base", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--focused-base", type=Path)
    parser.add_argument("--focused-new", type=Path)
    parser.add_argument("--limit", type=float, default=DEFAULT_LIMIT_PERCENT)
    args = parser.parse_args(argv)
    if bool(args.focused_base) != bool(args.focused_new):
        parser.error("give both --focused-base and --focused-new, or neither")

    base, new = _load(args.base), _load(args.new)
    pairs = [("full", base, new)]
    focused_rows: list[Row] = []
    if args.focused_base:
        focused_base, focused_new = _load(args.focused_base), _load(args.focused_new)
        pairs.append(("focused", focused_base, focused_new))
        pairs.append(("full and focused (new)", new, focused_new))
    problems = [
        f"{label} files are not comparable, {line}"
        for label, left, right in pairs
        for line in incomparable(left, right)
    ]
    if problems:
        print("ERROR: the result files cannot be compared:", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 2

    if args.focused_base:
        focused_rows = compare(focused_base, focused_new)
        for name in missing_in_new(focused_base, focused_new):
            print(f"WARNING: {name} is missing from the focused new file")
    verdicts = judge(compare(base, new), focused_rows, args.limit)
    print(format_verdicts(verdicts, args.limit))
    missing = missing_in_new(base, new)
    for name in missing:
        print(f"FAIL: {name} is in the base file and missing from the new file")
    for name in only_in_new(base, new):
        print(f"info: {name} is only in the new file and is not compared")
    failed = [verdict for verdict in verdicts if not verdict.passed]
    print(
        f"\nrule: best time at most {args.limit:g}% slower than the base; a scenario "
        "over that is judged by the focused rerun\n"
        f"result: {'FAIL' if failed or missing else 'PASS'} "
        f"({len(failed)} slower than the limit, {len(missing)} missing)"
    )
    return 1 if failed or missing else 0


if __name__ == "__main__":
    sys.exit(main())
