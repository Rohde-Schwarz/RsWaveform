"""Compare two benchmark result files scenario by scenario.

Usage: python benchmarks/compare.py results/0.6.json results/0.7.json [--limit 5]

Only the scenarios that both files hold are compared. The exit status is 1 if one of
them is slower in the second file by more than ``--limit`` percent.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_LIMIT_PERCENT = 5.0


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


def slower_than(rows: list[Row], limit_percent: float) -> list[Row]:
    """Return the rows whose new timing is slower by more than ``limit_percent``."""
    return [row for row in rows if row.change_percent > limit_percent]


def format_table(rows: list[Row], limit_percent: float) -> str:
    """Return the rows as a text table with a verdict for each scenario."""
    medians = any(row.median_change_percent is not None for row in rows)
    head = f"{'scenario':16s} {'base ms':>10s} {'new ms':>10s} {'change':>8s}"
    lines = [head + (f" {'median change':>14s}" if medians else "") + "  verdict"]
    for row in rows:
        verdict = "SLOWER" if row.change_percent > limit_percent else "ok"
        text = (
            f"{row.name:16s} {row.base_seconds * 1000:10.2f} "
            f"{row.new_seconds * 1000:10.2f} {row.change_percent:+7.1f}%"
        )
        if medians:
            median = row.median_change_percent
            text += f" {median:+13.1f}%" if median is not None else f" {'n/a':>14s}"
        lines.append(f"{text}  {verdict}")
    return "\n".join(lines)


def main() -> int:
    """Print the comparison of two result files; return 1 if a scenario is slower."""
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--limit", type=float, default=DEFAULT_LIMIT_PERCENT)
    args = parser.parse_args()
    loaded = [
        json.loads(path.read_text(encoding="utf-8")) for path in (args.base, args.new)
    ]
    rows = compare(*loaded)
    print(format_table(rows, args.limit))
    return 1 if slower_than(rows, args.limit) else 0


if __name__ == "__main__":
    sys.exit(main())
