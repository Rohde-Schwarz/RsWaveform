"""Merge several result files of one build into one, keeping the best timings.

Usage: python benchmarks/merge.py --label 0.7 --out results/0.7.json run1.json run2.json

A single run is noisy on a busy machine. Running the two builds that are compared
alternately for several rounds and keeping the fastest timing of each scenario over
the rounds removes most of that noise. The inputs must come from the same build and
hold the same scenarios.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

SAME_IN_ALL = (
    "samples",
    "repeat",
    "rswaveform",
    "python",
    "numpy",
    "platform",
    "processor",
)


def merge(results: list[dict], label: str, note: str = "") -> dict:
    """Return one result dict whose timings are the best of ``results``.

    Args:
        results: Parsed result files of one build.
        label: The label of the merged result.
        note: Free text for the result, for example the machine load; stored as
            ``note`` if it is not empty.

    Returns:
        The first result with the best timing of each scenario (``seconds``) and a
        ``rounds`` count. If every input holds ``median_seconds`` and ``worst_seconds``,
        the result holds the median of the round medians and the worst time too.

    Raises:
        ValueError: If ``results`` is empty, or the files differ in build, machine,
            sample count or scenarios.
    """
    if not results:
        raise ValueError("nothing to merge")
    first = results[0]
    for other in results[1:]:
        for key in SAME_IN_ALL:
            if other.get(key) != first.get(key):
                raise ValueError(f"results differ in {key!r}")
        if set(other["seconds"]) != set(first["seconds"]):
            raise ValueError("results hold different scenarios")
    seconds = {
        name: min(result["seconds"][name] for result in results)
        for name in first["seconds"]
    }
    merged = {**first, "label": label, "rounds": len(results), "seconds": seconds}
    if note:
        merged["note"] = note
    merged.pop("median_seconds", None)
    merged.pop("worst_seconds", None)
    if all("median_seconds" in result for result in results):
        # The median over the rounds of the median of each round, and the worst
        # single call of any round: they show how noisy the best times are.
        merged["median_seconds"] = {
            name: statistics.median(
                result["median_seconds"][name] for result in results
            )
            for name in seconds
        }
        merged["worst_seconds"] = {
            name: max(result["worst_seconds"][name] for result in results)
            for name in seconds
        }
    return merged


def main() -> int:
    """Merge the given result files and write the merged file."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--note", default="", help="text stored in the result")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()
    results = [json.loads(path.read_text(encoding="utf-8")) for path in args.inputs]
    try:
        merged = merge(results, args.label, args.note)
    except ValueError as error:
        parser.error(str(error))
    args.out.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
