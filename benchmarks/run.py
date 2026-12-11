"""Run the benchmark scenarios and write a JSON result file.

Usage: python benchmarks/run.py --label before [--samples 1000000]
       [--repeat 3] [--force] [--only wv_meta,wv_save]

The result holds the best time of each scenario (``seconds``), and its median and
its worst time over the repeats (``median_seconds``, ``worst_seconds``) to make the
noise of the run visible.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
from pathlib import Path

import numpy as np

import RsWaveform

sys.path.insert(0, str(Path(__file__).parent))
import scenarios

RESULTS = Path(__file__).parent / "results"


def check_overwrite(path: Path, force: bool) -> None:
    """Raise FileExistsError if ``path`` exists and ``force`` is not set."""
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists; pass --force to overwrite it")


def environment() -> dict:
    """Describe the library versions and machine that produced the timings."""
    return {
        "rswaveform": RsWaveform.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
    }


def main() -> None:
    """Run every scenario and write the result file named by ``--label``."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--samples", type=int, default=1_000_000)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--force", action="store_true", help="overwrite an existing result file"
    )
    parser.add_argument(
        "--only",
        default="",
        help="comma-separated scenario names; run only these (a focused rerun)",
    )
    args = parser.parse_args()
    path = RESULTS / f"{args.label}.json"
    try:
        check_overwrite(path, args.force)  # fail before the slow run
    except FileExistsError as error:
        parser.error(str(error))
    with scenarios.workspace() as work:
        built = scenarios.build(args.samples, work)
        names = [name for name in args.only.split(",") if name]
        unknown = [name for name in names if name not in built]
        if unknown:
            parser.error("unknown scenarios: " + ", ".join(unknown))
        durations = {
            name: scenarios.timings(fn, args.repeat)
            for name, fn in built.items()
            if not names or name in names
        }
    results = {name: min(values) for name, values in durations.items()}
    out = {
        "label": args.label,
        "samples": args.samples,
        "repeat": args.repeat,
        **environment(),
        "seconds": results,
        "median_seconds": {
            name: statistics.median(values) for name, values in durations.items()
        },
        "worst_seconds": {name: max(values) for name, values in durations.items()},
    }
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for name, sec in results.items():
        print(f"{name:12s} {sec * 1000:10.1f} ms")


if __name__ == "__main__":
    main()
