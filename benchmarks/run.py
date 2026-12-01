"""Run the benchmark scenarios and write a JSON result file.

Usage: python benchmarks/run.py --label before [--samples 1000000] [--repeat 3]
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import scenarios  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--samples", type=int, default=1_000_000)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    with scenarios.workspace() as work:
        results = {
            name: scenarios.timeit(fn, args.repeat)
            for name, fn in scenarios.build(args.samples, work).items()
        }
    out = {
        "label": args.label,
        "samples": args.samples,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "seconds": results,
    }
    path = Path(__file__).parent / "results" / f"{args.label}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for name, sec in results.items():
        print(f"{name:12s} {sec * 1000:10.1f} ms")


if __name__ == "__main__":
    main()
