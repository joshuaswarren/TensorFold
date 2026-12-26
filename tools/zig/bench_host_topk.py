#!/usr/bin/env python3
"""Compare host top-k benchmark binaries using ABBA timing and exact ordered-candidate fingerprints."""

import argparse
import json
import re
import statistics
import subprocess
from pathlib import Path

CASES = (
    ("scattered", 131075, 20),
    ("scattered", 151939, 64),
    ("rising", 32771, 20),
    ("tied", 32771, 20),
)


def measure(args, mode, width, k):
    reference = None
    times = {"base": [], "head": []}
    for label in ("base", "head", "head", "base") * args.blocks:
        result = subprocess.run([getattr(args, label).resolve(), mode, str(width), str(k), str(args.iterations)],
                                capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise SystemExit(f"{label} failed for {mode}/{width}/{k}: {result.stderr}")
        ns, digest = result.stderr.split()
        if reference is None:
            reference = digest
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or digest != reference:
            raise SystemExit(f"ordered candidates changed for {mode}/{width}/{k}")
        times[label].append(int(ns) / args.iterations / 1e3)
    print(json.dumps({"case": mode, "width": width, "k": k, "candidate_sha256": reference,
                      "us_per_draw": times, "median_us": {key: statistics.median(t) for key, t in times.items()}}),
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="baseline sampling_selection_bench executable")
    parser.add_argument("head", type=Path, help="candidate sampling_selection_bench executable")
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=180)
    args = parser.parse_args()
    if args.blocks < 1 or args.iterations < 1:
        parser.error("--blocks and --iterations must be positive")
    for mode, width, k in CASES:
        measure(args, mode, width, k)


if __name__ == "__main__":
    main()
