#!/usr/bin/env python3
"""Compare two grammar_head_subset_bench builds with exact plan parity and ABBA timing."""
import argparse
import statistics
import subprocess
from pathlib import Path


CASES = {"late": 80_000, "scattered": 80_000, "limit": 40_000, "dense": 150_000, "short": 500_000}


def measure(args, fixture, iterations):
    times = {"base": [], "head": []}
    reference = None
    for side in ("base", "head", "head", "base") * args.blocks:
        cmd = [str(getattr(args, side).resolve()), fixture, str(iterations)]
        run = subprocess.run(cmd, capture_output=True, check=True, timeout=45)
        header, output = run.stderr.split(b"\n", 1)
        ns, vocab, count = map(int, header.split())
        exact = (vocab, count, output)
        if reference is None:
            reference = exact
        elif exact != reference:
            raise SystemExit(f"{fixture}: grammar subset plans differ")
        times[side].append(ns / iterations)
    base, head = (statistics.median(times[side]) for side in ("base", "head"))
    print(f"{fixture}, vocab {vocab}, {count} IDs selected: "
          f"{base:.2f} -> {head:.2f} ns/row ({(head/base-1)*100:+.1f}%)", flush=True)
    print(f"  ns/row by run: {times}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("--blocks", type=int, default=4)
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("--blocks must be positive")
    for fixture, iterations in CASES.items():
        measure(args, fixture, iterations)


if __name__ == "__main__":
    main()
