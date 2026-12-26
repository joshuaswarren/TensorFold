#!/usr/bin/env python3
"""Compare two byte_join_bench binaries with exact output parity and ABBA timing."""
import argparse
import statistics
import subprocess
from pathlib import Path


CASES = ("prose", "code", "mixed", "fallback")


def measure(args, fixture):
    times = {"base": [], "head": []}
    reference = None
    for side in ("base", "head", "head", "base") * args.blocks:
        cmd = [str(getattr(args, side).resolve()), fixture, str(args.iterations)]
        run = subprocess.run(cmd, capture_output=True, check=True, timeout=45)
        header, output = run.stderr.split(b"\n", 1)
        ns, tokens, size = map(int, header.split())
        if len(output) != size:
            raise SystemExit(f"{fixture}: unexpected output size")
        exact = (tokens, output)
        if reference is None:
            reference = exact
        elif exact != reference:
            raise SystemExit(f"{fixture}: joined bytes differ")
        times[side].append(ns / (args.iterations * tokens))
    base, head = (statistics.median(times[side]) for side in ("base", "head"))
    print(f"{fixture} ({tokens} pieces, {size} bytes): {base:.2f} -> {head:.2f} ns/token "
          f"({(head/base-1)*100:+.1f}%)", flush=True)
    print(f"  ns/token by run: {times}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=500_000)
    args = parser.parse_args()
    if min(args.blocks, args.iterations) < 1:
        parser.error("blocks and iterations must be positive")
    for fixture in CASES:
        measure(args, fixture)


if __name__ == "__main__":
    main()
