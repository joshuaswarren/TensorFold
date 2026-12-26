#!/usr/bin/env python3
"""Compare two exp_pack_bench builds with exact SHA-256 parity and mirrored ABBA timing."""
import argparse
import statistics
import subprocess
from pathlib import Path

CASES = [
    ("exp_decode", "bf16_64k_mixed", 800),
    ("exp_decode", "bf16_64k_pos7b", 800),
    ("exp_decode", "fp16_64k_11b", 800),
    ("exp_decode", "fp16_64k_8b", 800),
    ("exp_decode", "bf16_64k_fib12", 800),
    ("exp_decode", "bf16_4k_mixed", 8_000),
    ("exp_decode", "bf16_256b_tiny", 60_000),
    ("decode_page", "bf16_64k_mixed", 400),
    ("decode_page", "fp16_64k_11b", 400),
]


def measure(args, mode, fixture, iterations):
    times = {"base": [], "head": []}
    reference = None
    for side in ("base", "head", "head", "base") * args.blocks:
        cmd = [str(getattr(args, side).resolve()), mode, fixture, str(iterations)]
        if args.cpu is not None:
            cmd = ["taskset", "-c", str(args.cpu)] + cmd
        run = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=120)
        ns_s, raw_s, pay_s, maxl_s, digest = run.stderr.strip().split()
        exact = (int(raw_s), int(pay_s), int(maxl_s), digest)
        if reference is None:
            reference = exact
        elif exact != reference:
            raise SystemExit(f"{mode}/{fixture}: decoded parity mismatch: {exact} != {reference}")
        times[side].append(int(ns_s) / iterations / 1000.0)
    base, head = (statistics.median(times[s]) for s in ("base", "head"))
    raw_len, pay_len, max_len, digest = reference
    pct = (head / base - 1.0) * 100.0
    print(f"{mode:11s} {fixture:15s} raw={raw_len:5d} pay={pay_len:5d} maxL={max_len:2d}: "
          f"{base:7.2f} -> {head:7.2f} us/page ({pct:+5.1f}%) sha256={digest[:16]}", flush=True)
    base_runs = [round(x, 2) for x in times["base"]]
    head_runs = [round(x, 2) for x in times["head"]]
    print(f"  base us: {base_runs}", flush=True)
    print(f"  head us: {head_runs}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--cpu", type=int, default=None)
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("--blocks must be positive")
    for mode, fixture, iterations in CASES:
        measure(args, mode, fixture, iterations)


if __name__ == "__main__":
    main()
