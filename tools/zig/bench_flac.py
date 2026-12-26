#!/usr/bin/env python3
"""Run matched ABBA CPU benchmarks of two flac_bench binaries and require identical FLAC SHA-256 digests."""

import argparse
import json
import re
import statistics
import subprocess
from pathlib import Path

WORKLOADS = (
    "short_1s_24k_mono",
    "speech_10s_24k_mono",
    "speech_10s_48k_stereo",
    "speech_30s_44k_mono",
    "speech_30s_44k_stereo",
    "noise_10s_44k_mono",
    "mixed_10s_44k_stereo",
)


def run_once(binary, workload, cpu, extra=()):
    """Run one pinned sample and return parsed bytes, timing, and SHA-256 digest."""
    cmd = ["taskset", "-c", str(cpu)] if cpu is not None else []
    cmd.extend([str(binary.resolve()), workload])
    cmd.extend(extra)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode:
        raise SystemExit(f"{binary} failed on {workload}: {proc.stderr}")
    lines = [line.strip() for line in proc.stderr.splitlines() if line.strip()]
    if len(lines) != 1:
        raise SystemExit(f"unexpected output from {binary} on {workload}: {proc.stderr}")
    name, pcm_b, flac_b, iters, cpu_ns, wall_ns, digest = lines[0].split()
    if name != workload or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise SystemExit(f"malformed output from {binary}: {lines[0]}")
    n = int(iters)
    return {
        "pcm_bytes": int(pcm_b),
        "flac_bytes": int(flac_b),
        "iters": n,
        "cpu_ms": int(cpu_ns) / n / 1e6,
        "wall_ms": int(wall_ns) / n / 1e6,
        "sha256": digest,
    }


def bench_workload(args, workload):
    """Run mirrored ABBA blocks and verify every sample matches the base SHA-256 digest."""
    cpu_times = {"base": [], "head": []}
    wall_times = {"base": [], "head": []}
    expected = None
    meta = None
    for label in ("base", "head", "head", "base") * args.blocks:
        extra = (str(args.iterations),) if args.iterations else ()
        row = run_once(getattr(args, label), workload, args.cpu, extra)
        if expected is None:
            expected = row["sha256"]
            meta = (row["pcm_bytes"], row["flac_bytes"], row["iters"])
        elif row["sha256"] != expected or row["flac_bytes"] != meta[1]:
            raise SystemExit(f"SHA-256 mismatch on {workload} ({label}): {row['sha256']} != {expected}")
        cpu_times[label].append(row["cpu_ms"])
        wall_times[label].append(row["wall_ms"])
    base_cpu = statistics.median(cpu_times["base"])
    head_cpu = statistics.median(cpu_times["head"])
    base_wall = statistics.median(wall_times["base"])
    head_wall = statistics.median(wall_times["head"])
    return {
        "workload": workload,
        "pcm_bytes": meta[0],
        "flac_bytes": meta[1],
        "iters": meta[2],
        "sha256": expected,
        "cpu_ms": cpu_times,
        "wall_ms": wall_times,
        "median_cpu_ms": {"base": base_cpu, "head": head_cpu, "speedup": base_cpu / head_cpu},
        "median_wall_ms": {"base": base_wall, "head": head_wall, "speedup": base_wall / head_wall},
        "disjoint_cpu": max(cpu_times["head"]) < min(cpu_times["base"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="baseline flac_bench executable")
    parser.add_argument("head", type=Path, help="candidate flac_bench executable")
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--cpu", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--workloads", default=",".join(WORKLOADS))
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("--blocks must be positive")
    # Negative control: flipping one sample must produce a distinct FLAC SHA-256 digest.
    ctrl_a = run_once(args.head, "short_1s_24k_mono", args.cpu, ("1",))
    ctrl_b = run_once(args.head, "short_1s_24k_mono", args.cpu, ("1", "--flip"))
    if ctrl_a["sha256"] == ctrl_b["sha256"]:
        raise SystemExit("negative control failed: flipped sample produced identical SHA-256")
    results = [bench_workload(args, name) for name in args.workloads.split(",") if name]
    print(json.dumps({"negative_control": {"clean": ctrl_a["sha256"], "flipped": ctrl_b["sha256"]},
                      "results": results}, indent=2))


if __name__ == "__main__":
    main()
