#!/bin/bash
# TF issue 2089, Mac Studio M1 Ultra arm (lane w7Y, row T5).
# One paste: unpack zig, clone from the local w93 objects, build native,
# run the two TF_PROMPT_ROWS arms, drop the receipt on the QNAP.
# Lease: run only while ~/scratch/studio-lease reads lane=w7Y.
set -euo pipefail

Q=/Volumes/QNAP-Public/w7Y-tf5
W=~/scratch/w7Y-tf5
SHA=${1:-99fa6f15d}
PORT=${2:-18441}

lease() { cat ~/scratch/studio-lease 2>/dev/null || echo "NO-LEASE-FILE"; }

echo "== lease =="; lease
lease | grep -q "^w7Y " || { echo "REFUSING: lease is not w7Y (got: $(lease))" >&2; exit 3; }

echo "== zig =="
mkdir -p "$W"
if [ ! -x "$W"/zig/zig ]; then
  mkdir -p "$W"/zig-unpack
  tar -xf "$Q"/zig-aarch64-macos-0.17.0.tar.xz -C "$W"/zig-unpack
  mv "$W"/zig-unpack/zig-aarch64-macos-0.17.0 "$W"/zig
  rmdir "$W"/zig-unpack
fi
"$W"/zig/zig version

echo "== repo =="
if [ ! -d "$W"/repo/.git ]; then
  git clone --no-hardlinks ~/scratch/w93-tf/repo "$W"/repo
fi
git -C "$W"/repo remote add fork https://github.com/joshuaswarren/TensorFold.git 2>/dev/null || true
git -C "$W"/repo fetch origin main
git -C "$W"/repo checkout -B w7y/tf2089 "$SHA" 2>/dev/null \
  || git -C "$W"/repo checkout -B w7y/tf2089 origin/main
BASE=$(git -C "$W"/repo rev-parse --short=10 HEAD)
echo "BASE=$BASE (QNAP read-only from the Studio; receipts stay local)"

echo "== build native (apple_m1 baseline cpu) =="
cd "$W"/repo
PATH="$W/zig:$PATH" zig build native -Dcpu=apple_m1 2>&1 | tail -5
BIN="$W"/repo/zig-out/native/bin/tensorfold-native
ls -la "$BIN"

echo "== pack =="
MODEL="$Q"/Qwen3.8-27B-MLX-4bit
ls "$MODEL" | head -5

echo "== arm rows=512 (default frame) =="
python3 "$Q"/tf2089_run.py --binary "$BIN" --model "$MODEL" --rows 512 \
  --context 32768 --port "$PORT" --out "$W"/out-rows512

echo "== arm rows=128 (frame to the cap) =="
python3 "$Q"/tf2089_run.py --binary "$BIN" --model "$MODEL" --rows 128 \
  --context 32768 --port "$PORT" --out "$W"/out-rows128

echo "== pass rows=512 with TF_Q27_PROFILE (class timings, indicative times) =="
python3 "$Q"/tf2089_run.py --binary "$BIN" --model "$MODEL" --rows 512 \
  --context 32768 --port "$PORT" --profile --out "$W"/out-profile

echo "== collect (receipts stay on the Studio; QNAP mount is read-only here) =="
ls -la "$W"/out-rows512 "$W"/out-rows128 "$W"/out-profile
echo "TF2089-STUDIO-DONE"
