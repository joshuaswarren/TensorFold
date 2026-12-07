#!/usr/bin/env python3
"""TF issue 2089, Mac Studio M1 Ultra arm: cold prefill, plain decode, reply identity.

Owns the server per arm (one TF_PROMPT_ROWS value), so each arm gets a fresh
process and its own RSS reading. Cells follow the issue's protocol: one stream,
greedy, no drafter, prompt cache off, fixed deterministic prompts, 3 samples.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

FILLER = (
    "The quick brown fox keeps a ledger of every orchard it has crossed, and the "
    "ledger holds four columns: the county, the frost date, the crate count and "
    "the name of the ferry that carried them. "
)


def fixed_prompt(target_tokens: int) -> str:
    # Deterministic text: same bytes for every arm, length grows by whole blocks.
    block = FILLER
    out = []
    n = 0
    while n < target_tokens:
        digest = hashlib.sha256(f"{n // 8}".encode()).hexdigest()[:12]
        out.append(f"[{digest}] {block}")
        n += len(block.split()) + 2
    return " ".join(out)


def stream_call(base: str, prompt: str, max_tokens: int, timeout: float = 900.0):
    body = {
        "model": "qwen27",
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    call = urllib.request.Request(
        base + "/v1/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    first = None
    usage = None
    tf = None
    text = []
    with urllib.request.urlopen(call, timeout=timeout) as response:
        for raw in response:
            line = raw.decode().strip()
            if line == "data: [DONE]":
                break
            if not line.startswith("data:"):
                continue
            event = json.loads(line[5:])
            if event.get("error"):
                raise RuntimeError(f"server SSE error: {event['error']}")
            now = time.perf_counter()
            block = event.get("tensorfold") or (event.get("usage") or {}).get("tensorfold")
            if block:
                tf = block
            for choice in event.get("choices", []):
                piece = choice.get("text") or (choice.get("delta") or {}).get("content")
                if piece:
                    text.append(piece)
                    if first is None:
                        first = now
            if event.get("usage"):
                usage = event["usage"]
    if usage is None:
        raise RuntimeError("no usage frame in stream")
    if tf is None:
        raise RuntimeError("no tensorfold runtime block in stream")
    prompt_tokens = usage.get("prompt_tokens") or 0
    prefill_seconds = tf.get("prefill_seconds")
    return {
        "ttft_s": (first - start) if first else None,
        "total_s": time.perf_counter() - start,
        "usage": usage,
        "tensorfold": tf,
        "prompt_tokens": prompt_tokens,
        "prefill_tok_s": (round(prompt_tokens / prefill_seconds, 2)
                          if prefill_seconds else None),
        "text_sha": hashlib.sha256("".join(text).encode()).hexdigest(),
    }


def server_rss_mib(pid: int) -> float:
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)],
                         capture_output=True, text=True, timeout=10)
    return round(int(out.stdout.strip() or 0) / 1024.0, 1)


def server_footprint(pid: int) -> str:
    # macOS phys_footprint: counts Metal-resident memory that RSS misses.
    out = subprocess.run(["ps", "-o", "footprint=", "-p", str(pid)],
                         capture_output=True, text=True, timeout=10)
    return out.stdout.strip() or "unavailable"


def decode_client_tok_s(sample: dict) -> float:
    completion = sample["usage"].get("completion_tokens") or 0
    span = (sample["total_s"] or 0) - (sample["ttft_s"] or 0)
    return round(completion / span, 2) if span > 0 else 0.0


def wait_health(base: str, child: subprocess.Popen, deadline_s: float = 900.0):
    deadline = time.monotonic() + deadline_s
    while True:
        if child.poll() is not None:
            raise RuntimeError("owned server exited during startup")
        try:
            with urllib.request.urlopen(base + "/health", timeout=3) as r:
                json.load(r)
            return
        except OSError:
            if time.monotonic() >= deadline:
                raise TimeoutError("server startup deadline") from None
            time.sleep(0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rows", type=int, required=True, help="TF_PROMPT_ROWS value")
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--port", type=int, default=18441)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--prefill", type=int, nargs="+", default=[2048, 4096, 16384])
    parser.add_argument("--skip-prefill", action="store_true",
                        help="decode cells only (ABBA re-verification)")
    parser.add_argument("--decode-tokens", type=int, default=256)
    parser.add_argument("--profile", action="store_true",
                        help="set TF_Q27_PROFILE=1 (class timings go to server.log; "
                             "timed cells are then indicative only)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if not 1 <= args.repeats <= 9 or not 1024 <= args.port <= 65535:
        raise ValueError("bad repeats or port")

    args.out.mkdir(parents=True, exist_ok=False)
    base = f"http://127.0.0.1:{args.port}"

    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", args.port))

    env = dict(os.environ)
    env["TF_PROMPT_ROWS"] = str(args.rows)
    if args.profile:
        env["TF_Q27_PROFILE"] = "1"
    command = [str(args.binary), "serve", str(args.model),
               "--context", str(args.context), "--name", "qwen27",
               "--host", "127.0.0.1", "--port", str(args.port),
               "--parallel", "1", "--no-thinking", "--temperature", "0",
               "--prompt-cache-gib", "0", "--snapshot-dir", "none",
               "--max-snapshots", "0", "--no-update-check"]

    receipt = {"rows": args.rows, "context": args.context, "profile": bool(args.profile),
               "binary": str(args.binary), "model": str(args.model),
               "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "prefill": {}, "decode": {}}

    with (args.out / "server.log").open("x") as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        print(f"START rows={args.rows} pid={child.pid}", flush=True)
        try:
            wait_health(base, child)
            time.sleep(2.0)
            receipt["rss_after_load_mib"] = server_rss_mib(child.pid)
            receipt["footprint_after_load"] = server_footprint(child.pid)

            decode_prompt = fixed_prompt(128)
            warm = stream_call(base, decode_prompt, args.decode_tokens)
            samples = [stream_call(base, decode_prompt, args.decode_tokens)
                       for _ in range(args.repeats)]
            receipt["decode"] = {
                "warmup": warm,
                "samples": samples,
                "median_reported_tok_s": statistics.median(
                    s["tensorfold"].get("tokens_per_second") or 0 for s in samples),
                "median_client_decode_tok_s": statistics.median(
                    decode_client_tok_s(s) for s in samples),
                "token_shas": sorted({s["tensorfold"].get("token_sha") for s in samples}),
                "text_shas": sorted({s["text_sha"] for s in samples}),
            }

            for n in ([] if args.skip_prefill else args.prefill):
                prompt = fixed_prompt(n)
                cells = [stream_call(base, prompt, 1) for _ in range(args.repeats)]
                receipt["prefill"][str(n)] = {
                    "samples": cells,
                    "median_prefill_tok_s": statistics.median(
                        c["prefill_tok_s"] or 0 for c in cells),
                    "prefill_widths": [c["tensorfold"].get("prefill_widths")
                                       for c in cells],
                    "prefill_raised": [c["tensorfold"].get("prefill_raised")
                                       for c in cells],
                    "prompt_tokens": [c["prompt_tokens"] for c in cells],
                }
            receipt["rss_after_cells_mib"] = server_rss_mib(child.pid)
            receipt["footprint_after_cells"] = server_footprint(child.pid)
        finally:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()

    receipt["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"DONE rows={args.rows} -> {args.out / 'receipt.json'}", flush=True)


if __name__ == "__main__":
    main()
