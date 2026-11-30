# Quality suite receipts

Each file here is one run of TensorFold Web's quality suite against one checkpoint, made with
[`tools/quality_suite.py`](../../../tools/quality_suite.py). `tensorfold models` shows each checkpoint's score from
these files, and a host test checks that the two agree.

- **The suite.** 228 items from [`web/tensorfold_web/quality.py`](../../../web/tensorfold_web/quality.py), digest
  `d21a62442423`: 100 GSM8K problems and 100 MMLU questions drawn with a fixed seed, 20 instruction checks and 8
  long-context items. Each item has a fixed reply length, and replies are scored by the Bench's strict rules. A run
  under another digest is not comparable.
- **How it runs.** One request at a time, greedy (temperature 0, top_p 1). Thinking is off when the model's
  `capabilities.thinking_switch` says an off request works, and left at the model's default otherwise. Drafts stay as
  shipped, because TensorFold's replies are the same with them or without.
- **What a file holds.** The suite digest, the checkpoint as `REPO@REVISION` and how that revision was established,
  the engine commit, the chip, the summary overall and per category, and every item's verdict. A missed item keeps
  the first 200 characters of its reply.
- **Names.** `REPO.CHIP.json`, with the repository's `/` written as `--`.
- **One score per checkpoint.** The same weights score within a point or so on either backend. Lightning MLX 4-bit at
  d9d758fb passed 192 items on an M5 Max (Metal) and 191 on a GB10 (CUDA). The three items that differ are GSM8K
  problems, where the backends' rounding sends a long greedy calculation down different tokens. The catalog cites
  the first receipt measured.

Rerun one:

```sh
tensorfold serve REPO --port 8080
python3 tools/quality_suite.py http://127.0.0.1:8080 out.json --checkpoint REPO@REVISION
```

## Fleet rerun, week of 2026-11-30 (digest cb6d38c977a7)

`qwen3.8-27b-64k.jarvis-ml.json` — the suite run from upstream main `25c3d44`
plus the reply-budget fix (`MMLU_TOKENS` 32→512, `LONG_TOKENS` 48→1024, this
branch's change) against the fleet's served `qwen3.8-27b-64k` (llama.cpp on
jarvis-ml :8091, the router core leg). Overall **175/228 (76.8%)**: gsm8k
80/100, mmlu 68/100, instructions 19/20, long_context 8/8.

The budgets are part of the suite digest, so this is a new suite and is not
comparable to runs under `d21a62442423`. The first fleet attempt under the old
digest scored 103/228 (mmlu 2/100, long_context 0/8) because a thinking model
through this chat template spends its whole reply budget inside `<think>`
before any answer text exists — every failed item read "cut at N tokens (no
answer)" with an empty reply; that run is superseded by this one and its
receipt is kept only in the lane journal, not here.
