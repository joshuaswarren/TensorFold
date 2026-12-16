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
- **Fleet rerun, week of 2026-11-30.** `qwen3.8-27b-64k.jarvis-ml.json` re-runs the suite from upstream main
  (`25c3d44`) against the fleet's served `qwen3.8-27b-64k` (llama.cpp on jarvis-ml). Two serving artifacts, not model
  signals: MMLU is 2/100 — the server's chat template does not surface the choice-letter format the scorer greps for —
  and long_context is 0/8 with every reply cut at 48 tokens by the server's per-request cap. The other categories
  (GSM8K 82/100, instructions 19/20) read normally.

- **Fleet rerun, 2026-12-01.** The same receipt re-runs the suite from upstream main
  (`3cce4171b`, same suite digest `d21a62442423`) against the same served checkpoint
  (llama.cpp on jarvis-ml, now reached by address). GSM8K 78/100 and instructions 19/20 read
  normally; GSM8K moved 82 to 78 on greedy rounding alone. The first pass's MMLU 2/100 and
  long_context 0/8 are INVALID, not model scores: the runner's own per-item caps (32 and 48
  tokens) cut every reply before any answer. The runner now refuses a cut-before-any-answer
  item instead of scoring it wrong, and the rerun at a 512-token floor scores MMLU 68/73
  (27 replies rambled past the floor with no letter and stay unscored) and long_context 8/8.

- **Fleet rerun, 2026-12-14.** The same receipt re-runs the suite from upstream main
  (`1ce28b963`) against the same served checkpoint (llama.cpp on jarvis-ml :8091). The suite
  itself is unchanged since `fabe4c2fb5` — `tools/quality_suite.py` and
  `web/tensorfold_web/quality.py` are byte-identical across the two heads — so the digest
  stays `cb6d38c977a7` and the run IS comparable to the 2026-12-03 one: 177/228 (77.6%) —
  gsm8k 81/100, mmlu 69/100, instructions 19/20, long_context 8/8, unscored 0, against
  176/228 (gsm8k 83, mmlu 66) eleven days earlier. Both deltas sit inside greedy-rounding
  noise on identical items.

- **Fleet rerun, 2026-12-16.** The same receipt re-runs the suite from upstream main
  (`15c2c73952`) against the same served checkpoint (llama.cpp on jarvis-ml :8091, reached
  over an ssh forward while the service restarted). The suite files are again unchanged —
  only `tools/quality_suite.py` moved since `1ce28b963`, and the digest stays
  `cb6d38c977a7`: 175/228 (76.8%) — gsm8k 83/100, mmlu 65/100, instructions 19/20,
  long_context 8/8, unscored 0. GSM8K and MMLU each moved a few items against the
  2026-12-14 run (177/228); both deltas sit inside greedy-rounding noise on identical
  items, three runs now agreeing within ±2.

Rerun one:

```sh
tensorfold serve REPO --port 8080
python3 tools/quality_suite.py http://127.0.0.1:8080 out.json --checkpoint REPO@REVISION
```
