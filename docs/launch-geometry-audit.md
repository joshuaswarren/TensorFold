# CUDA launch-geometry audit

[`tools/launch_geometry_audit.py`](../tools/launch_geometry_audit.py) encodes the census
for issue [#4951](https://github.com/ashhart/TensorFold/issues/4951): where every CUDA
launch site's grid and block geometry comes from, and every place a device property —
SM count or compute capability — decides geometry, kernel selection, or support.

The precedent this guards against is the Atom Verify3 finding: attention launching 24
CTAs across 82 SMs (29.3% exposed parallelism) because the grid was fixed while the
card was not. Every launch flows through `zig/src/cuda/launch.zig`
`launch(f, Config{grid, block, ...}, stream, &args)`, so the census enumerates each
`launch.launch(` call in `zig/src`, extracts the grid expression (inline literal,
named `Config` variable, or helper call), expands same-file variable definitions, and
classifies where the geometry comes from.

## How the audit runs

Each pinned site carries `file:line` evidence. On every run the tool:

- re-reads every pinned line and fails `--check` when a needle is missing (the code
  moved — re-audit that cell),
- scans `zig/src` for launch sites whose grid resolves to a literal (a new fixed
  geometry) and for lines where a queried `sms`/`capability`/`major`/`minor` gates a
  decision, and fails `--check` on any such site the census does not know,
- names every unresolved launch configuration instead of guessing.

```bash
python3 tools/launch_geometry_audit.py . --check   # exit 1 on stale pins or unclassified geometry
python3 tools/launch_geometry_audit.py . --json    # machine-readable classes + evidence
```

## Census at upstream `74e47a398b`

783 launch sites across 240 files:

| Class | Sites | Meaning |
| --- | --- | --- |
| `workload` | 683 | geometry derives from input shape (rows, tiles, heads, splits) — more work, more CTAs; correct by construction |
| `runtime-sm` | 48 | grid scales with the queried SM count and/or per-kernel occupancy — `k.sms * occupancy(...)`, `scoreSplit`, `selectDecodeWarps`, `resident_*` — the #4951 target shape |
| `fixed` | 52 | literal grids — every one pinned below |

The 52 fixed sites decompose on read: ~30 are `single-cta` plan/reduce/scalar kernels
that intend one block; ~15 are `shape-const` literals matched to a kernel contract
(18 codebook pre-tables, 256-entry LUT/rope builders, the 512-tile qplane diagnostic,
the 128-CTA `u1_2phase_128` kernel, 48 model units, the 2-CTA prefetch pacer); the
rest are tests, bench harnesses, and parameter pass-throughs. **No production fixed
grid strands SMs** — there is no Verify3-shaped site in the tree today.

## Decision gates — the flag surface

60 pinned sites where device properties decide geometry, selection or support:

| Kind | Count | Shape |
| --- | --- | --- |
| `envelope-exact` | 11 | a literal SM count selects (or refuses) a tile measured on that card; other counts take a documented fallback |
| `envelope-threshold` | 3 | `sms >= N` selects a wide variant |
| `capability` | 20 | capability-major/minor feature gates (Hopper+ clusters, PDL, gb10 chip paths, the SM70 loader, SM80+ kernel loads) |
| `support` | 7 | refuses devices outside a capability window |
| `guard` | 11 | `sms == 0` division guards, not decisions |
| `test-double` | 9 | fake-driver `multiprocessor_count`/capability attribute tables, inert |

The gate detector covers the spellings the tree actually uses: `sms`, `sm_count`,
`physical_sms`, `tuned_sms`, `capability[_major|_minor]`, `sm_major`/`sm_minor`,
`ctx.attribute(.compute_capability_*)`, bare `major`/`minor` comparisons in CUDA
files, and `=>` arrow tables — with `==`, `!=`, `>=`, `<=`, `>`, `<` — so a new
gate in any of those forms fails `--check` until it is pinned.

`zig/src/cuda/sm120_test_override.zig` is the envelope registry: `measured = {82}`
(the 82-SM 5090 Mobile) and `mt2 = {82, 170}` name the exact SM-count classes each
tile was measured on; `select` engages a tile automatically only on a listed count,
with an env override for experiments. `w4a8` (`tuned_sms = 170`),
`qwen3_5/cuda_prompt_coop` (same constant), `qwen3_5/cuda_mt2` (`sms == 170` → the
262144-row window tile), `affine4_kernels` (`sms == 82` → the mlp128 envelope) and
`nvfp4` (`capability == 120 and sms == 82` → fp8 smallm; its `useSmallm`
refusal is the same envelope inverted) and `qmmf` (`sm_count >= 96` → the
16-col quarter tile engages) all dispatch on literal
counts this way, each with a fallback — **the divergence class #4951 exists to
watch**: a future SM120 card at 96 or 144 SMs silently takes the fallback, and a
lab lane re-measuring the envelope is the fix, not a code change.

Two gates deserve a lab look when new hardware arrives:

- `zig/src/cuda/kernels.zig:252` — `wide` GDN tree requires `major == 12 and
  minor == 0 and sms >= 96`: GB10 (minor 1) never widens by design, but any new
  minor-0 SM120 part above 96 SMs takes the wide variant **unmeasured**.
- `zig/src/families/qwen4/cuda_fitq_budget.zig:191` — `sm_major > 12 or
  (== 12 and minor > 1)` returns `FitqShape`: a post-GB10 device is refused
  outright, not fallen back.

## What the profiler legs still owe

The issue's occupancy/trace checks need a CUDA device; this census supplies the
static half. When a lab lane takes a card: the `envelope-*` gates are the sites to
re-measure first, and `docs/` evidence belongs in this file's gate table.
