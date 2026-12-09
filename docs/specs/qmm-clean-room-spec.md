# Clean-room specification: QMM/Q4 compute kernels

Status: spec written before implementation, from first-principles
quantization math and the fork's measured contract receipt
(`docs/receipts/vulkan-qmm-tile-m1/`), not from the existing shader
sources. The implementation pass must not open the current `.comp`
files; validation compares behavior against the float64-class
reference the receipt defines.

## 1. Quantization model

Weights are affine-quantized, 4-bit, group size 64:

- A weight matrix W of shape [N, K] (row-major, output-major) is split
  along K into groups of 64 consecutive elements. The tail group keeps
  its true length; no padding is assumed.
- Each group g has a float scale `s[g]` and a float bias `b[g]`
  ("affine" quantization: `w ≈ s[g] * q + b[g]`, not scale-only).
- `q` values are 4-bit integers 0..15 stored two per byte, low nibble
  first (little-endian nibble order within each byte).
- Dequantized value: `w = s[g] * float(q) + b[g]`.

## 2. Kernel family contract

All four kernels compute `y[n] = sum_k W[n, k] * x[k]` (a row of the
quantized matrix times an activation vector), differing only in tiling
and activation dtype:

| Kernel | Activations | Strategy |
| --- | --- | --- |
| `qmm.comp` | bf16 | reference simple path, one workgroup per output row |
| `qmm_q4_vec4.comp` | bf16 | activations loaded in vec4 chunks |
| `qmm_q4_tile.comp` | bf16 | K tiled (tile length from push constant) |
| `qmm_q4_tile_rows.comp` | bf16 | K tiled, multiple output rows per workgroup |
| `qmm_q4_tile_f32` variant | f32 activations | same tiling, f32 loads |

Dispatch: `local_size = 256x1x1`; one invocation per workgroup covers
one output row (vec4/tile variants) or one row-tile (rows variant);
group count = ceil(rows / rows-per-workgroup).

## 3. Numerical rules (from the measured contract)

1. **Accumulation is float32 for the whole K reduction.** The sum
   gates require exact float32-class sums at K = 6144, where fp16
   accumulation misses by 10^3-10^9x and bf16 by 256x. No intermediate
   fp16/bf16 accumulation anywhere.
2. **Non-finite propagation classes match float64.** If any product
   term is NaN, the output is NaN. If terms sum to +inf or -inf, the
   output keeps that class. Implementation rule: accumulate in f32
   with plain `+` (no fast-math reassociation that reorders inf/NaN
   classes differently than sequential float64 summation), and never
   use `fmax`-based NaN-dropping accumulators.
3. **Final store rounds to the output dtype (bf16) with
   round-to-nearest-even**, via the standard bit-rounding idiom
   `bits + 0x7fff + ((bits >> 16) & 1)` on the f32 pattern.
4. **K tail.** The last group may be shorter than 64; every valid K
   element contributes exactly once. A shapes gate refuses no edge:
   K = 4097-style tails must land within the float64 bound.
5. **Purity.** Inputs (activations, packed q, scales, biases) are
   read-only; the kernel writes only its output slice. Guards around
   the buffers must stay byte-identical across five repeated runs.

## 4. Buffer layout (as built)

All buffers are u32-word form (no 16-bit GLSL types; this keeps the
kernel family portable across validator/driver builds):

- Binding 0: activations x, packed two bf16 per u32 word (even
  element in the low half), `ceil(K/2)` words.
- Binding 1: packed q, four bytes per u32 word (little-endian),
  `rows * ceil(ceil(K/2)/4)` words.
- Bindings 2/3: per-row per-group scales/biases, f32,
  `rows * groups_per_row` words.
- Binding 4: output y, packed two bf16 per u32 word, `ceil(rows/2)`
  words.
- Binding 5: spare, declared read-only so one binding layout serves
  the family.
- Push constants (7 x u32): `rows`, `k_total`, `groups_per_row`,
  `tile`, `rows_per_wg`, `out_offset`, `q_words` (total packed-q
  words; the tail clamp reads against it).

Nibble decode: byte index `k >> 1` inside the row's byte span, word
index `byte >> 2`, lane `byte & 3`; low nibble for even `k`. Group
index for element k: `k / 64`; group base `group * 64`; group length
`min(64, k_total - base)`.

## 5. Per-kernel work assignment (as built)

- `qmm.comp`: one workgroup (256 threads) per output-row PAIR; the
  two rows reduce sequentially in shared memory, the pair packs into
  one output word.
- `qmm_q4_vec4.comp`: row-pair workgroups; each thread walks K in
  8-element chunks (one q word + four x words per chunk).
- `qmm_q4_tile.comp`: row-pair workgroups; K walked in `tile`-sized
  passes (push constant) with one f32 accumulator per thread across
  the whole walk.
- `qmm_q4_tile_rows.comp`: `rows_per_wg` rows per workgroup
  (max 8); each K-tile of activations is staged in shared memory once
  and reused across the rows; per-(row,thread) accumulators reduce
  per row at the end.

Implementation rules that the validation gates forced:

1. Shared memory and the K stride key off `gl_LocalInvocationID.x`;
   `gl_GlobalInvocationID` is reserved for the workgroup/row
   selection. (A global-ID-keyed shared write is out of bounds for
   every workgroup after the first and corrupts their results.)
2. bf16 decodes by bit shift (`uintBitsToFloat(bits << 16)`), never
   `unpackHalf2x16` — that decodes IEEE fp16 and silently yields
   wrong values (bf16 1.0 = 0x3F80 reads as 1.875 in fp16).
3. The packed-q word read clamps against `q_words - 1` so an odd-K
   tail cannot read past the buffer (robustBufferAccess is off in
   the validation profile).

## 6. Validation gates (must pass before PR)

1. `glslangValidator --target-env vulkan1.3 -S comp <shader>` clean.
2. `spirv-val` clean on every produced SPIR-V.
3. Numerical parity harness (float64-class reference, same gates as
   the receipt): nonfinite classes (64 non-finite + 16 finite
   outputs), five-run byte-identical repeat with untouched guards,
   15-shape sweep within the float64 bound including K tails, exact
   f32-class sums at K 6144.
4. Planted controls (fmax-NaN drop, atomic reorder, input scribble,
   K-tail drop, fp16 accumulation) must stay caught by the harness.

## 7. fast_rope / sdpa_decode_native fixes (#5-#7)

Deferred pending the defect list: the fork has issues disabled and
upstream #5-#7 are unrelated (README footer; Flash Next perf note;
independent M5 Max run report). The T-series receipts are the likely
source of the defect numbering; the fix pass starts after the QMM
family lands and its specs are merged.
