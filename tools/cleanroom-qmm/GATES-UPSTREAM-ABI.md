# Upstream-ABI clean-room QMM/Q4 validation (llvmpipe)

Kernels in `zig/kernels/vulkan/cleanroom-q4/` implement the ABI of
`docs/vulkan-shader-specs/spec-qmm-q4-4.md` (5 bindings, bf16
uint16_t scales/biases, 120-byte std430 Params, element-indexed
output, ACT_F32 variants) and pass 18/18 gates on llvmpipe via
`run_parity_upstream_abi.py`:

- all 6 compiled variants (qmm_bf16, qmm_f32, qmm_q4_vec4,
  qmm_q4_tile, qmm_q4_tile_f32, qmm_q4_tile_rows) x
  {parity m2n8k128, parity offsets, nonfinite x=+inf/q=0/bias!=0 ->
  +-inf class, guard purity}: PASS.

Reference: float64 dequantized matvec per the spec formula
(x*(s*q+b), f32 accumulation, single RNE bf16 store).
