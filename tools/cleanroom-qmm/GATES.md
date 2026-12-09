# TF-04 clean-room QMM validation results (lavapipe, this CT)

Harness: `tools/cleanroom-qmm/run_parity.py` (python-vulkan binding,
llvmpipe via the lvp ICD). Reference: numpy float64 dequantized matvec
over the bf16-quantized inputs; gates = per-row bf16 output within
+-2 ulp of the reference, guard words untouched.

Kernels validated (glslangValidator vulkan1.3 zero errors, spirv-val
clean, recompiled per run):

- qmm.comp: acceptance `2 64 32 1 42` PASS, `4 4097 32 1 7` PASS,
  16-case sweep (seeds 7/42/1/13 x k {65,129,4096,4097}, rows=2)
  16/16 PASS.
- qmm_q4_tile_rows.comp: `4 129 32 4 7` PASS (rows_per_wg=4).
- qmm_q4_vec4.comp: acceptance pair PASS + K-tail sweep {65,129,4096,
  4097} PASS (after the local-ID chunk fix).
- qmm_q4_tile.comp: acceptance pair PASS + K-tail sweep PASS.

Reference semantics note: the reference multiplies by the
bf16-quantized activations (the kernel consumes bf16 x); comparing
against full-precision x produced a false 3-ulp mismatch.
