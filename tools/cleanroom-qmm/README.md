# Clean-room QMM/Q4 kernel family

Reference implementation of the affine q4 group-64 quantized matvec
family (`qmm.comp`, `qmm_q4_vec4.comp`, `qmm_q4_tile.comp`,
`qmm_q4_tile_rows.comp`), written to the specification in
`docs/specs/qmm-clean-room-spec.md` and validated on llvmpipe with
`run_parity.py` (results in `GATES.md`).

These kernels define their own ABI (u32-word buffers, 7-u32 push
block with `q_words`, row-pair / rows-per-wg dispatch). Wiring them
as drop-in replacements for the engine's current kernels requires
mapping the zig caller's dispatch contract; this lands them as a
validated clean-room reference family plus the parity harness first.

Known caveat: one unreproduced transient on `qmm_q4_vec4` (workgroup
1 garbage once in `4 4097`, never again in 25+ consecutive runs) -
a bounded flake-hunt loop (e.g. 500x that case) is recommended in CI
before the family is called stable.
