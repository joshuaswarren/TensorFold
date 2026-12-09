# Upstream-ABI clean-room QMM/Q4 validation

## ATC run (strict): upstream stage1_fixture probe, real hardware
(13-inch M1, G13G, honeykrisp ICD, zig 0.17.0, upstream main tree with
the four cleanroom kernels in place): **22/25 MILESTONEs PASS**.

- PASS: all datamove/gather/embedding/ids stages, the scalar-family
  project cases, tile=identical, repeats byte-identical, nonfinite
  refusals, guard purity.
- FAIL (3, one root cause): `m32 n6144 k2048`, `m1 n2048 k6144
  offsets`, `m1 n140000 k2048 chunked` — the vec4 image differs from
  the scalar image in the fixture's chunked-dispatch path
  (`shape`/`in_strides` semantics the cleanroom kernels do not yet
  implement; the dense-path cases all pass after the ascending-k
  reduction-order fix in qmm_q4_vec4).

## Pre-ATC llvmpipe gates (previous pass): 18/18 + sweeps PASS.
