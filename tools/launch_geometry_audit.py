#!/usr/bin/env python3
"""CUDA launch-geometry census (issue #4951).

The Atom Verify3 audit found an attention path launching 24 CTAs across 82
SMs - 29.3% exposed parallelism - because the grid was fixed while the card
was not. This tool maps where every CUDA launch site's grid/block geometry
comes from on upstream main, and pins every site where device properties
(SM count, compute capability) decide geometry or kernel selection.

How geometry flows: `zig/src/cuda/launch.zig` `launch(f, Config{grid,
block, ...}, stream, &args)` is the single launch API - `Config.grid` /
`Config.block` are `Dim3` expressions the caller computes. Device
properties enter through `Driver`/`Context` queries
(`cuDeviceGetAttribute(.multiprocessor_count)` -> `k.sms`,
`.compute_capability_{major,minor}` -> `capability`) and through
`Function.occupancy()` -> `cuOccupancyMaxActiveBlocksPerMultiprocessor`
(zig/src/cuda/module.zig). `gb10` is `capability == 121` (major 12,
minor 1) everywhere.

Site classes (from scanning every `launch.launch(` in zig/src):
  runtime-sm   - grid/block scales with the queried SM count or per-kernel
                 occupancy: `k.sms * occupancy(...)` patterns and helpers
                 (`scoreSplit`, `selectDecodeWarps`, `resident_*`).
  workload     - geometry derives from the input shape (rows, tiles,
                 heads, counts, splits) - correct by construction: more
                 work, more CTAs.
  single-cta   - `.x = 1` plan/reduce/scalar kernels that intend one
                 block (route plans, put-messages, tile builders).
  shape-const  - a literal grid matched to a model or kernel contract
                 constant (18 pre-codebook tables, 256-entry LUT/rope
                 builders, the 512-tile qplane diagnostic, the 128-CTA
                 u1_2phase_128 kernel, 48 model units, the 2-CTA pacer).
  test         - sites in *_test.zig, fake-driver doubles, probe harnesses.
  passthrough  - the grid arrives as a parameter from the caller
                 (`launch(f, cfg, ...)` where cfg is a Config argument, a
                 helper's `config(grid)`, `attendGrid()`).

Gate classes (the audit's flag surface - device-prop decision sites):
  envelope-exact      - a literal SM count selects a tile measured on that
                        card; other counts take a documented fallback. The
                        registry is zig/src/cuda/sm120_test_override.zig:
                        `measured = {82}` (5090 Mobile), `mt2 = {82, 170}`.
                        These diverge silently on any SM120 card whose SM
                        count is not listed (e.g. a 96- or 144-SM part).
  envelope-threshold  - `sms >= N` selects a wide variant; counts below
                        take the narrow default.
  capability          - capability-major/minor feature gates (Hopper
                        clusters, PDL, gb10 chip paths).
  support             - refuses devices outside a capability window
                        (qwen4's `sm_major > 12 or minor > 1` ceiling).
  guard               - `sms == 0` division guards, not decisions.

Each entry's `pins` are (file, line, needle) triples: the needle must
appear on that line. `--check` fails on a stale pin, on a scanned
fixed-geometry or gate site not in the tables, and on a pinned site whose
file lost the needle.

Usage:
  python3 tools/launch_geometry_audit.py [REPO_ROOT] [--check] [--json]
"""

import json
import os
import re
import sys

REPO_ROOT = "."

# ---------------------------------------------------------------------------
# Pinned gate census: every site in zig/src where a queried SM count or
# compute capability decides geometry, kernel selection, or support.
# (path, line, needle, kind, note)
# ---------------------------------------------------------------------------
GATES = [
    ("zig/src/cuda/sm120_test_override.zig", 7,
     "pub const measured = [_]usize{82};", "envelope-exact",
     "registry: tiles auto-dispatch only on the measured 82-SM class"),
    ("zig/src/cuda/sm120_test_override.zig", 10,
     "pub const mt2 = [_]usize{ 82, 170 };", "envelope-exact",
     "registry: mt2's measured classes are the 82- and 170-SM cards"),
    ("zig/src/cuda/affine4_kernels.zig", 82,
     'if (sms == 82 or @import("sys").environment.rawText("TF_CUDA_TEST_MLP128") != null) {',
     "envelope-exact",
     "5090-Mobile mlp128 measured-envelope tile; other counts keep the default"),
    ("zig/src/cuda/w4a8.zig", 85,
     "pub const tuned_sms = 170;", "envelope-exact",
     "w4a8 tile constants are fitted on the 170-SM card"),
    ("zig/src/cuda/w4a8.zig", 89,
     "return if (on and sms == tuned_sms) chooseTile(rows, n, k, sms) else 0;",
     "envelope-exact",
     "chooser engages only at sms == 170; else the 128x128 tile"),
    ("zig/src/cuda/nvfp4.zig", 173,
     "if (requested and capability == 120 and physical_sms == 82) {",
     "envelope-exact",
     "fp8 smallm kernel gated to the measured 82-SM SM120 card + env"),
    ("zig/src/cuda/nvfp4_thor.zig", 26,
     "return capability == 110 and sms == 20 and width == output and hidden == input and scratch_rows >= rows;",
     "envelope-exact",
     "Thor NVFP4 module: exact capability+SM match behind an env request"),
    ("zig/src/families/qwen3_5/cuda_mt2.zig", 28,
     "return if (sms == 170 and !w2) 262144 else through;",
     "envelope-exact",
     "170-SM class takes the 262144-row window tile; others take 131071"),
    ("zig/src/cuda/qmmf.zig", 130,
     "const default = if (sms >= 96) half_below_wide else half_below_default;",
     "envelope-threshold",
     ">=96 SMs picks the 200 half-tile threshold; env-overridable"),
    ("zig/src/cuda/kernels.zig", 252,
     "const wide = streams >= 2 and major == 12 and minor == 0 and sms >= 96;",
     "envelope-threshold",
     "wide GDN tree variant pinned to minor == 0 - GB10 (minor 1) never widens"),
    ("zig/src/cuda/ck.zig", 97,
     "c.clusters = capability_major >= 9;", "capability",
     "Hopper+ cluster launches"),
    ("zig/src/cuda/qmmf.zig", 233,
     ".clusters = capability_major >= 9,", "capability",
     "Hopper+ cluster launches"),
    ("zig/src/cuda/exl3.zig", 164,
     "cuDeviceGetAttribute(&major, .compute_capability_major, dev) == abi.success and major >= 9;",
     "capability", "Hopper+ feature gate"),
    ("zig/src/families/hy4_flash/mla_c1_cuda.zig", 25,
     "cuDeviceGetAttribute(&major, .compute_capability_major, dev) == cuda.abi.success and major >= 9;",
     "capability", "Hopper+ feature gate"),
    ("zig/src/families/hy4_flash/mla_c2_cuda.zig", 35,
     "cuDeviceGetAttribute(&major, .compute_capability_major, dev) == cuda.abi.success and major >= 9;",
     "capability", "Hopper+ feature gate"),
    ("zig/src/families/qwen3_5/cuda_host_embed.zig", 124,
     "const clusters = (try ctx.attribute(.compute_capability_major)) >= 9;",
     "capability", "Hopper+ cluster launches"),
    ("zig/src/families/flashnext/cuda_pdl.zig", 6,
     "return on and capability >= 90;", "capability",
     "programmatic-dependent-launch gate"),
    ("zig/src/families/nemotron/cuda_kernels.zig", 149,
     "k.gb10 = major == 12 and minor == 1;", "capability",
     "gb10 chip path"),
    ("zig/src/families/qwen3_5/cuda_sm70_init.zig", 48,
     "const gb10 = major == 12 and minor == 1;", "capability",
     "gb10 chip path"),
    ("zig/src/families/qwen3_5/cuda_sm70_init.zig", 57,
     "if (major == 12 and minor == 0) e.affine.wide_verify = true;",
     "capability",
     "wide_verify pinned to minor == 0, same shape as the wide tree gate"),
    ("zig/src/families/qwen4/cuda_prompt.zig", 41,
     "const gb10 = try ctx.attribute(.compute_capability_major) == 12 and",
     "capability", "gb10 chip path"),
    ("zig/src/families/nanbeige43/cuda.zig", 65,
     "if (try ctx.attribute(.compute_capability_major) != 12 or",
     "support", "family admits GB10 only"),
    ("zig/src/families/qwen4/cuda_fitq_budget.zig", 191,
     "if (dev.sm_major > 12 or (dev.sm_major == 12 and dev.sm_minor > 1)) return error.FitqShape;",
     "support", "fitq prompt refuses any device past GB10"),
    ("zig/src/families/inkling2/ops.zig", 185,
     "return capability == 120;", "capability",
     "64x16 prompt kernel serves the SM120 it was timed on only"),
    ("zig/src/cuda/tree_attention.zig", 108,
     "const one = g.sms > 0 and n * ng * hk <= slice_items;", "guard",
     "sms==0 division guard before the slice check"),
    ("zig/src/cuda/fitq_rf.zig", 29,
     "if (ntiles == 0 or ntiles > pre_sk_max_tiles or sms == 0) return 1;",
     "guard", "sms==0 division guard"),
    ("zig/src/cuda/fitq_rf.zig", 42,
     "if (ntiles == 0 or ntiles > pre_sk_max_tiles or sms == 0 or kt < 16) return 1;",
     "guard", "sms==0 division guard"),
    ("zig/src/cuda/fitq_plan.zig", 190,
     "if (blocks == 0 or sms == 0 or kt < 8) return 1;",
     "guard", "sms==0 division guard"),
    ("zig/src/cuda/fitq_dense_plan.zig", 103,
     "if (rows < once_rows or blocks == 0 or sms == 0) return false;",
     "guard", "sms==0 division guard"),
    ("zig/src/families/qwen3_5/cuda_prompt_coop.zig", 30,
     "pub const tuned_sms = 170;", "envelope-exact",
     "coop prompt tile constants fitted on the 170-SM card"),
    ("zig/src/families/qwen3_5/cuda_prompt_coop.zig", 87,
     "if (sms != tuned_sms or !fp8 or kv_heads == 0 or q_heads != group * kv_heads) return null;",
     "envelope-exact",
     "coop chunk pick refuses any SM count but 170"),
    ("zig/src/families/qwen3_5/cuda_engine.zig", 311,
     "if (major == 7 and minor == 0)", "capability",
     "Volta gets the sm70 init path"),
    ("zig/src/families/glm/cuda_q4.zig", 37,
     ".gb10 = major == 12 and minor == 1,", "capability",
     "gb10 chip path"),
    ("zig/src/core/weight_only.zig", 157,
     "if (dev.sms == 0 or dev.resident == 0) return false;", "guard",
     "sms==0 division guard"),
    ("zig/src/families/ricursive/cuda_attn.zig", 234,
     "return g.tree.sms > 0 and rows * ng * global_kv_heads <= ta.slice_items;",
     "guard", "sms==0 division guard (tree_attention's choice)"),
    ("zig/src/families/qwen4/cuda_fitq_storage.zig", 143,
     "if (sms == 0) return error.FitqShape;", "guard",
     "sms==0 division guard"),
    ("zig/src/families/qwen4/cuda_prompt.zig", 60,
     "if (active == 0 or sms == 0) return error.Qwen4PromptResources;",
     "guard", "sms==0 division guard"),
    ("zig/src/families/qwen4/cuda_fitq_budget.zig", 192,
     "if (dev.sms == 0) return error.FitqShape;", "guard",
     "sms==0 division guard"),
    ("zig/src/cuda_dense/kernels.zig", 265,
     "multiprocessor_count => 48", "test-double",
     "fake-driver attribute table; inert"),
    ("zig/src/cuda_dense/kernels.zig", 345,
     "multiprocessor_count => 48", "test-double",
     "fake-driver attribute table; inert"),
    ("zig/src/cuda/nvfp4.zig", 137,
     "if (p.capability != 120 or p.sms != 82) return false;",
     "envelope-exact",
     "useSmallm: the measured 16-row FP8 tile refuses any card but SM120/82-SM"),
    ("zig/src/cuda/qmmf.zig", 271,
     "if (sm_count >= 96 and l.half_below != 0) l.quarter_below = quarter_below_default;",
     "envelope-threshold",
     ">=96 SMs engage the 16-col quarter tile; smaller cards never quarter"),
    ("zig/src/cuda/qmmf.zig", 272,
     "if (capability_major >= 8) {", "capability",
     "Ampere+ kernels (narrow8, narrow48, prompt_k64) load only on SM80+"),
    ("zig/src/cuda/qmmf_sk1.zig", 31,
     "if (capability != 120 and capability != 121) return error.QwenNvfp4Sk1NeedsSm12x;",
     "support", "Qwen NVFP4 sk1 schedule admits SM120/GB10 only, behind env"),
    ("zig/src/cuda/nvfp4_prefill.zig", 28,
     "if (!enabled or moe or prompt.capability != 121) return null;",
     "support", "nvfp4 prefill kernel set is GB10-only and opt-in"),
    ("zig/src/native/cuda.zig", 259,
     "if (o.slide and capability != 121) {",
     "support", "--slide refuses anything but GB10 (sm_121)"),
    ("zig/src/families/qwen3_5/cuda_pdl.zig", 10,
     "supported.store(major >= 9, .release);", "capability",
     "PDL requires Hopper+"),
    ("zig/src/families/qwen3_5/cuda_pdl.zig", 11,
     "by_default.store(major == 12, .release);", "capability",
     "PDL defaults on at SM120 only"),
    ("zig/src/families/glm/cuda_pdl.zig", 9,
     "supported.store(major >= 9, .release);", "capability",
     "PDL requires Hopper+"),
    ("zig/src/families/glm/cuda_q4.zig", 38,
     ".clusters = major >= 9,", "capability",
     "Hopper+ cluster launches"),
    ("zig/src/families/qwen4/cuda_fitq_budget.zig", 190,
     "if (dev.sm_major < 8) return error.FitqPromptNeedsSm80;",
     "support", "fitq prompt refuses pre-SM80 silicon"),
    ("zig/src/core/weight_only.zig", 174,
     "if (dev.sms != 0 and dev.resident != 0) {", "guard",
     "sms==0 division guard"),
    ("zig/src/cuda_dense/kernels.zig", 263,
     ".compute_capability_major => 12,", "test-double",
     "fake-driver attribute table; inert"),
    ("zig/src/cuda_dense/kernels.zig", 264,
     ".compute_capability_minor => 0,", "test-double",
     "fake-driver attribute table; inert"),
    ("zig/src/cuda_dense/kernels.zig", 343,
     ".compute_capability_major => 12,", "test-double",
     "fake-driver attribute table; inert"),
    ("zig/src/cuda_dense/kernels.zig", 344,
     ".compute_capability_minor => 1,", "test-double",
     "fake-driver attribute table; inert"),
    ("zig/src/families/ling/fake_driver.zig", 190,
     ".multiprocessor_count => 48,", "test-double",
     "fake-driver attribute table; inert"),
    ("zig/src/families/ling/fake_driver.zig", 194,
     ".compute_capability_major => 12,", "test-double",
     "fake-driver attribute table; inert"),
    ("zig/src/families/ling/fake_driver.zig", 195,
     ".compute_capability_minor => 1,", "test-double",
     "fake-driver attribute table; inert"),
    ("zig/src/families/nanbeige43/cuda.zig", 66,
     "try ctx.attribute(.compute_capability_minor) != 1)",
     "support", "family admits GB10 only"),
    ("zig/src/families/qwen4/cuda_prompt.zig", 42,
     "try ctx.attribute(.compute_capability_minor) == 1;",
     "capability", "gb10 chip path"),
]

# ---------------------------------------------------------------------------
# Pinned fixed-geometry launch sites: every scanned `.grid` literal that is
# not workload- or SM-derived, with the verdict each site earned on read.
# (path, line, needle-on-line, verdict)
# ---------------------------------------------------------------------------
FIXED = [
    ("zig/src/cuda/fitq.zig", 503, ".x = 512", "shape-const",
     "qplane decode-check diagnostic; 512-tile kernel contract"),
    ("zig/src/cuda/fitq_moe_mix.zig", 72, ".x = 1", "single-cta",
     "mixPlan single-block plan kernel"),
    ("zig/src/cuda/fitq_moe_mix.zig", 115, ".x = 18", "shape-const",
     "pre_tables: 18 codebook tables is the kernel contract"),
    ("zig/src/cuda/fitq_moe_mix.zig", 299, ".x = 1", "single-cta",
     "plan kernel"),
    ("zig/src/cuda/fitq_moe_mix.zig", 301, ".x = 18", "shape-const",
     "pre_tables: 18 codebook tables"),
    ("zig/src/cuda/fitq_moe.zig", 330, ".x = 1", "single-cta",
     "plan kernel"),
    ("zig/src/cuda/fitq_moe.zig", 339, ".x = 18", "shape-const",
     "pre_table_uni: 18 codebook tables"),
    ("zig/src/cuda/fitq_moe.zig", 364, ".x = 1", "single-cta",
     "plan kernel"),
    ("zig/src/cuda/fitq_moe_u1.zig", 147, ".x = 128", "shape-const",
     "u1_2phase_128: the kernel name is the contract"),
    ("zig/src/cuda/exl3_group.zig", 123, "@intCast(end)", "param",
     "grid from the caller's `end`"),
    ("zig/src/core/exl3_quant/cuda_dispatch.zig", 101, ".x = 256",
     "shape-const", "build_lut: 256-entry codebook LUT"),
    ("zig/src/families/inkling2/modelopt.zig", 179, ".x = 1", "single-cta",
     "plan kernel"),
    ("zig/src/families/lfm2/kernels.zig", 108, "@intCast(x)", "param",
     "x/y arrive as parameters"),
    ("zig/src/families/muse_glimmer/cuda_df2_kernels.zig", 265, ".x = 1",
     "single-cta", "walk kernel"),
    ("zig/src/families/muse_glimmer/cuda_df2_kernels.zig", 285, ".x = 1",
     "single-cta", "walk kernel"),
    ("zig/src/families/muse_glimmer/cuda_tree.zig", 217, ".x = 1",
     "single-cta", "tree kernel"),
    ("zig/src/families/nemochonk/cuda/tp.zig", 269, ".x = 1", "single-cta",
     "tp put-message writer"),
    ("zig/src/families/drama3/cuda/speed_probe.zig", 38, ".x = 256",
     "test", "speed-probe bench harness"),
    ("zig/src/families/minimax_m3/cuda_follow.zig", 76, ".x = 1",
     "single-cta", "tp put-message writer"),
    ("zig/src/families/flashnext/cuda_moe.zig", 395, ".x = 1",
     "single-cta", "moe plan kernel"),
    ("zig/src/families/flashnext/cuda_prompt_step.zig", 284, ".x = 1",
     "single-cta", "prompt plan kernel"),
    ("zig/src/families/flashnext/cuda_mtp_roll.zig", 139,
     "@intCast((c + 255) / 256)", "param", "c arrives as a parameter"),
    ("zig/src/families/flashnext/cuda_batch_ops.zig", 35,
     "@intCast(cdiv(c, 256))", "param", "c arrives as a parameter"),
    ("zig/src/families/hy4_flash/ihc_fused_cuda.zig", 213, ".x = nu }",
     "shape-const", "nu = 48 model units (hidden 3072 const table)"),
    ("zig/src/families/hy4_flash/route_cuda.zig", 52, ".x = 1",
     "single-cta", "route m4 plan1 kernel"),
    ("zig/src/families/muse_spark/dflash2_load.zig", 111, ".x = 256",
     "shape-const", "rope cos/sin table builder"),
    ("zig/src/families/muse_spark/forward.zig", 228, ".x = 256",
     "shape-const", "muse_rope_tables builder"),
    ("zig/src/families/muse_spark/ops.zig", 115, ".x = u(b0)", "param",
     "b0 accumulates (l.n/128)*sk over the loop"),
    ("zig/src/families/qwen4/cuda_hc.zig", 77, "configuration", "param",
     "configuration.grid is reassigned per op branch from rows/d/streams"),
    ("zig/src/families/qwen4/cuda_hc_opt.zig", 146, ".x = 1",
     "single-cta", "hc plan kernel"),
    ("zig/src/families/qwen4/cuda_utq_ops.zig", 27, ".x = 1",
     "single-cta", "build_expert_tiles plan kernel"),
    ("zig/src/families/qwen4/cuda_dflash2_kernels.zig", 84, ".x = x, .y = y",
     "param", "x/y arrive as parameters"),
    ("zig/src/families/ernie5_5/l2pf.zig", 130, ".x = ctas",
     "shape-const", "ctas = 2: prefetch pacer contract"),
    ("zig/src/families/ernie5_5/cuda_head.zig", 95, ".x = 1", "single-cta",
     "head plan kernel"),
    ("zig/src/families/ernie5_5/cuda_head.zig", 120, ".x = 1", "single-cta",
     "head plan kernel"),
    ("zig/src/families/ernie5_5/cuda_head.zig", 134, ".x = 1", "single-cta",
     "head plan kernel"),
    ("zig/src/families/glm/cuda_loop_kernels.zig", 52,
     ".x = g.x, .y = g.y, .z = g.z", "param",
     "attendGrid(): heads/rows/splits shape grid"),
    ("zig/src/families/nemotron_decision/kernels.zig", 180, "@intCast(x)",
     "param", "x/y arrive as parameters"),
    ("zig/src/families/ling/graph.zig", 166, ".x = 1", "single-cta",
     "add_i32 scalar kernel"),
    ("zig/src/families/ling/engine.zig", 395, ".x = 1", "single-cta",
     "scalar kernel"),
    ("zig/src/families/deepseek_v41/kernels_release_ex.zig", 201, ".x = 1",
     "single-cta", "group plan kernel"),
    ("zig/src/cuda_dense/dflash2_ops.zig", 244, ".x = x, .y = y", "param",
     "x/y arrive as parameters"),
    ("zig/src/cuda_dense/kernels.zig", 94, "g", "param",
     "go(): grid arrives as [3]usize from the caller"),
    ("zig/src/cuda/triton.zig", 84, "self.config(grid)", "param",
     "triton kernel launchOn: grid is a Dim3 parameter"),
    ("zig/src/families/glm/cuda_pdl.zig", 35, "config(cfg, on())", "param",
     "PDL wrapper: cfg arrives as a Config parameter"),
]

TEST_FILE = re.compile(r"(_test\.zig$|_tests\.zig$|^zig/tests/|runtime_tests\.zig$|test_driver|_testdouble)")


# ---------------------------------------------------------------------------
# Mechanical scan: enumerate every launch.launch( site in zig/src, extract
# the grid expression (inline literal, named Config var, or helper call),
# and classify it by expanding same-file variable definitions.
# ---------------------------------------------------------------------------
SM_PAT = re.compile(
    r"\b(sms|multiprocessor|multiprocessor_count|occupancy|smCount|numSms|"
    r"maxActiveBlocks|blocksPerSm|block_count|scoreSplit|selectDecodeWarps|"
    r"resident_w1|resident_w4|cus)\b")
CAP_PAT = re.compile(
    r"\b(capability|capability_major|capability_minor|gb10|isGb10|smVersion|"
    r"sm_major|sm_minor|ccMajor)\b")
NUM = re.compile(r"^\d+$")
KEYWORDS = {
    "intCast", "intFromEnum", "intFromFloat", "intFromBool", "as", "min",
    "max", "div", "ceil", "cdiv", "divExact", "divFloor", "divCeil", "true",
    "false", "u", "u1", "u8", "u16", "u32", "u64", "usize", "i32", "i64",
    "c_int", "f32", "f64", "if", "else", "switch", "fn", "self", "launch",
    "cuda", "config", "std", "math", "unreachable", "catch", "try",
}


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().splitlines()
    except OSError:
        return []


def _var_defs(lines, name):
    """All expressions `name` is bound to in `lines` (const/var/assign/+=)."""
    out = []
    pat = re.compile(
        r"\s*(?:const|var)\s+" + re.escape(name) + r"\s*(?::[^=]+)?=\s*(.+?);?\s*$")
    pat2 = re.compile(r"\s*" + re.escape(name) + r"\s*=\s*(.+?);?\s*$")
    pat3 = re.compile(r"\s*" + re.escape(name) + r"\s*\+=\s*(.+?);?\s*$")
    for l in lines:
        m = pat.match(l) or pat2.match(l)
        if m:
            out.append(m.group(1))
        elif pat3.match(l):
            out.append("(accumulator)")
    return out


def _strip(txt):
    txt = re.sub(r"\.\s*(x|y|z)\s*=", " ", txt)  # .x= field names
    txt = re.sub(r"@\w+", " ", txt)               # builtins
    return txt


def _classify(expr, lines, depth=0):
    """Classify a grid/block expression: runtime-sm | capability | fixed | workload."""
    expr = expr.strip().rstrip(",")
    txt = _strip(expr)
    if SM_PAT.search(txt):
        return "runtime-sm"
    if CAP_PAT.search(txt):
        return "capability"
    ids = [i for i in re.findall(r"\b([a-zA-Z_]\w*)\b", txt)
           if i not in KEYWORDS and not NUM.match(i)]
    if not ids:
        return "fixed"
    if depth >= 4:
        return "workload"
    saw, unres = set(), 0
    for ident in set(ids):
        defs = _var_defs(lines, ident)
        if not defs:
            unres += 1
            continue
        for d in defs:
            if d == "(accumulator)":
                saw.add("workload")
            else:
                saw.add(_classify(d, lines, depth + 1))
    if "runtime-sm" in saw:
        return "runtime-sm"
    if "capability" in saw:
        return "capability"
    if "workload" in saw:
        return "workload"
    if unres:
        return "workload"
    return "fixed"


def _grid_exprs(lines, i):
    """Grid expressions for the launch.launch( at lines[i] (0-based)."""
    ctx = "\n".join(lines[i:i + 12])
    m = re.search(r"\.grid\s*=\s*(\.\{[^}]*\}|[A-Za-z_]\w*(?:\.\w+)*)", ctx)
    if m:
        return [m.group(1)]
    # config arrives as a variable or helper call
    arg = re.search(r"launch\.launch\([^,]+,\s*([A-Za-z_][\w.]*(?:\([^)]*\))?)",
                    lines[i])
    v = arg.group(1) if arg else None
    if not v:
        return []
    out = []
    if re.match(r"^\w+$", v):
        # `const cfg: cuda.Config = .{\n  .grid = ...` may span lines
        for j, l in enumerate(lines):
            if re.match(r"\s*(?:const|var)\s+" + v + r"\b", l):
                blk = "\n".join(lines[j:j + 8])
                g = re.search(
                    r"\.grid\s*=\s*(\.\{[^}]*\}|[A-Za-z_]\w*(?:\.\w+)*)", blk)
                if g:
                    out.append(g.group(1))
    elif "(" in v:
        fname = v.split("(")[0].split(".")[-1]
        for j, l in enumerate(lines):
            if re.match(r"\s*(pub\s+)?fn\s+" + fname + r"\b", l):
                blk = "\n".join(lines[j:j + 40])
                g = re.search(
                    r"\.grid\s*=\s*(\.\{[^}]*\}|[A-Za-z_]\w*(?:\.\w+)*)", blk)
                if g:
                    out.append(g.group(1))
    return out


def scan(root):
    """Return (sites, unresolved): sites is [(path, line, grid_expr, cls)]."""
    sites, unresolved = [], []
    for dp, _dirs, fns in os.walk(os.path.join(root, "zig", "src")):
        for fn in fns:
            if not fn.endswith(".zig"):
                continue
            path = os.path.join(dp, fn)
            lines = _read(path)
            for i, line in enumerate(lines):
                if "launch.launch(" not in line:
                    continue
                if os.path.relpath(path, root).startswith("zig/src/cluster/"):
                    continue  # cluster.launch is a job launcher, not CUDA
                exprs = _grid_exprs(lines, i)
                if not exprs:
                    unresolved.append((path, i + 1, line.strip()[:100]))
                    continue
                for e in exprs:
                    sites.append((path, i + 1, e, _classify(e, lines)))
    return sites, unresolved


GATE_OP = r"(?:==|!=|>=|<=|>|<)"
# Named device-property spellings: safe in any file (a `.`/`sms`/`capability`
# word boundary keeps out `min_sm`, `macos_major` and friends).
GATE_NAMED = re.compile(
    rf"\b(?:sms|sm_count|physical_sms|smCount|num_sms)\s*{GATE_OP}\s*\d+|"
    rf"\b\d+\s*(?:==|!=|>=|<=)\s*sms\b|"
    rf"\bcapability(?:_major|_minor)?\s*{GATE_OP}\s*\d+|"
    rf"\bcompute_capability_(?:major|minor)\b[^;]*?{GATE_OP}\s*\d+|"
    rf"\bmultiprocessor_count\s*(?:=>|{GATE_OP})\s*\d+|"
    rf"\bsm_major\s*{GATE_OP}\s*\d+|"
    rf"\bsm_minor\s*{GATE_OP}\s*\d+|"
    r"\btuned_sms\b")
# Bare `major`/`minor` comparisons mean compute capability only in CUDA files
# (osVersion().major, macos_major and format majors stay out).
GATE_MAJOR_MINOR = re.compile(
    rf"\b(?:major|minor)\s*{GATE_OP}\s*\d+")
CUDA_FILE = re.compile(r"(/cuda[^/]*/|/cuda_dense/|cuda[^/]*\.zig$)")


def gate_hits(root):
    """Lines in non-test zig/src files where sms/capability values gate."""
    hits = []
    for dp, _dirs, fns in os.walk(os.path.join(root, "zig", "src")):
        for fn in fns:
            if not fn.endswith(".zig"):
                continue
            path = os.path.join(dp, fn)
            rel = os.path.relpath(path, root)
            if TEST_FILE.search(rel):
                continue
            rel_dir = os.path.relpath(dp, root)
            if rel_dir.startswith("zig/src/vulkan") or rel_dir.startswith(
                    "zig/src/core/contract"):
                continue
            cuda_file = bool(CUDA_FILE.search("/" + rel))
            for i, line in enumerate(_read(path)):
                ls = line.lstrip()
                if ls.startswith("//") or "std.testing" in line or ls.startswith('test "'):
                    continue
                if GATE_NAMED.search(line) or (
                        cuda_file and GATE_MAJOR_MINOR.search(line)):
                    hits.append((path, i + 1, ls))
    return hits


def check(root):
    errors = []
    pinned_gates = {(p, l) for p, l, _n, _k, _note in GATES}
    pinned_fixed = {(p, l) for p, l, _n, _v, _note in FIXED}

    # 1. pins resolve
    for p, l, needle, kind, note in GATES:
        lines = _read(os.path.join(root, p))
        if not (1 <= l <= len(lines)):
            errors.append(f"stale pin {p}:{l} (file has {len(lines)} lines)")
        elif needle not in lines[l - 1]:
            errors.append(f"stale pin {p}:{l} wants '{needle}' got "
                          f"'{lines[l - 1].strip()[:80]}'")
    for p, l, needle, verdict, note in FIXED:
        lines = _read(os.path.join(root, p))
        if not (1 <= l <= len(lines)):
            errors.append(f"stale pin {p}:{l} (file has {len(lines)} lines)")
        elif needle not in "\n".join(lines[l - 1:l + 8]):
            errors.append(f"stale pin {p}:{l} wants '{needle}' within 8 "
                          "lines of the launch site")

    # 2. scanned fixed-geometry sites must be pinned
    sites, unresolved = scan(root)
    seen = {(os.path.relpath(p, root), l) for p, l, _e, _c in sites}
    for p, l, e, cls in sites:
        rel = os.path.relpath(p, root)
        if cls == "fixed" and not TEST_FILE.search(rel):
            if (rel, l) not in pinned_fixed:
                errors.append(f"unpinned fixed site {rel}:{l} '{e[:60]}'")
    for p, l in pinned_fixed:
        if p.endswith("_test.zig") or TEST_FILE.search(p):
            continue
        if (p, l) not in seen and os.path.exists(os.path.join(root, p)):
            errors.append(f"pinned fixed site {p}:{l} no longer scans "
                          "(line moved or launch gone)")

    # 3. gate-like lines must be pinned
    for p, l, text in gate_hits(root):
        rel = os.path.relpath(p, root)
        if (rel, l) not in pinned_gates:
            errors.append(f"unpinned gate {rel}:{l} '{text[:80]}'")

    # 4. unresolved configs named
    for p, l, text in unresolved:
        errors.append(f"unresolved launch config "
                      f"{os.path.relpath(p, root)}:{l} '{text[:80]}'")
    return sites, errors


def main():
    global REPO_ROOT
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args:
        REPO_ROOT = args[0]
    root = REPO_ROOT
    sites, errors = check(root)

    from collections import Counter
    cls_count = Counter(c for _p, _l, _e, c in sites)
    matrix = {
        "sites": len(sites),
        "classes": dict(sorted(cls_count.items())),
        "gates": {
            k: sum(1 for g in GATES if g[3] == k)
            for k in sorted({g[3] for g in GATES})
        },
        "fixed_pinned": len(FIXED),
    }
    if "--json" in sys.argv:
        print(json.dumps({"census": matrix, "errors": errors}, indent=2))
    else:
        print("launch-geometry census (issue #4951)")
        for k, v in matrix["classes"].items():
            print(f"  {k:<12} {v}")
        print(f"  total sites   {matrix['sites']}")
        print("decision gates:")
        for k, v in matrix["gates"].items():
            print(f"  {k:<22} {v}")
        if errors:
            print("FAIL:")
            for e in errors:
                print("  " + e)
    if "--check" in sys.argv:
        sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
