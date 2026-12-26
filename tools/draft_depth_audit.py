#!/usr/bin/env python3
"""Draft/verify depth-selection census (issue #3621).

Every family's drafter should choose its draft and verify length each round
from measured acceptance and timing via the shared lane rules - not a fixed
setting. This tool encodes the verified census of WHERE each family's draft
length comes from, with `file:line` pins that prove every verdict.

How selection works upstream of this audit: the core round loop computes
`DraftRequest.depth` per stream per round through `lanes.depth.Rule`
(zig/src/core/lanes/depth.zig). `Rule.headDepth`/`Rule.depth` pick the ask:
  - `k.lane_depth > 0` pins a constant (no family sets it - CLI only);
  - `granted_depth`/`node_probabilities`/`confidence_floor` price the ask
    from the drafter's own measured per-node chances;
  - else `Rule.depth` prices it over `family_costs` (each Model's timed
    `window_costs`) and the stream's measured acceptance rates - and when
    `family_costs` is empty, falls back to a fixed {1,2,3,most} bucket keyed
    only on first-token acceptance. Verify length follows the granted depth
    (held drafts are the verify rows), so one selection covers both.

Verdicts:
  priced      - timed-at-load cost tables feed the rule: the per-round depth
                is priced from measured window/lane/shared forward ms and
                measured acceptance (#3621's target shape).
  chances     - the drafter reports its own measured per-draft chances
                (Facts.chances / confidence_floor / tree_nodes); the rule
                picks depth from those chances (granted_depth / floors).
  modeled     - the rule prices on a committed const or comptime-modeled
                cost table, not on timings measured at load on this machine.
  acceptance  - no cost tables reach the rule: depth falls back to the fixed
                {1,2,3,most} bucket on measured acceptance alone (acceptance
                measured, timing not).
  fixed       - the family pins the draft length regardless of the ask
                (e.g. refuses any depth other than a constant).
  none        - no live drafting machinery on this path.

Each cell's `pins` are (file, line, needle) triples: the needle must appear
on that line. `--check` fails on a stale pin, on an unclassified
depth-selection file, and on a no-drafter family that gained selection code.

Usage:
  python3 tools/draft_depth_audit.py [REPO_ROOT] [--check] [--json]
"""

import json
import os
import re
import sys

REPO_ROOT = "."
FAMILIES = "zig/src/families"
SKIP = re.compile(r"(^|/)(test_|tests/|fixtures/|oracle/|.*_test\.zig$|.*_fixture.*\.zig$|fake_driver\.zig$)")

# Files participate in depth selection when they consume the rule's ask or
# produce a drafter Facts the rule reads.
CONSUMES_ASK = re.compile(
    r"@min\([^)]*\.depth|\.depth = r\.depth|\.depth = req\.depth"
    r"|depth = @min\(item\.depth|\b(?:req|r)\.depth\b")
PRODUCES_FACTS = re.compile(r"\.step_ms =")
OWN_RULE = re.compile(r"lanes\.depth\.Rule")
# A no-drafter family gained selection code: it produces drafter facts, keeps
# measured step times, or starts consuming the measured ask.
NEW_DRAFTER = re.compile(
    r"dr\.Facts|\.step_ms =|@min\([^)]*\b(?:req|r)\.depth\b|lanes\.proposer\.Proposer")

# Verified cells: (family, path) -> verdict + line-anchored evidence pins.
CENSUS = {
    ("deepseek_v41", "lanes"): dict(v="chances", pins=[
        ("zig/src/families/deepseek_v41/draft/lanes.zig", 154, "window_costs = window"),
        ("zig/src/families/deepseek_v41/draft/lanes.zig", 508, "asks_now = r.depth > 0"),
    ], note="Model sets draft_probabilities + window/shared cost tables: shared rounds allocated over measured chain chances; lone rounds draft the full block (node_probabilities branch returns most)"),
    ("dots_mocr", "hip"): dict(v="acceptance", pins=[
        ("zig/src/families/dots_mocr/hip_backend.zig", 265, "r.depth > 0"),
    ], note="consumes req.depth; facts wire no cost tables -> want-bucket on measured acceptance"),
    ("flashnext", "lanes"): dict(v="priced", pins=[
        ("zig/src/families/flashnext/backend.zig", 464, "s.held_n = r.depth"),
        ("zig/src/families/flashnext/batch_costs.zig", 144, "shared_costs = if (c)"),
    ], note="consumes r.depth; timed window(shared)/shared tables priced when calibration ran"),
    ("flashnext", "hip"): dict(v="acceptance", pins=[
        ("zig/src/families/flashnext/hip/draft_batch.zig", 64, "@min(r.depth, lanes_mod.max_depth)"),
        ("zig/src/families/flashnext/hip/facts.zig", 37, "shared_heads = false"),
    ], note="consumes r.depth; hip Model wires no cost tables (shared_heads off: no shared price table) -> want-bucket"),
    ("glm", "cuda lanes"): dict(v="modeled", pins=[
        ("zig/src/families/glm/cuda_lanes.zig", 564, "r.depth > 0"),
        ("zig/src/families/glm/cuda_mtp_lanes.zig", 30, "@min(r.depth, engine.max_drafts)"),
        ("zig/src/families/glm/cuda_copy_policy.zig", 25, "window_costs = costTable"),
    ], note="consumes r.depth; priced on a committed costTable const, not load-timed"),
    ("glm", "host lanes"): dict(v="priced", pins=[
        ("zig/src/families/glm/backend.zig", 77, "window_costs = if (b.costs)"),
        ("zig/src/families/glm/backend.zig", 488, ".depth = r.depth"),
    ], note="consumes r.depth; timed costs when calibration ran, committed one-Mac table fallback"),
    ("glm", "metal dflash"): dict(v="family-rule", pins=[
        ("zig/src/families/glm/metal_dflash_head_depth.zig", 135, "var main_rule: lanes.depth.Rule"),
        ("zig/src/families/glm/metal_dflash_rounds.zig", 242, "h.depth(&x.head, req.depth"),
    ], note="family-instantiated lanes.depth.Rule pricing its own head within the ask: measured, but not the shared rule's round"),
    ("glm_dsa", "metal"): dict(v="priced", pins=[
        ("zig/src/families/glm_dsa/backend.zig", 58, "window_costs = if (b.timed)"),
        ("zig/src/families/glm_dsa/backend.zig", 220, "@min(r.depth, eng.max_depth)"),
    ], note="consumes r.depth capped by max_depth; timed window_costs"),
    ("glm_loop", "metal"): dict(v="modeled", pins=[
        ("zig/src/families/glm_loop/backend.zig", 502, "@min(req.depth, max_mtp_drafts)"),
        ("zig/src/families/glm_loop/mtp.zig", 11, "pub const window_costs"),
    ], note="consumes req.depth capped at const max_mtp_drafts=5; priced on a committed const table"),
    ("hy4_flash", "metal"): dict(v="priced", pins=[
        ("zig/src/families/hy4_flash/serve_metal.zig", 391, "window_costs = &self.costs"),
        ("zig/src/families/hy4_flash/serve_metal.zig", 550, "runDraft(c, anchor_row, bonus, r.depth)"),
    ]),
    ("minimax_m3", "cuda"): dict(v="modeled", pins=[
        ("zig/src/families/minimax_m3/cuda_lanes.zig", 19, "gb10_window_costs = costTable"),
        ("zig/src/families/minimax_m3/cuda_lanes.zig", 102, "&gb10_window_costs"),
        ("zig/src/families/minimax_m3/dflash2.zig", 299, ".depth = d.config.block - 1"),
        ("zig/src/families/minimax_m3/dspark.zig", 292, ".depth = d.config.block"),
    ], note="consumes req.depth via cuda_lanes priced on a committed gb10 const table; dspark/dflash2 drafter Facts carry no prior/costs"),
    ("muse_spark", "cuda"): dict(v="priced", pins=[
        ("zig/src/families/muse_spark/native.zig", 89, "window_costs = l.costs"),
        ("zig/src/families/muse_spark/rounds.zig", 66, "@min(r.depth"),
    ], note="consumes r.depth; timed costs"),
    ("muse_glimmer", "cuda"): dict(v="modeled", pins=[
        ("zig/src/families/muse_glimmer/cuda_backend.zig", 528, "@min(@as(usize, req.depth), max_d)"),
        ("zig/src/families/muse_glimmer/cuda_tree.zig", 239, "pub const df_window_costs"),
    ], note="consumes req.depth; priced on a committed const table"),
    ("muse_glimmer", "metal tree"): dict(v="acceptance", pins=[
        ("zig/src/families/muse_glimmer/backend_tree.zig", 329, "@min(req.depth, b1)"),
    ], note="consumes req.depth; metal facts wire no cost tables -> want-bucket"),
    ("nemotron", "cuda"): dict(v="priced", pins=[
        ("zig/src/families/nemotron/backend.zig", 171, "window_costs = self.costs"),
        ("zig/src/families/nemotron/backend.zig", 448, ".depth = r.depth"),
        ("zig/src/families/nemotron/cuda_lanes.zig", 175, "window_costs = self.costs"),
    ], note="consumes r.depth; timed costs (backend + cuda_lanes)"),
    ("nemotron", "hip"): dict(v="acceptance", pins=[
        ("zig/src/families/nemotron/hip/lanes.zig", 460, "held[0..@min(r.depth"),
    ], note="consumes r.depth; hip Model wires no cost tables -> want-bucket"),
    ("nemotron", "cuda LiLiCorr"): dict(v="modeled", pins=[
        ("zig/src/families/nemotron/cuda_lilicorr.zig", 341, "verify_window_costs = blk"),
        ("zig/src/families/nemotron/cuda_lilicorr.zig", 358, "window_costs = &verify_window_costs"),
    ], note="priced on a comptime ramp anchored at one measured ~14ms/1-row datum, not a timed table"),
    ("nemotron_parse", "cuda"): dict(v="fixed", pins=[
        ("zig/src/families/nemotron_parse/backend.zig", 213, "r.depth > 1"),
    ], note="aux head predicts exactly one token; refuses any ask above 1"),
    ("nemochonk", "lanes"): dict(v="modeled", pins=[
        ("zig/src/families/nemochonk/backend.zig", 294, "window_costs = if (is_flash_exl3)"),
        ("zig/src/families/nemochonk/cuda/backend.zig", 538, "@min(r.depth, 8)"),
    ], note="consumes r.depth capped at 8; priced on committed mtp/flash/exl3 const tables"),
    ("nemochonk", "dflash2"): dict(v="chances", pins=[
        ("zig/src/families/nemochonk/cuda/dflash2.zig", 164, "chances = true"),
        ("zig/src/families/nemochonk/dflash2.zig", 181, "chances = true"),
    ], note="drafter reports prior + per-node chances with tree_nodes; granted-depth/chances selection"),
    ("qwen3_5", "cuda"): dict(v="chances", pins=[
        ("zig/src/families/qwen3_5/cuda_draft.zig", 419, "window_costs = d.costs"),
    ], note="drafter Facts carry prior + timed window/lane costs + trees with chances"),
    ("qwen3_5", "cuda mtp"): dict(v="priced", pins=[
        ("zig/src/families/qwen3_5/cuda_mtp_contract.zig", 19, "window_costs = d.costs"),
    ], note="prior + timed tables; the drafter's depth cap is a literal 3 (cuda_drafter_open.zig:379)"),
    ("qwen3_5", "hip"): dict(v="acceptance", pins=[
        ("zig/src/families/qwen3_5/backend/hip/engine/hip_lanes.zig", 482, ".depth = r.depth"),
    ], note="consumes r.depth; hip engine facts wire no cost tables -> want-bucket"),
    ("ricursive", "cuda"): dict(v="priced", pins=[
        ("zig/src/families/ricursive/cuda_dflash2.zig", 326, "window_costs = costs"),
    ], note="timed window/lane/shared tables"),
    ("ricursive", "tp2"): dict(v="priced", pins=[
        ("zig/src/families/ricursive/tp2_draft.zig", 414, "window_costs = d.costs"),
    ], note="committed prior + timed tables"),
    ("ricursive", "host"): dict(v="acceptance", pins=[
        ("zig/src/families/ricursive/dflash2.zig", 190, ".depth = d.config.block - 1"),
    ], note="host reference drafter: no prior or cost tables -> want-bucket"),
    ("inkling2", "cuda dflash2"): dict(v="priced", pins=[
        ("zig/src/families/inkling2/cuda_dflash2.zig", 345, "window_costs = d.lone"),
    ], note="committed prior + timed lone/shared/hold tables"),
    ("inkling2", "cuda dspark"): dict(v="acceptance", pins=[
        ("zig/src/families/inkling2/cuda_dspark.zig", 135, "prior = &prior"),
    ], note="committed 3-deep prior but no cost tables and step_ms 0 -> want-bucket"),
    ("inkling2", "dspark lanes"): dict(v="chances", pins=[
        ("zig/src/families/inkling2/dspark_lanes.zig", 278, "chances = chancesFn"),
    ], note="chanced vtable variant reports measured chances"),
    ("inkling2", "metal"): dict(v="chances", pins=[
        ("zig/src/families/inkling2/metal/dflash2.zig", 235, "chances = true"),
        ("zig/src/families/inkling2/metal/dspark.zig", 220, "chances = true"),
        ("zig/src/families/inkling2/metal/small_dspark.zig", 198, "chances = true"),
    ], note="dspark/dflash2/small_dspark report measured chances + committed priors"),
    ("inkling2", "metal exl3"): dict(v="chances", pins=[
        ("zig/src/families/inkling2/metal_exl3/dflash2.zig", 269, "confidence_floor = d.floor"),
        ("zig/src/families/inkling2/metal_exl3/dspark.zig", 231, "chances = d.floor != null"),
    ], note="chances + confidence_floor (+tree_nodes): per-node measured selection"),
    ("gemma4", "cuda"): dict(v="priced", pins=[
        ("zig/src/families/gemma4/cuda_dflash.zig", 285, "window_costs = &x.costs"),
        ("zig/src/families/gemma4/cuda_assistant.zig", 167, "window_costs = &x.costs"),
    ], note="committed prior + timed tables on both dflash and assistant drafters"),
    ("gemma4", "host"): dict(v="acceptance", pins=[
        ("zig/src/families/gemma4/dflash.zig", 179, "prior = &prior"),
        ("zig/src/families/gemma4/assistant.zig", 195, ".depth = depth"),
    ], note="host drafters carry prior-or-nothing but no cost tables -> want-bucket"),
    ("ernie5_5", "drafter"): dict(v="chances", pins=[
        ("zig/src/families/ernie5_5/drafter.zig", 102, "chances = out.chances"),
    ], note="DSpark reports measured chances when confidence rows are loaded"),
    ("kolibri1", "cuda"): dict(v="priced", pins=[
        ("zig/src/families/kolibri1/drafter.zig", 339, "window_costs = costs"),
    ], note="timed window/lane/hold tables; depth cap from serving config"),
    ("flint", "metal"): dict(v="priced", pins=[
        ("zig/src/families/flint/backend.zig", 101, "window_costs = if (self.timed)"),
        ("zig/src/families/flint/draft.zig", 104, ".depth = 7"),
    ], note="drafter caps at 7; the target Model's timed tables price the ask"),
    ("dflash", "host"): dict(v="acceptance", pins=[
        ("zig/src/families/dflash/drafter.zig", 104, ".depth = d.depth"),
    ], note="the DFlash2 drafter family itself: timed step_ms but no cost tables -> want-bucket"),
    ("qwen4", "cuda"): dict(v="acceptance", pins=[
        ("zig/src/families/qwen4/mtp_drafter.zig", 189, ".depth = d.depth"),
        ("zig/src/families/qwen4/dspark16.zig", 119, ".depth = depth"),
    ], note="mtp/dspark16 Facts carry no prior or cost tables -> want-bucket; lone DFlash2 can take env-fed measured prices via TF_QWEN4_DFLASH_PRICES_MS (dflash2_prices.zig)"),
    ("step5", "metal"): dict(v="acceptance", pins=[
        ("zig/src/families/step5/backend.zig", 429, "@min(r.depth, max_drafts)"),
        ("zig/src/families/step5/backend.zig", 18, "max_drafts = 3"),
    ], note="consumes r.depth capped at const max_drafts=3; Model facts wire no cost tables -> want-bucket"),
    ("mistral_contrastive", "lane"): dict(v="none", pins=[
        ("zig/src/families/mistral_contrastive/lane.zig", 91, "error.PromptOnly"),
    ], note="prompt-only lane; draft refuses unconditionally"),
    ("ling", "lanes"): dict(v="none", pins=[
        ("zig/src/families/ling/lanes.zig", 265, "error.NoDraftHead"),
    ], note="no draft head loaded; refused by name"),
    ("llama", "drafter"): dict(v="priced", pins=[
        ("zig/src/families/llama/drafter.zig", 365, ".priced = true"),
        ("zig/src/families/llama/drafter.zig", 386, "r.d.step_ms orelse"),
        ("zig/src/families/llama/pricing.zig", 41, "pub fn depthDrafting"),
        ("zig/src/native/llama.zig", 18, "drafter: ?*fl.drafter.Drafter"),
    ], note="--drafter: a smaller Llama proposes via lanes.proposer; depthDrafting/depthShared price the round from fitted round times + measured step_ms"),
    ("qwen27", "mtp"): dict(v="chances", pins=[
        ("zig/src/native/qwen27_mtp.zig", 130, "x.step_ms = try x.time()"),
        ("zig/src/native/qwen27_mtp.zig", 224, "confidence_floor = x.controls.floor"),
    ], note="native MTP head: timed step_ms + chances/confidence_floor Facts"),
    ("qwen27", "drafter"): dict(v="priced", pins=[
        ("zig/src/native/qwen27_drafts.zig", 115, "proposal(b.window, b.copies, r.depth"),
        ("zig/src/native/qwen27_drafts.zig", 126, ".costs = if (lone) costs"),
        ("zig/src/families/qwen27/drafter.zig", 91, "pub fn propose"),
    ], note="DFlash2/DSpine tree drafter: r.depth -> proposal nodes; the lone stream's timed round costs price the ask"),
    ("qwen27", "sn mtp"): dict(v="fixed", pins=[
        ("zig/src/families/qwen27/sn_mtp.zig", 145, "TF_MTP_DRAFTS"),
        ("zig/src/families/qwen27/sn_mtp.zig", 302, "@min(it.depth, max_depth)"),
        ("zig/src/families/qwen27/sn_mtp_batch.zig", 60, "@min(hit.depth, scratch_mod.max_depth)"),
        ("zig/src/families/qwen27/sn_mtp_scratch.zig", 14, "max_depth: u32 = 4"),
        ("zig/src/native/sensenova_mtp_drafter.zig", 25, ".depth = m.depth"),
    ], note="Facts pin .depth to env TF_MTP_DRAFTS (3, cap scratch max_depth=4); holds still consume the ask via @min"),
    ("nemochonk", "host tree"): dict(v="acceptance", pins=[
        ("zig/src/families/nemochonk/backend_tree.zig", 448, "draftPlan(r.depth"),
    ], note="host tree path consumes the ask into draftPlan; no own cost tables -> want-bucket"),
}

# Families with no live drafting path (refuse nonzero depth or carry no head).
NO_DRAFTER = {
    "cohere_asr_v2", "cosmos3", "day0_image", "dory", "drama3", "ergo",
    "gigachat4", "glm_ax", "glm_ocr", "gpt_oss", "h3", "ideogram46", "idol",
    "kimi_k3", "lfm2", "lfm2_moe", "lfm3", "lighton_ocr", "liquid",
    "maxwell", "molmo3", "moss_image", "nanbeige43", "nemo_audio",
    "nemotron_decision", "parakeet_tdt", "qwen3", "qwen3_asr",
    "qwen_image", "qwen_shared", "radio", "sensenova_loop", "spark25",
    "uocr", "zonos3",
}

# Selection-shaped files in classified families that forward but do not
# choose a depth (adapters, openers, tests of the contract itself).
EXEMPT_FILES = {
    "zig/src/families/deepseek_v41/serve_engine.zig",
    "zig/src/families/deepseek_v41/serve_lanes.zig",
    "zig/src/families/deepseek_v41/serve_cli.zig",
    "zig/src/families/deepseek_v41/draft/dspark.zig",
    "zig/src/families/deepseek_v41/cuda_model.zig",
    "zig/src/families/deepseek_v41/metal/load_admission.zig",
    "zig/src/families/deepseek_v41/metal/markov.zig",
    "zig/src/families/deepseek_v41/invariance_runner.zig",
    "zig/src/families/muse_glimmer/backend.zig",
    "zig/src/families/muse_glimmer/cuda_native.zig",
    "zig/src/families/nemochonk/backend.zig",
    "zig/src/families/nemochonk/cuda/backend.zig",
    "zig/src/families/nemochonk/cuda/kernels.zig",
    "zig/src/families/qwen3_5/cuda_drafter_open.zig",
    "zig/src/families/qwen3_5/cuda_draft_support.zig",
    "zig/src/families/qwen3_5/cuda_mtp.zig",
    "zig/src/families/qwen3_5/cuda_host_embed.zig",
    "zig/src/families/qwen3_5/cuda_prefill_trace.zig",
    "zig/src/families/qwen3_5/cuda_record_readback.zig",
    "zig/src/families/qwen3_5/cuda_round_identity.zig",
    "zig/src/families/qwen3_5/cuda_mtp_coupled_rig.zig",
    "zig/src/families/qwen3_5/cuda_native.zig",
    "zig/src/families/qwen3_5/cuda_cost_adapter.zig",
    "zig/src/families/glm/cuda_engine.zig",
    "zig/src/families/glm/cuda_follow.zig",
    "zig/src/families/glm/cuda_lane_costs.zig",
    "zig/src/families/glm/cuda_mtp_load.zig",
    "zig/src/families/glm/cuda_mtp_shared.zig",
    "zig/src/families/glm/cuda_ranks.zig",
    "zig/src/families/glm/cuda_weights.zig",
    "zig/src/families/glm/dflash.zig",
    "zig/src/families/glm/dflash_draw.zig",
    "zig/src/families/glm/draw_rule.zig",
    "zig/src/families/glm/metal_dflash_source.zig",
    "zig/src/families/glm/mtp.zig",
    "zig/src/families/glm/mtp32.zig",
    "zig/src/families/glm/round_prof.zig",
    "zig/src/families/glm/slots.zig",
    "zig/src/families/glm/slots_drafts.zig",
    "zig/src/families/glm/mirror.zig",
    "zig/src/families/glm_loop/mtp.zig",
    "zig/src/families/minimax_m3/cuda_engine.zig",
    "zig/src/families/minimax_m3/cuda_native.zig",
    "zig/src/families/minimax_m3/model.zig",
    "zig/src/families/muse_spark/engine.zig",
    "zig/src/families/muse_spark/draft_main.zig",
    "zig/src/families/muse_spark/dflash2.zig",
    "zig/src/families/muse_spark/native.zig",
    "zig/src/families/nemotron/cuda_costs.zig",
    "zig/src/families/nemotron/cuda_kernels.zig",
    "zig/src/families/nemotron/cuda_modelopt.zig",
    "zig/src/families/nemotron/cuda_mtp.zig",
    "zig/src/families/nemotron/cuda_profile_window.zig",
    "zig/src/families/nemotron/cuda_salm.zig",
    "zig/src/families/nemotron/cuda_weights.zig",
    "zig/src/families/nemotron/cuda_drafter_open.zig",
    "zig/src/families/nemotron/gpu_round.zig",
    "zig/src/families/nemotron/head_tree.zig",
    "zig/src/families/nemotron/hip/forward.zig",
    "zig/src/families/nemotron/hip/load.zig",
    "zig/src/families/nemotron/hip/round.zig",
    "zig/src/families/nemotron/xpu_engine.zig",
    "zig/src/families/flashnext/batch_meta.zig",
    "zig/src/families/flashnext/cuda_dflash2.zig",
    "zig/src/families/flashnext/cuda_disk.zig",
    "zig/src/families/flashnext/cuda_kv_lanes.zig",
    "zig/src/families/flashnext/cuda_lanes.zig",
    "zig/src/families/flashnext/cuda_lanes_bytes.zig",
    "zig/src/families/flashnext/cuda_mtp.zig",
    "zig/src/families/flashnext/cuda_mtp_load.zig",
    "zig/src/families/flashnext/cuda_mtp_nonfinite_fixture.zig",
    "zig/src/families/flashnext/cuda_mtp_ops.zig",
    "zig/src/families/flashnext/cuda_prompt_main.zig",
    "zig/src/families/flashnext/cuda_tfq3.zig",
    "zig/src/families/flashnext/cuda_window_graph.zig",
    "zig/src/families/flashnext/hip/lanes.zig",
    "zig/src/families/flashnext/hip/lanes_taps.zig",
    "zig/src/families/flashnext/hip/load.zig",
    "zig/src/families/flashnext/pack.zig",
    "zig/src/families/flashnext/replay_buffers.zig",
    "zig/src/families/flashnext/rows_load.zig",
    "zig/src/families/flashnext/session.zig",
    "zig/src/families/flashnext/xpu_dflash2.zig",
    "zig/src/families/flashnext/xpu_engine.zig",
    "zig/src/families/flashnext/xpu_load.zig",
    "zig/src/families/flashnext/xpu_store.zig",
    "zig/src/families/inkling2/cuda_dflash2.zig",
    "zig/src/families/inkling2/cuda_disk.zig",
    "zig/src/families/inkling2/cuda_dspark.zig",
    "zig/src/families/inkling2/dspark_head.zig",
    "zig/src/families/inkling2/dspark_lanes.zig",
    "zig/src/families/inkling2/metal/dflash2.zig",
    "zig/src/families/inkling2/metal/dspark.zig",
    "zig/src/families/inkling2/metal/forced_path_preflight.zig",
    "zig/src/families/inkling2/metal/small_dspark.zig",
    "zig/src/families/inkling2/metal_exl3/dflash2.zig",
    "zig/src/families/inkling2/metal_exl3/dspark.zig",
    "zig/src/families/inkling2/names.zig",
    "zig/src/families/inkling2/xpu_dspark.zig",
    "zig/src/families/ricursive/cuda_dflash2.zig",
    "zig/src/families/ricursive/cuda_native.zig",
    "zig/src/families/ricursive/dflash2.zig",
    "zig/src/families/ricursive/tp2_draft.zig",
    "zig/src/families/ricursive/tp2_native.zig",
    "zig/src/families/gemma4/assistant.zig",
    "zig/src/families/gemma4/cuda_assistant.zig",
    "zig/src/families/gemma4/cuda_dflash.zig",
    "zig/src/families/gemma4/cuda_disk.zig",
    "zig/src/families/gemma4/cuda_native.zig",
    "zig/src/families/gemma4/dflash.zig",
    "zig/src/families/gemma4/kernels.zig",
    "zig/src/families/gemma4/xpu_engine.zig",
    "zig/src/families/qwen4/dflash2_prices.zig",
    "zig/src/families/qwen4/native_host.zig",
    "zig/src/families/qwen27/residency.zig",
    "zig/src/families/ernie5_5/drafter.zig",
    "zig/src/families/ernie5_5/names.zig",
    "zig/src/families/ernie5_5/pack.zig",
    "zig/src/families/kolibri1/drafter.zig",
    "zig/src/families/kolibri1/native.zig",
    "zig/src/families/lfm3/xpu_engine.zig",
    "zig/src/families/hy4_flash/fp8/dfly_run.zig",
    "zig/src/families/hy4_flash/fp8/disk.zig",
    "zig/src/families/hy4_flash/metal_draft.zig",
    "zig/src/families/hy4_flash/model_weights.zig",
    "zig/src/families/dflash/drafter.zig",
    "zig/src/families/dory/cuda_disk.zig",
    "zig/src/families/flint/draft.zig",
    "zig/src/families/spark25/cuda_disk.zig",
    "zig/src/families/zonos3/edit_plan.zig",
    "zig/src/families/qwen4/mtp_drafter.zig",
    "zig/src/families/qwen4/dspark16.zig",
    "zig/src/families/qwen4/metal_mtp_chain.zig",
    "zig/src/families/qwen4/mtp_gpu_chain_exec.zig",
    "zig/src/families/deepseek_v41/engram_io.zig",
    "zig/src/families/ernie5_5/native.zig",
    "zig/src/families/flashnext/cuda_lanes_draft.zig",
    "zig/src/families/flashnext/cuda_lane_costs.zig",
    "zig/src/families/glm/cuda_lane_cost_measure.zig",
    "zig/src/families/glm/metal_dflash_inline.zig",
    "zig/src/families/hy4_flash/fp8/backend_ops.zig",
    "zig/src/families/inkling2/metal_exl3/dflash2_encode.zig",
    "zig/src/families/inkling2/metal_exl3/dflash2_direct.zig",
    "zig/src/families/nemotron/cuda_lilicorr_round.zig",
    "zig/src/families/nemotron/cuda_lilicorr_open.zig",
    "zig/src/families/nemotron/hip/costs.zig",
    "zig/src/families/qwen3_5/cuda_mtp_batch.zig",
    "zig/src/families/qwen3_5/cuda_draft_hold.zig",
    "zig/src/families/qwen3_5/backend/hip/engine/hip_costs.zig",
    "zig/src/families/qwen3_5/backend/hip/engine/mtp.zig",
    "zig/src/families/qwen4/dflash2.zig",
    "zig/src/families/nemotron/cuda_lilicorr.zig",
    "zig/src/families/nemochonk/dflash2.zig",
    "zig/src/families/nemochonk/cuda/dflash2.zig",
    "zig/src/families/gemma4/cuda_moe.zig",
    "zig/src/families/muse_glimmer/cuda_tree.zig",
    # Target-side no-draft-head refusals: they reject a nonzero ask but do not
    # choose a depth; the family's drafter cell carries the selection site.
    "zig/src/families/ricursive/backend.zig",
    "zig/src/families/ricursive/cuda_backend.zig",
    "zig/src/families/ricursive/tp2_lanes.zig",
    "zig/src/families/inkling2/loop_backend.zig",
    "zig/src/families/inkling2/metal/backend.zig",
    "zig/src/families/inkling2/metal/small_backend.zig",
    "zig/src/families/inkling2/metal_exl3/backend_verify.zig",
    "zig/src/families/glm/ep_control.zig",
    "zig/src/families/minimax_m3/backend.zig",
    "zig/src/families/kolibri1/backend.zig",
    "zig/src/families/ernie5_5/backend.zig",
    "zig/src/families/qwen4/lanes_adapter.zig",
    "zig/src/families/gemma4/backend.zig",
    "zig/src/families/gemma4/cuda_backend.zig",
    "zig/src/families/qwen3_5/backend.zig",
    "zig/src/families/qwen3_5/cpu_backend.zig",
    "zig/src/families/qwen3_5/backend/vulkan/backend.zig",
    "zig/src/families/qwen3_5/cuda_native.zig",
    "zig/src/families/llama/backend.zig",
    "zig/src/native/qwen27_draft.zig",
    "zig/src/native/qwen27_draft_block.zig",
    "zig/src/native/qwen27_mtp_flags.zig",
    "zig/src/native/qwen27_mask_fake.zig",
    "zig/src/native/cuda_drafted.zig",
}


def non_test_text(text):
    """File text with top-level `test` blocks removed (brace-depth tracked)."""
    out, in_test, depth = [], False, 0
    for line in text.splitlines():
        if not in_test and re.match(r"\s*test\b", line):
            in_test, depth = True, 0
        if in_test:
            depth += line.count("{") - line.count("}")
            if depth <= 0:
                in_test = False
            continue
        out.append(line)
    return "\n".join(out)


def line_at(root, path, lineno):
    try:
        with open(os.path.join(root, path), errors="replace") as f:
            for i, l in enumerate(f, 1):
                if i == lineno:
                    return l
    except OSError:
        return None
    return None


def check_pins(root):
    bad = []
    for (fam, cell), entry in CENSUS.items():
        for path, lineno, needle in entry.get("pins", []):
            line = line_at(root, path, lineno)
            if line is None or needle not in line:
                bad.append((fam, cell, path, lineno, needle))
    return bad


def native_family(rel, text, fams):
    """Which family a zig/src/native adapter serves, or None when generic."""
    found = set()
    for m in re.finditer(r"families/([a-z0-9_]+)|\btf\.([a-z0-9_]+)\b|@import\(\"([a-z0-9_]+)\"\)", text):
        for g in m.groups():
            if g:
                n = g.replace("_", "")
                found.update(f for f in fams if f.replace("_", "") == n)
    stem = os.path.basename(rel).split(".")[0]
    found.update(f for f in fams if stem.startswith(f + "_"))
    return next(iter(found)) if len(found) == 1 else None


def selection_files(root):
    """Files that consume the ask or produce drafter facts, per family."""
    out = {}
    fam_root = os.path.join(root, FAMILIES)
    fams = sorted(f for f in os.listdir(fam_root)
                  if os.path.isdir(os.path.join(fam_root, f)))

    def hit(rel, text):
        return (PRODUCES_FACTS.search(text) or CONSUMES_ASK.search(text)
                or OWN_RULE.search(text))

    for fam in fams:
        hits = []
        for dp, _, fns in os.walk(os.path.join(fam_root, fam)):
            for fn in fns:
                if not fn.endswith(".zig"):
                    continue
                rel = os.path.relpath(os.path.join(dp, fn), root)
                if SKIP.search(rel):
                    continue
                try:
                    with open(os.path.join(dp, fn), errors="replace") as _f:
                        text = _f.read()
                except OSError:
                    continue
                if hit(rel, text):
                    hits.append(rel)
        if hits:
            out[fam] = hits
    # Serve-path adapters under zig/src/native attribute to one family via
    # their imports or name; multi-family dispatchers are generic plumbing.
    nroot = os.path.join(root, "zig/src/native")
    if os.path.isdir(nroot):
        for fn in sorted(os.listdir(nroot)):
            if not fn.endswith(".zig"):
                continue
            rel = os.path.relpath(os.path.join(nroot, fn), root)
            if SKIP.search(rel):
                continue
            try:
                with open(os.path.join(nroot, fn), errors="replace") as _f:
                    text = _f.read()
            except OSError:
                continue
            fam = native_family(rel, text, fams)
            if fam and hit(rel, text):
                out.setdefault(fam, []).append(rel)
    return out


def _read(root, rel):
    with open(os.path.join(root, rel), errors="replace") as _f:
        return _f.read()

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    root = args[0] if args else REPO_ROOT
    want_check = "--check" in sys.argv
    want_json = "--json" in sys.argv

    bad_pins = check_pins(root)
    files = selection_files(root)
    pinned_files = {p for cell in CENSUS.values() for p, _l, _n in cell.get("pins", [])}
    census_fams = {f for (f, _c) in CENSUS}

    unclassified = []
    for fam in sorted(set(files) & census_fams):
        for rel in files[fam]:
            if rel not in pinned_files and rel not in EXEMPT_FILES:
                unclassified.append((fam, rel))

    phantom = sorted(f for f in NO_DRAFTER
                     for rel in files.get(f, [])
                     if NEW_DRAFTER.search(non_test_text(_read(root, rel))))

    if want_json:
        print(json.dumps({
            "bad_pins": bad_pins,
            "unclassified_files": unclassified,
            "no_drafter_families_with_selection": phantom,
            "cells": [{"family": f, "path": c, "verdict": CENSUS[(f, c)]["v"],
                       "site": f"{CENSUS[(f, c)]['pins'][0][0]}:{CENSUS[(f, c)]['pins'][0][1]}"}
                      for (f, c) in sorted(CENSUS)],
        }, indent=2))
        return

    print("# Draft/verify depth-selection census (issue #3621)\n")
    counts = {}
    for (fam, cell) in sorted(CENSUS):
        c = CENSUS[(fam, cell)]
        pin = c["pins"][0]
        counts[c["v"]] = counts.get(c["v"], 0) + 1
        print(f"| {fam} | {cell} | {c['v']} | {pin[0]}:{pin[1]} | {c.get('note', '')} |")
    print("\nverdicts: " + ", ".join(f"{k}: {counts[k]}" for k in sorted(counts)) +
          f". Families with no live drafter: {len(NO_DRAFTER)}")

    if bad_pins:
        print("\nSTALE PINS (re-audit these cells):")
        for b in bad_pins:
            print(" ", b)
    if unclassified:
        print("\nUNCLASSIFIED depth-selection files:")
        for f, rel in unclassified:
            print(" ", f, "->", rel)
    if phantom:
        print("\nno-drafter families that gained selection code (re-audit):")
        for f in phantom:
            print(" ", f)

    if want_check and (bad_pins or unclassified or phantom):
        sys.exit(1)


if __name__ == "__main__":
    main()
