#!/usr/bin/env python3
"""MoE grouped expert-launch census (issue #3622).

Every model family with routed experts should run all tokens of a step that
share an expert in ONE grouped launch - not one launch per (token, expert)
pair. This tool encodes the verified census: each family's routed-expert
dispatch site per backend, the launch pattern it takes, and the source pin
that proves it. On each run it re-checks that every pinned site still exists
in the checkout and scans for routed-dispatch code the table does not know,
so a new family or a regressed cell cannot slip through silently.

Verdicts:
  grouped    - routed pairs are planned/sorted/indexed by expert and one
               launch covers a whole expert's token group (the #3622 shape).
  per-token  - the dispatch loop iterates (token, expert) pairs and issues
               per-pair launches (the #3622 gap).
  no-moe     - the family carries no routed-expert execution path.

A cell lists its evidence as `file:line`-anchored pins: strings that must
appear at the cited line. `--check` fails on a missing pin (the dispatch
moved - re-audit it), on an unclassified family, and on any "no-moe" family
that gained routed-dispatch files.

Usage:
  python3 tools/moe_grouped_audit.py [REPO_ROOT] [--check] [--json]
"""

import json
import os
import re
import sys

REPO_ROOT = "."
FAMILIES = "zig/src/families"
SKIP = re.compile(r"(^|/)(test_|tests/|fixtures/|oracle/|.*_test\.zig$|.*_fixture.*\.zig$|fake_driver\.zig$)")
# A file participates in routed-expert dispatch when it mentions experts and
# dispatch vocabulary (not config keys or sampling top-k): kernel-side
# launch/dispatch/encode words, or host-side per-pair forwards (`.mlp(`,
# `.one(` — ling's per-token paths name nothing launchy).
DISPATCH_HINT = re.compile(r"launch|dispatch|encode|\.mlp\(|\.one\(", re.I)
ROUTED = re.compile(r"routed|expert", re.I)

# Verified cells: (family, backend) -> verdict + line-anchored evidence pins.
CENSUS = {
    ("deepseek_v41", "cuda"): dict(v="grouped", pins=[
        ("zig/src/families/deepseek_v41/block_prefill_moe.zig", 1, "x3gm's ragged"),
    ], note="x3gm ragged launches: one launch per expert's ragged row block"),
    ("deepseek_v41", "metal"): dict(v="grouped", pins=[
        ("zig/src/families/deepseek_v41/metal/moe.zig", 95, "ex.plan("),
    ], note="ex.plan slots/pairs then grouped kernels; expertsMma one grouped MXFP4 pass"),
    ("drama3", "cuda"): dict(v="grouped", pins=[
        ("zig/src/families/drama3/cuda/kernels.zig", 1, "grouped.zig's plan"),
    ]),
    ("drama3", "metal"): dict(v="grouped", pins=[
        ("zig/src/families/drama3/metal/forward.zig", 121, "routerCompact"),
    ], note="routerCompact + Route{picks,counts,members,pairs} -> expertsNvfp4"),
    ("ernie5_5", "cuda"): dict(v="grouped", pins=[
        ("zig/src/families/ernie5_5/forward.zig", 532, "launchMoe"),
    ], note="plan.route over pairs + ex.prompt items; tfq6 launchMoe one call"),
    ("ergo", "cuda"): dict(v="grouped", pins=[
        ("zig/src/cuda/tfq6_moe_launch.zig", 445, "pub fn launchMoeErgo"),
    ], note="served by shared tfq5/tfq6 Ergo launch: one launch per layer over all picks"),
    ("flashnext", "cuda"): dict(v="grouped", pins=[
        ("zig/src/families/flashnext/cuda_moe.zig", 399, "launchExpert"),
    ], note="plan kernel -> launchExpert over items_b/counts"),
    ("flashnext", "xpu"): dict(v="grouped", pins=[
        ("zig/src/families/flashnext/xpu_ops.zig", 216, "moe_compact"),
    ], note="moe_compact builds exp_grp/n_act/row_list; one moe_up/down launch gridded over groups"),
    ("flashnext", "zig"): dict(v="grouped", pins=[
        ("zig/src/families/flashnext/replay_model.zig", 388, "by_expert"),
    ]),
    ("flint", "metal"): dict(v="grouped", pins=[
        ("zig/src/families/flint/forward.zig", 275, "route_pick"),
    ], note="route_pick plan + x.experts indexed over all slots / expertsByExpert for wide rows"),
    ("gemma4", "cuda"): dict(v="grouped", pins=[
        ("zig/src/families/gemma4/cuda_moe.zig", 82, "grouped.maxItems"),
    ]),
    ("glm", "cuda"): dict(v="grouped", pins=[
        ("zig/src/families/glm/cuda_moe.zig", 1, "grouped NVFP4"),
    ]),
    ("glm", "metal"): dict(v="grouped", pins=[
        ("zig/src/families/glm/kernels.zig", 65, "moe_gateup_pick"),
    ], note="each routed group replays the route select's picks"),
    ("glm_dsa", "metal"): dict(v="grouped", pins=[
        ("zig/src/families/glm_dsa/layer_prompt.zig", 101, "pub fn experts"),
    ], note="moeJobsPrompt builds jobs/members/dispatch -> encodeIndirect over the job list"),
    ("glm_loop", "metal"): dict(v="grouped", pins=[
        ("zig/src/families/glm_loop/kernels.zig", 404, "pub fn encodeMoeExperts"),
    ], note="grouped jobs+pairs; dispatchGroups over num_jobs"),
    ("hy4_flash", "metal"): dict(v="grouped", pins=[
        ("zig/src/families/hy4_flash/metal_tensor_experts.zig", 133, "pub fn group"),
    ]),
    ("inkling2", "cuda"): dict(v="grouped", pins=[
        ("zig/src/families/inkling2/experts.zig", 1, "grouped kernels"),
    ]),
    ("kimi_k3", "metal"): dict(v="grouped", pins=[
        ("zig/src/families/kimi_k3/experts.zig", 18, "plan by expert"),
    ]),
    ("kolibri1", "cuda"): dict(v="grouped", pins=[
        ("zig/src/families/kolibri1/forward.zig", 12, "cuda.grouped"),
    ]),
    ("lfm2_moe", "cuda"): dict(v="grouped", pins=[
        ("zig/src/families/lfm2_moe/cuda_forward.zig", 134, "grouped.Plan"),
    ]),
    ("lfm2_moe", "metal"): dict(v="grouped", pins=[
        ("zig/src/families/lfm2_moe/forward.zig", 364, "lfm2_sort"),
    ], note="lfm2_sort expert-sorted starts/tokens -> gatherGlu or encodeGrouped over all slots"),
    ("ling", "metal"): dict(v="per-token", pins=[
        ("zig/src/families/ling/metal_moe.zig", 71, "for (0..n) |t| for (0..8) |j|"),
    ], note="rows.mlp per (token,expert) pair; each mlp is 4 commit+wait command buffers"),
    ("ling", "cuda"): dict(v="grouped", pins=[
        ("zig/src/families/ling/block_ffn.zig", 55, "router.route"),
    ]),
    ("ling", "cpu"): dict(v="per-token", pins=[
        ("zig/src/families/ling/cpu_forward.zig", 178, "one.mlp"),
    ], note="CPU host reference path; no kernel launches (host MLP per pair)"),
    ("minimax_m3", "cuda"): dict(v="grouped", pins=[
        ("zig/src/families/minimax_m3/cuda_forward.zig", 78, "cuda.experts.Grouped"),
    ]),
    ("muse_spark", "cuda"): dict(v="grouped", pins=[
        ("zig/src/families/muse_spark/prompt.zig", 166, "windows of ewin"),
    ]),
    ("nemochonk", "cuda"): dict(v="grouped", pins=[
        ("zig/src/families/nemochonk/cuda/layer.zig", 330, "nc_route_plan_buckets"),
    ]),
    ("nemochonk", "metal"): dict(v="grouped", pins=[
        ("zig/src/families/nemochonk/kernels_exl3_moe.zig", 56, "pub fn routedW1"),
    ]),
    ("nemotron", "hip"): dict(v="grouped", pins=[
        ("zig/src/hip/moe_nemotron.zig", 35, "own pairs"),
    ]),
    ("nemotron", "metal"): dict(v="grouped", pins=[
        ("zig/src/families/nemotron/forward.zig", 169, "indexed row kernels"),
    ]),
    ("qwen27", "metal"): dict(v="grouped", pins=[
        ("zig/src/families/qwen27/moe_gpu.zig", 1, "or sorted"),
    ]),
    ("qwen3_5", "cuda"): dict(v="grouped", pins=[
        ("zig/src/families/qwen3_5/cuda_mtp.zig", 299, "pub fn routed"),
    ]),
    ("qwen4", "cuda"): dict(v="grouped", pins=[
        ("zig/src/families/qwen4/cuda_experts.zig", 155, "launchMoeWithScratch"),
    ], note="tfq5_prompt.launch / launchMoeWithScratch single calls over all picks"),
    ("qwen4", "metal"): dict(v="grouped", pins=[
        ("zig/src/families/qwen4/metal_exl3_nax_r1.zig", 84, "qwen4_moe_exl3_bucket"),
    ], note="encodeGu/encodeDownComb: one dispatch over (width, top_k) covering all slots"),
    ("qwen4", "vulkan"): dict(v="per-token", pins=[
        ("zig/src/families/qwen4/vulkan_experts.zig", 154, "for (host_ids, 0..) |id, slot|"),
    ], note="host loop over picks: e.one records ~7 dispatches per (row,expert) slot; sharedExpertForward also loops per row (bridge path, rows<=128)"),
    ("step5", "metal"): dict(v="grouped", pins=[
        ("zig/src/families/step5/forward.zig", 248, "route.select"),
    ]),
    ("uocr", "metal"): dict(v="grouped", pins=[
        ("zig/src/families/uocr/kernels.zig", 40, "ud_expert_gu"),
    ]),
    ("zonos3", "cuda"): dict(v="grouped", pins=[
        ("zig/src/families/zonos3/cuda/engine.zig", 563, ".picks"),
    ], note="lin launches indexed by picks cover all t*top_k slots in one call"),
    ("mlx_tf", "metal"): dict(v="grouped", pins=[
        ("engines/mlx_tf/src/model_layer_moe.zig", 1, "bucketed"),
    ], note="engine backend: batched/bucketed MoE over total_slots in one encode"),
    ("vulkan_tf", "vulkan"): dict(v="grouped", pins=[
        ("engines/vulkan_tf/src/model_moe.zig", 14, "pub fn dispatchMoeExpert"),
    ], note="engine backend: one dispatch over (gx, top_k, rows) covering all slots"),
}

# Families that carry routed-expert config/weights but no execution dispatch.
NO_MOE = {
    "cohere_asr_v2", "cosmos3", "day0_image", "dflash", "dory", "dots_mocr",
    "gigachat4", "glm_ax", "gpt_oss", "h3", "ideogram46", "idol", "lfm2",
    "lfm3", "lighton_ocr", "liquid", "llama", "maxwell", "mistral_contrastive",
    "molmo3", "moss_image", "muse_glimmer", "nanbeige43", "nemo_audio",
    "nemotron_decision", "nemotron_parse", "parakeet_tdt", "qwen3", "qwen3_asr",
    "qwen_image", "radio", "ricursive", "spark25",
}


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
    for (fam, be), cell in CENSUS.items():
        for path, lineno, needle in cell.get("pins", []):
            line = line_at(root, path, lineno)
            if line is None or needle not in line:
                bad.append((fam, be, path, lineno, needle))
    return bad


# Files that merely mention routed/expert vocabulary without dispatching experts.
NO_MOE_EXEMPT_FILES = {
    "zig/src/families/h3/block.zig",    # "routed attention", not routed experts
    "zig/src/families/glm_ax/config.zig",  # prose mention of glm_moe_dsa dispatch naming
}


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


def routed_dispatch_files(root):
    out = {}
    fam_root = os.path.join(root, FAMILIES)
    fams = sorted(f for f in os.listdir(fam_root)
                  if os.path.isdir(os.path.join(fam_root, f)))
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
                if rel in NO_MOE_EXEMPT_FILES:
                    continue
                if ROUTED.search(text) and DISPATCH_HINT.search(text):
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
            if SKIP.search(rel) or rel in NO_MOE_EXEMPT_FILES:
                continue
            try:
                with open(os.path.join(nroot, fn), errors="replace") as _f:
                    text = _f.read()
            except OSError:
                continue
            fam = native_family(rel, text, fams)
            if fam and ROUTED.search(text) and DISPATCH_HINT.search(text):
                out.setdefault(fam, []).append(rel)
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    root = args[0] if args else REPO_ROOT
    want_check = "--check" in sys.argv
    want_json = "--json" in sys.argv

    bad_pins = check_pins(root)
    files = routed_dispatch_files(root)
    census_fams = {f for (f, _b) in CENSUS}
    unclassified = sorted(set(files) - census_fams - NO_MOE)
    phantom = sorted(f for f in NO_MOE if f in files)

    if want_json:
        print(json.dumps({
            "bad_pins": bad_pins,
            "unclassified_families": unclassified,
            "no_moe_families_with_dispatch": phantom,
            "cells": [{"family": f, "backend": b, "verdict": CENSUS[(f, b)]["v"],
                       "site": f"{CENSUS[(f, b)]['pins'][0][0]}:{CENSUS[(f, b)]['pins'][0][1]}"}
                      for (f, b) in sorted(CENSUS)],
        }, indent=2))
        return

    print("# MoE grouped expert-launch census (issue #3622)\n")
    gaps = 0
    for (fam, be) in sorted(CENSUS):
        c = CENSUS[(fam, be)]
        pin = c["pins"][0] if c.get("pins") else None
        where = f"{pin[0]}:{pin[1]}" if pin else "-"
        if c["v"] == "per-token":
            gaps += 1
        print(f"| {fam} | {be} | {c['v']} | {where} | {c.get('note', '')} |")
    print(f"\n{gaps} per-token cell(s). "
          f"Families without routed-expert dispatch: {len(NO_MOE)}")

    if bad_pins:
        print("\nSTALE PINS (re-audit these cells):")
        for b in bad_pins:
            print(" ", b)
    if unclassified:
        print("\nUNCLASSIFIED families with routed-dispatch files:")
        for f in unclassified:
            print(" ", f, "->", files[f][:4])
    if phantom:
        print("\nno-moe families that gained dispatch files (re-audit):")
        for f in phantom:
            print(" ", f, "->", files[f][:4])

    if want_check and (bad_pins or unclassified or phantom):
        sys.exit(1)


if __name__ == "__main__":
    main()
