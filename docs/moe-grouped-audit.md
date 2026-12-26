# MoE grouped expert-launch audit

[`tools/moe_grouped_audit.py`](../tools/moe_grouped_audit.py) encodes the census of
routed-expert dispatch for issue [#3622](https://github.com/ashhart/TensorFold/issues/3622):
every model family that carries routed experts, every backend it runs on, and whether
the expert call is a grouped launch or one launch per (token, expert) pair.

A grouped launch plans or sorts the step's expert picks once, then runs all tokens that
share an expert in one call (the shared helpers are `zig/src/cuda/grouped.zig`,
`zig/src/cuda/experts.zig` and the tfq5/tfq6 `launchMoe` family). A per-token cell loops
over pairs and issues a launch for each, which multiplies command-buffer commits and
host round-trips by `tokens × top_k`.

## How the audit runs

Each census cell pins its evidence as `file:line` anchors against the live checkout. On
every run the tool:

- re-reads every pinned line and fails `--check` when a needle is missing (the dispatch
  moved — re-audit that cell),
- scans `zig/src/families/` plus the serve-path adapters in `zig/src/native/` (a file
  counts toward its family when its imports or name point at exactly one) for
  routed-dispatch code the census does not know — `routed`/`expert` vocabulary paired
  with any dispatch spelling (`launch`, `dispatch`, `encode`, and the host per-pair
  forwards `.mlp(`/`.one(` that name nothing launchy) — and fails `--check` on an
  unclassified family or on a `no-moe` family that gained dispatch files.

Test, fixture, oracle and contract files never count as dispatch evidence.

```bash
python3 tools/moe_grouped_audit.py . --check   # exit 1 on stale pins or unclassified code
python3 tools/moe_grouped_audit.py . --json    # machine-readable cells + evidence
```

## Census verdicts

| Verdict | Meaning |
| --- | --- |
| `grouped` | Picks are planned/sorted/indexed by expert; one launch covers an expert's whole token group |
| `per-token` | The dispatch loop iterates (token, expert) pairs and issues per-pair launches — the #3622 gap |
| `no-moe` | The family has no routed-expert execution path |

## Findings at the audited head

Nearly every live MoE path is grouped. Three cells are `per-token`:

| Family | Backend | Site | Shape |
| --- | --- | --- | --- |
| ling | metal | `zig/src/families/ling/metal_moe.zig` | `for (0..n) |t| for (0..8) |j|` calls `rows.mlp` per pair; each `mlp` commits and waits its own command buffer four times — `n × 8 × 4` GPU round-trips per MoE layer on the live decode path |
| qwen4 | vulkan | `zig/src/families/qwen4/vulkan_experts.zig` | picks download to host, then a per-slot loop calls `e.one` (~7 dispatches per pair); `sharedExpertForward` repeats the same per-row loop |
| ling | cpu | `zig/src/families/ling/cpu_forward.zig` | host reference path — a per-pair MLP on the CPU with no kernel launches; noted for completeness, not a launch-storm gap |

All other families with routed dispatch — deepseek_v41, drama3, ernie5_5, ergo,
flashnext (cuda/xpu/zig), flint, gemma4, glm, glm_dsa, glm_loop, hy4_flash, inkling2,
kimi_k3, kolibri1, lfm2_moe, ling (cuda), minimax_m3, muse_spark, nemochonk, nemotron
(metal/hip), qwen27, qwen3_5, qwen4 (cuda/metal), step5, uocr, zonos3 — plus the
mlx_tf and vulkan_tf engine backends sort, bucket or index the picks once and launch
over the grouped plan. Families with only routed-expert config or weight names (no
execution dispatch) are listed as `no-moe` in the tool.

## Fixing a per-token cell

The gap fix follows the shape the rest of the tree already uses: keep the router's pick
list, sort or bucket it by expert id once per layer, then drive the existing
`cuda.grouped` plan or the backend's indexed row kernels over the buckets so a single
launch covers each expert's token group. `ling/metal` is the highest-value cell: its
`n × 8 × 4` commit+wait sequence sits on the live decode path.

## Related documentation

- [Optimization ledger](optimization-ledger.md): cross-family speed and memory optimization tracker.
- [Kernel contract](kernel-contract.md): exactness gates every ported kernel must satisfy.
- [Win propagation audit](win-propagation-audit.md): the sibling all-families x all-backends census.
