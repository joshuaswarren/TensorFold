# Draft/verify depth-selection audit

[`tools/draft_depth_audit.py`](../tools/draft_depth_audit.py) encodes the census for issue
[#3621](https://github.com/ashhart/TensorFold/issues/3621): every family's drafter, every
backend it runs on, and where its draft length comes from each round.

The shared lane rules already choose a per-stream draft ask: the round loop computes
`DraftRequest.depth` through `lanes.depth.Rule` (`zig/src/core/lanes/depth.zig`), and the
held drafts a depth produces are the next round's verify rows — one selection covers both.
`Rule.headDepth`/`Rule.depth` price the ask over the family's timed `window_costs`,
`shared_costs` and `lane_costs` tables plus measured per-stream acceptance rates, or over
the drafter's own measured per-node chances (`Facts.chances`, `confidence_floor`,
`tree_nodes` → `granted_depth`). When a family wires no cost tables, the same rule falls
back to a fixed `{1,2,3,most}` bucket keyed only on first-token acceptance — acceptance is
measured, timing is not.

## How the audit runs

Each census cell pins its evidence as `file:line` anchors against the live checkout. On
every run the tool:

- re-reads every pinned line and fails `--check` when a needle is missing (the code
  moved — re-audit that cell),
- scans `zig/src/families/` plus the serve-path adapters in `zig/src/native/` (a file
  counts toward its family when its imports or name point at exactly one) for
  depth-selection code — a `draft` impl consuming the ask in any spelling
  (`req.depth`/`r.depth` reads, not only `.depth =`/ `@min` assignments), a `dr.Facts`
  producer, a `lanes.depth.Rule` instantiation — the census does not know, and fails
  `--check` on an unclassified file or on a `no-drafter` family that gained selection
  machinery. A gained drafter is detected by `dr.Facts` production, a measured
  `.step_ms` write, an ask-consuming `@min`, or a `lanes.proposer.Proposer` vtable;
  matches inside `test` blocks never count (tests exercise the contract).

Test, fixture, oracle and contract files never count as selection evidence. Target-side
`NoDraftHead` refusals in classified families are exempted as plumbing: they reject the
ask without choosing a depth.

```bash
python3 tools/draft_depth_audit.py . --check   # exit 1 on stale pins or unclassified code
python3 tools/draft_depth_audit.py . --json    # machine-readable cells + evidence
```

## Census verdicts

| Verdict | Meaning |
| --- | --- |
| `priced` | Timed-at-load cost tables feed the rule; depth is priced from measured window/lane/shared forward ms and measured acceptance — the #3621 shape |
| `chances` | The drafter reports its own measured per-draft chances; the rule picks depth from them (granted-depth / confidence-floor / tree nodes) |
| `family-rule` | The family instantiates `lanes.depth.Rule` itself and prices within the ask (glm's Metal dflash head) |
| `modeled` | The rule prices on a committed const or comptime-modeled cost table, not timings measured at load |
| `acceptance` | No cost tables reach the rule: the `{1,2,3,most}` want-bucket on measured acceptance alone |
| `fixed` | The family pins the draft length regardless of the ask (nemotron_parse allows depth 1 only) |
| `none` | No live drafting machinery on that path |

## Headline census (at commit `74e47a398b`)

45 verified cells across 26 families; 35 families carry no live drafter.

- **priced (15)**: glm_dsa/metal, hy4_flash/metal, muse_spark, nemotron/cuda, ricursive
  cuda+tp2, inkling2/cuda-dflash2, gemma4/cuda, kolibri1, flint, qwen3_5 cuda-mtp, glm
  host lanes, llama (`--drafter`: a smaller Llama proposes via `lanes.proposer`, priced
  on fitted round times), qwen27's DFlash2/DSpine tree drafter (timed costs on the lone
  stream).
- **chances (8)**: inkling2 metal + exl3 + dspark-lanes, nemochonk dflash2, qwen3_5/cuda,
  ernie5_5, deepseek_v41, qwen27's native MTP head (timed `step_ms`,
  `confidence_floor`).
- **modeled (6)**: glm/cuda, glm_loop, minimax_m3, muse_glimmer/cuda, nemochonk lanes,
  nemotron LiLiCorr (a comptime ramp anchored at one ~14 ms/row datum).
- **acceptance (12)**: dots_mocr, flashnext/hip, muse_glimmer/metal, nemotron/hip,
  qwen3_5/hip, ricursive host, inkling2/cuda-dspark, gemma4 host, dflash, qwen4 (with an
  opt-in env-priced lone path), step5, nemochonk host tree.
- **fixed (2)**: nemotron_parse drafts exactly one token; qwen27's SenseNova MTP pins
  Facts depth to `TF_MTP_DRAFTS` (default 3, cap 4) though its holds still consume the
  ask.
- **family-rule (1)**: glm/metal dflash prices its own `lanes.depth.Rule`.

## What closes a cell

Per the issue: every drafter chooses draft *and* verify length per round from measured
acceptance **and** timing. An `acceptance` cell closes by wiring the path's timed
`window_costs` (and `shared_costs` for shared rounds, `lane_costs` for the lane planner)
into its `lanes.Model`/`dr.Facts` — no core change needed; the rule already does the
pricing. A `modeled` cell closes by replacing the committed table with a load-timed one
(the `if (timed)` calibration pattern the `priced` cells use). The `fixed` cell needs a
drafter that can serve deeper asks. `none` cells are out of scope until the family gains a
drafter.
