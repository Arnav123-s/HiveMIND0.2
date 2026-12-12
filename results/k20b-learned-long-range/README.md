# K20b verification record

**Local pilot only.** The [specification and offline commands](../../docs/k20b-learned-long-range.md) define the test. The corpus archive is external. Start verification with the two read-only commands below at the repository root.

```sh
python results/k20b-learned-long-range/audit.py
python -m training.experiments.k20b.run verify results/k20b-learned-long-range
```

## One seed, two identical learning trajectories per arm

Seed 977, four layers, width 128, 256 updates per arm, 262,144 training targets. The two runs of each arm give exactly the same learning trajectory by the recorded measures, including every loss, final bits digest, scoring and diagnostic arrays. The repeat checks an evaluation optimization. N remains **one**.

| Panel | Control | Treatment | Control minus treatment, bpb |
|---|---:|---:|---:|
| B and C after B, sole primary | 2.999235 | 2.940085 | +0.059150 |
| Persuasion after B | 2.672203 | 2.652169 | +0.020034 |
| Alice after B | 3.326268 | 3.228001 | +0.098266 |
| Emma after A | 3.180303 | 3.145036 | +0.035267 |
| Emma after B | 2.901561 | 2.870505 | +0.031056 |

The final penalty is −0.031056 bpb and excess forgetting is +0.004210. Both are point estimates. The larger improvement on Carroll matters. Persuasion alone fell short of the +0.030 effect size. The pilot cannot establish a confidence bound or predict how the response varies with book selection, width or training duration.

## What the interventions establish

| B+C condition at fixed treatment weights | Full | Slots of age <128 only | Reverse distant value assignments |
|---|---:|---:|---:|
| Trained switches | 2.940085 | 2.987657 | 3.008614 |
| Initial head switches restored | 3.030195 | 3.038153 | 3.034901 |
| Trained head bits shifted within rows | 3.030808 | 3.045217 | — |

Bypass bpb was 3.027895. Truncation cost 0.047572 bpb with the trained head and 0.007958 after reset. The learned interaction was +0.039614, or +0.033163 using the density-preserving shift. Reversing just distant assignments cost 0.068528 trained versus 0.004706 reset. This gives a +0.063822 interaction while preserving attention mass. These differences show sensitivity to correctly associated remote information carried by trained switches. The last interaction exceeds the net gain by 0.004672 bpb. Interacting features and coadaptation mean it is not an additive fraction of the total gain.

Of 8,192 address and 8,192 gate switches, 3,634 and 3,893 respectively differed from initialization. At the final training state, full versus restricted gradients differed by over 1e−10 at 212,992 of 212,992 inspected weights across the four final projections and the head on the first training batch. The separate far-source gradient test checks the two bands and verifies changes to rounded evidence and actual binary decisions.

## Cost and provenance

| Run | Mean control / treated ms | Ratio of means | Mean paired ratio | Ratio of medians | Combined peak B |
|---|---:|---:|---:|---:|---:|
| Original pilot | 159.530 / 167.990 | 1.05303 | 1.05588 | 1.05895 | 912,257,024 |
| Same-seed replay | 159.863 / 170.689 | 1.06772 | 1.07057 | 1.05674 | 911,732,736 |
| Full-width scale | 17,237.341 / 17,690.092 | 1.02627 | 1.02840 | 1.02698 | 5,865,062,400 |

Each step includes loss, backward, voting, AdamW and install. Forward-only ratios of means were 1.05116, 1.08463 and 1.00227 respectively. The replay's forward-only ratio crossed 1.08. The registered cap applies to steps. RAM sums three process peaks. No observed swap or GPU work. The full-width treatment worker peaked at 2,846,957,568 B, which exceeds the product's separate 2 GB release ceiling. This research run does not certify full-width product training.

The independent packed 16-plane scalar probe of the trained width-768 snapshot used 85,200,896 B peak RSS and 1,573,384 B of fixed reader state. All 512 KV outputs were bit-exact against prefill. All dense argmaxes matched, maximum absolute logit error was 0.0000457764 and bpb gap was 0.0000000513. Its training-row score has no role in the primary. The packed input is reproducible from the scale seed.

Development on training bytes exposed a 1.158× step ratio for a full-channel prototype at width 64. The final half-width head at width 128 measured 1.06182× in a synchronized training-only dry run. The protocol uses one third of each K20 stream for the larger model and explicit ablations. Controls and treatment always share exposure at a given geometry.

The original source was pinned at df10ec4 before the held-out pilot. Its complete receipts are preserved in `original/` and at 0ffd492. Repeating the unchanged prefix for all interventions projected 5,737.95 CPU-s, above 5,400. The replay at 77dc658 reuses only the invariant prefix per pair of evaluation rows, with exact equivalence tests. Total measured evaluation CPU fell from 7.5091 s to 4.6769 s. Whole-screen budget checks also charge work between pairs. No change to the training model, gates, seeds, data, barriers or timed work. Scale and native results were carried forward unchanged after checking the source differences. They were run once. The scale worker ran before the initial pilot plan was assembled. Neither the training-only dry run nor the synthetic 32-pair coordinator test is held-out evidence.

Projected screen CPU is 5,053.43 seconds (1.404 h), wall 3,134.41 seconds. Actual timing can vary. No screen has run. Plan hashes and per-receipt SHA-256 checks detect corruption, without authenticating the operator. The unfiltered repository suite has four missing-fixture collection errors. The exclusion audit's 80 failures and four errors match the pinned base by identifier. The lean suite passed 1,115 with 21 skips and 80 deselections. Native checks passed. Of the standalone, device, persistence and update checks, 52 passed and the P3b export-dependent test skipped. K20b preflight passed all 45. See the raw logs, command exits and sorted IDs.
