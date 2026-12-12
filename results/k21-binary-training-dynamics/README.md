# K21 verification

[Spec](../../docs/k21-binary-training-dynamics.md) · [Training change](../../training/experiments/k21/dynamics.py) · [Preflight](preflight.json) · [Frozen plan](sizing.json)

**No scored screen.** No held-out effect or retention conclusion.

## Checks

PLAN, PREFLIGHT and VERIFY exited 0. **32/32 passed, zero skips**. This counts 29 unit and protocol tests, two live pilot pairs and one full-width exercise. The live pairs used seeds 977 and 983, 96 updates per book, and scored only training bytes for cost. The operator agreed exactly with the independent transition calculation and control matched stock for 30 updates, including a reload after 15. Final switch hashes differed between arms. At widths 64 and 768 the decoder remained stock. Tests covered every future cut at lengths 64 and 512 at small width, future gradients and row isolation. Full-width workers verified the round trip of 84,934,656 bits and exact weights and logits after reconstruction.

During development, two tests used the rounded decimal literal 0.8 as their expected value. Evaluating the registered FP32 operations yields 0.7999999523162842, one representable step lower. The corrected fixtures require exact equality. No optimizer or gate changed.

INTEL(R) XEON(R) PLATINUM 8573C, one CPU thread on logical core 0, Linux, Python 3.13.5, Torch 2.15.0+cpu, NumPy 2.5.5. The preflight receipt digest is `b454856b52f3e8a352ca3dae0d10055e291ca71daf961769b64f6287435effb4`. The plan digest is `66d5fc790c64be647edd43934423b9b7ad4499353385a962210bc104e4f1c931`.

## Cost on this host

| Measurement | Control | K21 | Ratio |
|---|---:|---:|---:|
| Width 64, pooled train | 16.065513 s | 15.274369 s | 0.95076× |
| Width 64, pooled forward | 0.599024 s | 0.594260 s | 0.99205× |
| Width 768, median train | 25.405809 s | 27.111460 s | 1.06714× |
| Width 768, median forward | 1.003264 s | 0.993763 s | 0.99053× |

Paired peak RSS increments were -0.176 and -0.461 MiB on the timing pilots and +0.078 MiB at width 768. No observed swap. Full-width resident tensor storage was 856,093,260 bytes in each arm. The 1.08× timing and 16 MiB incremental peak ceilings remain binding in the screen. Ratios below one may reflect host variation.

The slower projected pair took 74.108 s before padding. Scale training time only, keep all startup, scoring on training bytes, timing and teardown, then multiply by 1.35 and round up to 101 s. For 24 serial pairs add 60 s to give **2,484 CPU s (0.6900 CPU-hours), 2,484 s wall, 856.18 MiB projected combined peak and zero GPU**. Caps are 5,400 CPU s, 4,200 s wall, under 10 decimal GB combined and zero GPU. Preflight itself took 697.40 CPU s and 701.36 s wall, outside that projection.

## What changed at a fixed optimizer state

A separate explanatory probe applied the two transitions at each of 128 stock steps on Emma (seed 977), using identical gradients, evidence, scales and rounding uniforms. Only stock advanced. Of 106,470 stock flips, 103,976 were common and 2,494 were absent under K21. Another 2,750 appeared only under K21. Across all steps K21 would make 0.24% more flips while reducing the sum of squared switch displacements from 5,073.15 to 5,018.99 (−1.07%). This holds the float parameters fixed within each comparison. It measures a one-step effect, with no estimate of the compression benefit after the trajectories diverge.

[Diagnostic code](vote_audit.py) · [Training-only counts](vote_audit.json)

## Regression checks

| Suite | Exit | Result |
|---|---:|---|
| Base 95ad061, full | 1 | 80 failed, 1050 passed, 21 skipped, 45 warnings, 4 errors in 454.38s (0:07:34) |
| K21, full | 1 | 80 failed, 1050 passed, 21 skipped, 45 warnings, 4 errors in 580.77s (0:09:40) |
| K21, lean | 0 | 1050 passed, 21 skipped, 80 deselected, 45 warnings in 467.17s (0:07:47) |

**Zero new failures.** Both full runs produced the same 84 status and test ID pairs. All appear in `tests/LEAN-DESELECT.tsv` (68 workflow, 12 Drive data, four prior issues). SHA-256 of sorted status and node ID lines with LF endings was `71c3dfa4631506a12008149b9035c8ff2ef5d74b8f18f43d841bf1acef3cc1b9`. Suite skips are separate from K21's zero-skip preflight.

From the repository root, set K13_ARCHIVE to the pinned ZIP for offline execution. See the spec for the fresh-directory commands. Verify existing local receipts only on the matching runtime.

```sh
python training/experiments/k21/run.py VERIFY --out results/k21-binary-training-dynamics
python results/k21-binary-training-dynamics/vote_audit.py
python -m pytest -q tests --continue-on-collection-errors -p no:cacheprovider
python scripts/lean_tests.py
```
