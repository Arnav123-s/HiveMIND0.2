# K23 verification

[Spec](../../docs/k23-architecture-representation.md) · [Source](../../training/experiments/k23/) · [Plan](sizing.json) · [Preflight](preflight.json)

Tested implementation `b4ae58a35008bec41a78d1ed6b8a90bfb23d5f3f` on top of
`bf75b86ef17fb3589b5bf9be56c7b77e0ae8adc0`. The spec and all experimental code
are bound to the pinned inputs by the receipt source SHA-256
`679977a6928fcaabc155988ac468b0bfff01ef0cda1cecdafef0d64185ac65ad`.

**34/34 tests passed, zero skips.** PLAN, PREFLIGHT and VERIFY exited 0.
The full-width probe and both packed decoders passed. SCREEN has not
run. There is no held-out compression or retention result.

### Screen projection

The two off-seed pilots ran on cores 0 and 1 of an AMD EPYC 9V74 80-Core Processor.
Using 128 updates on training text, scaling only the loop by six, then
padding the slower total by 50% gives 49 seconds per arm after rounding up.
With 64 arms on two lanes plus 30 seconds for coordination, the projection
is **0.8794 CPU-hours** (3,166 aggregate CPU seconds), **1,598 seconds wall**,
**1014.32 MiB** aggregate peak RAM and **zero GPU**.
Limits are 1.5 CPU-hours, 4,200 seconds wall, under 10 decimal GB and zero GPU.
The separate preflight took 856.16 CPU seconds and 852.33 seconds wall.

| Preflight comparison | K23 / stock time | Extra peak RSS |
|---|---:|---:|
| 3 × 64 train, context 64 | 1.00445× | +1.309 MiB (pilots) |
| 3 × 64 forward | 1.00490× | same pilots |
| 12 × 768 train, context 512 | 0.99307× | +0.781 MiB |
| 12 × 768 forward | 0.98988× | same workers |
| Packed A, two 512-token decodes | 0.98265× | -0.941 MiB |
| Packed B scalar, two 512-token decodes | 0.99045× | +0.000 MiB |

The largest measured time ratio was 1.00490× (cap 1.08×).
The largest observed RSS increment was +1.309 MiB (cap 16 MiB).
Full-width allocation peaks sampled at step boundaries differed by
+0.022 MiB. These samples can miss transient storage.
The training mixer itself uses one 12 MiB output buffer at 2 × 512
and up to 0.75 MiB of backward scratch. The initial concatenation
implementation could temporarily allocate 24 MiB. I stopped its
preflight during the width probe and reran the complete procedure
after bounding the workspace. The frozen gates stayed unchanged.

### Correctness

The control matched stock and K23 matched an independent stock
pre-hook through 30 updates with reload at 15. All 63 and 511
future cuts, row isolation, future gradients, the truth table,
input and weight gradients, unchanged scoring state and matched
tapes passed. The zero-gradient and suffix tests use the treatment.
The full-width check used two warmups plus eight measured steps
with separate median training and forward ratios.

A reconstructed both dense exports exactly and replayed incremental
logits and KV exactly. Toggling the mixer changed logits while
preserving all cached keys and values at fixed weights. B matched
full versus incremental logits exactly with 24 scalar bitplanes.
Independent FP32 reductions have separate error limits. The largest
absolute differences were 3.8146973e-06 for A full versus incremental (cap 1e−5),
3.8146973e-06 for A versus trainer and 1.1444092e-05 for B versus trainer
(cap 1e−4 each).

### Regression audit

- Lean suite exited 0. 1050 passed, 21 skipped, 80 deselected, 45 warnings in 428.77s (0:07:08)
- Unfiltered K18 base exited 1. 80 failed, 1050 passed, 21 skipped, 45 warnings, 4 errors in 426.63s (0:07:06)
- Unfiltered K23 exited 1. 80 failed, 1050 passed, 21 skipped, 45 warnings, 4 errors in 433.73s (0:07:13)

**Zero new failures.** The unfiltered runs have identical sorted
status and node-ID lines, including the four collection errors.
All 84 match the unchanged tests/LEAN-DESELECT.tsv (68 archived
workflow, 12 data and four pre-existing entries). SHA-256 of the
LF-terminated lines is `71c3dfa4631506a12008149b9035c8ff2ef5d74b8f18f43d841bf1acef3cc1b9`.
The broader suite's skips are independent of the 34 preflight tests.

### Reproduction

Use a clean output directory and the commands in the spec. The
receipts here used Python 3.13.5, torch 2.15.0+cpu and NumPy 2.5.5.
Run `python scripts/lean_tests.py` and
`python -m pytest -q tests --continue-on-collection-errors -p no:cacheprovider`
with the repository dependencies, CPU Torch and single-threaded math.
The original K18 branch was checked separately under the same environment.

```text
verified {"preflight": "92415dd9f42256baf1653d007e6efceb9e94badb0a0671a835a58b830d32db29", "sizing": "0cb34566e129dffaa9aa91ccb24bb8bd0e1bdbf4674cfd533e9ac071b82a32df", "projection": {"cpu_h": 0.8794444444444445, "cpu_s": 3166, "gpu": 0, "jobs": 2, "peak_bytes": 1063591936, "per_arm_s": 49, "wall_s": 1598}}

..............................................................s......... [  6%]
........................................................................ [ 13%]
........................................................................ [ 20%]
........................................................................ [ 26%]
..........ssssssssssssssssss............................................ [ 33%]
........................................................................ [ 40%]
........................................................................ [ 47%]
........................................................................ [ 53%]
........................................................................ [ 60%]
........................................................................ [ 67%]
........................................................................ [ 73%]
........................................................................ [ 80%]
........................................................................ [ 87%]
........................................................................ [ 94%]
.....................s.....s...................................          [100%]
=============================== warnings summary ===============================
tests/test_talk_exam.py: 45 warnings
  /usr/lib/python3.13/multiprocessing/popen_fork.py:67: DeprecationWarning: This process (pid=14848) is multi-threaded, use of fork() may lead to deadlocks in the child.
    self.pid = os.fork()

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
1050 passed, 21 skipped, 80 deselected, 45 warnings in 428.77s (0:07:08)
lean suite: full suite minus 4 files and 80 tests listed in tests/LEAN-DESELECT.tsv
```
