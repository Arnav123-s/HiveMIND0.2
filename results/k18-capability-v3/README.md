# K18 review patch verification

[Protocol](../../docs/k18-capability-v3.md) · [Source and tests](../../training/experiments/k18/) · [Plan](sizing.json) · [Preflight](preflight.json)

PLAN, PREFLIGHT and VERIFY exited 0. All **29/29 tests** passed.
The full-width probe and both packed decoders passed. SCREEN remains unscored.
No held-out quality verdict was produced.

| Projected SCREEN | Estimate | Limit |
|---|---:|---:|
| Aggregate CPU | 2,270 s (0.6306 CPU-h) | 1.5 CPU-h |
| Wall | 1,150 s | 4,200 s |
| Aggregate peak RAM | 891,723,776 bytes (850.41 MiB) | <10 decimal GB |
| GPU | 0 | 0 |

On AMD EPYC 9V45 96-Core Processor, the two seed-977 pilots ran concurrently
on CPUs 0 and 1. The last worker reached the barrier at 4.963879 s.
The first forward warmup began no earlier than 4.963964 s. Scaling just the
128-update loop by six and padding the slower total by 50% gives
35 seconds per arm after rounding up. Preflight itself used
615.35 CPU seconds and 610.67 s wall.

| Matched cost | K18/control time | Extra peak RSS |
|---|---:|---:|
| 3 × 64 train | 0.99822× | +0.293 MiB (pilot pair) |
| 3 × 64 forward | 1.00545× | same pilots |
| 12 × 768 train, context 512 | 1.00509× | +2.957 MiB |
| 12 × 768 forward, context 512 | 1.00386× | same workers |
| Packed A, 512 tokens | 1.00887× | -3.523 MiB |
| Packed B scalar, 512 tokens | 0.98686× | +0.746 MiB |

Tiny timing alternates warmed blocks on one core. Both full-width ratios use
eight measured steps per arm after two warmups. The full-width peak RSS was
1,998,876,672 bytes for the larger worker. The difference in live
allocation peaks sampled at step boundaries was +3.027 MiB. These
samples can miss transient allocations. Linux high-water RSS covers the
whole worker lifetime. The timing checks test compliance with the cap.

Control matched stock and K18 matched an independent stock lookup hook
through 30 updates, including reload at 15. All 63 and 511 future cuts,
row isolation and future-gradient checks passed. The zeroed scores
matched a direct lookup, final normalization and output projection on
training bytes for both arms. The model and trainer fingerprints stayed
unchanged.

Both ten-update exports passed the exact readout and causality checks,
A dense reconstruction, A incremental logit and KV replay, B independent
readout and B full versus incremental equality. The largest native FP32
absolute differences were 3.3378601e-06 for A full versus incremental
(limit 1e−5), 3.8146973e-06 for A versus trainer and
1.1444092e-05 for B versus trainer (limit 1e−4 each).

## Regression checks

- `python scripts/lean_tests.py` exited 0 with 1050 passed, 21 skipped, 80 deselected, 45 warnings in 331.13s (0:05:31).
- `python -m pytest -q tests --continue-on-collection-errors -p no:cacheprovider`
  exited 1 with 80 failed, 1050 passed, 21 skipped, 45 warnings, 4 errors in 337.52s (0:05:37).

All 84 failure and error IDs matched the unchanged `tests/LEAN-DESELECT.tsv`
and the clean-base audit recorded at `a578149` (68 workflow, 12 data, four
pre-existing). Sorted status and node-ID lines with LF endings have SHA-256
`71c3dfa4631506a12008149b9035c8ff2ef5d74b8f18f43d841bf1acef3cc1b9`. No new failures.

## Reproduction

The receipts bind the runner in this commit and the pinned upstream blobs
to source SHA-256 `c45e8736c3d3a03fa1feb0ce6d1bce94b83e52fbf2add75227beff5b712cb94d`.
Use the protocol's commands in a fresh directory on the intended host.
The original design receipts remain in Git at `a578149`.

VERIFY and lean suite output follow.

```text
verified {"preflight": "a01354eb25c5ebe273b310ce246685c8f2149d6b3ca95798d053a53199f969d4", "sizing": "9ee5b61e30d9d05b9139f6623c0b01955cbd0ebe85f1409d2610b271ff6e6ca4", "projection": {"cpu_h": 0.6305555555555555, "cpu_s": 2270, "gpu": 0, "jobs": 2, "peak_bytes": 891723776, "per_arm_s": 35, "wall_s": 1150}}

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
  /usr/lib/python3.13/multiprocessing/popen_fork.py:67: DeprecationWarning: This process (pid=4106) is multi-threaded, use of fork() may lead to deadlocks in the child.
    self.pid = os.fork()

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
1050 passed, 21 skipped, 80 deselected, 45 warnings in 331.13s (0:05:31)
lean suite: full suite minus 4 files and 80 tests listed in tests/LEAN-DESELECT.tsv
```
