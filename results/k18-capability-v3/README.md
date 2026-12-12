# K18 design verification

[Protocol](../../docs/k18-capability-v3.md) · [Source and tests](../../training/experiments/k18/)

**Unscored.** All 21 preflight tests, the full-width probe and both packed
decoders passed. The command sequence PLAN, PREFLIGHT, VERIFY exited 0.
No record SCREEN ran. These checks establish feasibility only.

The tested source commit is `2230f8db1ed4dbc53e45aa0f75551eaabd9254a0`. The receipts lock
the same code, upstream blobs, CPU and library versions by digest.
Use a fresh directory to reproduce them on the intended host.

On AMD EPYC 9V45 96-Core Processor, the two-lane SCREEN projects **2,526 CPU seconds
(0.7017 CPU-hours), 1,278 s wall, 891,764,736 bytes
(850.45 MiB) aggregate peak and zero GPU**. The slower of two seed-977
pilots gives 39 seconds per arm after extrapolation and 50% padding.
Preflight itself took 486.03 CPU seconds and 493.61 s wall.
Full-width peak RSS was 1,998,852,096 bytes for the larger worker.

| Matched cost | Time relative to control | Extra peak RSS (MiB) |
|---|---:|---:|
| 3 × 64, train | 1.02425× | +0.383 |
| 3 × 64, forward | 0.99609× | same pilot pair |
| 12 × 768, context 512, train | 0.93073× | +3.059 |
| 12 × 768, context 512, forward | 0.95581× | same full-width pair |
| Packed A, 512 steps | 1.01583× | -1.246 |
| Packed B scalar, 512 steps | 1.00595× | +0.750 |

Full-width sampled live allocation difference was +3.025 MiB.
A control update took 26.76 s versus
20.43 s for its fastest. Treat timing as a budget
check. These few observations cannot establish a speedup.
The small timing comparison alternates warmed blocks. Small RSS comes from
separate pilot workers. Each decoder charged the extra head load twice,
once per run. Engine A's memory reading precedes the independent dense
reconstruction.

Control matched stock and K18 matched an independent stock lookup hook.
Both checks required exact state and logits through 30 steps with reload at 15. All 63 and 511 future cuts,
row isolation and future-gradient checks passed. The six-update full-width
exports passed exact dense reconstruction, A incremental logit and KV replay,
B independent readout and full versus incremental equality. Native FP32
reductions differ. Maximum absolute differences were
4.2915344e-06 for A full versus incremental (limit 1e−5),
4.7683716e-06 for A versus trainer and 6.1988831e-06
for B versus trainer (limit 1e−4 each).

## Regression checks

The repository's lean suite exited 0 with 1050 passed, 21 skipped, 80 deselected, 45 warnings in 365.39s (0:06:05).
Unfiltered pytest exited 2 at four collection errors. With
`--continue-on-collection-errors` it exited 1 with 80 failed, 1050 passed, 21 skipped, 45 warnings, 4 errors in 376.10s (0:06:16).
The exclusion audit exited 1 on K18 and the clean parent `95ad061`.
Both audits and the continued run have identical failed/error IDs, exactly the
84 entries in the unchanged `tests/LEAN-DESELECT.tsv` (68 workflow, 12 data,
four pre-existing). The sorted status and node-ID lines, LF terminated,
hash to `71c3dfa4631506a12008149b9035c8ff2ef5d74b8f18f43d841bf1acef3cc1b9`.

Commands were `python -m pytest -q tests`, the continued version with
`-p no:cacheprovider`, `python scripts/lean_tests.py` and
`python scripts/lean_tests.py --audit`. The legacy generation exam is outside
this experiment. The VERIFY and lean outputs follow.

```text
verified {"preflight": "b13ca494da0a862c99570ea212021bda24ebfdf7d070a270ce5aa6be1cc6b4e0", "sizing": "8b6e0d77f60b286b8ba8b04a61b79a05d091ee41622c7edca2718d9895cf71ec", "projection": {"cpu_h": 0.7016666666666667, "cpu_s": 2526, "gpu": 0, "jobs": 2, "peak_bytes": 891764736, "per_arm_s": 39, "wall_s": 1278}}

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
  /usr/lib/python3.13/multiprocessing/popen_fork.py:67: DeprecationWarning: This process (pid=10331) is multi-threaded, use of fork() may lead to deadlocks in the child.
    self.pid = os.fork()

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
1050 passed, 21 skipped, 80 deselected, 45 warnings in 365.39s (0:06:05)
lean suite: full suite minus 4 files and 80 tests listed in tests/LEAN-DESELECT.tsv
```
