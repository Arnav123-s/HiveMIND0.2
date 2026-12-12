# K17 design verification

[Spec and commands](../../docs/k17-capability-v2.md) · [Implementation](../../training/experiments/k17/)

**Unscored.** All 17 preflight tests and the full-width and packed engine probes
passed. No SCREEN was launched. The comparison uses the text protocol from
`876f661` through B-end. The source digest and package versions are in the receipts.

| Check | Time / control | Extra peak RSS (MiB) |
| --- | ---: | ---: |
| Screen-size training | 0.99675 | -0.4883 |
| Screen-size forward | 1.00613 | Same isolated workers |
| 12 × 768 training | 1.01223 | -0.0391 |
| Packed scalar decode | 1.00253 | +0.0156 |

Small timing uses interleaved matched updates and forwards. Small RSS comes from
separate 128-step workers. Both packed engines used the same table hash. Scalar
split parity was exact. Engine A reproduced its KV state and logits exactly from
the exported table. The maximum native full-versus-incremental FP32 difference
in A was 2.86102295e-06.

Two-lane projection on AMD EPYC 9V45 96-Core Processor is 426 aggregate CPU seconds
(0.1183 CPU-h), 228 wall seconds, 891,461,632 bytes peak and 0 GPU.
The separate live preflight used 253.440 CPU seconds and 253.754 wall
seconds. The full-width control peaked at 1,996,451,840 bytes.
Run PREFLIGHT, PLAN and VERIFY in a fresh output directory for a new host.

## Verification record

- `python training/experiments/k17/run.py` with PREFLIGHT, PLAN and VERIFY
  (same `--out`, two lanes) each exited 0. VERIFY output follows.
- `python -m pytest -q tests` exited 2 during collection on the four files
  the repository documents in [LEAN-DESELECT.tsv](../../tests/LEAN-DESELECT.tsv).
  The old workflows are archived and the work-order fixture is absent.
- `python scripts/lean_tests.py` exited 0. Combined output follows.
- `python scripts/lean_tests.py --audit` ran the excluded set separately and
  exited 1 on this branch and an independent clean checkout of `95ad061`.
  Both identified the same 80 failed tests and four collection errors. All
  84 IDs matched the unmodified list (68 workflow, 12 data and 4 pre-existing).
  Sorted status and node ID lines with LF endings had SHA-256
  `71c3dfa4631506a12008149b9035c8ff2ef5d74b8f18f43d841bf1acef3cc1b9` on both checkouts.

```text
verified {"preflight": "7ca4c60b23ca58593f9dafce81ca395081b10f572c27d9ac3cad25b1356a5f60", "sizing": "ec7125a3fe434e835a641eab6e97b266aabc54381b13ccbddc58812d14a96d50", "projection": {"cpu_h": 0.11833333333333333, "cpu_s": 426, "gpu": 0, "jobs": 2, "peak_bytes": 891461632, "per_arm_s": 33, "wall_s": 228}}
```

```text
lean suite: full suite minus 4 files and 80 tests listed in tests/LEAN-DESELECT.tsv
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
  /usr/lib/python3.13/multiprocessing/popen_fork.py:67: DeprecationWarning: This process (pid=3867) is multi-threaded, use of fork() may lead to deadlocks in the child.
    self.pid = os.fork()

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
1050 passed, 21 skipped, 80 deselected, 45 warnings in 333.59s (0:05:33)
```
