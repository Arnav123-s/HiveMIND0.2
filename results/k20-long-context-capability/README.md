# K20 preflight record

**Ready for review. No quality screen.** All 23 tests passed. Full-width and packed probes passed. PLAN and VERIFY passed. The projected screen uses 1.1100 CPU-hours (3,996 CPU-s), 2,028 s wall, 893,837,312 bytes (852.43 MiB) aggregate peak RSS and zero GPU. No measured held-out gain or retention verdict.

[Protocol and commands](../../docs/k20-long-context-capability.md) · [Implementation](../../training/experiments/k20) · [Preflight](preflight.json) · [Plan](sizing.json)

## Reproduction

AMD EPYC 9V74 80-Core Processor, Linux, CPUs [2, 3], one Torch thread per arm. Python 3.13.5, PyTorch 2.15.0+cpu, NumPy 2.5.5, g++ 14.2.0. Used the pinned K13 ZIP via `K13_ARCHIVE`. The runner checks the data, sources, compiler, compiled operator, CPU, affinity and receipt digests. Use a new directory for a new preflight. Receipts here describe the review environment.

- Preflight SHA-256 field `f658e813c5d8d692be3f122fc0b8763ab8429873c915825410c1bf6dc41926fd`
- Plan SHA-256 field `26672448ea5d61b4ca4ba312011c9616a683f16c81b3e0144a3ffc99b8e1e2bd`
- Packed weights SHA-256 `66ed6ea1db056476cac666bb87f9a54f2d6e6ef6948f8a1da1e9ba6bf40dc782`
- The preflight itself used 782.45 CPU-s and 744.92 seconds wall. The screen projection separately pads the slower pilot extrapolation to 82 s per arm and adds 60 s per budget.

## Timed work at 512

| Warm workload | Control | K20 | Ratio |
|---|---:|---:|---:|
| Width 64, 96 updates | 5.92697 s | 6.15096 s | 1.03779× |
| Width 64, 384 forwards | 3.12518 s | 3.15917 s | 1.01087× |
| Width 768, four updates | 114.77031 s | 107.14603 s | 0.93357× |
| Width 768, 32 forwards | 45.39976 s | 45.31631 s | 0.99816× |
| A, 4 × prefill | 16.69244 s | 16.48958 s | 0.98785× |
| A, 4 × 32 incremental steps | 1.72549 s | 1.72670 s | 1.00070× |
| B, 2 × prefill | 16.58723 s | 16.28972 s | 0.98206× |
| B, 2 × 32 incremental steps | 1.47477 s | 1.46602 s | 0.99407× |

Paired peak RSS differences in MiB were +0.371 and +0.633 on the pilots, +0.020 at width 768, +7.047 on A and +0.004 on B. The full-width sampled allocation change was -0.003 MiB. Largest full-width training worker before export was 1,996,943,360 bytes. No observed swap. These are host-specific measurements. The same ceilings remain binding during SCREEN.

### Timing amendment before any quality run

The first complete preflight missed the full-width forward cap at 1.084584×. Its raw measurements are retained in `initial-timings.json`. Eight timed forwards per arm were interspersed with expensive training steps. The added matcher alone took about 38 microseconds on the 512-byte probe row (median of 20 blocks of 100). That measurement isolates the operation and cannot waive the end-to-end gate.

The new protocol warms both models after training and interleaves 32 individually timed matched forwards per arm without updates between them. The table uses the entire new run. The timing amendment left the model, evaluation, statistical lines and 1.08× gate unchanged. Absolute timing is host dependent. An earlier development probe exposed export contention, so both full workers now wait at a barrier before export.

## Correctness

The off and on arms each matched their independent reference logits and state through 30 updates, including step-15 reload. All 511 future cuts, 512 incremental offsets, future gradients and row isolation passed. The trained control checkpoint was exported once for both engines. A reconstructed the dense checkpoint logits exactly. Both readers passed cache poisoning and reset. A's KV replay and B's full versus split responses were exact.

K20 changed 107 logits in the shared 512-byte fixture. Every native correction matched the byte-search oracle bitwise. The C++ and PyTorch operators gave identical results on a common input. Native A (avx512) and B (scalar, 24 planes) matched all 512 PyTorch argmaxes off and on. Maximum native logit differences from dense across both conditions were 2.86102295e-06 for A and 4.76837158e-06 for B. A mixed-shape drift was 3.81469727e-06. The native kernels have different reductions.

## Repository tests

| Command | Exit | Result |
|---|---:|---|
| `python scripts/lean_tests.py` | 0 | 1050 passed, 21 skipped, 80 deselected, 45 warnings in 445.90s (0:07:25) |
| `python -m pytest -q tests` | 2 | 4 errors in 7.16s |
| `python -m pytest -q --continue-on-collection-errors tests` | 1 | 80 failed, 1050 passed, 21 skipped, 45 warnings, 4 errors in 450.68s (0:07:30) |
| `python scripts/lean_tests.py --audit` | 1 | 80 failed, 4 errors in 13.97s |
| Same audit on unchanged main 95ad061 | 1 | 80 failed, 4 errors in 13.37s |

The failing IDs match the base exclusion audit exactly. Three collection errors need the archived grow workflow, one needs the absent retained-skills data. No exclusions or production paths changed. The separate synthetic coordinator check exercised all 48 receipt writes, two-lane barriers and budget stops without scoring either book.
