# K15-C1 · Local CPU build receipt

**Pre-flight passed. CALIBRATE completed in 222.39 seconds elapsed on CPU.**
Ten independent control runs consumed 844.75 CPU-seconds in aggregate.
Five pairs ran concurrently, each on one pinned logical core with one Torch
thread. No GPU was used. The separate pre-flight took 336.56 seconds.

[Calibration and lock](calibration.json) · [Pre-flight measurements](preflight.json) ·
[Protocol and commands](../../training/experiments/k15_c1/README.md) ·
[CPU notebook](../../colab/HiveMIND_K15_C1_byte_shift.ipynb)

| Check | Observed | Cap |
|---|---:|---:|
| Small text updates | 0.9882× | 1.08× |
| Small task updates | 0.9932× | 1.08× |
| Small prefill | 1.0299× | 1.05× |
| 12 × 768 updates | 1.0240× | 1.08× |
| Packed C++ decode | 1.0120× | 1.05× |
| Python packed max logit difference | 0.00000525 | 0.00001 |
| C++ packed max logit difference | 0 | 0.00001 |
| Training peak RSS increment | 40 KiB | 16 MiB |
| Packed C++ peak RSS increment | 0 | 16 MiB |

All eight harness tests passed. Full-width training peaked at 2,093,494,272
bytes with zero swap. The engine check used the actual five-step control export.
The separate session driver passed its interruption and integrity test on
synthetic rows. The repository lean suite returned 1,050 passed, 21 skipped,
80 deselected. The full suite as originally invoked could not collect tests
that reference the archived grow workflow.

## The control spread makes a short screen impractical

| Metric | Ten-control mean | Paired SD | Individual pairs for 80% detection |
|---|---:|---:|---:|
| Persuasion after text | 2.46992 bpb | 0.02303 bpb | 6 |
| Copy/reverse macro | 55.434% | 59.755 pp | 2,455 |
| Copy | 63.940% | 56.634 pp | — |
| Reverse | 46.927% | 64.019 pp | — |

The task score varied from 21.20% to 98.47% even though the evaluation panel
was identical. The five paired macro differences spanned −77.12 to +70.64 pp.
The locked design requires **2,455 pairs** for an estimated joint detection
power lower bound of 80.011% against zero under the paired t model. This is
a planning estimate based on just five independently initialized control pairs.
A same-initialization treatment comparison can have different variance. The
3.162 pp sampling guard is applied as a negative floor on each component gain.
KILL requires the upper confidence limit to fall below that floor.

The control mean on Emma went from 2.7411 bpb after Persuasion to 10.6644 after
the task. Persuasion rose from 2.4699 to 10.6037 bpb. These are replay-off
baselines. No treatment quality comparison was run.

At calibration throughput a complete screen would take about 30 hours elapsed
on this host (222.39 × 2,455 / 5 seconds). Colab may be slower. SCREEN is off
by default. The notebook supports persistence between sessions on matching
hosts. No interim quality decision or reduced seed list is authorized by this lock.
