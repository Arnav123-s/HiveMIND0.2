# K15-C1 · Local CPU calibration

[Calibration](calibration.json) · [Pre-flight](preflight.json) ·
[Protocol](../../training/experiments/k15_c1/README.md) ·
[Colab CPU notebook](../../colab/HiveMIND_K15_C1_byte_shift.ipynb)

## Current SCREEN plan

[Live pre-flight](text-screen/preflight.json) · [Verified sizing](text-screen/sizing.json)

**Six matched pairs** test B compression only. The one-sided paired t test
has 86.02% power to detect a 0.030 bpb reduction against zero, using the
larger measured B SD (0.02303 independent vs 0.01323 matched). Five pairs
give 77.08%. The 12 workers reserve 1.20 CPU-h and 2,160 s on two cores.
Post-task A/B retention, timing and RAM remain safeguards. Copy and reverse
accuracy and the worst seed are descriptive. SCREEN has not run.

Live pre-flight passed 9/9 tests in a 319.18 s CPU-only run including
the full-width and packed-engine checks. Text and task training ran at
1.0012× and 1.0392×, full-width training at 1.0210×, forward at 1.0196×
and packed decode at 1.0141×. Maximum logit errors were 5.25e−6 for Python
and zero for C++. RSS changed by −136 KiB in training and zero in decode.
The two separate resume and budget tests passed. The notebook restored
the same code and verified the plan locally with SCREEN disabled.

## Historical calibration at `33acf98`

The following results and the original receipts document the superseded
joint rule. Its matched pilot estimate was 783 pairs and its A/A lock was
2,455 pairs. The new plan uses the raw pilot measurements only.

### Accuracy by seed

Each cell gives copy / reverse / macro accuracy in percent on the same 1,000
copy and 1,048 reverse items. Model initialization, vote RNG, training batches
and evaluation panels match between the two rightmost accuracy columns. Seed s indexes the task RNG seeded at s+20000.

| Seed s | Control s | Control s+50000 | C1 s+50000 | Matched macro Δ (pp) |
|---:|---:|---:|---:|---:|
| 101 | 73.70 / 39.03 / 56.36 | 37.50 / 25.19 / 31.35 | 97.90 / 94.75 / 96.33 | +64.98 |
| 202 | 99.90 / 96.76 / 98.33 | 28.00 / 14.41 / 21.20 | 87.50 / 74.52 / 81.01 | +59.81 |
| 303 | 99.90 / 97.04 / 98.47 | 36.40 / 18.89 / 27.65 | 87.00 / 76.81 / 81.91 | +54.26 |
| 404 | 96.80 / 50.57 / 73.69 | 39.00 / 17.18 / 28.09 | 99.00 / 96.37 / 97.69 | +69.60 |
| 505 | 31.20 / 17.37 / 24.28 | 97.00 / 92.84 / 94.92 | 83.20 / 82.35 / 82.77 | -12.15 |

The largest adjacent gap in the ten sorted control macro scores is
25.02 pp. It separates 5 runs at 21.20–31.35%
from 5 at 56.36–98.47%. This is a descriptive split.
Ten observations cannot establish population bimodality. All five independent control pairs cross the split.
In the matched pairs four low-scoring controls gain 54–70 pp, while seed
505's high-scoring alternate control loses 12.15 pp. With four low controls
and one high control the pilot estimate is especially sensitive to that seed.

Within each pair the data are identical. The A/A differences measure sensitivity to independent
initialization and vote randomness. Matching also holds those sources fixed
and allows the shift itself to change the training trajectory.

| Paired sample SD | Independent A/A | Matched C1 vs control |
|---|---:|---:|
| Copy (pp) | 56.6343 | 32.2003 |
| Reverse (pp) | 64.0191 | 35.5390 |
| Macro (pp) | 59.7551 | 33.7224 |
| B gain (bpb) | 0.023027 | 0.013229 |

The matched marginal 80% minima are 4 pairs for +0.030 bpb and
783 for +3 pp. At 783 pairs the joint power lower bound is
80.01978% using the same one-sided noncentral t calculation
against zero. These counts depend on the estimated SDs. They cannot guarantee
a PASS at the exact effect bars. The pilot never supplies SCREEN observations.

The ten controls averaged 2.46992 bpb on Persuasion after text, 63.94%
copy, 46.93% reverse and 55.43% macro. After task training, Emma
went from 2.7411 to 10.6644 bpb and Persuasion to 10.6037 bpb.

### Historical live execution

CPU only. The 15 fresh workers took 329.08 s elapsed (1245.06 CPU-seconds
in aggregate). The slowest worker took 121.12 s against the 360 s limit.
The expanded run exceeded the original five-minute overall target.
The separate pre-flight took 313.00 s. All eight tests passed on pinned
core 2, with the same core selection as the original receipt. The first local
attempt on core 4 exceeded the forward cap at 1.0565×. No limit changed.

| Check | Observed | Cap |
|---|---:|---:|
| Small text / task updates | 0.9946× / 1.0415× | 1.08× |
| Small prefill | 1.0374× | 1.05× |
| 12 × 768 updates | 0.9778× | 1.08× |
| Packed C++ decode | 1.0113× | 1.05× |
| Python / C++ max logit error | 5.25e-6 / 0 | 1e-5 |
| Training / decode RSS change | −8 KiB / 0 | +16 MiB |

Full-width training peaked at 2,043,822,080 bytes with zero swap. The packed
engines used the actual five-step control export. Colab was not rerun.
