# Switch-machine readout micro-trial

Mode: **smoke**; paired seeds: **1**.

Intervals: percentile bootstrap of paired seed-level differences (10,000 resamples, fixed bootstrap seed). No CI for a single seed. Ties are incorrect. All scores are full signed scores.

Configuration: `{"correlated_words": 8, "cue_probes": 48, "heldout_per_subtype": 4, "survival_words": 64, "updates": 12}`.

## Delayed held-out top-1 accuracy (primary)

| Seed | FLAT | CMEM | CMEM-PAIRS |
| --- | --- | --- | --- |
| 31000 | 1.00000 | 1.00000 | 1.00000 |

Accuracy difference, paired 95% CI: CMEM − FLAT = +0.00000 (CI unavailable: one seed); CMEM-PAIRS − CMEM = +0.00000 (CI unavailable: one seed); CMEM-PAIRS − FLAT = +0.00000 (CI unavailable: one seed).

### Known post-correction leads (class/subtype order)

| Seed | FLAT | CMEM | CMEM-PAIRS |
| --- | --- | --- | --- |
| 31000 | 56,64,64,64,59,59 | 31,32,31,29,33,32 | 59,62,59,56,63,56 |

## Monotonicity

Falls are measured on affirmative append/seal events; inhibitory seals are re-scored separately.

| Seed | FLAT | CMEM | CMEM-PAIRS |
| --- | --- | --- | --- |
| 31000 | 24 | 0 | 0 |

Fall count difference, paired 95% CI: CMEM − FLAT = -24.00000 (CI unavailable: one seed); CMEM-PAIRS − CMEM = +0.00000 (CI unavailable: one seed); CMEM-PAIRS − FLAT = -24.00000 (CI unavailable: one seed).

| Seed | Arm | Probe × append checks | Probe × seal checks | Inhibitory seal falls |
| --- | --- | --- | --- | --- |
| 31000 | FLAT | 10368 | 198 | 0 |
| 31000 | CMEM | 10368 | 180 | 6 |
| 31000 | CMEM-PAIRS | 10368 | 180 | 6 |

## Survival (initial Δ = 4)

| Seed | FLAT | CMEM | CMEM-PAIRS |
| --- | --- | --- | --- |
| 31000 | survived (final lead 4) | survived (final lead 4) | survived (final lead 4) |

| Seed | FLAT | CMEM | CMEM-PAIRS |
| --- | --- | --- | --- |
| 31000 | 1 | 1 | 1 |

Survival indicator difference, paired 95% CI: CMEM − FLAT = +0.00000 (CI unavailable: one seed); CMEM-PAIRS − CMEM = +0.00000 (CI unavailable: one seed); CMEM-PAIRS − FLAT = +0.00000 (CI unavailable: one seed).

## Correlated shared cue

Exact single-input rival score histograms (score: frequency) and mean score.

| Seed | Arm | Histogram |
| --- | --- | --- |
| 31000 | FLAT | 0: 48 |
| 31000 | CMEM | 0: 47, 2: 1 |
| 31000 | CMEM-PAIRS | 0: 47, 2: 1 |

| Seed | FLAT | CMEM | CMEM-PAIRS |
| --- | --- | --- | --- |
| 31000 | 0.00000 | 0.04167 | 0.04167 |

Mean rival score difference, paired 95% CI: CMEM − FLAT = +0.04167 (CI unavailable: one seed); CMEM-PAIRS − CMEM = +0.00000 (CI unavailable: one seed); CMEM-PAIRS − FLAT = +0.04167 (CI unavailable: one seed).

## Latent-bit variant

Exact single-input rival score histograms (score: frequency) and mean score.

| Seed | Arm | Histogram |
| --- | --- | --- |
| 31000 | FLAT | 0: 44, 408: 4 |
| 31000 | CMEM | 0: 44, 53: 4 |
| 31000 | CMEM-PAIRS | 0: 44, 106: 4 |

| Seed | FLAT | CMEM | CMEM-PAIRS |
| --- | --- | --- | --- |
| 31000 | 34.00000 | 4.41667 | 8.83333 |

Mean rival score difference, paired 95% CI: CMEM − FLAT = -29.58333 (CI unavailable: one seed); CMEM-PAIRS − CMEM = +4.41667 (CI unavailable: one seed); CMEM-PAIRS − FLAT = -25.16667 (CI unavailable: one seed).

## Contamination (subtype 0/0 delayed recall)

| Seed | Clean | Contaminated | Difference |
| --- | --- | --- | --- |
| 31000 | 1.00000 | 0.00000 | -1.00000 |

Contaminated − clean, paired 95% CI: -1.00000 (CI unavailable: one seed)

## Composition

| Seed | FLAT | CMEM | CMEM-PAIRS |
| --- | --- | --- | --- |
| 31000 | 1.00000 | 0.00000 | 1.00000 |

Two weak cues accuracy difference, paired 95% CI: CMEM − FLAT = -1.00000 (CI unavailable: one seed); CMEM-PAIRS − CMEM = +1.00000 (CI unavailable: one seed); CMEM-PAIRS − FLAT = +0.00000 (CI unavailable: one seed).

## Pre-screens

Fanout: refused placement candidates / attempted ranked candidates on legitimate positives. FLAT has no fanout cap; zero attempts/zero rate is a display convention.

| Seed | Arm | Attempts | Refused | Rate | Misses | Consolidations | Copied |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 31000 | FLAT | 0 | 0 | 0.0 | 12 | 0 | 0 |
| 31000 | CMEM | 1286 | 348 | 0.27060653188180406 | 72 | 0 | 0 |
| 31000 | CMEM-PAIRS | 1286 | 348 | 0.27060653188180406 | 72 | 0 | 0 |

| Seed | FLAT | CMEM | CMEM-PAIRS |
| --- | --- | --- | --- |
| 31000 | 0.00000 | 0.27061 | 0.27061 |

Fanout refusal rate difference, paired 95% CI: CMEM − FLAT = +0.27061 (CI unavailable: one seed); CMEM-PAIRS − CMEM = +0.00000 (CI unavailable: one seed); CMEM-PAIRS − FLAT = +0.27061 (CI unavailable: one seed).

Split-pattern recurrence: distance between misses in the same class.

| Seed | Arm | 1 | 4 | 16 | 32 | 33 | 64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 31000 | FLAT | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 31000 | CMEM | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 |
| 31000 | CMEM-PAIRS | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 |

Paired 95% CI, rate difference vs shortest gap within arm:

| Arm | Gap | Difference [95% CI] |
| --- | --- | --- |
| FLAT | 4 | +0.00000 (CI unavailable: one seed) |
| FLAT | 16 | +0.00000 (CI unavailable: one seed) |
| FLAT | 32 | +0.00000 (CI unavailable: one seed) |
| FLAT | 33 | +0.00000 (CI unavailable: one seed) |
| FLAT | 64 | +0.00000 (CI unavailable: one seed) |
| CMEM | 4 | +0.00000 (CI unavailable: one seed) |
| CMEM | 16 | +0.00000 (CI unavailable: one seed) |
| CMEM | 32 | +0.00000 (CI unavailable: one seed) |
| CMEM | 33 | -1.00000 (CI unavailable: one seed) |
| CMEM | 64 | -1.00000 (CI unavailable: one seed) |
| CMEM-PAIRS | 4 | +0.00000 (CI unavailable: one seed) |
| CMEM-PAIRS | 16 | +0.00000 (CI unavailable: one seed) |
| CMEM-PAIRS | 32 | +0.00000 (CI unavailable: one seed) |
| CMEM-PAIRS | 33 | -1.00000 (CI unavailable: one seed) |
| CMEM-PAIRS | 64 | -1.00000 (CI unavailable: one seed) |
