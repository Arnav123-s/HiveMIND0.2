# Switch-machine readout micro-trial

Mode: **smoke**; paired seeds: **1**.

Intervals: percentile bootstrap of paired seed-level differences (10,000 resamples, fixed bootstrap seed). No CI for a single seed. Ties are incorrect. All scores are full signed scores.

Configuration: `{"correlated_words": 8, "cue_probes": 48, "heldout_per_subtype": 4, "survival_words": 64, "updates": 12}`.

## Delayed held-out top-1 accuracy (primary)

| Seed | FLAT accuracy | CMEM accuracy | CMEM-PAIRS accuracy |
| --- | --- | --- | --- |
| 31000 | 1.00000 | 1.00000 | 1.00000 |

Accuracy difference, paired 95% CI: CMEM − FLAT = +0.00000 (CI unavailable: one seed); CMEM-PAIRS − CMEM = +0.00000 (CI unavailable: one seed); CMEM-PAIRS − FLAT = +0.00000 (CI unavailable: one seed).

### Known post-correction leads (class/subtype order)

| Seed | FLAT correction leads | CMEM correction leads | CMEM-PAIRS correction leads |
| --- | --- | --- | --- |
| 31000 | 56,64,64,64,59,59 | 31,32,31,29,33,32 | 59,62,59,56,63,56 |

## Monotonicity

Falls are measured on affirmative append/seal events; inhibitory seals are re-scored separately.

| Seed | FLAT affirmative falls | CMEM affirmative falls | CMEM-PAIRS affirmative falls |
| --- | --- | --- | --- |
| 31000 | 24 | 0 | 0 |

Fall count difference, paired 95% CI: CMEM − FLAT = -24.00000 (CI unavailable: one seed); CMEM-PAIRS − CMEM = +0.00000 (CI unavailable: one seed); CMEM-PAIRS − FLAT = -24.00000 (CI unavailable: one seed).

| Seed | Arm | Probe × append checks | Probe × seal checks | Inhibitory seal falls |
| --- | --- | --- | --- | --- |
| 31000 | FLAT | 10368 | 198 | 0 |
| 31000 | CMEM | 10368 | 180 | 6 |
| 31000 | CMEM-PAIRS | 10368 | 180 | 6 |

## Survival (initial Δ = 4)

| Seed | FLAT survival | CMEM survival | CMEM-PAIRS survival |
| --- | --- | --- | --- |
| 31000 | survived (final lead 4) | survived (final lead 4) | survived (final lead 4) |

| Seed | FLAT survival indicator | CMEM survival indicator | CMEM-PAIRS survival indicator |
| --- | --- | --- | --- |
| 31000 | 1 | 1 | 1 |

Survival indicator difference, paired 95% CI: CMEM − FLAT = +0.00000 (CI unavailable: one seed); CMEM-PAIRS − CMEM = +0.00000 (CI unavailable: one seed); CMEM-PAIRS − FLAT = +0.00000 (CI unavailable: one seed).

## Correlated shared cue

Single-input rival excess scores (integer score units, not accuracy). Histograms include zero scores.

| Seed | Arm | Correlated shared cue excess score histogram (score: frequency) |
| --- | --- | --- |
| 31000 | FLAT | 0: 48 |
| 31000 | CMEM | 0: 47, 2: 1 |
| 31000 | CMEM-PAIRS | 0: 47, 2: 1 |

Pooled score distribution across seeds (each probe counted once):

| Arm | Correlated shared cue probe count | correlated score P10 | correlated mean score | correlated median score | correlated score P90 | correlated max score |
| --- | --- | --- | --- | --- | --- | --- |
| FLAT | 48 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0 |
| CMEM | 48 | 0.00000 | 0.04167 | 0.00000 | 0.00000 | 2 |
| CMEM-PAIRS | 48 | 0.00000 | 0.04167 | 0.00000 | 0.00000 | 2 |

| Seed | FLAT correlated mean rival score | CMEM correlated mean rival score | CMEM-PAIRS correlated mean rival score |
| --- | --- | --- | --- |
| 31000 | 0.00000 | 0.04167 | 0.04167 |

Mean rival score difference, paired 95% CI: CMEM − FLAT = +0.04167 (CI unavailable: one seed); CMEM-PAIRS − CMEM = +0.00000 (CI unavailable: one seed); CMEM-PAIRS − FLAT = +0.04167 (CI unavailable: one seed).

## Latent-bit variant

Single-input rival excess scores (integer score units, not accuracy). Histograms include zero scores.

| Seed | Arm | Latent-bit variant excess score histogram (score: frequency) |
| --- | --- | --- |
| 31000 | FLAT | 0: 44, 408: 4 |
| 31000 | CMEM | 0: 44, 53: 4 |
| 31000 | CMEM-PAIRS | 0: 44, 106: 4 |

Pooled score distribution across seeds (each probe counted once):

| Arm | Latent-bit variant probe count | latent score P10 | latent mean score | latent median score | latent score P90 | latent max score |
| --- | --- | --- | --- | --- | --- | --- |
| FLAT | 48 | 0.00000 | 34.00000 | 0.00000 | 0.00000 | 408 |
| CMEM | 48 | 0.00000 | 4.41667 | 0.00000 | 0.00000 | 53 |
| CMEM-PAIRS | 48 | 0.00000 | 8.83333 | 0.00000 | 0.00000 | 106 |

| Seed | FLAT latent mean rival score | CMEM latent mean rival score | CMEM-PAIRS latent mean rival score |
| --- | --- | --- | --- |
| 31000 | 34.00000 | 4.41667 | 8.83333 |

Mean rival score difference, paired 95% CI: CMEM − FLAT = -29.58333 (CI unavailable: one seed); CMEM-PAIRS − CMEM = +4.41667 (CI unavailable: one seed); CMEM-PAIRS − FLAT = -25.16667 (CI unavailable: one seed).

## Contamination (subtype 0/0 delayed recall)

| Seed | CMEM clean subtype recall | CMEM contaminated subtype recall | Recall difference |
| --- | --- | --- | --- |
| 31000 | 1.00000 | 0.00000 | -1.00000 |

Contaminated − clean, paired 95% CI: -1.00000 (CI unavailable: one seed)

## Composition

| Seed | FLAT composition accuracy | CMEM composition accuracy | CMEM-PAIRS composition accuracy |
| --- | --- | --- | --- |
| 31000 | 1.00000 | 0.00000 | 1.00000 |

Two weak cues accuracy difference, paired 95% CI: CMEM − FLAT = -1.00000 (CI unavailable: one seed); CMEM-PAIRS − CMEM = +1.00000 (CI unavailable: one seed); CMEM-PAIRS − FLAT = +0.00000 (CI unavailable: one seed).

## Pre-screens

Fanout: refused ranked candidate attempts / attempted ranked candidates on legitimate positives. A proposal may encounter multiple refused candidates, or no eligible candidate. FLAT has no fanout cap; zero attempts/zero rate is a display convention.

| Seed | Arm | Candidate attempts | Candidate refusals | Candidate refusal rate | Misses | Consolidations | Copied |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 31000 | FLAT | 0 | 0 | 0.00000000 | 12 | 0 | 0 |
| 31000 | CMEM | 1286 | 348 | 0.27060653 | 72 | 0 | 0 |
| 31000 | CMEM-PAIRS | 1286 | 348 | 0.27060653 | 72 | 0 | 0 |

| Seed | FLAT candidate refusal rate | CMEM candidate refusal rate | CMEM-PAIRS candidate refusal rate |
| --- | --- | --- | --- |
| 31000 | 0.00000 | 0.27061 | 0.27061 |

Fanout refusal rate difference, paired 95% CI: CMEM − FLAT = +0.27061 (CI unavailable: one seed); CMEM-PAIRS − CMEM = +0.00000 (CI unavailable: one seed); CMEM-PAIRS − FLAT = +0.27061 (CI unavailable: one seed).

| Arm | Total candidate refusals | Total candidate attempts | Pooled refused / attempted |
| --- | --- | --- | --- |
| FLAT | 0 | 0 | N/A |
| CMEM | 348 | 1286 | 0.27060653 |
| CMEM-PAIRS | 348 | 1286 | 0.27060653 |

Proposal-level incidence was not stored in this legacy result; candidate counts do not identify distinct proposals.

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
