# Fractal Round 7 — scale, noise, roughness and seams

Base: `ddfee5ebd812edb3042eeab075f7eeb198f058d1` (`codex/fractal-round6`); branch: `codex/fractal-round7`. Standalone measurement; no generation-path change.

## Fixed representation and scoring

At side N the transform stores the 2N−1 boundary bits (X₀₀, then first-row and first-column XOR differences) and row-major interior ones of the mixed XOR difference D. Reconstruction integrates the boundary and uses X(i,j) = X(i−1,j) XOR X(i,j−1) XOR X(i−1,j−1) XOR D(i,j).

- D empty: prefix `10` and all 2N−1 boundary bits (2N+1 bits total).
- D nonempty: prefix `11`, one nonzero-boundary flag, optional full boundary, 3-bit Rice parameter k (0…7, minimize true gap length and choose smaller k on ties), and Rice words for the gaps before each D one. A word costs floor(gap/2ᵏ)+1+k bits. The gap starts from previous position −1; no trailing zeros or end marker.
- Fallback: prefix `0` plus one flat packed count array, at coarse-first scales 0, 1 or 2. Its charged width is 1 + (2ˢ)² × bit_length((N/2ˢ)²). Scales are numbered 0 (whole grid) to log₂(N) (raw cells). A scored scale requires every aligned count to be exactly recoverable.
- The indexed slot supplies the exact logical record length and N externally, just as in round 6. For the fallback, length identifies its level; count fields sum to all coarser levels. Finer unknowns are never guessed: forced exact counts from saturated blocks are checked but, as in round 6, extra complete scales beyond the nominated fallback point are not scored.
- The actual round-6 whole-budget multiple-choice DP chooses one record per pattern, maximizing total nominal exact scales; ties minimize used bits, then lexicographic option indices (plaquette, F0, F1, F2). No class quotas or greedy choices.

**Exactness is a build invariant**, not a metric to trade for compression: every plaquette candidate (selected or not) is decoded from its genuine bit string, compared cell by cell, and independently checked at every aligned scale. Every identifiable fallback count is also checked against the source, and ambiguous finer counts remain absent rather than inexact. A mismatch aborts the build.

## Part A — Does the margin survive scale?

Standard seed: `20261212`. Shuffle 16 parity and 16 clumped labels once using the round-2 seed; consume draws for each label in arrival order, exactly as round 6.

- **Parity:** Draw N-1 independent row generator bits (first row bit fixed to 0) and N independent column generator bits; X_ij = r_i XOR c_j.
- **Clumped:** Draw 1..3 rectangles, uniformly drawing two distinct boundary coordinates per axis from 0..N inclusive, and fill their union with ones; zeros elsewhere. This is the unchanged round-2 clumped generator, sampled directly at N, not resized pixels.
- **Budget:** 2560 * (N/16)^2 = 10*N^2 bits for the entire 32-pattern stream (5/16 bit per pattern-cell).

The 16×16 control exactly reproduces every inherited round-6 standard measurement, including the stream, each candidate, allocation, and charges. No generator draws or representation parameters are tuned to fit the larger budgets.

| Size | Number of scales | Exact pattern-scales / possible | Used / budget (bits) | Unused bits | Budget used | Mean clumped &#124;D&#124; | Plaquette candidates exactly decoded |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16×16 (control) | 5 | 160/160 | 1,484/2,560 | 1,076 | 57.96875% | 5.3125 | 32/32 |
| 32×32 | 6 | 192/192 | 2,231/10,240 | 8,009 | 21.787109% | 6.25 | 32/32 |
| 64×64 | 7 | 224/224 | 4,050/40,960 | 36,910 | 9.887695% | 9.125 | 32/32 |

**Finding:** on the unchanged rectangle-union stream, the full-resolution plaquette allocation fits at both larger sizes; the fraction of the area-scaled budget spent falls. The margin grows rather than disappears. There is no preassigned score line. Fixed rectangle count means the number of corners does not grow in proportion to area; this is not yet a claim about scale-dependent texture or natural images.

### 32×32 per-pattern options

Aligned block sides (coarse to fine): 32, 16, 8, 4, 2, 1 pixels; **6 scales**. All plaquette records together cost 2,231 bits.

Candidates: P = full plaquette; F0/F1/F2 = complete-level fallback (respectively 1/2/3 nominal exact scales). Chosen bits include tags. The JSON additionally records boundary flag, Rice parameter, exact scale indices for every option, and any saturated-count extra complete scales.

| Index | Family | &#124;D&#124; | P bits | F0 bits | F1 bits | F2 bits | DP choice | Chosen bits | Exact scales |
|---:|---|---:|---:|---:|---:|---:|---|---:|---:|
| 0 | clumped | 9 | 141 | 12 | 37 | 113 | plaquette_low_curvature | 141 | 6 |
| 1 | parity | 0 | 65 | 12 | 37 | 113 | plaquette_flat | 65 | 6 |
| 2 | parity | 0 | 65 | 12 | 37 | 113 | plaquette_flat | 65 | 6 |
| 3 | clumped | 10 | 143 | 12 | 37 | 113 | plaquette_low_curvature | 143 | 6 |
| 4 | clumped | 8 | 70 | 12 | 37 | 113 | plaquette_low_curvature | 70 | 6 |
| 5 | clumped | 4 | 42 | 12 | 37 | 113 | plaquette_low_curvature | 42 | 6 |
| 6 | parity | 0 | 65 | 12 | 37 | 113 | plaquette_flat | 65 | 6 |
| 7 | parity | 0 | 65 | 12 | 37 | 113 | plaquette_flat | 65 | 6 |
| 8 | parity | 0 | 65 | 12 | 37 | 113 | plaquette_flat | 65 | 6 |
| 9 | clumped | 8 | 75 | 12 | 37 | 113 | plaquette_low_curvature | 75 | 6 |
| 10 | clumped | 4 | 43 | 12 | 37 | 113 | plaquette_low_curvature | 43 | 6 |
| 11 | parity | 0 | 65 | 12 | 37 | 113 | plaquette_flat | 65 | 6 |
| 12 | parity | 0 | 65 | 12 | 37 | 113 | plaquette_flat | 65 | 6 |
| 13 | clumped | 6 | 118 | 12 | 37 | 113 | plaquette_low_curvature | 118 | 6 |
| 14 | clumped | 4 | 44 | 12 | 37 | 113 | plaquette_low_curvature | 44 | 6 |
| 15 | parity | 0 | 65 | 12 | 37 | 113 | plaquette_flat | 65 | 6 |
| 16 | parity | 0 | 65 | 12 | 37 | 113 | plaquette_flat | 65 | 6 |
| 17 | parity | 0 | 65 | 12 | 37 | 113 | plaquette_flat | 65 | 6 |
| 18 | parity | 0 | 65 | 12 | 37 | 113 | plaquette_flat | 65 | 6 |
| 19 | parity | 0 | 65 | 12 | 37 | 113 | plaquette_flat | 65 | 6 |
| 20 | clumped | 12 | 98 | 12 | 37 | 113 | plaquette_low_curvature | 98 | 6 |
| 21 | clumped | 8 | 73 | 12 | 37 | 113 | plaquette_low_curvature | 73 | 6 |
| 22 | clumped | 6 | 122 | 12 | 37 | 113 | plaquette_low_curvature | 122 | 6 |
| 23 | clumped | 1 | 17 | 12 | 37 | 113 | plaquette_low_curvature | 17 | 6 |
| 24 | parity | 0 | 65 | 12 | 37 | 113 | plaquette_flat | 65 | 6 |
| 25 | clumped | 8 | 75 | 12 | 37 | 113 | plaquette_low_curvature | 75 | 6 |
| 26 | clumped | 4 | 43 | 12 | 37 | 113 | plaquette_low_curvature | 43 | 6 |
| 27 | parity | 0 | 65 | 12 | 37 | 113 | plaquette_flat | 65 | 6 |
| 28 | parity | 0 | 65 | 12 | 37 | 113 | plaquette_flat | 65 | 6 |
| 29 | clumped | 4 | 43 | 12 | 37 | 113 | plaquette_low_curvature | 43 | 6 |
| 30 | parity | 0 | 65 | 12 | 37 | 113 | plaquette_flat | 65 | 6 |
| 31 | clumped | 4 | 44 | 12 | 37 | 113 | plaquette_low_curvature | 44 | 6 |

### 64×64 per-pattern options

Aligned block sides (coarse to fine): 64, 32, 16, 8, 4, 2, 1 pixels; **7 scales**. All plaquette records together cost 4,050 bits.

Candidates: P = full plaquette; F0/F1/F2 = complete-level fallback (respectively 1/2/3 nominal exact scales). Chosen bits include tags. The JSON additionally records boundary flag, Rice parameter, exact scale indices for every option, and any saturated-count extra complete scales.

| Index | Family | &#124;D&#124; | P bits | F0 bits | F1 bits | F2 bits | DP choice | Chosen bits | Exact scales |
|---:|---|---:|---:|---:|---:|---:|---|---:|---:|
| 0 | clumped | 10 | 234 | 14 | 45 | 145 | plaquette_low_curvature | 234 | 7 |
| 1 | parity | 0 | 129 | 14 | 45 | 145 | plaquette_flat | 129 | 7 |
| 2 | parity | 0 | 129 | 14 | 45 | 145 | plaquette_flat | 129 | 7 |
| 3 | clumped | 8 | 89 | 14 | 45 | 145 | plaquette_low_curvature | 89 | 7 |
| 4 | clumped | 12 | 129 | 14 | 45 | 145 | plaquette_low_curvature | 129 | 7 |
| 5 | clumped | 10 | 235 | 14 | 45 | 145 | plaquette_low_curvature | 235 | 7 |
| 6 | parity | 0 | 129 | 14 | 45 | 145 | plaquette_flat | 129 | 7 |
| 7 | parity | 0 | 129 | 14 | 45 | 145 | plaquette_flat | 129 | 7 |
| 8 | parity | 0 | 129 | 14 | 45 | 145 | plaquette_flat | 129 | 7 |
| 9 | clumped | 4 | 49 | 14 | 45 | 145 | plaquette_low_curvature | 49 | 7 |
| 10 | clumped | 12 | 129 | 14 | 45 | 145 | plaquette_low_curvature | 129 | 7 |
| 11 | parity | 0 | 129 | 14 | 45 | 145 | plaquette_flat | 129 | 7 |
| 12 | parity | 0 | 129 | 14 | 45 | 145 | plaquette_flat | 129 | 7 |
| 13 | clumped | 8 | 97 | 14 | 45 | 145 | plaquette_low_curvature | 97 | 7 |
| 14 | clumped | 8 | 95 | 14 | 45 | 145 | plaquette_low_curvature | 95 | 7 |
| 15 | parity | 0 | 129 | 14 | 45 | 145 | plaquette_flat | 129 | 7 |
| 16 | parity | 0 | 129 | 14 | 45 | 145 | plaquette_flat | 129 | 7 |
| 17 | parity | 0 | 129 | 14 | 45 | 145 | plaquette_flat | 129 | 7 |
| 18 | parity | 0 | 129 | 14 | 45 | 145 | plaquette_flat | 129 | 7 |
| 19 | parity | 0 | 129 | 14 | 45 | 145 | plaquette_flat | 129 | 7 |
| 20 | clumped | 8 | 81 | 14 | 45 | 145 | plaquette_low_curvature | 81 | 7 |
| 21 | clumped | 8 | 92 | 14 | 45 | 145 | plaquette_low_curvature | 92 | 7 |
| 22 | clumped | 4 | 68 | 14 | 45 | 145 | plaquette_low_curvature | 68 | 7 |
| 23 | clumped | 12 | 129 | 14 | 45 | 145 | plaquette_low_curvature | 129 | 7 |
| 24 | parity | 0 | 129 | 14 | 45 | 145 | plaquette_flat | 129 | 7 |
| 25 | clumped | 12 | 123 | 14 | 45 | 145 | plaquette_low_curvature | 123 | 7 |
| 26 | clumped | 16 | 162 | 14 | 45 | 145 | plaquette_low_curvature | 162 | 7 |
| 27 | parity | 0 | 129 | 14 | 45 | 145 | plaquette_flat | 129 | 7 |
| 28 | parity | 0 | 129 | 14 | 45 | 145 | plaquette_flat | 129 | 7 |
| 29 | clumped | 12 | 127 | 14 | 45 | 145 | plaquette_low_curvature | 127 | 7 |
| 30 | parity | 0 | 129 | 14 | 45 | 145 | plaquette_flat | 129 | 7 |
| 31 | clumped | 2 | 147 | 14 | 45 | 145 | plaquette_low_curvature | 147 | 7 |

## Part B — Adversarial geometry and noise

### B1: rough random-walk blobs (16×16)

Walk seed: `20261215`; standard stream seed: `20261212`. For each of the 16 standard clumped slots in arrival order, start a walk at a uniform random cell. Take 256 uniformly selected cardinal unit steps, clamping coordinates at the grid boundary (an outward step stays at its edge cell). Fill the union of all clipped square brushes of Chebyshev radius (5 - roughness) centered at the start and every visited cell. Reuse identical paths at every roughness, preserve the 16 standard parity grids and their slots, and use the whole-stream DP. Roughness 0 means a thick smooth mask; 5 is the unthickened, sponge-like walk trace. All masks are 4-connected; coverage changes with radius. Hole counts measure 4-connected zero components that never touch the grid edge.

The budget is 2,560 bits for all 32 slots, and the same whole-budget DP considers all four round-6 options per pattern at every roughness. Mean |D| and occupancy are over the 16 walk-blob patterns only; exact scales are over both families (160 possible).

| Roughness | Brush radius | Mean occupied area | Mean enclosed holes | Mean blob &#124;D&#124; | Exact scales / total | Bits used / budget | All-plaquette bits | Fallback selections | Plaquette exact / candidates |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5 | 93.457031% | 0 | 2.8125 | 160/160 | 1,392/2,560 | 1,392 | 0 | 32/32 |
| 1 | 4 | 88.061523% | 0 | 4.5 | 160/160 | 1,581/2,560 | 1,581 | 0 | 32/32 |
| 2 | 3 | 79.785156% | 0 | 6.1875 | 160/160 | 1,736/2,560 | 1,736 | 0 | 32/32 |
| 3 | 2 | 69.360352% | 0 | 9.6875 | 160/160 | 2,003/2,560 | 2,003 | 0 | 32/32 |
| 4 | 1 | 55.566406% | 0.25 | 16.875 | 160/160 | 2,430/2,560 | 2,430 | 0 | 32/32 |
| 5 | 0 | 34.155273% | 1.1875 | 39.125 | 146/160 | 2,542/2,560 | 3,425 | 7 | 32/32 |

The brush shrinkage uses identical paths at each level, rather than independently choosing favorable blobs. Occupancy and hole counts are reported because roughness is not isolated from filled area. A score reduction denotes exact but coarser retained counts, not an incorrectly reconstructed plaquette.

### B2: uniform random flips on parity grids (16×16)

Flip seed: `20261216`. Keep the 16 original parity patterns/arrival indices. Independently draw a uniform random permutation of all 256 cells for each pattern from a seeded PRNG; XOR the first n positions, so each level uses a uniform n-element sample without replacement, nested across levels. Round requested percentages to the nearest integer cell (half upward); report proportions n/256. Measured crossover uses strict inequality (tie is not cheaper); the auxiliary 0, 1 and 2 flip levels resolve the small-n onset between no noise and requested 1%.

Scale-2 fallback cost is **81 bits**, including its tag (16 aligned 4×4 counts at five bits each, plus one tag); it is a three-scale point. The actual serialized plaquette costs include their flag, optional boundary, Rice parameter and gaps; no entropy estimate or rounding of code length is used.

| Nominal rate | Flips / 256 cells | Actual rate | Mean &#124;D&#124; | Mean P bits | P min–max | P cheaper / tie / F2 cheaper | Exact plaquette decodes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Auxiliary | 0 | 0% | 0 | 33 | 33–33 | 16 / 0 / 0 | 16/16 |
| Auxiliary | 1 | 0.390625% | 3.75 | 60.0625 | 51–67 | 16 / 0 / 0 | 16/16 |
| Auxiliary | 2 | 0.78125% | 6.875 | 79.4375 | 69–88 | 10 / 0 / 6 | 16/16 |
| 1% | 3 | 1.171875% | 10 | 93.75 | 83–106 | 0 / 0 / 16 | 16/16 |
| 2% | 5 | 1.953125% | 15.75 | 119.75 | 110–136 | 0 / 0 / 16 | 16/16 |
| 5% | 13 | 5.078125% | 38.6875 | 191.375 | 151–213 | 0 / 0 / 16 | 16/16 |

**Measured crossover (mean true bit cost):** first at 3/256 flips = **1.171875%** (nominal 1%); mean |D| = 10, mean record 93.75 bits > 81 bits. A strictly cheaper fallback means P costs more than F2 (ties do not qualify).
First cheaper individual F2 at 2/256 = 0.78125% (6 patterns).
First level with F2 cheaper for every pattern: 3/256 = 1.171875%.

#### True per-pattern bit costs and defects

Cells contain **|D| / plaquette record bits**; every F2 candidate costs 81 bits. Arrival indices are those of the original stream. JSON includes also the actual flipped cell positions, boundary presence and each comparison.

| Parity slot | 0 flips | 1 flips | 2 flips | 3 flips | 5 flips | 13 flips |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 / 33 | 4 / 56 | 6 / 71 | 10 / 87 | 16 / 117 | 42 / 199 |
| 2 | 0 / 33 | 4 / 63 | 6 / 78 | 10 / 97 | 16 / 121 | 38 / 191 |
| 6 | 0 / 33 | 2 / 52 | 6 / 74 | 10 / 95 | 13 / 110 | 24 / 151 |
| 7 | 0 / 33 | 4 / 62 | 6 / 71 | 10 / 95 | 14 / 111 | 44 / 206 |
| 8 | 0 / 33 | 4 / 66 | 6 / 79 | 8 / 88 | 14 / 115 | 38 / 191 |
| 11 | 0 / 33 | 2 / 51 | 6 / 69 | 10 / 83 | 16 / 117 | 40 / 195 |
| 12 | 0 / 33 | 4 / 53 | 8 / 86 | 10 / 97 | 18 / 131 | 46 / 211 |
| 15 | 0 / 33 | 4 / 62 | 8 / 87 | 12 / 105 | 16 / 122 | 42 / 200 |
| 16 | 0 / 33 | 4 / 52 | 8 / 85 | 8 / 85 | 14 / 115 | 37 / 187 |
| 17 | 0 / 33 | 4 / 63 | 6 / 79 | 10 / 97 | 16 / 122 | 38 / 192 |
| 18 | 0 / 33 | 4 / 65 | 8 / 85 | 10 / 94 | 16 / 116 | 40 / 196 |
| 19 | 0 / 33 | 4 / 60 | 8 / 79 | 12 / 94 | 18 / 126 | 31 / 171 |
| 24 | 0 / 33 | 4 / 67 | 6 / 78 | 8 / 88 | 13 / 112 | 27 / 161 |
| 27 | 0 / 33 | 4 / 58 | 6 / 79 | 10 / 98 | 18 / 132 | 42 / 201 |
| 28 | 0 / 33 | 4 / 64 | 8 / 83 | 10 / 91 | 14 / 113 | 42 / 197 |
| 30 | 0 / 33 | 4 / 67 | 8 / 88 | 12 / 106 | 20 / 136 | 48 / 213 |

### B3: empirical defect-cost crossover

Pool 192 actual plaquette candidates: 96 walk-blob candidates and 96 noise candidates (including one unperturbed parity control level). Do not duplicate B1's repeated parity controls or filter observations by which record the DP selected.

Scale-2 first becomes cheaper for some observed record at **|D| = 7**; the last observed |D| with a strictly cheaper plaquette is **8**. Both outcomes occur at |D| = 7, 8. All observed |D| ≥ **9** have P strictly more expensive than F2.

The grouped empirical mean first exceeds 81 bits at |D| = **8** (85.285714 bits). No later observed mean reversals.

**Interpretation:** Compare actual plaquette record lengths with the tagged 81-bit Scale-2 fallback (the round-6 nominal three-scale point). A small D does not uniquely determine bit cost: optional nonzero boundary adds 31 bits and row-major gaps affect the optimal Rice parameter and word lengths. This empirical bracket and overlap do not prove a universal D-only cutoff. Scale-0 and Scale-1 fallback points are cheaper still but retain fewer complete levels. Scale-2 does not generally recover every raw cell; its exactness is of its retained counts, not of a guessed grid. Among round-6's candidate points, only the plaquette option guarantees whole-grid recovery for arbitrary grids. The separately listed fallback exceptions have finer counts fully forced by saturated retained blocks; round 6 still scores only nominal scales. Consequently there is no general cheaper *lossless* crossover to the offered fallbacks; the observed crossover is their cost/retained-scale tradeoff.

At 16×16 the three nominal fallback costs are scale 0 = 10 bits, scale 1 = 29 bits, scale 2 = 81 bits.

The measurements include 4 verified saturated-count exceptions where a fallback can recover the raw grid too. Their actual costs are listed below; they are not an increasing-|D| crossover or extra scored levels.

| Source | Level | Slot | &#124;D&#124; | Plaquette bits | Full-recoverable fallback | Bits |
|---|---|---:|---:|---:|---|---:|
| b1 | roughness 0 | 4 | 0 | 33 | fallback_scale_0 | 10 |
| b1 | roughness 0 | 10 | 0 | 33 | fallback_scale_0 | 10 |
| b1 | roughness 0 | 22 | 0 | 33 | fallback_scale_0 | 10 |
| b1 | roughness 0 | 25 | 0 | 33 | fallback_scale_0 | 10 |

### Cost curve by observed defect count

| &#124;D&#124; | Observations | Min P bits | Mean P bits | Max P bits | P cheaper / tie / F2 cheaper |
|---:|---:|---:|---:|---:|---:|
| 0 | 20 | 33 | 33 | 33 | 20 / 0 / 0 |
| 1 | 5 | 42 | 44.4 | 46 | 5 / 0 / 0 |
| 2 | 6 | 49 | 51.666667 | 54 | 6 / 0 / 0 |
| 3 | 6 | 55 | 58.333333 | 61 | 6 / 0 / 0 |
| 4 | 23 | 52 | 62.217391 | 67 | 23 / 0 / 0 |
| 5 | 8 | 67 | 70.125 | 72 | 8 / 0 / 0 |
| 6 | 13 | 67 | 74.230769 | 79 | 13 / 0 / 0 |
| 7 | 6 | 78 | 80.666667 | 83 | 2 / 1 / 3 |
| 8 | 14 | 79 | 85.285714 | 88 | 1 / 0 / 13 |
| 9 | 1 | 90 | 90 | 90 | 0 / 0 / 1 |
| 10 | 15 | 83 | 93.866667 | 98 | 0 / 0 / 15 |
| 11 | 3 | 101 | 101.333333 | 102 | 0 / 0 / 3 |
| 12 | 5 | 94 | 102.8 | 107 | 0 / 0 / 5 |
| 13 | 7 | 102 | 108 | 112 | 0 / 0 / 7 |
| 14 | 5 | 111 | 113.8 | 115 | 0 / 0 / 5 |
| 15 | 1 | 119 | 119 | 119 | 0 / 0 / 1 |
| 16 | 9 | 115 | 118.888889 | 122 | 0 / 0 / 9 |
| 17 | 4 | 117 | 121.5 | 125 | 0 / 0 / 4 |
| 18 | 3 | 126 | 129.666667 | 132 | 0 / 0 / 3 |
| 19 | 2 | 101 | 115 | 129 | 0 / 0 / 2 |
| 20 | 1 | 136 | 136 | 136 | 0 / 0 / 1 |
| 21 | 1 | 140 | 140 | 140 | 0 / 0 / 1 |
| 22 | 1 | 113 | 113 | 113 | 0 / 0 / 1 |
| 23 | 1 | 146 | 146 | 146 | 0 / 0 / 1 |
| 24 | 3 | 141 | 148 | 152 | 0 / 0 / 3 |
| 25 | 1 | 143 | 143 | 143 | 0 / 0 / 1 |
| 27 | 2 | 160 | 160.5 | 161 | 0 / 0 / 2 |
| 28 | 1 | 161 | 161 | 161 | 0 / 0 / 1 |
| 31 | 1 | 171 | 171 | 171 | 0 / 0 / 1 |
| 36 | 1 | 168 | 168 | 168 | 0 / 0 / 1 |
| 37 | 1 | 187 | 187 | 187 | 0 / 0 / 1 |
| 38 | 3 | 191 | 191.333333 | 192 | 0 / 0 / 3 |
| 40 | 3 | 176 | 189 | 196 | 0 / 0 / 3 |
| 42 | 7 | 190 | 197.428571 | 201 | 0 / 0 / 7 |
| 43 | 1 | 200 | 200 | 200 | 0 / 0 / 1 |
| 44 | 1 | 206 | 206 | 206 | 0 / 0 / 1 |
| 46 | 1 | 211 | 211 | 211 | 0 / 0 / 1 |
| 47 | 1 | 208 | 208 | 208 | 0 / 0 / 1 |
| 48 | 1 | 213 | 213 | 213 | 0 / 0 / 1 |
| 50 | 1 | 187 | 187 | 187 | 0 / 0 / 1 |
| 52 | 1 | 215 | 215 | 215 | 0 / 0 / 1 |
| 55 | 2 | 212 | 216 | 220 | 0 / 0 / 2 |

**Part B measurement complete:** all six roughnesses, all three requested noise rates plus the discrete controls, and the numerical crossover bracket are measured. No inexact reconstruction is counted as a result.

## Part C — 32×32 parity seam

Seed `20261217`; 16 paired patterns. For each pattern draw two independent 32x32 parity grids using round2_sieve.parity_grid; retain rows 0..15 of the first and rows 16..31 of the second. The matched single-rule control retains all rows of the first draw. No rejection or conditioning on the resulting D.

A plaquette coordinate (i,j) uses its lower-right grid cell, with zero-based grid indices. The seam band therefore has i=16 (between grid rows 15 and 16). Within each half the row generator cancels, so every off-seam D is zero. At the seam, D(16,j) = (c_top[j] XOR c_top[j−1]) XOR (c_bottom[j] XOR c_bottom[j−1]); a change solely in row generators or a global complement of the column vector is invisible. This identity is independently checked per pattern. With independent uniform column generators the expected seam count is 31/2 = 15.5.

**Measured:** 253 of 253 defects on row 16 (100%); 0 off seam. Mean |D| = 15.8125. All 16/16 seam grids and 16/16 paired single-rule grids reconstructed exactly at raw resolution and every aligned scale.

Mean stored cost: **176.3125 bits** (seam) versus **65 bits** (matched single rule); totals 2,821 vs 1,040 bits. All costs are literal encoded record lengths under the unchanged round-6 format.

### Distribution by plaquette row

| Lower-right cell row i | Total &#124;D&#124; (all patterns) | Mean per pattern |
|---:|---:|---:|
| 1 | 0 | 0 |
| 2 | 0 | 0 |
| 3 | 0 | 0 |
| 4 | 0 | 0 |
| 5 | 0 | 0 |
| 6 | 0 | 0 |
| 7 | 0 | 0 |
| 8 | 0 | 0 |
| 9 | 0 | 0 |
| 10 | 0 | 0 |
| 11 | 0 | 0 |
| 12 | 0 | 0 |
| 13 | 0 | 0 |
| 14 | 0 | 0 |
| 15 | 0 | 0 |
| 16 | 253 | 15.8125 |
| 17 | 0 | 0 |
| 18 | 0 | 0 |
| 19 | 0 | 0 |
| 20 | 0 | 0 |
| 21 | 0 | 0 |
| 22 | 0 | 0 |
| 23 | 0 | 0 |
| 24 | 0 | 0 |
| 25 | 0 | 0 |
| 26 | 0 | 0 |
| 27 | 0 | 0 |
| 28 | 0 | 0 |
| 29 | 0 | 0 |
| 30 | 0 | 0 |
| 31 | 0 | 0 |

### Matched costs

| Pair | Seam &#124;D&#124; | Seam bits | Single-rule &#124;D&#124; | Single-rule bits |
|---:|---:|---:|---:|---:|
| 0 | 22 | 208 | 0 | 65 |
| 1 | 15 | 173 | 0 | 65 |
| 2 | 12 | 155 | 0 | 65 |
| 3 | 15 | 173 | 0 | 65 |
| 4 | 17 | 183 | 0 | 65 |
| 5 | 18 | 188 | 0 | 65 |
| 6 | 12 | 155 | 0 | 65 |
| 7 | 13 | 161 | 0 | 65 |
| 8 | 13 | 161 | 0 | 65 |
| 9 | 13 | 161 | 0 | 65 |
| 10 | 18 | 188 | 0 | 65 |
| 11 | 17 | 183 | 0 | 65 |
| 12 | 15 | 173 | 0 | 65 |
| 13 | 19 | 193 | 0 | 65 |
| 14 | 19 | 193 | 0 | 65 |
| 15 | 15 | 173 | 0 | 65 |

The JSON retains every per-pattern distribution across all 31 D rows. No zero-defect seam is rejected by the generator.

## Verification

Regenerate from the repository root with pytest installed in the active Python environment:

```sh
python -m training.fractal.round7 --record-tests
```

Python 3.13.5 (main, Aug 10 2026, 12:06:59) [GCC 14.2.0]; Linux-6.18.64-x86_64-with-glibc2.41.

Two fresh interpreter runs: 2.367s and 2.270s. Deep equality of **every non-runtime measurement field: True**.

First canonical SHA-256: `29fb8eec9010d11e9e888b88c0ea6c888941905e83f375c5e0239e8856ca6171`.

Second canonical SHA-256: `29fb8eec9010d11e9e888b88c0ea6c888941905e83f375c5e0239e8856ca6171`.

The JSON stores both whole measurement outputs; timing and test output metadata are excluded from the comparison. The build raises before reporting a nonexact candidate or a deterministic mismatch.

### round7

```sh
.venv/bin/python -m pytest -q tests/test_fractal_round7_codec.py tests/test_fractal_round7_part_a.py tests/test_fractal_round7_part_b.py tests/test_fractal_round7_part_c.py tests/test_fractal_round7_report.py
```

Exit code: 0.

```text
...................................                                      [100%]
35 passed in 5.43s
```

### all_fractal

```sh
.venv/bin/python -m pytest -q tests/test_fractal_contract.py tests/test_fractal_counting.py tests/test_fractal_discovery.py tests/test_fractal_exhaustive.py tests/test_fractal_parity.py tests/test_fractal_round2_depth.py tests/test_fractal_round2_learner.py tests/test_fractal_round2_pyramid.py tests/test_fractal_round2_sieve.py tests/test_fractal_round3_learner.py tests/test_fractal_round3_oracle.py tests/test_fractal_round3_partition.py tests/test_fractal_round3_replay.py tests/test_fractal_round4.py tests/test_fractal_round5_forgetting.py tests/test_fractal_round5_planner.py tests/test_fractal_round5_report.py tests/test_fractal_round5_tower.py tests/test_fractal_round6_part_a.py tests/test_fractal_round6_part_b.py tests/test_fractal_round6_part_c.py tests/test_fractal_round6_report.py tests/test_fractal_round7_codec.py tests/test_fractal_round7_part_a.py tests/test_fractal_round7_part_b.py tests/test_fractal_round7_part_c.py tests/test_fractal_round7_report.py tests/test_fractal_spotchecks.py tests/test_fractal_stencils.py
```

Exit code: 0.

```text
.......................................................................................................................... [ 82%]
.........................                                                [100%]
147 passed, 166 subtests passed in 34.24s
```

### full_suite

```sh
.venv/bin/python -m pytest -q tests
```

Exit code: 2.

```text
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:539: in open
    return io.open(self, mode, buffering, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/HiveMIND0.2/training/reports/retained-skills/work-order-cases.json'
=========================== short test summary info ============================
ERROR tests/test_gate_split.py - FileNotFoundError: [Errno 2] No such file or...
ERROR tests/test_hours.py - FileNotFoundError: [Errno 2] No such file or dire...
ERROR tests/test_slice_deadline.py - FileNotFoundError: [Errno 2] No such fil...
ERROR tests/test_talk_saved.py - FileNotFoundError: [Errno 2] No such file or...
!!!!!!!!!!!!!!!!!!! Interrupted: 4 errors during collection !!!!!!!!!!!!!!!!!!!!
4 errors in 4.74s
```

At the exact base (before adding round-7 tests), full-suite collection already fails in `test_gate_split.py`, `test_hours.py`, `test_slice_deadline.py` and `test_talk_saved.py`: the pinned base lacks `.github/workflows/grow.yml` and `training/reports/retained-skills/work-order-cases.json`. This is the same known blocker recorded in round 6. The JSON includes unedited stdout/stderr and exit status. No full-project pass is claimed and no unrelated fixtures were changed.

## Disclaimer

- **Assumptions.** This is logical payload bit accounting, not physical switches, Python heap, bus traffic, online admission, read cost, or encoder/decoder compute. Indexed records have externally known lengths and grid dimensions. Scale counts follow round-6 nominal fallback scoring; full raw recovery is required for plaquette records but not for a deliberately coarser fallback. The seeded generators and integer rounding policies define finite samples; the roughness brush changes occupancy as well as edge geometry.

- **Alternatives rejected and why.** No resized 16×16 pixels, extra Rice-parameter bits, unaccounted headers, additional full/raw fallback points, greedy budget allocator, or partial-scale credit: each would change the comparison to round 6. We did not interpolate a continuous noise crossover from three nominal rates, treat D-count alone as the bit cost, or call an 81-bit scale-2 aggregate record lossless raw storage. We did not condition the seam fixture on detecting a defect; row-only rule changes can be invisible.

- **What could be wrong.** Fixed rectangle count and independent random parity generators do not represent all larger or naturally textured grids. The radius/occupancy coupling confounds roughness with coverage; the noise sample is finite, and Rice lengths depend on positions and boundary presence, not only |D|. The seam's localization is for the stated horizontal piecewise-parity model, not arbitrary edges. External record framing is not free on every physical implementation. This offline optimum does not establish runtime or generalization.

- **What evidence would change it.** Any nonexact reconstructed cell or retained count, an independent reproduction with different non-runtime results, a lower-cost feasible allocation under the same options, or evidence of a changed round-6 ledger would invalidate the build or its comparison. Predeclared additional seeds, occupancy-matched random walks, denser larger-scale patterns, correlated noise, other seam orientations, and charged framing or hardware read/compute cost would test the edges beyond these fixtures. Restoring the missing pinned-base test fixtures would permit full-project verification.
