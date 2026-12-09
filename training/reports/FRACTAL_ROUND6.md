# Fractal Round 6 — allocation, plaquettes, and literal fixtures

Base: `df99559a9bf1185195e9da12c23497f81bb38afc` (`codex/fractal-round5`); branch: `codex/fractal-round6`. Standalone exact-switch experiment only; no training/generation-path change.

| Part | Verdict | Key measurement |
|---|---|---|
| A | PASS | 136 auditor; 131 actual mixed optimum; 95 actual all-flat optimum |
| B | STRONG PASS | 160/160 standard; 160/160 overlay; mean clumped &#124;D&#124; 5.3125 |
| C | PASS | 1,140/1,140; 32/65,536; greedy 0 vs optimal 99 (explicit detail/deadline fixture) |

The requested thresholds are applied unchanged; the measurements below are not fitted to them.

## Part A — allocation dispute

**PASS:** the auditor's 136/160 is reproducible with the compact parity representation, but the same allocation costs 2,928 bits in the actual round-2 representations. The repo's mixed offline optimum is 131/160; the historical all-flat optimum is 95/160. There are 0 unexplained scales in the bridge. The dispute is not evidence of a better allocation in the unchanged machine.

Use `round2_sieve.generate_stream(20261212)` without regenerating or sorting the patterns. Scales in this report are numbered coarse to fine (0 = entire 16×16 total, 4 = raw pixels); the repo uses the reverse level numbering. Each scores one only when every aligned count is recoverable. Every candidate level's recoverable count is checked against the original grid, and no flat candidate gained an extra complete scale from forced finer counts (extra scales: flat 0, packed 0).

### The charges

| Scale | Aligned side | Flat payload (both) | Auditor flat + 3 | Repo flat + 1 | Repo factored parity payload + 1 |
|---:|---:|---:|---:|---:|---:|
| 0 | 16 | 9 | 12 | 10 | 10 |
| 1 | 8 | 28 | 31 | 29 | 17 |
| 2 | 4 | 80 | 83 | 81 | 28 |
| 3 | 2 | 192 | 195 | 193 | 43 |
| 4 | 1 | 256 | 259 | 257 | 58 |

- The flat representation is **one** complete count array at the selected scale, not all the preceding arrays stored cumulatively. Summing its fields supplies all coarser scales. There is no discrepancy in the unpacked flat payload widths. The original nonfactored 2-D count pyramid costs 10, 31, 91, 235, 427 payload bits coarse to fine; actual count verification establishes that at each level its exact scales match flat, with strictly greater bit charge. It is therefore dominated for this objective (not necessarily for query cost).
- The auditor's compact parity stores 31 independent generator bits (fix the redundant row gauge to zero), plus one bit to obtain the specified **32-bit total**. Its encoder/decoder is separate from the repo's `FactoredParityPyramid`, which stores two one-dimensional count pyramids, with one known gauge bit per level. The full payload is 9+7+11+15+15 = 57 bits, plus one tag = **58 bits per parity**. The compact parity reconstructs exactly but doesn't retain the same ready-made count hierarchy; it is a change in representation, not merely a tag choice.
- One-bit repo mode tags versus three-bit auditor flat headers save 2 bits per flat record: 32 bits for these 16 clumped records, or 64 bits if all 32 records are flat.
- Base-5 packing of 64 two-by-two counts has exact width ceil(log₂(5⁶⁴)) = 149 instead of 192, a 43-bit saving at Scale 3. The actual round-2 flat store does not do this. A distinct codec encodes and decodes all 64 base-5 digits for the packed counterfactual. Scales are unchanged at a fixed retention level.

### Reproduce the fixed 12 Scale-2 / 4 raw allocation

Assign raw Scale 4 to the first four clumped arrivals (indices 0, 3, 4, 5); the remaining twelve use Scale 2. All sixteen parity patterns pass the sieve, and all sixteen clumped ones fail it. The choice of four clumped patterns does not affect the scores on this fixture.

| Ledger | Parity bits | Clumped bits | Payload bits | Header bits | Total bits | Exact scales (parity + clumped) | Fits 2,560? |
|---|---:|---:|---:|---:|---:|---:|---|
| Auditor static (literal 32-bit parity) | 512 | 2032 | 2480 | 64 | 2544 | 80 + 56 = 136 | yes |
| Same static, 3-bit mode for all | 544 | 2032 | 2480 | 96 | 2576 | 80 + 56 = 136 | NO |
| Same static, 32 + extra 3 on parity | 560 | 2032 | 2480 | 112 | 2592 | 80 + 56 = 136 | NO |
| Same static, compact parity + repo tags | 512 | 2000 | 2480 | 32 | 2512 | 80 + 56 = 136 | yes |
| Same static, actual repo representations | 928 | 2000 | 2896 | 32 | 2928 | 80 + 56 = 136 | NO |

Literal auditor: 16×32 + 12×(80+3) + 4×(256+3) = **2,544 bits**, leaving 16 bits; 16×5 + 12×3 + 4×5 = **136 scales** (56 clumped). Actual repo: 16×58 + 12×81 + 4×257 = **2,928 bits**, over budget by 368 bits. The unbudgeted allocation still recovers 136 scales; it is not a valid 2,560-bit repo allocation. If only the ledger is changed, retaining the auditor compact parity codec and charging the repo one-bit tag, the 136 scales fit in 2,512 bits. The new representation is valid; it is not a point in the unchanged repo’s count-pyramid candidate set.

The phrase ‘3-bit header per pattern’ is not consistent with 512 total parity bits if it also applies to the 31 parity generators. Charging 31+3 yields 2,576 bits (16 over); charging 32+3 yields 2,592 (32 over). Both alternatives are measured, without replacing the auditor's explicit 32-bit/512-bit parity premise.

### Full-knowledge offline optima and cross-prices

For each pattern, enumerate all five flat levels and (when permitted by the model and the sieve) the compact full parity or all five factored parity levels. Dynamic programming retains the minimum bit charge for each attainable total exact-scale score. This is exact: an allocation with the same score and greater cost cannot help any independent later choice. Choose the highest feasible score, then the minimum bits, then deterministic finer-level/arrival tie-breaks. Every pattern receives a state. This is not a streaming coarsening planner.

The table includes the independent 2,048-bit clumped subproblem, the smaller actual-repo parity remainder, the full 2,560-bit DP (mixed and all-flat), the packed alternatives, and the unchanged routed greedy replay. Scores in the clumped-only rows are out of 80, others 160. The last columns re-encode that **same retention allocation** (not reoptimizing) under literal auditor unpacked or actual repo formats. An asterisk marks exceeding the row's budget; the score is still recoverable if those bits were available. All scores, allocation records, headers, and additional cross-prices including packed are in JSON.

| Model | Budget | Chosen bits | Exact / possible | Clumped | Auditor unpacked bits | Actual repo bits |
|---|---:|---:|---:|---:|---:|---:|
| Auditor flat, clumped-only DP (2,048) | 2,048 | 2,032 | 56/80 | 56/80 | 2,032 | 2,000 |
| Repo flat, clumped-only DP (2,048) | 2,048 | 2,000 | 56/80 | 56/80 | 2,032 | 2,000 |
| Auditor packed, clumped-only DP (2,048) | 2,048 | 2,018 | 58/80 | 58/80 | 2,448* | 2,416* |
| Repo tags + packed (hypothetical), clumped DP (2,048) | 2,048 | 1,986 | 58/80 | 58/80 | 2,448* | 2,416* |
| Repo flat, clumped DP with actual parity remainder | 1,632 | 1,584 | 51/80 | 51/80 | 1,616 | 1,584 |
| Auditor mixed offline DP | 2,560 | 2,544 | 136/160 | 56/80 | 2,544 | 2,928* |
| Auditor mixed offline DP, packed | 2,560 | 2,530 | 138/160 | 58/80 | 2,960* | 3,344* |
| Auditor mixed DP, 3-bit mode for all | 2,560 | 2,512 | 135/160 | 55/80 | 2,480 | 2,864* |
| Auditor mixed DP, 3-bit mode for all + packed | 2,560 | 2,493 | 137/160 | 57/80 | 2,848* | 3,232* |
| Auditor mixed DP, 32 + extra 3 on parity | 2,560 | 2,528 | 135/160 | 55/80 | 2,480 | 2,864* |
| Auditor mixed DP, 32 + extra 3 on parity + packed | 2,560 | 2,509 | 137/160 | 57/80 | 2,848* | 3,232* |
| Compact parity + repo tags DP | 2,560 | 2,512 | 136/160 | 56/80 | 2,544 | 2,928* |
| Compact parity + repo tags + packed DP | 2,560 | 2,498 | 138/160 | 58/80 | 2,960* | 3,344* |
| Actual repo mixed offline DP | 2,560 | 2,512 | 131/160 | 51/80 | 2,128 | 2,512 |
| Actual repo parity + hypothetical packed flat DP | 2,560 | 2,500 | 132/160 | 52/80 | 2,288 | 2,672* |
| Actual repo all-flat DP (round-2 oracle) | 2,560 | 2,540 | 95/160 | 47/80 | 2,604* | 2,540 |
| Auditor all-flat DP | 2,560 | 2,552 | 94/160 | 47/80 | 2,552 | 2,488 |
| Auditor all-flat DP, packed | 2,560 | 2,552 | 94/160 | 47/80 | 2,552 | 2,488 |
| Replay repo routed greedy (flat fallback) | 2,560 | 2,512 | 131/160 | 51/80 | 2,128 | 2,512 |

**Packed 138 claim:** with literal parity charges the allocation is 10 clumped at packed Scale 3 and 6 at Scale 2: 2,018 clumped bits + 512 parity = **2,530 bits**, 58 clumped + 80 parity = **138/160**. Each of those ten packed states saves 43 bits (430 total) versus unpacked for that retention split. The DP gains two scales vs the auditor unpacked optimum. Adding the packed option to the actual repo parity and one-bit flat model would gain only 1 scale in this comparison; that is not the repo's current codec.

### Reconcile the gap without moving a pass line

The nominal 2,048-bit clumped-only optimum is 56/80 in the repo accounting, at 2,000 bits. But keeping all 16 full repo parity pyramids costs 928 bits, not 512, so leaves **1,632** bits. At that cap the clumped optimum is 51/80 (1,584 bits). The unrestricted mixed DP could coarsen the factored parity states or select flat ones, but chooses all full parity states and reaches the same 131. The measured routed greedy baseline also reaches 131: the offline oracle does not beat that replay here. The old 95 oracle never had parity options.

| Rule change, followed by full reoptimization | Fixed-allocation bit delta | Optimum scale delta | Running score |
|---|---:|---:|---:|
| 3-bit to 1-bit flat header (16 clumped records); keep 31-bit raw parity codec | -32 | +0 | 136 |
| replace compact raw parity generators with repo factored count pyramid; reoptimize | +416 | -5 | 131 |
| remove all sieve/factored options to compare to round-2 pure-flat oracle; reoptimize | +3,184 | -36 | 95 |

The fixed-allocation +3,184-bit figure is the penalty for replacing 16 full factored parity states by 16 full raw flat arrays (16×(256−57)), before reoptimizing the now all-flat allocation. It is not a claim that the reoptimized all-flat store costs that many extra bits.

The mixed gap is 136−131 = 5 scales, and the all-flat gap is 136−95 = 41 = 5+36. Changing the literal auditor’s flat headers to repo mode tags alters cost but not this mixed optimum; the uniform three-bit header variant has one fewer scale (135 unpacked or 137 packed). Unexplained scales: **0**. The old all-flat score is reproduced, not contradicted, by the auditor's different permissible representation.

## Part B — mixed-XOR plaquette representation

**STRONG PASS** under the fixed lines; no thresholds were adjusted.

For a binary 16×16 array, the transform is 31 boundary bits followed by 225 interior plaquettes. The inverse starts with X₀₀, cumulatively XORs the row-0 and column-0 differences, then reconstructs each interior bit as Dᵢⱼ XOR Xᵢ₋₁,ⱼ XOR Xᵢ,ⱼ₋₁ XOR Xᵢ₋₁,ⱼ₋₁. All terms on the right are already known during row-major decoding. Every choice of the 256 transform bits produces one grid, and reapplying the transform gives those same bits: a bijection, not a lossy predictor. The measurements also encode/decode and compare each source.

### Bit charges and allocation rules

- Flat plaquette code: two mode bits + 31 boundary bits = **33 bits** when |D|=0.
- Low-curvature code: two mode bits + one boundary flag + 31 boundary bits iff nonzero + three Rice-parameter bits + the Rice gap lengths. Rice gaps count zeros preceding each next one, starting from position 0; the parameter k minimizes the actual sum of unary quotient plus terminator plus k remainder bits over k=0…7. No count, uncharged sentinel, or raw grid is read by the decoder. The encoded slot's known length delimits the sequence, as in round 2.
- Scale numbering: 0=total, 1=8×8 blocks, 2=4×4, 3=2×2, 4=raw. Prefixes distinguish the one-bit fallback mode (`0`) and the two-bit exact modes (`10`, `11`). The fallback level is identified by its distinct charged frame length. Fallbacks retain a single complete dyadic count array; summing it recovers the coarser scales.

| Fallback point | Charged bits | Complete scales |
|---|---:|---|
| fallback_scale_0 | 10 | 0 |
| fallback_scale_1 | 29 | 0, 1 |
| fallback_scale_2 | 81 | 0, 1, 2 |

One multiple-choice knapsack over all 32 records per stream, budget 2,560 bits; exact scale score comes first, minimum total bits at equal score. Every pattern must be retained at one point. No partial-level recovery gets a score. The DP picks only exact plaquette options on both fixtures; no fallback was needed, and no fallback candidate could recover extra complete levels.

The standard stream is the round-2 stream. Overlay seed: `20261214`. Rectangle sampling: Independent parity grids from the round-2 generator; uniform rectangle endpoints sampled until area 20..80 inclusive, then XOR. Clumped grids/arrival indices unchanged. Each replacement is a fresh random parity grid XOR a solid rectangle, with original clumped samples and arrival positions unchanged.

| Metric | Standard | Overlay |
|---|---:|---:|
| Total exact scales / 160 | 160 | 160 |
| Clumped exact scales / 80 | 80 | 80 |
| Mean clumped &#124;D&#124; | 5.3125 | 5.3125 |
| Final charged bits | 1484 | 1898 |
| Unused budget bits | 1076 | 662 |
| Bit-exact plaquette round trips / 32 | 32 | 32 |

Clumped |D| totals 85 plaquettes over 16 grids; clumped |D|, in stream order: 7, 4, 12, 6, 4, 4, 6, 4, 2, 2, 4, 4, 6, 6, 6, 8.

| Fixed criterion | Observed | Met? |
|---|---:|---|
| STRONG: standard ≥ 148 | 160 | yes |
| STRONG: mean clumped &#124;D&#124; ≤ 28 | 5.3125 | yes |
| STRONG: overlay ≥ 140 | 160 | yes |
| KILL: standard ≤ 138 | 160 | no |
| KILL: mean clumped &#124;D&#124; ≥ 40 | 5.3125 | no |

### Per-pattern choices

Both streams have the same clumped indices. Index is zero-based arrival position; the full JSON records the options, reconstruction/encoding details and overlay rectangles.

#### Standard

| Index | Family | Chosen option | Bits | &#124;D&#124; | Rice k | Exact scales |
|---:|---|---|---:|---:|---:|---|
| 0 | clumped | plaquette_low_curvature | 79 | 7 | 4 | 0, 1, 2, 3, 4 |
| 1 | parity | plaquette_flat | 33 | 0 | — | 0, 1, 2, 3, 4 |
| 2 | parity | plaquette_flat | 33 | 0 | — | 0, 1, 2, 3, 4 |
| 3 | clumped | plaquette_low_curvature | 33 | 4 | 5 | 0, 1, 2, 3, 4 |
| 4 | clumped | plaquette_low_curvature | 106 | 12 | 4 | 0, 1, 2, 3, 4 |
| 5 | clumped | plaquette_low_curvature | 77 | 6 | 5 | 0, 1, 2, 3, 4 |
| 6 | parity | plaquette_flat | 33 | 0 | — | 0, 1, 2, 3, 4 |
| 7 | parity | plaquette_flat | 33 | 0 | — | 0, 1, 2, 3, 4 |
| 8 | parity | plaquette_flat | 33 | 0 | — | 0, 1, 2, 3, 4 |
| 9 | clumped | plaquette_low_curvature | 34 | 4 | 4 | 0, 1, 2, 3, 4 |
| 10 | clumped | plaquette_low_curvature | 35 | 4 | 5 | 0, 1, 2, 3, 4 |
| 11 | parity | plaquette_flat | 33 | 0 | — | 0, 1, 2, 3, 4 |
| 12 | parity | plaquette_flat | 33 | 0 | — | 0, 1, 2, 3, 4 |
| 13 | clumped | plaquette_low_curvature | 72 | 6 | 4 | 0, 1, 2, 3, 4 |
| 14 | clumped | plaquette_low_curvature | 34 | 4 | 5 | 0, 1, 2, 3, 4 |
| 15 | parity | plaquette_flat | 33 | 0 | — | 0, 1, 2, 3, 4 |
| 16 | parity | plaquette_flat | 33 | 0 | — | 0, 1, 2, 3, 4 |
| 17 | parity | plaquette_flat | 33 | 0 | — | 0, 1, 2, 3, 4 |
| 18 | parity | plaquette_flat | 33 | 0 | — | 0, 1, 2, 3, 4 |
| 19 | parity | plaquette_flat | 33 | 0 | — | 0, 1, 2, 3, 4 |
| 20 | clumped | plaquette_low_curvature | 49 | 2 | 4 | 0, 1, 2, 3, 4 |
| 21 | clumped | plaquette_low_curvature | 50 | 2 | 4 | 0, 1, 2, 3, 4 |
| 22 | clumped | plaquette_low_curvature | 66 | 4 | 5 | 0, 1, 2, 3, 4 |
| 23 | clumped | plaquette_low_curvature | 35 | 4 | 5 | 0, 1, 2, 3, 4 |
| 24 | parity | plaquette_flat | 33 | 0 | — | 0, 1, 2, 3, 4 |
| 25 | clumped | plaquette_low_curvature | 44 | 6 | 4 | 0, 1, 2, 3, 4 |
| 26 | clumped | plaquette_low_curvature | 78 | 6 | 4 | 0, 1, 2, 3, 4 |
| 27 | parity | plaquette_flat | 33 | 0 | — | 0, 1, 2, 3, 4 |
| 28 | parity | plaquette_flat | 33 | 0 | — | 0, 1, 2, 3, 4 |
| 29 | clumped | plaquette_low_curvature | 76 | 6 | 4 | 0, 1, 2, 3, 4 |
| 30 | parity | plaquette_flat | 33 | 0 | — | 0, 1, 2, 3, 4 |
| 31 | clumped | plaquette_low_curvature | 88 | 8 | 4 | 0, 1, 2, 3, 4 |

#### Overlay

| Index | Family | Chosen option | Bits | &#124;D&#124; | Rice k | Exact scales |
|---:|---|---|---:|---:|---:|---|
| 0 | clumped | plaquette_low_curvature | 79 | 7 | 4 | 0, 1, 2, 3, 4 |
| 1 | overlay | plaquette_low_curvature | 65 | 4 | 4 | 0, 1, 2, 3, 4 |
| 2 | overlay | plaquette_low_curvature | 64 | 4 | 4 | 0, 1, 2, 3, 4 |
| 3 | clumped | plaquette_low_curvature | 33 | 4 | 5 | 0, 1, 2, 3, 4 |
| 4 | clumped | plaquette_low_curvature | 106 | 12 | 4 | 0, 1, 2, 3, 4 |
| 5 | clumped | plaquette_low_curvature | 77 | 6 | 5 | 0, 1, 2, 3, 4 |
| 6 | overlay | plaquette_low_curvature | 52 | 2 | 6 | 0, 1, 2, 3, 4 |
| 7 | overlay | plaquette_low_curvature | 65 | 4 | 4 | 0, 1, 2, 3, 4 |
| 8 | overlay | plaquette_low_curvature | 54 | 2 | 6 | 0, 1, 2, 3, 4 |
| 9 | clumped | plaquette_low_curvature | 34 | 4 | 4 | 0, 1, 2, 3, 4 |
| 10 | clumped | plaquette_low_curvature | 35 | 4 | 5 | 0, 1, 2, 3, 4 |
| 11 | overlay | plaquette_low_curvature | 65 | 4 | 5 | 0, 1, 2, 3, 4 |
| 12 | overlay | plaquette_low_curvature | 61 | 4 | 4 | 0, 1, 2, 3, 4 |
| 13 | clumped | plaquette_low_curvature | 72 | 6 | 4 | 0, 1, 2, 3, 4 |
| 14 | clumped | plaquette_low_curvature | 34 | 4 | 5 | 0, 1, 2, 3, 4 |
| 15 | overlay | plaquette_low_curvature | 63 | 4 | 4 | 0, 1, 2, 3, 4 |
| 16 | overlay | plaquette_low_curvature | 64 | 4 | 4 | 0, 1, 2, 3, 4 |
| 17 | overlay | plaquette_low_curvature | 52 | 2 | 5 | 0, 1, 2, 3, 4 |
| 18 | overlay | plaquette_low_curvature | 67 | 4 | 5 | 0, 1, 2, 3, 4 |
| 19 | overlay | plaquette_low_curvature | 51 | 2 | 5 | 0, 1, 2, 3, 4 |
| 20 | clumped | plaquette_low_curvature | 49 | 2 | 4 | 0, 1, 2, 3, 4 |
| 21 | clumped | plaquette_low_curvature | 50 | 2 | 4 | 0, 1, 2, 3, 4 |
| 22 | clumped | plaquette_low_curvature | 66 | 4 | 5 | 0, 1, 2, 3, 4 |
| 23 | clumped | plaquette_low_curvature | 35 | 4 | 5 | 0, 1, 2, 3, 4 |
| 24 | overlay | plaquette_low_curvature | 53 | 2 | 6 | 0, 1, 2, 3, 4 |
| 25 | clumped | plaquette_low_curvature | 44 | 6 | 4 | 0, 1, 2, 3, 4 |
| 26 | clumped | plaquette_low_curvature | 78 | 6 | 4 | 0, 1, 2, 3, 4 |
| 27 | overlay | plaquette_low_curvature | 64 | 4 | 4 | 0, 1, 2, 3, 4 |
| 28 | overlay | plaquette_low_curvature | 49 | 2 | 4 | 0, 1, 2, 3, 4 |
| 29 | clumped | plaquette_low_curvature | 76 | 6 | 4 | 0, 1, 2, 3, 4 |
| 30 | overlay | plaquette_low_curvature | 53 | 2 | 5 | 0, 1, 2, 3, 4 |
| 31 | clumped | plaquette_low_curvature | 88 | 8 | 4 | 0, 1, 2, 3, 4 |

## Part C — three literal-fixture verifications

**PASS** using the explicit collapse/read interpretation below.

| Fixed check | Required | Actual | Result |
|---|---|---|---|
| Saturated quadrant 2 successful reads | 1,140/1,140 | 1,140/1,140 | PASS |
| Affine array membership | 32/65,536 | 32/65,536 | PASS |
| Greedy failure: greedy / optimum | 0 / 99 | 0 / 99 | PASS |

### C1: literal weights and saturated quadrant

Reuse the round-5 checkerboard with bottom-left quadrant (index 2, row-major) all ones, and the same count-frontier cost and one-collapse-per-epoch rule. The 64 unit cell reads and four 2×2 count blocks in each of the four quadrants give exactly 64 + 4(32+2+3+4) = 228 attempts per epoch. All other read weights are zero; there is no normalization or padding. The five post-collapse budget caps are 84, 83, 82, 81, 70 bits. Enumeration found 96 feasible orders, 24 optimal; all complete quadrant 2. The read oracle uses only the frontier counts, whose sharp bounds coincide for every subquery of a saturated terminal.

| Epoch | Collapsed block (row, col; side) | Resident bits | Successful reads |
|---:|---|---:|---:|
| 1 | (4, 0; 2) | 84 | 228 |
| 2 | (4, 2; 2) | 83 | 228 |
| 3 | (6, 0; 2) | 82 | 228 |
| 4 | (6, 2; 2) | 81 | 228 |
| 5 | (4, 0; 4) | 70 | 228 |

### C2: exhaustive affine membership

Use z as the four binary coordinate bits (two for row, two for column), not as two scalar coordinates or freely chosen row/column generators. For each of the 2¹⁶ arrays, x(0) forces b and x(eₖ) XOR b forces each coefficient aₖ. Check x(z) against all sixteen cells; 32 arrays pass. Independent XOR enumeration of the four coordinate planes and the constant bit gives 32 distinct arrays and the exact same family: True.

### C3: greedy counterexample

The weights `(99,0), (0,100), (0,100), (0,100)` belong to A/B/C/D respectively. A block's weighted read is a representative **cell-detail** read inside that 2×2 block; the underlying grid is a mixed checkerboard, so after collapse its 2×2 count cannot determine the cell. A deadline at the first epoch requires at least one collapse, and the second forces the root collapse. With the round-5 frontier charge, full expansion is 21 bits, and the caps are 20, 6 bits. More than one collapse is legal at a deadline; there are 17 reachable frontiers and 16 feasible first-epoch frontiers. DP searches them all.

Greedy cumulative loss before taking its first action is A=99, B=C=D=100, so it collapses A. It ignores that every block must lose detail by epoch 2 anyway. The optimal schedule preserves A until after epoch 1, then collapses to the root. Both lose every epoch-2 fine-detail read (root count 8 of 16, each queried cell’s sharp count range [0,1]), but only the optimal schedule preserves the 99 first-epoch reads.

| Schedule | Epoch | Collapses | Bits | Successful reads |
|---|---:|---|---:|---:|
| Greedy | 1 | A | 20 | 0 |
| Greedy | 2 | B, C, D, root | 6 | 0 |
| Optimal | 1 | B | 20 | 99 |
| Optimal | 2 | A, C, D, root | 6 | 0 |

The fine-detail interpretation and a first-epoch collapse deadline are essential, not implicit in aggregate count queries. As an explicit sensitivity check, keeping the same weights and caps but reading the 2×2 aggregate counts instead gives greedy / optimal = 99 / 99; the first-level collapse preserves the block aggregate. With no first-epoch deadline, postponing all collapses would also preserve A. These alternatives are not substituted for the stated greedy-failure case.

## Verification

Regenerate from the repo root:

```sh
python -m training.fractal.round6 --record-tests
```

Python 3.13.5 (main, Aug 10 2026, 12:06:59) [GCC 14.2.0]; Linux-6.18.64-x86_64-with-glibc2.41.

Two fresh interpreter runs: 1.279s and 1.264s. Non-runtime deep equality: **True**.

First SHA-256 `5acecb7b4d1637a10197786aeff7ff5bb6b27f8bcf4d9d770105bf554ca24106`; second SHA-256 `5acecb7b4d1637a10197786aeff7ff5bb6b27f8bcf4d9d770105bf554ca24106`. The JSON retains the whole second result as well as the first. Timing and test output metadata are not inputs to the measurement hash.

### round6

```sh
.venv/bin/python -m pytest -q tests/test_fractal_round6_part_a.py tests/test_fractal_round6_part_b.py tests/test_fractal_round6_part_c.py tests/test_fractal_round6_report.py
```

Exit code: 0.

```text
.....................                                                    [100%]
21 passed in 4.65s
```

### all_fractal

```sh
.venv/bin/python -m pytest -q tests/test_fractal_contract.py tests/test_fractal_counting.py tests/test_fractal_discovery.py tests/test_fractal_exhaustive.py tests/test_fractal_parity.py tests/test_fractal_round2_depth.py tests/test_fractal_round2_learner.py tests/test_fractal_round2_pyramid.py tests/test_fractal_round2_sieve.py tests/test_fractal_round3_learner.py tests/test_fractal_round3_oracle.py tests/test_fractal_round3_partition.py tests/test_fractal_round3_replay.py tests/test_fractal_round4.py tests/test_fractal_round5_forgetting.py tests/test_fractal_round5_planner.py tests/test_fractal_round5_report.py tests/test_fractal_round5_tower.py tests/test_fractal_round6_part_a.py tests/test_fractal_round6_part_b.py tests/test_fractal_round6_part_c.py tests/test_fractal_round6_report.py tests/test_fractal_spotchecks.py tests/test_fractal_stencils.py
```

Exit code: 0.

```text
................................................................................................................           [100%]
112 passed, 166 subtests passed in 26.42s
```

### full_suite

```sh
.venv/bin/python -m pytest -q tests
```

Exit code: 2.

```text
E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/HiveMIND0.2/training/reports/retained-skills/work-order-cases.json'
=========================== short test summary info ============================
ERROR tests/test_gate_split.py - FileNotFoundError: [Errno 2] No such file or...
ERROR tests/test_hours.py - FileNotFoundError: [Errno 2] No such file or dire...
ERROR tests/test_slice_deadline.py - FileNotFoundError: [Errno 2] No such fil...
ERROR tests/test_talk_saved.py - FileNotFoundError: [Errno 2] No such file or...
!!!!!!!!!!!!!!!!!!! Interrupted: 4 errors during collection !!!!!!!!!!!!!!!!!!!!
4 errors in 4.36s
```

Full-suite collection fails at the same missing pinned-base files as round 5: `.github/workflows/grow.yml` and `training/reports/retained-skills/work-order-cases.json`. The four collection errors were also reproduced before this round's new tests. The experiment does not repair unrelated missing files or claim full-project success. The JSON contains unedited stdout/stderr and exit codes for every test command.

## Disclaimer

- **Assumptions.** All costs are logical payload bits including the specified tags, boundary flag and Rice parameter, not physical memory, Python heap, encoder workspace, compute, or bus traffic. Like the pinned round-2 store, all records have known indexed slot lengths and grid dimensions; an unframed concatenated stream would require separately charged lengths or self-delimiting codes. Part A prioritizes the explicit 32 parity bits (including its tag) and uses three-bit headers on flat auditor allocations; it also tests the universal and additional-header interpretations. Part B fixes seed 20261214 for the new overlays, samples endpoints uniformly conditional on area, and awards fallback complete levels only (repo-forced extra full levels are separately checked). Part C uses the inherited round-5 budgets and aligned count queries, saturates quadrant 2 to one (zero saturation is also tested), scores after collapse, and uses the explicit first-epoch and fine-detail read assumptions for the greedy counterexample as documented above.
- **Alternatives rejected and why.** The 95-scale all-flat oracle cannot be used as a mixed-allocation benchmark; its candidate set excludes the sieve. We did not silently equate the 31-bit parity generator payload with the 57-bit factored count-pyramid payload, assume the repo already packs base-5 digits, or add coarse arrays redundantly. We did not change the standard stream, adjust thresholds, use oracle labels in the plaquette decoder, or score partial scales. A per-class quota or greedy knapsack would not establish the requested offline maximum. For the Rice code, a fixed-width sparse-index list or explicit D cardinality would change the requested charge; the frame length is used instead. For C3, 2×2 aggregate queries survive the first collapse, and no epoch-1 deadline permits postponing collapse: neither reproduces the stated counterexample. Those are measured/tested as alternatives, not hidden changes to the primary fixtures.
- **What could be wrong.** The auditor might intend a genuinely uniform framing tax or count-query cost model rather than the explicit storage-only parity charge. The auditor's compact generator codec and plaquette codec may read/reconstruct more bits and take more switch operations to answer counts than the factored pyramid. These experiments establish existence, exactness and offline storage performance, not cheap incremental reads, online admission, hardware cost, or generalization. Solid rectangles induce sparse mixed differences; natural or random high-curvature inputs may erase the advantage. The overlay uses one specified seed and distribution, not all rectangles, all mixtures, or natural images. C3 is not determined solely by its weights and final deadline without defining the read granularity and earlier deadline; the pass is conditional on the explicit fixture. Full-project verification is blocked if the unrelated base files are absent.
- **Evidence that would change this conclusion.** A different complete auditor bit ledger, a cost model charging record framing or query operations, a counterexample to the inverse or exact-count verification, a feasible better allocation under the same candidate set, or an independent reproduction disagreeing with the DP would reopen A or B. Predeclared additional budgets and independent streams (including high-curvature and non-rectangular overlays) plus a fixed online/read-cost comparison would test B beyond this fixture. A fully specified alternative C3 read/deadline trace could change its verdict. Restoring the missing base fixtures would allow full-suite verification.
