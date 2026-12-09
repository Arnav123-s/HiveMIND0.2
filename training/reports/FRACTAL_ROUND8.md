# Fractal Round 8 — hybrid plaquette/exception records

Base: `85bb7cee1bcf6d54d8cc646429f1c903dcc8eb13` (`codex/fractal-round7`); branch: `codex/fractal-round8`. Standalone experiment; no generation-path change.

**Fixed-line verdict: FAIL (one or more fixed lines not met).** The fixed thresholds and stream draws have not been altered. A failed line is a result, not permission to recode the cost or score.

## Representation and scoring

The interior mixed XOR difference D uses the same row-major gaps and 2L−1 boundary differences as rounds 6/7. Every bit below is an actual emitted bit; the known grid side L and externally indexed exact record length are supplied to the decoder as in the base.

| Mode | Two-bit tag | Content after tag | Charged bits at L=16 | Scored scales |
|---|---|---|---:|---:|
| P — pure plaquette | 00 | Identical round-6/7 plaquette string | 2 + old P length | 5 |
| H — hybrid | 01 | gamma(f+1), old P of X XOR F, f sorted row-major addresses | 2 + gamma(f+1) + old P length + 8f | 5 |
| C — Scale-2 count fallback | 10 | 16 exact 4×4 counts, radix-17 packed in 79 bits | 81 | 3 |
| R — raw | 11 | All cells in row-major order | 258 | 5 |

The unchanged inner P string retains the two-bit flat/nonflat prefix, boundary flag (nonempty D only), optional boundary, 3-bit Rice parameter, and gap-coded interior ones. For an empty D its width is 33 bits at L=16; the new pure outer tag makes that 35 bits. The hybrid adds one outer tag, not a second outer pure tag. For gamma(f+1), the count costs 2 floor(log₂(f+1)) + 1 bits, including f=0 and f=L². Each exception charges ceil(log₂(L²)) address bits and no value bit. The count and frame length locate the exact end of the embedded P and the start of the fixed-width exception tail. The decoder checks ordered, distinct in-range addresses, decodes P, and toggles each address once. There is no source-derived side information.

To satisfy **both** the fixed 81-bit fallback charge and the two-bit four-mode marker, the fallback repacks the same sixteen independent counts as digits of radix (L/4)²+1; at L=16 their joint rank needs only 66 bits and is padded to 79 payload bits. The previous 80-bit flat array plus one-bit tag cannot literally be wrapped in two tag bits and remain 81 bits. Repacking leaves all count values, recovered queries, three nominal scored levels and cost unchanged; the two extra fine levels are never guessed. This is not a fifth option or an uncharged bit. At parameterized L=4, sixteen raw binary counts have no spare bit, so the fallback uses 18 bits; at L≥8 the old Scale-2 widths are retained. Sizes are powers of two ≥4.

Aligned scales are coarse to fine (16, 8, 4, 2, 1 cell side). One multiple-choice DP over all pattern slots and the whole 2,560-bit budget selects exactly one of P/H/C/R per pattern. The DP maximizes nominal complete-scale score, then minimizes bits, then uses lexicographic option indices (P, H, C, R). No family quotas, partial scale points or extra credit for saturated fallback blocks. Every lossless candidate is checked by real decoding, raw-cell equality and independently recomputed aligned counts at every scale, even if the DP discards it. Every fallback candidate is decoded and every recoverable count checked; unknown fine counts stay unknown. A discrepancy aborts the measurement. C is explicitly not a general full-grid record.

## F selection

Deterministic, grid-only heuristic (not an exhaustive global search):

> Deterministic multi-start bit-cost greedy extraction, not global search.
> Start from empty F, a fitted row/column parity base, a zero-boundary
> base, and local majority-smoothed bases. At each step test adding or
> removing one exception; on a singleton stall test local domino/line/
> square moves. Only strict improvements of the search objective are
> accepted, ties prefer fewer flips and then the smaller integer mask.
> Besides actual charged-cost descent, follow discounted-address (half
> and three-quarter price) descents from empty F to cross local barriers;
> EVERY prefix is evaluated with the real, undiscounted encoded length,
> and the best prefix is then descended using the full charge again.
> Starts farther than 64 bits from the initial real empty-F cost are
> skipped to bound unproductive work on dense grids. The final choice
> always minimizes real cost among the visited candidates; discounts
> are a search aid, never a change to the charged address ledger.

The parity seed tries every source row as an initial column vector, alternates row and column majority votes to a non-improving Hamming-distance step, and retains the least-mismatch (then smallest-mask) fit; ties in votes keep the previous bit. The smoothing seeds use clipped 4-neighbor or 3×3 majority votes, one or two passes, preserving the current cell on a tie. The zero-boundary seed toggles just the one-valued first-row/column cells. Local multi-cell moves are contiguous dominoes, length-three lines and 2×2 squares.

The search's predicted charged length is checked against the actual serialized hybrid record. F is a set (add/remove via XOR); the final list is sorted and distinct. No stream label, clean parity target, injected defect addresses, random seed, or pass-line information is supplied to the selector. The empty-F hybrid is a candidate even when no flip is beneficial, but P then costs less.

## Stream results against the fixed lines

- **S1 (sponge):** standard round-2 seed `20261212`; unchanged round-7 B1 roughness=5, radius=0, walk seed `20261215`, 256 clipped cardinal steps per clumped slot; 16 untouched parity slots. No reseeding. Fresh round-7 control: 146/160 at 2,542 bits, 7 fallbacks (exact match).
- **S2 (noisy parity):** unchanged round-7 B2 permutation draws with seed `20261216`; 13 of 256 distinct positions (5.078125%, nominal 5%) flipped in each of the 16 original parity slots; 16 unchanged round-2 clumped grids. Round-7 B2 mean pure record length reproduced: 191.375 bits (before the two outer mode bits).
- **S3 (regression):** exact round-2 standard stream, seed `20261212`; fresh round-7 control 160/160 at 1,484 bits.

| Stream | Fixed score line | P / H / C / R selections | Bits used / budget | Score / 160 | Noisy P/H at 5 scales | Verdict |
|---|---:|---:|---:|---:|---:|---|
| S1 | ≥156 | 18 / 6 / 8 / 0 | 2,461 / 2,560 | 144 / 160 | — | **FAIL** |
| S2 | ≥152 | 10 / 11 / 11 / 0 | 2,507 / 2,560 | 138 / 160 | 5/16 (≥14) | **FAIL** |
| S3 | ≥160 | 26 / 6 / 0 / 0 | 1,482 / 2,560 | 160 / 160 | — | **PASS** |

**Observed behavior:** The rough walk blobs have mean tagged P/H costs 183.062 / 181.375 bits; the limited savings do not offset the added outer mode charge on the stream. The noisy parity grids have mean tagged P/H costs 193.375 / 143.750 bits, with mean |F| = 12.312 and mean residual |D| = 0.688. The exceptions capture much of the speckle, but their address-only ledger is still too expensive at the pinned budget. The standard regression retains all five scales.

### Bits and score by allocated mode

| Stream | Record | Patterns | Total charged bits | Complete-scale score |
|---|---|---:|---:|---:|
| S1 | plaquette | 18 | 853 | 90 |
| S1 | hybrid | 6 | 960 | 30 |
| S1 | fallback | 8 | 648 | 24 |
| S1 | raw | 0 | 0 | 0 |
| S2 | plaquette | 10 | 505 | 50 |
| S2 | hybrid | 11 | 1,111 | 55 |
| S2 | fallback | 11 | 891 | 33 |
| S2 | raw | 0 | 0 | 0 |
| S3 | plaquette | 26 | 1,065 | 130 |
| S3 | hybrid | 6 | 417 | 30 |
| S3 | fallback | 0 | 0 | 0 |
| S3 | raw | 0 | 0 | 0 |

S2 noisy subgroup: {'plaquette': 0, 'hybrid': 5, 'fallback': 11, 'raw': 0}; raw does not satisfy the P/H requirement. One fallback costs two points, so S1 permits at most 2 fallbacks, S2 at most 4, and S3 none.

| Stream | All pure bits | Cheapest all-exact bits with offered candidates | Unused budget | Exact lossless checks | Verified fallback records |
|---|---:|---:|---:|---:|---:|
| S1 | 3,489 | 3,455 | 99 | 96/96 | 32/32 |
| S2 | 4,082 | 3,222 | 53 | 96/96 | 32/32 |
| S3 | 1,548 | 1,482 | 1078 | 96/96 | 32/32 |

For S2, the minimum budget satisfying **both** fixed lines with the actual offered candidates is **3,082 bits** (fixed budget 2,560). This cost certificate enumerates at most two nonqualifying noisy slots and compares the cheapest full-record upgrades from fallback for the remaining clumped slots. It is not another deployed allocator or a claim of global optimality over every possible F; it explains the observed candidate-limited result.

## Why the failed pass lines cannot be reached by a better F search alone

An independent **all-flip-set lower bound** is calculated from each source grid, without using the greedy selector. This is an optimistic relaxation of the format, not a new record or deployed allocator.

Let q(c) be the number of currently nonzero D entries incident to cell c. For any set of f flipped cells, at most the sum of the f largest q(c) original defects can disappear (the union is no larger than the sum). Ignore overlap and all newly created defects. This gives a lower bound n on the remaining defect count. Apply the same calculation to every suffix of the row-major original D positions: if even the f largest suffix incidences cannot cover all its ones, at least one residual defect is in that suffix. Thus obtain a lower bound M on last residual position + 1. Bounds are independent, so they need not be simultaneously attainable.

For a nonempty residual with n_actual ones and last+1 = M_actual, the sum of preceding gaps is M_actual − n_actual. For each Rice parameter k, each remainder is at most 2^k−1, so payload length is at least **k·n_actual + max(n_actual, ceil(M_actual / 2^k))**. The expression is monotone in both variables; substitute their lower bounds (n ≥ 1) and minimize over all eight allowed k. If n=0 is possible, also allow the fixed flat P cost. Charge all actual tag/count/address widths for each f.

Handle a zero boundary separately: it forces every originally-one boundary cell (first row or column) to flip, and no originally-zero boundary cell may flip. Update D for those forced flips, then bound the remaining interior flips in the same optimistic way. The nonzero-boundary branch charges its 31 bits and relaxes which boundaries are attainable. Minimize over both branches and every f from 0 to L². This includes every possible F, even if an optimistic residual is not realizable.

Use these lower-bound costs for P/H and the exact raw and fallback costs in a proof-only outcome-indexed DP (score, noisy qualifying count), separately from the actual bit-indexed selection. Since every real candidate costs at least its bound, every real allocation also does. Hence a lower bound above 2,560 is a certificate of infeasibility under this exact record format, not just a bad result of the heuristic.

| Stream | Fixed score threshold | Qualifying noisy threshold | Minimum bits lower bound to meet both | Upper bound on score within 2,560 | Upper bound on noisy P/H within 2,560 | Format infeasible? |
|---|---:|---:|---:|---:|---:|---|
| S1 | 156 | — | **2,637** | 154 | — | **True** |
| S2 | 152 | 14 | **2,790** | 146 | 9 | **True** |

Even granting a hypothetical additional two-bit saving per slot (for example, if the old P prefix could be reused as an outer marker), a 32-pattern stream can save at most 64 bits. The respective lower bounds would still exceed 2,560 bits. The charged implementation does not take that hypothetical saving.

The JSON includes all 64 per-pattern lower bounds. The proof does not calculate the world's best F, or guarantee the upper score is attainable; it establishes that even an unrealistically favorable set of residuals cannot reach the two pinned targets. Improving search alone cannot resolve the gap under this format and these fixtures.

### Per-pattern measurements

The JSON retains the actual candidate bit strings, selected mode and score, F addresses and count width, original and residual D counts, and the original injected S2 noise addresses (for verification only). Costs in the following tables are complete tagged records.

#### S1

| Slot | Family | &#124;D(X)&#124; | &#124;D(X XOR F)&#124; | &#124;F&#124; | P bits | H bits | C bits | R bits | Chosen | Bits | Score |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 0 | jagged | 28 | 24 | 1 | 163 | 162 | 81 | 258 | hybrid | 162 | 5 |
| 1 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 2 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 3 | jagged | 55 | 55 | 0 | 214 | 215 | 81 | 258 | fallback | 81 | 3 |
| 4 | jagged | 55 | 55 | 0 | 222 | 223 | 81 | 258 | fallback | 81 | 3 |
| 5 | jagged | 24 | 20 | 4 | 154 | 146 | 81 | 258 | hybrid | 146 | 5 |
| 6 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 7 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 8 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 9 | jagged | 40 | 40 | 0 | 178 | 179 | 81 | 258 | plaquette | 178 | 5 |
| 10 | jagged | 47 | 39 | 2 | 210 | 209 | 81 | 258 | fallback | 81 | 3 |
| 11 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 12 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 13 | jagged | 43 | 29 | 4 | 202 | 198 | 81 | 258 | fallback | 81 | 3 |
| 14 | jagged | 42 | 42 | 0 | 198 | 199 | 81 | 258 | fallback | 81 | 3 |
| 15 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 16 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 17 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 18 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 19 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 20 | jagged | 42 | 30 | 3 | 192 | 189 | 81 | 258 | hybrid | 189 | 5 |
| 21 | jagged | 36 | 28 | 2 | 170 | 168 | 81 | 258 | hybrid | 168 | 5 |
| 22 | jagged | 52 | 52 | 0 | 217 | 218 | 81 | 258 | fallback | 81 | 3 |
| 23 | jagged | 21 | 17 | 1 | 142 | 138 | 81 | 258 | hybrid | 138 | 5 |
| 24 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 25 | jagged | 50 | 50 | 0 | 189 | 190 | 81 | 258 | fallback | 81 | 3 |
| 26 | jagged | 27 | 25 | 1 | 162 | 157 | 81 | 258 | hybrid | 157 | 5 |
| 27 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 28 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 29 | jagged | 22 | 22 | 0 | 115 | 116 | 81 | 258 | plaquette | 115 | 5 |
| 30 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 31 | jagged | 42 | 34 | 2 | 201 | 195 | 81 | 258 | fallback | 81 | 3 |

#### S2

| Slot | Family | &#124;D(X)&#124; | &#124;D(X XOR F)&#124; | &#124;F&#124; | P bits | H bits | C bits | R bits | Chosen | Bits | Score |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 0 | clumped | 7 | 3 | 2 | 81 | 79 | 81 | 258 | hybrid | 79 | 5 |
| 1 | noisy_parity | 42 | 0 | 13 | 201 | 146 | 81 | 258 | hybrid | 146 | 5 |
| 2 | noisy_parity | 38 | 0 | 13 | 193 | 146 | 81 | 258 | hybrid | 146 | 5 |
| 3 | clumped | 4 | 4 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 4 | clumped | 12 | 12 | 2 | 108 | 85 | 81 | 258 | hybrid | 85 | 5 |
| 5 | clumped | 6 | 6 | 0 | 79 | 80 | 81 | 258 | plaquette | 79 | 5 |
| 6 | noisy_parity | 24 | 2 | 8 | 153 | 127 | 81 | 258 | hybrid | 127 | 5 |
| 7 | noisy_parity | 44 | 0 | 13 | 208 | 146 | 81 | 258 | fallback | 81 | 3 |
| 8 | noisy_parity | 38 | 0 | 13 | 193 | 146 | 81 | 258 | fallback | 81 | 3 |
| 9 | clumped | 4 | 4 | 0 | 36 | 37 | 81 | 258 | plaquette | 36 | 5 |
| 10 | clumped | 4 | 4 | 0 | 37 | 38 | 81 | 258 | plaquette | 37 | 5 |
| 11 | noisy_parity | 40 | 0 | 13 | 197 | 146 | 81 | 258 | fallback | 81 | 3 |
| 12 | noisy_parity | 46 | 0 | 13 | 213 | 146 | 81 | 258 | fallback | 81 | 3 |
| 13 | clumped | 6 | 6 | 0 | 74 | 75 | 81 | 258 | plaquette | 74 | 5 |
| 14 | clumped | 4 | 4 | 0 | 36 | 37 | 81 | 258 | plaquette | 36 | 5 |
| 15 | noisy_parity | 42 | 0 | 13 | 202 | 146 | 81 | 258 | fallback | 81 | 3 |
| 16 | noisy_parity | 37 | 0 | 13 | 189 | 146 | 81 | 258 | fallback | 81 | 3 |
| 17 | noisy_parity | 38 | 0 | 13 | 194 | 146 | 81 | 258 | fallback | 81 | 3 |
| 18 | noisy_parity | 40 | 0 | 13 | 198 | 146 | 81 | 258 | fallback | 81 | 3 |
| 19 | noisy_parity | 31 | 4 | 11 | 173 | 142 | 81 | 258 | hybrid | 142 | 5 |
| 20 | clumped | 2 | 2 | 0 | 51 | 52 | 81 | 258 | plaquette | 51 | 5 |
| 21 | clumped | 2 | 2 | 0 | 52 | 53 | 81 | 258 | plaquette | 52 | 5 |
| 22 | clumped | 4 | 4 | 0 | 68 | 69 | 81 | 258 | plaquette | 68 | 5 |
| 23 | clumped | 4 | 4 | 0 | 37 | 38 | 81 | 258 | plaquette | 37 | 5 |
| 24 | noisy_parity | 27 | 5 | 9 | 163 | 133 | 81 | 258 | hybrid | 133 | 5 |
| 25 | clumped | 6 | 2 | 2 | 46 | 43 | 81 | 258 | hybrid | 43 | 5 |
| 26 | clumped | 6 | 4 | 2 | 80 | 47 | 81 | 258 | hybrid | 47 | 5 |
| 27 | noisy_parity | 42 | 0 | 13 | 203 | 146 | 81 | 258 | fallback | 81 | 3 |
| 28 | noisy_parity | 42 | 0 | 13 | 199 | 146 | 81 | 258 | fallback | 81 | 3 |
| 29 | clumped | 6 | 8 | 2 | 78 | 76 | 81 | 258 | hybrid | 76 | 5 |
| 30 | noisy_parity | 48 | 0 | 13 | 215 | 146 | 81 | 258 | fallback | 81 | 3 |
| 31 | clumped | 8 | 10 | 2 | 90 | 87 | 81 | 258 | hybrid | 87 | 5 |

#### S3

| Slot | Family | &#124;D(X)&#124; | &#124;D(X XOR F)&#124; | &#124;F&#124; | P bits | H bits | C bits | R bits | Chosen | Bits | Score |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 0 | clumped | 7 | 3 | 2 | 81 | 79 | 81 | 258 | hybrid | 79 | 5 |
| 1 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 2 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 3 | clumped | 4 | 4 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 4 | clumped | 12 | 12 | 2 | 108 | 85 | 81 | 258 | hybrid | 85 | 5 |
| 5 | clumped | 6 | 6 | 0 | 79 | 80 | 81 | 258 | plaquette | 79 | 5 |
| 6 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 7 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 8 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 9 | clumped | 4 | 4 | 0 | 36 | 37 | 81 | 258 | plaquette | 36 | 5 |
| 10 | clumped | 4 | 4 | 0 | 37 | 38 | 81 | 258 | plaquette | 37 | 5 |
| 11 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 12 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 13 | clumped | 6 | 6 | 0 | 74 | 75 | 81 | 258 | plaquette | 74 | 5 |
| 14 | clumped | 4 | 4 | 0 | 36 | 37 | 81 | 258 | plaquette | 36 | 5 |
| 15 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 16 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 17 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 18 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 19 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 20 | clumped | 2 | 2 | 0 | 51 | 52 | 81 | 258 | plaquette | 51 | 5 |
| 21 | clumped | 2 | 2 | 0 | 52 | 53 | 81 | 258 | plaquette | 52 | 5 |
| 22 | clumped | 4 | 4 | 0 | 68 | 69 | 81 | 258 | plaquette | 68 | 5 |
| 23 | clumped | 4 | 4 | 0 | 37 | 38 | 81 | 258 | plaquette | 37 | 5 |
| 24 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 25 | clumped | 6 | 2 | 2 | 46 | 43 | 81 | 258 | hybrid | 43 | 5 |
| 26 | clumped | 6 | 4 | 2 | 80 | 47 | 81 | 258 | hybrid | 47 | 5 |
| 27 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 28 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 29 | clumped | 6 | 8 | 2 | 78 | 76 | 81 | 258 | hybrid | 76 | 5 |
| 30 | parity | 0 | 0 | 0 | 35 | 36 | 81 | 258 | plaquette | 35 | 5 |
| 31 | clumped | 8 | 10 | 2 | 90 | 87 | 81 | 258 | hybrid | 87 | 5 |

## Re-measured cost crossover in |D|

Use the same unfiltered pool as round-7 B3: 96 roughness-0…5 walk-mask observations and 96 parity-noise observations at 0, 1, 2, 3, 5 and 13 flips, 192 total. No duplicate parity controls across roughness levels and no conditioning on which option won. Group by **original** defect count |D(X)|, not residual |D(X XOR F)|; price actual records including all tags, gamma counts and addresses. Fallback is the pinned 81-bit three-scale record.

All 576 lossless candidate observations and 192 fallback observations were checked exactly (some are the same grids as in S1–S3).

| Pair (left vs right) | First observed D right strictly cheaper | Last observed D left strictly cheaper | Both strict outcomes at D | Ties at D | First D right cheaper for all later observations | First D right mean cheaper | Later mean reversals | Overall left / tie / right |
|---|---:|---:|---|---|---:|---:|---|---:|
| plaquette / hybrid | 2 | 55 | [2, 3, 4, 5, 6, 7, 8, 10, 12, 13, 16, 17, 19, 24, 40, 42] | [5, 12] | — | 2 | [5, 7, 9, 11, 15, 22, 23, 50, 52, 55] | 85 / 2 / 105 |
| plaquette / fallback | 7 | 7 | [7] | [6, 8] | 9 | 7 | [] | 80 / 4 / 108 |
| hybrid / fallback | 7 | 20 | [8, 10, 12, 13, 14, 16] | [7] | 21 | 7 | [8, 10, 18, 20] | 120 / 2 / 70 |

A crossover is empirical, not a universal D-only threshold: gaps, boundary presence, local arrangement and extractability of the defects matter. P and H both retain all five scales, while C is a cheaper lower-fidelity representation on some patterns, not a lossless alternative. Mixed outcomes at a D value and nonmonotone mean reversals are reported instead of fitting a spurious single cutoff.

| Original &#124;D&#124; | N | P min / mean / max | H min / mean / max | C bits | P vs H (left / tie / right) | P vs C | H vs C |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 20 | 35 / 35 / 35 | 36 / 36 / 36 | 81 | 20 / 0 / 0 | 20 / 0 / 0 | 20 / 0 / 0 |
| 1 | 5 | 44 / 46.400 / 48 | 45 / 47.400 / 49 | 81 | 5 / 0 / 0 | 5 / 0 / 0 | 5 / 0 / 0 |
| 2 | 6 | 51 / 53.667 / 56 | 46 / 51.833 / 57 | 81 | 4 / 0 / 2 | 6 / 0 / 0 | 6 / 0 / 0 |
| 3 | 6 | 57 / 60.333 / 63 | 57 / 60 / 64 | 81 | 4 / 0 / 2 | 6 / 0 / 0 | 6 / 0 / 0 |
| 4 | 23 | 54 / 64.217 / 69 | 46 / 53.957 / 68 | 81 | 8 / 0 / 15 | 23 / 0 / 0 | 23 / 0 / 0 |
| 5 | 8 | 69 / 72.125 / 74 | 70 / 72.500 / 75 | 81 | 5 / 1 / 2 | 8 / 0 / 0 | 8 / 0 / 0 |
| 6 | 13 | 69 / 76.231 / 81 | 54 / 60.385 / 79 | 81 | 4 / 0 / 9 | 10 / 3 / 0 | 13 / 0 / 0 |
| 7 | 6 | 80 / 82.667 / 85 | 81 / 83.333 / 85 | 81 | 5 / 0 / 1 | 2 / 0 / 4 | 0 / 2 / 4 |
| 8 | 14 | 81 / 87.286 / 90 | 54 / 65.143 / 90 | 81 | 1 / 0 / 13 | 0 / 1 / 13 | 10 / 0 / 4 |
| 9 | 1 | 92 / 92 / 92 | 93 / 93 / 93 | 81 | 1 / 0 / 0 | 0 / 0 / 1 | 0 / 0 / 1 |
| 10 | 15 | 85 / 95.867 / 100 | 64 / 75.267 / 100 | 81 | 5 / 0 / 10 | 0 / 0 / 15 | 10 / 0 / 5 |
| 11 | 3 | 103 / 103.333 / 104 | 104 / 104.333 / 105 | 81 | 3 / 0 / 0 | 0 / 0 / 3 | 0 / 0 / 3 |
| 12 | 5 | 96 / 104.800 / 109 | 64 / 81.200 / 109 | 81 | 1 / 1 / 3 | 0 / 0 / 5 | 3 / 0 / 2 |
| 13 | 7 | 104 / 110 / 114 | 71 / 97.857 / 111 | 81 | 3 / 0 / 4 | 0 / 0 / 7 | 2 / 0 / 5 |
| 14 | 5 | 113 / 115.800 / 117 | 80 / 87.200 / 116 | 81 | 0 / 0 / 5 | 0 / 0 / 5 | 4 / 0 / 1 |
| 15 | 1 | 121 / 121 / 121 | 122 / 122 / 122 | 81 | 1 / 0 / 0 | 0 / 0 / 1 | 0 / 0 / 1 |
| 16 | 9 | 117 / 120.889 / 124 | 80 / 93.778 / 124 | 81 | 3 / 0 / 6 | 0 / 0 / 9 | 6 / 0 / 3 |
| 17 | 4 | 119 / 123.500 / 127 | 110 / 119.500 / 127 | 81 | 2 / 0 / 2 | 0 / 0 / 4 | 0 / 0 / 4 |
| 18 | 3 | 128 / 131.667 / 134 | 79 / 79.667 / 80 | 81 | 0 / 0 / 3 | 0 / 0 / 3 | 3 / 0 / 0 |
| 19 | 2 | 103 / 117 / 131 | 98 / 115 / 132 | 81 | 1 / 0 / 1 | 0 / 0 / 2 | 0 / 0 / 2 |
| 20 | 1 | 138 / 138 / 138 | 80 / 80 / 80 | 81 | 0 / 0 / 1 | 0 / 0 / 1 | 1 / 0 / 0 |
| 21 | 1 | 142 / 142 / 142 | 138 / 138 / 138 | 81 | 0 / 0 / 1 | 0 / 0 / 1 | 0 / 0 / 1 |
| 22 | 1 | 115 / 115 / 115 | 116 / 116 / 116 | 81 | 1 / 0 / 0 | 0 / 0 / 1 | 0 / 0 / 1 |
| 23 | 1 | 148 / 148 / 148 | 149 / 149 / 149 | 81 | 1 / 0 / 0 | 0 / 0 / 1 | 0 / 0 / 1 |
| 24 | 3 | 143 / 150 / 154 | 127 / 139 / 146 | 81 | 1 / 0 / 2 | 0 / 0 / 3 | 0 / 0 / 3 |
| 25 | 1 | 145 / 145 / 145 | 144 / 144 / 144 | 81 | 0 / 0 / 1 | 0 / 0 / 1 | 0 / 0 / 1 |
| 27 | 2 | 162 / 162.500 / 163 | 133 / 145 / 157 | 81 | 0 / 0 / 2 | 0 / 0 / 2 | 0 / 0 / 2 |
| 28 | 1 | 163 / 163 / 163 | 162 / 162 / 162 | 81 | 0 / 0 / 1 | 0 / 0 / 1 | 0 / 0 / 1 |
| 31 | 1 | 173 / 173 / 173 | 142 / 142 / 142 | 81 | 0 / 0 / 1 | 0 / 0 / 1 | 0 / 0 / 1 |
| 36 | 1 | 170 / 170 / 170 | 168 / 168 / 168 | 81 | 0 / 0 / 1 | 0 / 0 / 1 | 0 / 0 / 1 |
| 37 | 1 | 189 / 189 / 189 | 146 / 146 / 146 | 81 | 0 / 0 / 1 | 0 / 0 / 1 | 0 / 0 / 1 |
| 38 | 3 | 193 / 193.333 / 194 | 146 / 146 / 146 | 81 | 0 / 0 / 3 | 0 / 0 / 3 | 0 / 0 / 3 |
| 40 | 3 | 178 / 191 / 198 | 146 / 157 / 179 | 81 | 1 / 0 / 2 | 0 / 0 / 3 | 0 / 0 / 3 |
| 42 | 7 | 192 / 199.429 / 203 | 146 / 166.714 / 199 | 81 | 1 / 0 / 6 | 0 / 0 / 7 | 0 / 0 / 7 |
| 43 | 1 | 202 / 202 / 202 | 198 / 198 / 198 | 81 | 0 / 0 / 1 | 0 / 0 / 1 | 0 / 0 / 1 |
| 44 | 1 | 208 / 208 / 208 | 146 / 146 / 146 | 81 | 0 / 0 / 1 | 0 / 0 / 1 | 0 / 0 / 1 |
| 46 | 1 | 213 / 213 / 213 | 146 / 146 / 146 | 81 | 0 / 0 / 1 | 0 / 0 / 1 | 0 / 0 / 1 |
| 47 | 1 | 210 / 210 / 210 | 209 / 209 / 209 | 81 | 0 / 0 / 1 | 0 / 0 / 1 | 0 / 0 / 1 |
| 48 | 1 | 215 / 215 / 215 | 146 / 146 / 146 | 81 | 0 / 0 / 1 | 0 / 0 / 1 | 0 / 0 / 1 |
| 50 | 1 | 189 / 189 / 189 | 190 / 190 / 190 | 81 | 1 / 0 / 0 | 0 / 0 / 1 | 0 / 0 / 1 |
| 52 | 1 | 217 / 217 / 217 | 218 / 218 / 218 | 81 | 1 / 0 / 0 | 0 / 0 / 1 | 0 / 0 / 1 |
| 55 | 2 | 214 / 218 / 222 | 215 / 219 / 223 | 81 | 2 / 0 / 0 | 0 / 0 / 2 | 0 / 0 / 2 |

## Verification

From the repository root using the active Python environment with pytest:

```sh
python -m training.fractal.round8 --record-tests
```

Python 3.13.5 (main, Aug 10 2026, 12:06:59) [GCC 14.2.0]; Linux-6.18.64-x86_64-with-glibc2.41.

Two fresh Python processes: 7.434 s and 7.244 s. Deep equality of every non-runtime measurement field: **True**.

- First SHA-256: `7fca298dd5a330bc53221e70b7a0ab9b567b5b0f4083fd2cf65c539e2693fb3b`.
- Second SHA-256: `7fca298dd5a330bc53221e70b7a0ab9b567b5b0f4083fd2cf65c539e2693fb3b`.

The JSON contains both complete measurement results; only execution-time/test metadata is outside the comparison. Fixed-line failures remain in both results.

### round8

```sh
.venv/bin/python -m pytest -q tests/test_fractal_round8.py tests/test_fractal_round8_bounds.py
```

Exit code: 0.

```text
........................                                                 [100%]
24 passed in 13.34s
```

### all_fractal

```sh
.venv/bin/python -m pytest -q tests/test_fractal_contract.py tests/test_fractal_counting.py tests/test_fractal_discovery.py tests/test_fractal_exhaustive.py tests/test_fractal_parity.py tests/test_fractal_round2_depth.py tests/test_fractal_round2_learner.py tests/test_fractal_round2_pyramid.py tests/test_fractal_round2_sieve.py tests/test_fractal_round3_learner.py tests/test_fractal_round3_oracle.py tests/test_fractal_round3_partition.py tests/test_fractal_round3_replay.py tests/test_fractal_round4.py tests/test_fractal_round5_forgetting.py tests/test_fractal_round5_planner.py tests/test_fractal_round5_report.py tests/test_fractal_round5_tower.py tests/test_fractal_round6_part_a.py tests/test_fractal_round6_part_b.py tests/test_fractal_round6_part_c.py tests/test_fractal_round6_report.py tests/test_fractal_round7_codec.py tests/test_fractal_round7_part_a.py tests/test_fractal_round7_part_b.py tests/test_fractal_round7_part_c.py tests/test_fractal_round7_report.py tests/test_fractal_round8.py tests/test_fractal_round8_bounds.py tests/test_fractal_spotchecks.py tests/test_fractal_stencils.py
```

Exit code: 0.

```text
.......................................................................................................................... [ 71%]
.................................................                        [100%]
171 passed, 166 subtests passed in 46.12s
```

### full_suite

```sh
.venv/bin/python -m pytest -q tests
```

Exit code: 2.

```text
    return PathBase.read_text(self, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_abc.py:632: in read_text
    with self.open(mode='r', encoding=encoding, errors=errors, newline=newline) as f:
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
4 errors in 4.33s
```

Full-suite collection is still blocked by the same missing pinned-base files documented in round 7: `.github/workflows/grow.yml` and `training/reports/retained-skills/work-order-cases.json` (four collection errors). Both are absent from commit 85bb7ce. The JSON includes complete unedited stdout/stderr and exit codes. No full-project pass is claimed; unrelated fixtures were left untouched.

## Disclaimer

- **Assumptions.** Logical bit-string accounting with an externally known frame length and dyadic grid size; not physical switches, memory addressing overhead, CPU cost, or online storage. Scales are nominal complete exact counts. Full raw recovery is mandatory for P/H/R; C deliberately retains only three nominal scales, with any additional forced counts exact but unscored. The named seeds specify a finite test sample, and round-7 roughness changes the occupied area as well as geometry.
- **Alternatives rejected and why.** No oracle clean target or injected address list, free exceptions, uncharged mode/count flags, variable-length exception addresses, altered Rice code, added allocator modes, seed changes, family quotas, or moved pass lines. A greedy per-pattern allocator would not ensure a whole-budget optimum; an exhaustive search over all 2^(L²) flip sets is not the method used and would be computationally prohibitive. Radix-packing retained counts resolves the fixed tag/width tension without charging 82 bits or changing recovered counts.
- **What could be wrong.** The deterministic selector can stick in local minima and its true global compression gap is unknown. The DP is exact over its offered four candidates only. The all-F certificate proves the fixed S1 and S2 targets infeasible for the specified representation and fixtures, not that the reported scores attain the global maximum. The measured crossover can move with geometry, seeds, grid side, fitting method and the external framing convention. A verified fallback is not an exact reconstruction of every unknown raw cell.
- **What evidence would change it.** Any nonexact cell or retained count, mispriced bit string, inconsistent repeated measurement, or a better allocation over these candidates would invalidate the implementation. An independently verified cheaper F would improve the observed result; a counterexample to the mathematical lower bound or an allocation attaining the pinned lines under identical representation, seeds and budget would refute the certificate. Predeclared fresh seeds and real address/framing/read costs test generalization beyond these fixtures. Restoring any missing pinned-base fixtures is needed to establish full-project test status if collection remains blocked.
