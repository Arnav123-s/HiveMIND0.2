# Fractal Round 9 — exact entropy-priced hybrid and count ladder

Base: `fb15fd62919b235e02c8f37164b8cb848afa9ae8` (`codex/fractal-round8`); branch: `codex/fractal-round9`. Standalone 16×16 experiment; no generation-path change.

Round 8's certificate put its old S1/S2 fixed targets beyond 2,560 bits (at least 2,637 and 2,790 bits, respectively). This round changes the encoding and restores cheaper count options; it does not reseed or change the grids.

## Stage 1 — new format

All lengths are emitted, decodable logical bits, including every selected mode and count field. As in rounds 6–8, the indexed frame supplies the record length and the decoder knows the grid dimensions. The five aligned count levels are numbered 0–4, coarse to fine (16, 8, 4, 2, and 1 cell block sides).

| Candidate | Marker | Payload after marker | Exact charge at side 16 | Nominal exact scales |
|---|---|---|---:|---:|
| P | 00 | Unmodified round-6 plaquette encoding | 2 + old P length | 5 |
| H | 01 | gamma(f+1), hybrid base, rank of sorted f-cell exception set | 2 + gamma length + base length + E(256,f) | 5 |
| C0 | 1, 10-bit frame | Exact total count, 9 bits | 10 | 1 |
| C1 | 10 | Four block counts, radix 65, padded to 27 bits | 29 | 2 |
| C2 | 10 | Sixteen block counts, radix 17, padded to 79 bits | 81 | 3 |
| C3 | 10 | Sixty-four block counts, radix 5, packed in 149 bits | 151 | 4 |
| R | 11 | 256 row-major binary cells | 258 | 5 |

**Exact entropy charge.** For any universe of N positions and sorted set of m distinct positions, E(N,m) = (C(N,m) − 1).bit_length(), exactly ceil(log₂ C(N,m)) using integer arithmetic (zero bits when m=0 or N). For sorted zero-based positions p₁ < … < pₘ, the colex rank sumᵢ C(pᵢ,i) in [0, C(N,m)) is written in exactly E(N,m) bits and unranked by the decoder. The hybrid's exception list therefore costs E(256,f) bits total, not 8f (for example, f=13 costs 72 rather than 104 list bits); f is encoded separately as Elias gamma(f+1), length 2 floor(log₂(f+1)) + 1. This count and the external frame identify the exception rank at the end of the record. Unused rank values are invalid.

**Hybrid base.** The old grid transform gives 31 first-row/first-column boundary-difference bits and the 225 row-major interior mixed-XOR differences. The base grid is X XOR F. Its flat (D empty) form remains the 2-bit flat prefix plus 31 boundary bits = 33 bits, with no position payload and no need for a position codec selector. For a nonempty D, its exact price is

`2 + 1 + (31 if boundary nonzero else 0) + 1 + min(3 + R(D), 8 + E(225, d))`,

where d is the base's interior defect count and R(D) is the minimum Rice gap payload length over k=0,…,7. The first 2 bits select the nonflat prefix; the next bit indicates boundary presence. The following codec selector costs one bit. Rice carries its 3-bit k; enumerative coding carries the 8-bit integer d before the rank of the d positions. The cardinality is necessary to invert the rank (rank width alone cannot disambiguate d and 225−d). The encoder chooses the cheaper **complete decodable** position representation including its own parameter/count field, not a fictitious bare-entropy bill. The pure P candidate is not entropy-modified.

**Count and raw framing.** Scale 0 needs 257 possible counts, which cannot fit into 8 payload bits under a two-bit tag. Restore its established one-bit count marker in an externally framed 10-bit record. This is disjoint from P/H (leading 0), and R cannot be length 10. The remaining three count records share the round-8 two-bit `10` marker and are distinguished by the exact frame length; their least-significant-first radix digits recover the block counts and hence the coarser sums. C1 needs 25 rank bits and C2 needs 66 rank bits; their charged payloads are padded to 27 and 79 bits to preserve the requested total costs. C3 needs exactly (5⁶⁴−1).bit_length() = 149 payload bits; plus two-bit tag this is **151 bits**. The raw charge also includes its two-bit marker.

Lossless records are checked against the source cells and all aligned counts. Each count record is decoded and checked at its nominal levels, as well as every finer count that is forced by the stored counts. Unknown finer counts are not guessed. Saturated count blocks can sometimes establish more than the nominal levels; this gives no extra score, keeping the established retention metric. No incorrect known count is permitted.

### How candidates and allocations are constructed

The hybrid selector is a grid-only deterministic multi-start search, not given the stream label, clean source, injected noise addresses, or target score. It uses the round-8 parity, boundary, and local smoothing seeds, tests singleton moves and, on stalls, adjacent dominoes, three-cell lines and 2×2 squares. Complement flip masks are priced too. The 25% and 50% discounted exception-payload paths help cross local barriers. For nonflat grids it also prices shifted block-majority and connected-component seeds, descends from up to four additional seeds, tries up to three passes of rectangle and one-in/one-out exchange moves, and uses a width-six, depth-four singleton beam with true-cost descent from promising finalists. Final candidate comparisons use the actual serialized charge, never the temporary search discount. The chosen hybrid and its serialized bit string are verified independently of whether that candidate is allocated.

One whole-budget multiple-choice DP considers all seven candidates for every pattern. It maximizes the total number of nominal retained scales; ties favor more full-retention noisy patterns, then fewer bits, then the fixed candidate order P, H, C0, C1, C2, C3, R. The secondary noisy criterion cannot displace a higher primary score. The certificate independently reverses the DP: it minimizes cost for each reachable (score, noisy-full count) outcome rather than maximizing score at each bit cost. Full-retention cost is also calculated directly as the sum of the cheapest five-scale records in each slot. All stated optima here are exact over the generated decodable record menu, not an unproven exhaustive minimization over 2^256 flip sets.

### Fixed fixtures

- **S1 (sponge):** round-8 fixtures: standard stream seed `20261212`, 16 unchanged parity slots and 16 roughness-5, radius-0 walk blobs (walk seed `20261215`, 256 clipped cardinal steps).
- **S2 (noisy parity):** unchanged noise permutations, seed `20261216`; 16 noisy parity grids (13 distinct flipped cells each, 13/256 = 5.078125%) and 16 smooth clumped grids. Original slot order is preserved.
- **S3 (standard regression):** the unchanged round-2 standard stream, seed `20261212`: 16 parity and 16 clumped grids.

### Feasibility numbers before verdicts

| Stream | Minimum bits for all 32 patterns at all five scales (160/160) | Best achievable score at 2,560 bits | Maximum noisy full at that optimum |
|---|---:|---:|---:|
| S1 | **3,340** | **147/160** | — |
| S2 | **2,740** | **153/160** | 14/16 |
| S3 | **1,480** | **160/160** | — |

These full-retention sums do not constrain the stream allocation to full records; the optimum column is computed over the restored count ladder as well. The two calculations answer different questions.

### Independent minimum-cost certificates

| Stream | Independent full-retention cost | Minimum bits for Stage-2 target | Minimum bits for score/noisy optimum | Minimum bits for any higher score |
|---|---:|---:|---:|---:|
| S1 | 3,340 | 2,715 | 2,555 | 2,607 |
| S2 | 2,740 | 2,551 | 2,551 | 2,570 |
| S3 | 1,480 | 1,480 | 1,480 | — |

A target certificate above the budget proves that no allocation of the offered exact records can reach the target. The S1 numerical target is 150 points and the S2 target is 12 five-scale noisy patterns at the score optimum. The first table's maximum-noisy-at-optimum value determines whether both conditions are simultaneously achievable. A dash in the last column means no mathematically higher score exists; otherwise the minimum cost for a higher score must exceed 2,560 bits. A menu-limited result by itself is not an all-flip-set lower bound.

### Supplemental all-flip-set bound

The following optimistic bounds account for even the flip sets not visited by the actual selector. They are not wire prices of offered records. For each possible exception cardinality, cell/plaquette incidence bounds optimistically limit both the defects removed and the defects created. The lower and upper residual cardinalities bound the entropy rank width and the last-position bound gives a Rice payload lower bound. Complementing all cells preserves the mixed-XOR differences; boundary-zero cases account for the forced boundary flips. The stronger joint frontier uses an exact row-derivative min-plus DP: for each at-most exception count and cutoff row, minimize residual defect count with every later defect forced to zero. A 2^15-state Hamming-cube transform evaluates adjacent row transitions, and zero-boundary cases fix the first row and column under either exception polarity. This ties the lower residual count to the possible final defect row; incidence also bounds the upper count and the final position. The resulting Rice/enum lower bound may still allow unrealizable within-row defect geometry. It prices every count and selector field, then feeds lower bounds (not actual record costs) into the independent outcome DP. It establishes global impossibility if the relaxed minimum target cost already exceeds the fixed budget; otherwise it does not prove global attainability or optimality.

| Stream | Full-retention cost lower bound | Numerical target cost lower bound | Score upper bound at budget | Noisy full upper bound at any score | Global target impossible? |
|---|---:|---:|---:|---:|---|
| S1 | 3,145 | 2,615 | 148 | — | True |
| S2 | 2,713 | 2,524 | 154 | 16 | False |

## Stage 2 — verdicts

S3 requires the original 160/160 line. S1 must attain its Stage-1 score optimum and that optimum must be at least 150/160. S2 must attain its Stage-1 score optimum and retain all five scales of at least 12 of the 16 noisy patterns. Raw is a full-retention option too. If the Stage-1 menu optimum is below a line, report the optimum and the format/menu certificate rather than lowering the line or reclassifying partial records.

| Stream | P / H / C0 / C1 / C2 / C3 / R selections | Bits used / budget | Score | Noisy full | Verdict |
|---|---:|---:|---:|---:|---|
| S1 | 17 / 9 / 0 / 1 / 5 / 0 / 0 | 2,555/2,560 | 147/160 | — | **FORMAT-BOUND** |
| S2 | 10 / 20 / 1 / 1 / 0 / 0 / 0 | 2,551/2,560 | 153/160 | 14/16 | **PASS** |
| S3 | 26 / 6 / 0 / 0 / 0 / 0 / 0 | 1,480/2,560 | 160/160 | — | **PASS** |

**Result interpretation.**
- S1: **FORMAT-BOUND**; score 147/160, certified optimum 147/160. Minimum numerical-target certificate: 2,715 bits.
  The all-F lower bound of 2,615 bits also rules out the target under the wire format, independently of the F search.
- S2: **PASS**; score 153/160, certified optimum 153/160. Minimum numerical-target certificate: 2,551 bits. Full noisy retention: 14/16 (maximum 14/16 at the score optimum).
- S3: **PASS**; score 160/160, certified optimum 160/160. Minimum numerical-target certificate: 1,480 bits.

### Bits and score by allocated type

| Stream | Record | Patterns | Charged bits | Retained-scale score |
|---|---|---:|---:|---:|
| S1 | P (plaquette) | 17 | 675 | 85 |
| S1 | H (hybrid) | 9 | 1,446 | 45 |
| S1 | C0 (fallback0) | 0 | 0 | 0 |
| S1 | C1 (fallback1) | 1 | 29 | 2 |
| S1 | C2 (fallback2) | 5 | 405 | 15 |
| S1 | C3 (fallback3) | 0 | 0 | 0 |
| S1 | R (raw) | 0 | 0 | 0 |
| S2 | P (plaquette) | 10 | 505 | 50 |
| S2 | H (hybrid) | 20 | 2,007 | 100 |
| S2 | C0 (fallback0) | 1 | 10 | 1 |
| S2 | C1 (fallback1) | 1 | 29 | 2 |
| S2 | C2 (fallback2) | 0 | 0 | 0 |
| S2 | C3 (fallback3) | 0 | 0 | 0 |
| S2 | R (raw) | 0 | 0 | 0 |
| S3 | P (plaquette) | 26 | 1,065 | 130 |
| S3 | H (hybrid) | 6 | 415 | 30 |
| S3 | C0 (fallback0) | 0 | 0 | 0 |
| S3 | C1 (fallback1) | 0 | 0 | 0 |
| S3 | C2 (fallback2) | 0 | 0 | 0 |
| S3 | C3 (fallback3) | 0 | 0 | 0 |
| S3 | R (raw) | 0 | 0 | 0 |

### Itemized hybrid bit ledger

All H candidates are priced before allocation, not just the selected ones. The candidate rows below aggregate all 32 generated hybrid records per stream; the allocated rows aggregate only selected H records. Header bits include outer tag, base prefix, boundary flag and position selector. F count is gamma(f+1); D metadata is the Rice parameter or the enumerative cardinality. The payload columns are the actual list bits and the totals contain no hypothetical savings.

| Stream | Hybrid scope | Records | Flat / Rice / enumerative bases | Header | Boundary | F count | F rank | D metadata | D payload | Total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 | candidates | 32 | 16 / 13 / 3 | 160 | 775 | 114 | 904 | 63 | 1,345 | 3,361 |
| S1 | allocated | 9 | 0 / 9 / 0 | 54 | 124 | 67 | 624 | 27 | 550 | 1,446 |
| S2 | candidates | 32 | 14 / 18 / 0 | 164 | 682 | 142 | 1,234 | 54 | 484 | 2,760 |
| S2 | allocated | 20 | 12 / 8 / 0 | 96 | 465 | 118 | 1,090 | 24 | 214 | 2,007 |
| S3 | candidates | 32 | 16 / 16 / 0 | 160 | 682 | 46 | 109 | 48 | 471 | 1,516 |
| S3 | allocated | 6 | 0 / 6 / 0 | 36 | 31 | 20 | 109 | 18 | 201 | 415 |

| Stream | Unused budget | Lossless candidates exactly decoded | Count candidates verified |
|---|---:|---:|---:|
| S1 | 5 | 96/96 | 128/128 |
| S2 | 9 | 96/96 | 128/128 |
| S3 | 1080 | 96/96 | 128/128 |

The JSON provides the source-slot index, family, source and residual defect counts, exception positions, complete candidate bit strings and their exact lengths, selected type, and scored scales for every stream.

### Per-pattern measurements

#### S1

| Slot | Family | D count | Residual D count | F count | P | H | C0 | C1 | C2 | C3 | R | Choice | Bits | Score |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 0 | jagged | 28 | 2 | 17 | 163 | 152 | 10 | 29 | 81 | 151 | 258 | H | 152 | 5 |
| 1 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 2 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 3 | jagged | 55 | 8 | 31 | 214 | 201 | 10 | 29 | 81 | 151 | 258 | C1 | 29 | 2 |
| 4 | jagged | 55 | 55 | 0 | 222 | 223 | 10 | 29 | 81 | 151 | 258 | C2 | 81 | 3 |
| 5 | jagged | 24 | 10 | 10 | 154 | 133 | 10 | 29 | 81 | 151 | 258 | H | 133 | 5 |
| 6 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 7 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 8 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 9 | jagged | 40 | 16 | 8 | 178 | 174 | 10 | 29 | 81 | 151 | 258 | H | 174 | 5 |
| 10 | jagged | 47 | 8 | 27 | 210 | 183 | 10 | 29 | 81 | 151 | 258 | H | 183 | 5 |
| 11 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 12 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 13 | jagged | 43 | 13 | 12 | 202 | 185 | 10 | 29 | 81 | 151 | 258 | H | 185 | 5 |
| 14 | jagged | 42 | 42 | 0 | 198 | 199 | 10 | 29 | 81 | 151 | 258 | C2 | 81 | 3 |
| 15 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 16 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 17 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 18 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 19 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 20 | jagged | 42 | 14 | 17 | 192 | 177 | 10 | 29 | 81 | 151 | 258 | H | 177 | 5 |
| 21 | jagged | 36 | 14 | 13 | 170 | 157 | 10 | 29 | 81 | 151 | 258 | H | 157 | 5 |
| 22 | jagged | 52 | 16 | 16 | 217 | 216 | 10 | 29 | 81 | 151 | 258 | C2 | 81 | 3 |
| 23 | jagged | 21 | 13 | 7 | 142 | 134 | 10 | 29 | 81 | 151 | 258 | H | 134 | 5 |
| 24 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 25 | jagged | 50 | 50 | 0 | 189 | 191 | 10 | 29 | 81 | 151 | 258 | C2 | 81 | 3 |
| 26 | jagged | 27 | 13 | 6 | 162 | 151 | 10 | 29 | 81 | 151 | 258 | H | 151 | 5 |
| 27 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 28 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 29 | jagged | 22 | 22 | 0 | 115 | 116 | 10 | 29 | 81 | 151 | 258 | P | 115 | 5 |
| 30 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 31 | jagged | 42 | 16 | 11 | 201 | 193 | 10 | 29 | 81 | 151 | 258 | C2 | 81 | 3 |

#### S2

| Slot | Family | D count | Residual D count | F count | P | H | C0 | C1 | C2 | C3 | R | Choice | Bits | Score |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 0 | clumped | 7 | 3 | 2 | 81 | 79 | 10 | 29 | 81 | 151 | 258 | H | 79 | 5 |
| 1 | noisy_parity | 42 | 0 | 13 | 201 | 114 | 10 | 29 | 81 | 151 | 258 | H | 114 | 5 |
| 2 | noisy_parity | 38 | 0 | 13 | 193 | 114 | 10 | 29 | 81 | 151 | 258 | H | 114 | 5 |
| 3 | clumped | 4 | 4 | 0 | 35 | 37 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 4 | clumped | 12 | 6 | 5 | 108 | 83 | 10 | 29 | 81 | 151 | 258 | H | 83 | 5 |
| 5 | clumped | 6 | 6 | 0 | 79 | 81 | 10 | 29 | 81 | 151 | 258 | P | 79 | 5 |
| 6 | noisy_parity | 24 | 5 | 9 | 153 | 111 | 10 | 29 | 81 | 151 | 258 | H | 111 | 5 |
| 7 | noisy_parity | 44 | 0 | 13 | 208 | 114 | 10 | 29 | 81 | 151 | 258 | H | 114 | 5 |
| 8 | noisy_parity | 38 | 0 | 13 | 193 | 114 | 10 | 29 | 81 | 151 | 258 | H | 114 | 5 |
| 9 | clumped | 4 | 4 | 0 | 36 | 38 | 10 | 29 | 81 | 151 | 258 | P | 36 | 5 |
| 10 | clumped | 4 | 4 | 0 | 37 | 39 | 10 | 29 | 81 | 151 | 258 | P | 37 | 5 |
| 11 | noisy_parity | 40 | 0 | 13 | 197 | 114 | 10 | 29 | 81 | 151 | 258 | H | 114 | 5 |
| 12 | noisy_parity | 46 | 0 | 13 | 213 | 114 | 10 | 29 | 81 | 151 | 258 | H | 114 | 5 |
| 13 | clumped | 6 | 6 | 0 | 74 | 76 | 10 | 29 | 81 | 151 | 258 | P | 74 | 5 |
| 14 | clumped | 4 | 4 | 0 | 36 | 38 | 10 | 29 | 81 | 151 | 258 | P | 36 | 5 |
| 15 | noisy_parity | 42 | 0 | 13 | 202 | 114 | 10 | 29 | 81 | 151 | 258 | H | 114 | 5 |
| 16 | noisy_parity | 37 | 0 | 13 | 189 | 114 | 10 | 29 | 81 | 151 | 258 | H | 114 | 5 |
| 17 | noisy_parity | 38 | 0 | 13 | 194 | 114 | 10 | 29 | 81 | 151 | 258 | H | 114 | 5 |
| 18 | noisy_parity | 40 | 0 | 13 | 198 | 114 | 10 | 29 | 81 | 151 | 258 | H | 114 | 5 |
| 19 | noisy_parity | 31 | 0 | 13 | 173 | 114 | 10 | 29 | 81 | 151 | 258 | H | 114 | 5 |
| 20 | clumped | 2 | 2 | 0 | 51 | 53 | 10 | 29 | 81 | 151 | 258 | P | 51 | 5 |
| 21 | clumped | 2 | 2 | 0 | 52 | 54 | 10 | 29 | 81 | 151 | 258 | P | 52 | 5 |
| 22 | clumped | 4 | 4 | 0 | 68 | 70 | 10 | 29 | 81 | 151 | 258 | P | 68 | 5 |
| 23 | clumped | 4 | 4 | 0 | 37 | 39 | 10 | 29 | 81 | 151 | 258 | P | 37 | 5 |
| 24 | noisy_parity | 27 | 3 | 11 | 163 | 113 | 10 | 29 | 81 | 151 | 258 | H | 113 | 5 |
| 25 | clumped | 6 | 2 | 2 | 46 | 43 | 10 | 29 | 81 | 151 | 258 | H | 43 | 5 |
| 26 | clumped | 6 | 4 | 2 | 80 | 47 | 10 | 29 | 81 | 151 | 258 | H | 47 | 5 |
| 27 | noisy_parity | 42 | 0 | 13 | 203 | 114 | 10 | 29 | 81 | 151 | 258 | H | 114 | 5 |
| 28 | noisy_parity | 42 | 0 | 13 | 199 | 114 | 10 | 29 | 81 | 151 | 258 | C0 | 10 | 1 |
| 29 | clumped | 6 | 8 | 2 | 78 | 76 | 10 | 29 | 81 | 151 | 258 | H | 76 | 5 |
| 30 | noisy_parity | 48 | 0 | 13 | 215 | 114 | 10 | 29 | 81 | 151 | 258 | C1 | 29 | 2 |
| 31 | clumped | 8 | 10 | 2 | 90 | 87 | 10 | 29 | 81 | 151 | 258 | H | 87 | 5 |

#### S3

| Slot | Family | D count | Residual D count | F count | P | H | C0 | C1 | C2 | C3 | R | Choice | Bits | Score |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 0 | clumped | 7 | 3 | 2 | 81 | 79 | 10 | 29 | 81 | 151 | 258 | H | 79 | 5 |
| 1 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 2 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 3 | clumped | 4 | 4 | 0 | 35 | 37 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 4 | clumped | 12 | 6 | 5 | 108 | 83 | 10 | 29 | 81 | 151 | 258 | H | 83 | 5 |
| 5 | clumped | 6 | 6 | 0 | 79 | 81 | 10 | 29 | 81 | 151 | 258 | P | 79 | 5 |
| 6 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 7 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 8 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 9 | clumped | 4 | 4 | 0 | 36 | 38 | 10 | 29 | 81 | 151 | 258 | P | 36 | 5 |
| 10 | clumped | 4 | 4 | 0 | 37 | 39 | 10 | 29 | 81 | 151 | 258 | P | 37 | 5 |
| 11 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 12 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 13 | clumped | 6 | 6 | 0 | 74 | 76 | 10 | 29 | 81 | 151 | 258 | P | 74 | 5 |
| 14 | clumped | 4 | 4 | 0 | 36 | 38 | 10 | 29 | 81 | 151 | 258 | P | 36 | 5 |
| 15 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 16 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 17 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 18 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 19 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 20 | clumped | 2 | 2 | 0 | 51 | 53 | 10 | 29 | 81 | 151 | 258 | P | 51 | 5 |
| 21 | clumped | 2 | 2 | 0 | 52 | 54 | 10 | 29 | 81 | 151 | 258 | P | 52 | 5 |
| 22 | clumped | 4 | 4 | 0 | 68 | 70 | 10 | 29 | 81 | 151 | 258 | P | 68 | 5 |
| 23 | clumped | 4 | 4 | 0 | 37 | 39 | 10 | 29 | 81 | 151 | 258 | P | 37 | 5 |
| 24 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 25 | clumped | 6 | 2 | 2 | 46 | 43 | 10 | 29 | 81 | 151 | 258 | H | 43 | 5 |
| 26 | clumped | 6 | 4 | 2 | 80 | 47 | 10 | 29 | 81 | 151 | 258 | H | 47 | 5 |
| 27 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 28 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 29 | clumped | 6 | 8 | 2 | 78 | 76 | 10 | 29 | 81 | 151 | 258 | H | 76 | 5 |
| 30 | parity | 0 | 0 | 0 | 35 | 36 | 10 | 29 | 81 | 151 | 258 | P | 35 | 5 |
| 31 | clumped | 8 | 10 | 2 | 90 | 87 | 10 | 29 | 81 | 151 | 258 | H | 87 | 5 |

## Re-measured record-type crossover

Use the same unfiltered round-7/8 pool: 96 roughness observations and 96 parity-noise observations (192 total). Group by ORIGINAL plaquette count D(X), not its residual after removing exceptions. Every cost is a full framed record including all tags and required counts.

Verified 576 lossless and 768 fallback record observations (some overlap the stream fixtures).

The crossover table shows pairwise empirical cost comparisons, not fidelity equivalence: the fallback points always retain fewer nominal scales than a lossless record. A cheaper record need not be the better whole-budget allocation. Mixed outcomes/ties and nonmonotone mean reversals are preserved, rather than fitting a universal D-only threshold.

| Pair (left / right) | First D right strictly cheaper | Last D left strictly cheaper | D with both strict outcomes | D with ties | First D after which right always cheaper | First D right mean cheaper | Later mean reversals | Overall left / tie / right |
|---|---:|---:|---|---|---:|---:|---|---:|
| P / H | 1 | 55 | [1, 2, 3, 4, 5, 6, 8, 10, 12, 13, 16, 17, 19, 24, 42, 55] | [1, 3, 7, 12, 25] | — | 1 | [7, 9, 11, 15, 22, 23, 25, 50] | 75 / 6 / 111 |
| P / C0 | 0 | — | [] | [] | 0 | 0 | [] | 0 / 0 / 192 |
| P / C1 | 0 | — | [] | [] | 0 | 0 | [] | 0 / 0 / 192 |
| P / C2 | 7 | 7 | [7] | [6, 8] | 9 | 7 | [] | 80 / 4 / 108 |
| P / C3 | 24 | 25 | [24] | [] | 27 | 27 | [] | 162 / 0 / 30 |
| P / R | — | 55 | [] | [] | — | — | [] | 192 / 0 / 0 |
| H / C0 | 0 | — | [] | [] | 0 | 0 | [] | 0 / 0 / 192 |
| H / C1 | 0 | — | [] | [] | 0 | 0 | [] | 0 / 0 / 192 |
| H / C2 | 7 | 20 | [8, 10, 12, 13, 14, 16] | [] | 21 | 7 | [8, 10, 12, 18, 20] | 120 / 0 / 72 |
| H / C3 | 28 | 48 | [40, 42] | [27] | 50 | 28 | [31, 37, 38, 40, 42, 44, 46, 48] | 179 / 1 / 12 |
| H / R | — | 55 | [] | [] | — | — | [] | 192 / 0 / 0 |
| C0 / C1 | — | 55 | [] | [] | — | — | [] | 192 / 0 / 0 |
| C0 / C2 | — | 55 | [] | [] | — | — | [] | 192 / 0 / 0 |
| C0 / C3 | — | 55 | [] | [] | — | — | [] | 192 / 0 / 0 |
| C0 / R | — | 55 | [] | [] | — | — | [] | 192 / 0 / 0 |
| C1 / C2 | — | 55 | [] | [] | — | — | [] | 192 / 0 / 0 |
| C1 / C3 | — | 55 | [] | [] | — | — | [] | 192 / 0 / 0 |
| C1 / R | — | 55 | [] | [] | — | — | [] | 192 / 0 / 0 |
| C2 / C3 | — | 55 | [] | [] | — | — | [] | 192 / 0 / 0 |
| C2 / R | — | 55 | [] | [] | — | — | [] | 192 / 0 / 0 |
| C3 / R | — | 55 | [] | [] | — | — | [] | 192 / 0 / 0 |

The following observed D groups have min / mean / max charged cost; a single number means all observations have the same cost.

| Original D count | N | P | H | C0 | C1 | C2 | C3 | R |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 20 | 35 | 36 | 10 | 29 | 81 | 151 | 258 |
| 1 | 5 | 44 / 46.400 / 48 | 35 / 44.600 / 49 | 10 | 29 | 81 | 151 | 258 |
| 2 | 6 | 51 / 53.667 / 56 | 46 / 52.500 / 58 | 10 | 29 | 81 | 151 | 258 |
| 3 | 6 | 57 / 60.333 / 63 | 48 / 58.167 / 64 | 10 | 29 | 81 | 151 | 258 |
| 4 | 23 | 54 / 64.217 / 69 | 46 / 54.348 / 69 | 10 | 29 | 81 | 151 | 258 |
| 5 | 8 | 69 / 72.125 / 74 | 57 / 65.250 / 76 | 10 | 29 | 81 | 151 | 258 |
| 6 | 13 | 69 / 76.231 / 81 | 53 / 60 / 80 | 10 | 29 | 81 | 151 | 258 |
| 7 | 6 | 80 / 82.667 / 85 | 82 / 84.333 / 86 | 10 | 29 | 81 | 151 | 258 |
| 8 | 14 | 81 / 87.286 / 90 | 53 / 64.429 / 91 | 10 | 29 | 81 | 151 | 258 |
| 9 | 1 | 92 | 94 | 10 | 29 | 81 | 151 | 258 |
| 10 | 15 | 85 / 95.867 / 100 | 62 / 74.200 / 101 | 10 | 29 | 81 | 151 | 258 |
| 11 | 3 | 103 / 103.333 / 104 | 105 / 105.333 / 106 | 10 | 29 | 81 | 151 | 258 |
| 12 | 5 | 96 / 104.800 / 109 | 62 / 80.200 / 109 | 10 | 29 | 81 | 151 | 258 |
| 13 | 7 | 104 / 110 / 114 | 70 / 96.286 / 111 | 10 | 29 | 81 | 151 | 258 |
| 14 | 5 | 113 / 115.800 / 117 | 74 / 81.400 / 111 | 10 | 29 | 81 | 151 | 258 |
| 15 | 1 | 121 | 122 | 10 | 29 | 81 | 151 | 258 |
| 16 | 9 | 117 / 120.889 / 124 | 74 / 90.111 / 125 | 10 | 29 | 81 | 151 | 258 |
| 17 | 4 | 119 / 123.500 / 127 | 109 / 119.750 / 128 | 10 | 29 | 81 | 151 | 258 |
| 18 | 3 | 128 / 131.667 / 134 | 74 | 10 | 29 | 81 | 151 | 258 |
| 19 | 2 | 103 / 117 / 131 | 98 / 115.500 / 133 | 10 | 29 | 81 | 151 | 258 |
| 20 | 1 | 138 | 74 | 10 | 29 | 81 | 151 | 258 |
| 21 | 1 | 142 | 134 | 10 | 29 | 81 | 151 | 258 |
| 22 | 1 | 115 | 116 | 10 | 29 | 81 | 151 | 258 |
| 23 | 1 | 148 | 150 | 10 | 29 | 81 | 151 | 258 |
| 24 | 3 | 143 / 150 / 154 | 111 / 129.667 / 145 | 10 | 29 | 81 | 151 | 258 |
| 25 | 1 | 145 | 145 | 10 | 29 | 81 | 151 | 258 |
| 27 | 2 | 162 / 162.500 / 163 | 113 / 132 / 151 | 10 | 29 | 81 | 151 | 258 |
| 28 | 1 | 163 | 152 | 10 | 29 | 81 | 151 | 258 |
| 31 | 1 | 173 | 114 | 10 | 29 | 81 | 151 | 258 |
| 36 | 1 | 170 | 157 | 10 | 29 | 81 | 151 | 258 |
| 37 | 1 | 189 | 114 | 10 | 29 | 81 | 151 | 258 |
| 38 | 3 | 193 / 193.333 / 194 | 114 | 10 | 29 | 81 | 151 | 258 |
| 40 | 3 | 178 / 191 / 198 | 114 / 134 / 174 | 10 | 29 | 81 | 151 | 258 |
| 42 | 7 | 192 / 199.429 / 203 | 114 / 146.429 / 199 | 10 | 29 | 81 | 151 | 258 |
| 43 | 1 | 202 | 185 | 10 | 29 | 81 | 151 | 258 |
| 44 | 1 | 208 | 114 | 10 | 29 | 81 | 151 | 258 |
| 46 | 1 | 213 | 114 | 10 | 29 | 81 | 151 | 258 |
| 47 | 1 | 210 | 183 | 10 | 29 | 81 | 151 | 258 |
| 48 | 1 | 215 | 114 | 10 | 29 | 81 | 151 | 258 |
| 50 | 1 | 189 | 191 | 10 | 29 | 81 | 151 | 258 |
| 52 | 1 | 217 | 216 | 10 | 29 | 81 | 151 | 258 |
| 55 | 2 | 214 / 218 / 222 | 201 / 212 / 223 | 10 | 29 | 81 | 151 | 258 |

## Verification

From the repository root:

```sh
python -m training.fractal.round9 --record-tests
```

Python 3.13.5 (main, Aug 10 2026, 12:06:59) [GCC 14.2.0]; Linux-6.18.64-x86_64-with-glibc2.41.

Two fresh Python processes: 78.137 s and 76.202 s. Deep equality of every non-runtime measurement field: **True**.

- First SHA-256: `e200bce2ec1d46b9f401ecad512b227fdb98825077f156436df8d2addcb17c15`.
- Second SHA-256: `e200bce2ec1d46b9f401ecad512b227fdb98825077f156436df8d2addcb17c15`.

The JSON retains both complete measurement results; runtime and external test execution metadata are not included in this comparison.

### round9

```sh
.venv/bin/python -m pytest -q tests/test_fractal_round9.py tests/test_fractal_round9_bounds.py tests/test_fractal_round9_codec.py tests/test_fractal_round9_search.py
```

Exit code: 0.

stdout:

```text
............................                                             [100%]
28 passed in 88.19s (0:01:28)
```

### all_fractal

```sh
.venv/bin/python -m pytest -q tests/test_fractal_contract.py tests/test_fractal_counting.py tests/test_fractal_discovery.py tests/test_fractal_exhaustive.py tests/test_fractal_parity.py tests/test_fractal_round2_depth.py tests/test_fractal_round2_learner.py tests/test_fractal_round2_pyramid.py tests/test_fractal_round2_sieve.py tests/test_fractal_round3_learner.py tests/test_fractal_round3_oracle.py tests/test_fractal_round3_partition.py tests/test_fractal_round3_replay.py tests/test_fractal_round4.py tests/test_fractal_round5_forgetting.py tests/test_fractal_round5_planner.py tests/test_fractal_round5_report.py tests/test_fractal_round5_tower.py tests/test_fractal_round6_part_a.py tests/test_fractal_round6_part_b.py tests/test_fractal_round6_part_c.py tests/test_fractal_round6_report.py tests/test_fractal_round7_codec.py tests/test_fractal_round7_part_a.py tests/test_fractal_round7_part_b.py tests/test_fractal_round7_part_c.py tests/test_fractal_round7_report.py tests/test_fractal_round8.py tests/test_fractal_round8_bounds.py tests/test_fractal_round9.py tests/test_fractal_round9_bounds.py tests/test_fractal_round9_codec.py tests/test_fractal_round9_search.py tests/test_fractal_spotchecks.py tests/test_fractal_stencils.py
```

Exit code: 0.

stdout:

```text
.......................................................................................................................... [ 61%]
........................................................................ [ 97%]
.....                                                                    [100%]
199 passed, 166 subtests passed in 135.63s (0:02:15)
```

### full_suite

```sh
.venv/bin/python -m pytest -q tests
```

Exit code: 2.

stdout:

```text

==================================== ERRORS ====================================
__________________ ERROR collecting tests/test_gate_split.py ___________________
tests/test_gate_split.py:10: in <module>
    FLOW = yaml.safe_load((ROOT / ".github" / "workflows" / "grow.yml").read_text())
                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:548: in read_text
    return PathBase.read_text(self, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_abc.py:632: in read_text
    with self.open(mode='r', encoding=encoding, errors=errors, newline=newline) as f:
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:539: in open
    return io.open(self, mode, buffering, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/HiveMIND0.2/.github/workflows/grow.yml'
_____________________ ERROR collecting tests/test_hours.py _____________________
tests/test_hours.py:16: in <module>
    FLOW = yaml.safe_load((ROOT / ".github" / "workflows" / "grow.yml").read_text())
                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:548: in read_text
    return PathBase.read_text(self, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_abc.py:632: in read_text
    with self.open(mode='r', encoding=encoding, errors=errors, newline=newline) as f:
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:539: in open
    return io.open(self, mode, buffering, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/HiveMIND0.2/.github/workflows/grow.yml'
________________ ERROR collecting tests/test_slice_deadline.py _________________
tests/test_slice_deadline.py:16: in <module>
    FLOW = yaml.safe_load((ROOT / ".github" / "workflows" / "grow.yml").read_text())
                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:548: in read_text
    return PathBase.read_text(self, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_abc.py:632: in read_text
    with self.open(mode='r', encoding=encoding, errors=errors, newline=newline) as f:
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:539: in open
    return io.open(self, mode, buffering, encoding, errors, newline)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/HiveMIND0.2/.github/workflows/grow.yml'
__________________ ERROR collecting tests/test_talk_saved.py ___________________
tests/test_talk_saved.py:12: in <module>
    CASES = json.loads((ROOT / "training/reports/retained-skills/work-order-cases.json").read_text())
                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/usr/lib/python3.13/pathlib/_local.py:548: in read_text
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
4 errors in 4.53s
```

Full-suite collection was blocked by missing files. See the exact file paths and collection errors in the process output above; no full-project pass is claimed. Unrelated pinned-base fixtures were left untouched.

## Disclaimer

- **Assumptions.** The slot index, external frame length and dyadic 16×16 grid dimensions are known, as in round 8; this is logical bit accounting, not physical switch count, memory-address overhead or deployed runtime. The full-retention P/H/R modes must reconstruct every cell. C0–C3 retain one through four nominal complete scales, respectively, and exact inferred counts only; unspecified fine cells are not required or claimed to be recovered. The fixture and crossover draws cover a finite sample; walk roughness changes area as well as geometry.
- **Alternatives rejected and why.** Flat 8-bit exception addresses waste the sorted-set structure; free entropy prices without actual invertible ranks and cardinalities are not a wire format. A single 2-bit count marker at a total cost of 10 bits cannot identify 257 Scale-0 outcomes, so we retain the legacy one-bit tag in a 10-bit frame. Raw counts padded to independent fixed fields would overcharge the packed count ladder. We did not give the selector oracle clean targets or injected positions, reseed the fixtures, silently change nominal scoring or thresholds, or use a greedy per-slot allocator; none would establish the requested optimum at the fixed whole-stream budget.
- **What could be wrong.** Exact DP optimality is over the offered menu of round-9 records. The hybrid search is not an exhaustive optimizer over all 2^256 flip sets, so the menu minimum may exceed the global best bit cost of the abstract hybrid family. An all-flip-set relaxation, where supplied, is a lower bound rather than proof that each selected F is globally optimal. The crossover is empirical and can move with different geometry, seeds, grid side, selector or framing assumptions. Count records are not general-purpose lossless raw reconstructions.
- **What evidence would change it.** Any wrong decoded cell or retained count, mismatched charge and serialized length, incomplete framing distinction, invalid computed rank, reproducibility discrepancy, better allocation on the same menu, or independently verified cheaper F would challenge the respective claim. A counterexample to an all-F lower bound would refute that certificate. A proven global hybrid optimizer could replace the menu-limited minimum; new predeclared streams and measured physical read/framing costs would test generalization. If unrelated full-suite collection is blocked, restoring the missing pinned-base fixtures is necessary to establish the full-project test status.
