# Fractal Round 10 — exact causal plaquette arithmetic records

Base: `51e865867e298e5abb88cff2ec5a156ebee6df8c` (`codex/fractal-round9`); branch: `codex/fractal-round10`. Standalone exact-storage experiment; no generation-path change.

**Deciding result (indexed slots): 147 → 156/160 at 2,560 bits; cheapest full retention 3,340 → 2,698 bits.** The new menu needs 2,530 actual record/table bits for its optimum. With every standalone byte-envelope framing bit charged too, the separate 2,560-bit optimum is 142 → 151/160. Neither metric is an ideal entropy price.

The pinned sponge fixture S1 is the exact round-8/9 stream: 16 unchanged parity patterns interleaved with 16 roughness-5, radius-0 porous walk blobs (256 clipped cardinal steps), not 32 independently generated blobs. S3 is the unchanged round-6/round-2 standard stream; S2 is the unchanged round-9 noisy-parity stream (13 flips in each of 16 parity slots, alongside 16 clumped patterns). Standard seed **20261212**, walks **20261215**, noise **20261216**. No generator, seeds, labels, slot order, scoring, boundary format or legacy record tags were altered.

## Stage 1 — measurement and frontier

### Plaquette events and probabilities

At raster position (i,j), `h=X[i−1,j] XOR X[i−1,j−1]`, `v=X[i,j−1] XOR X[i−1,j−1]`, `D=X[i,j] XOR X[i−1,j] XOR X[i,j−1] XOR X[i−1,j−1]`. Outgoing edges are `h XOR D`, `v XOR D`. The six event names are defined by `(h+v,D)`; KT4 separates the two single-open orientations using `2h+v`, and KT1 ignores context. Counts total 7,200 interior plaquettes. Empirical probabilities are conditional on context; “—” means an unobserved state, not a probability zero.

| Incoming state | D=0 event | Pooled count | P(D=0) | D=1 event | Pooled count | P(D=1) |
|---|---|---:|---:|---|---:|---:|
| 00 | uniform | 3432 | 95.92% | opening corner | 146 | 4.08% |
| 01 or 10 | straight passage | 2129 | 86.58% | single edge turn | 330 | 13.42% |
| 11 | checkerboard saddle | 1013 | 87.10% | closing corner | 150 | 12.90% |

Each pattern has 225 events. Below U,O,S,T,B,C denote uniform, opening corner, straight passage, single-edge turn, checkerboard saddle, closing corner. The three probability columns are P(D=1 | incoming state); P(D=0) is its complement. JSON carries the count pair and both probabilities for **every** KT1, KT3, KT4 and Frozen24 context, per pattern and pooled.

| Slot | Family | U | O | S | T | B | C | P1(00) | P1(single) | P1(11) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | jagged | 181 | 7 | 16 | 13 | 0 | 8 | 3.72% | 44.83% | 100.00% |
| 1 | parity | 144 | 0 | 72 | 0 | 9 | 0 | 0.00% | 0.00% | 0.00% |
| 2 | parity | 30 | 0 | 105 | 0 | 90 | 0 | 0.00% | 0.00% | 0.00% |
| 3 | jagged | 138 | 14 | 30 | 25 | 2 | 16 | 9.21% | 45.45% | 88.89% |
| 4 | jagged | 137 | 13 | 32 | 28 | 1 | 14 | 8.67% | 46.67% | 93.33% |
| 5 | jagged | 186 | 5 | 15 | 16 | 0 | 3 | 2.62% | 51.61% | 100.00% |
| 6 | parity | 48 | 0 | 114 | 0 | 63 | 0 | 0.00% | 0.00% | 0.00% |
| 7 | parity | 14 | 0 | 107 | 0 | 104 | 0 | 0.00% | 0.00% | 0.00% |
| 8 | parity | 56 | 0 | 113 | 0 | 56 | 0 | 0.00% | 0.00% | 0.00% |
| 9 | jagged | 167 | 10 | 18 | 19 | 0 | 11 | 5.65% | 51.35% | 100.00% |
| 10 | jagged | 152 | 11 | 24 | 25 | 2 | 11 | 6.75% | 51.02% | 84.62% |
| 11 | parity | 56 | 0 | 113 | 0 | 56 | 0 | 0.00% | 0.00% | 0.00% |
| 12 | parity | 30 | 0 | 105 | 0 | 90 | 0 | 0.00% | 0.00% | 0.00% |
| 13 | jagged | 158 | 9 | 24 | 25 | 0 | 9 | 5.39% | 51.02% | 100.00% |
| 14 | jagged | 153 | 10 | 29 | 22 | 1 | 10 | 6.13% | 43.14% | 90.91% |
| 15 | parity | 70 | 0 | 115 | 0 | 40 | 0 | 0.00% | 0.00% | 0.00% |
| 16 | parity | 70 | 0 | 115 | 0 | 40 | 0 | 0.00% | 0.00% | 0.00% |
| 17 | parity | 40 | 0 | 130 | 0 | 55 | 0 | 0.00% | 0.00% | 0.00% |
| 18 | parity | 20 | 0 | 140 | 0 | 65 | 0 | 0.00% | 0.00% | 0.00% |
| 19 | parity | 18 | 0 | 99 | 0 | 108 | 0 | 0.00% | 0.00% | 0.00% |
| 20 | jagged | 159 | 10 | 24 | 21 | 0 | 11 | 5.92% | 46.67% | 100.00% |
| 21 | jagged | 176 | 8 | 13 | 19 | 0 | 9 | 4.35% | 59.38% | 100.00% |
| 22 | jagged | 143 | 11 | 29 | 32 | 1 | 9 | 7.14% | 52.46% | 90.00% |
| 23 | jagged | 183 | 5 | 21 | 12 | 0 | 4 | 2.66% | 36.36% | 100.00% |
| 24 | parity | 80 | 0 | 110 | 0 | 35 | 0 | 0.00% | 0.00% | 0.00% |
| 25 | jagged | 155 | 9 | 20 | 30 | 0 | 11 | 5.49% | 60.00% | 100.00% |
| 26 | jagged | 177 | 7 | 21 | 12 | 0 | 8 | 3.80% | 36.36% | 100.00% |
| 27 | parity | 30 | 0 | 105 | 0 | 90 | 0 | 0.00% | 0.00% | 0.00% |
| 28 | parity | 48 | 0 | 114 | 0 | 63 | 0 | 0.00% | 0.00% | 0.00% |
| 29 | jagged | 189 | 8 | 14 | 7 | 0 | 7 | 4.06% | 33.33% | 100.00% |
| 30 | parity | 72 | 0 | 111 | 0 | 42 | 0 | 0.00% | 0.00% | 0.00% |
| 31 | jagged | 152 | 9 | 31 | 24 | 0 | 9 | 5.59% | 43.64% | 100.00% |

### Per-pattern prices

Ideal KT price (D only, no header or boundary) is exactly `−log₂[B(n0+½,n1+½)/B(½,½)]` summed over the contexts, resetting per pattern; evaluated with log-gamma in double precision. The cost of an empty context is zero. Those values are diagnostics **only**. `P` is the repository's actual pure round-9 plaquette bit string (Rice). `H0` is its actual entropy-capable hybrid with no exceptions, including all tags, selectors, count and boundary. `Flat` is their minimum. `H` is the actual round-9 searched hybrid, and `KT3 wire` is the actual record length with the boundary and selector included. Neither an ideal log price nor a naked binomial entropy is billed to the allocator.

| Slot | D count | KT1 ideal | KT3 ideal | KT4 ideal | P | H0 | Flat | H | KT3 wire |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 28 | 126.186247 | 81.142976 | 82.407547 | 163 | 165 | 163 | 152 | 119 |
| 1 | 0 | 4.733440 | 10.755916 | 13.674140 | 35 | 36 | 35 | 36 | 48 |
| 2 | 0 | 4.733440 | 11.543471 | 14.716764 | 35 | 36 | 35 | 36 | 49 |
| 3 | 55 | 184.764144 | 140.764995 | 140.981239 | 214 | 216 | 214 | 201 | 179 |
| 4 | 55 | 184.764144 | 138.474627 | 139.160205 | 222 | 223 | 222 | 223 | 176 |
| 5 | 24 | 114.436255 | 72.992422 | 74.539189 | 154 | 153 | 153 | 133 | 110 |
| 6 | 0 | 4.733440 | 11.683012 | 14.878652 | 35 | 36 | 35 | 36 | 49 |
| 7 | 0 | 4.733440 | 11.118173 | 13.838650 | 35 | 36 | 35 | 36 | 49 |
| 8 | 0 | 4.733440 | 11.702725 | 14.930641 | 35 | 36 | 35 | 36 | 49 |
| 9 | 40 | 156.153075 | 102.027463 | 103.474322 | 178 | 180 | 178 | 174 | 140 |
| 10 | 47 | 170.589331 | 124.508702 | 126.251273 | 210 | 209 | 209 | 183 | 162 |
| 11 | 0 | 4.733440 | 11.702725 | 14.930641 | 35 | 36 | 35 | 36 | 49 |
| 12 | 0 | 4.733440 | 11.543471 | 14.716764 | 35 | 36 | 35 | 36 | 49 |
| 13 | 43 | 162.587660 | 109.133789 | 110.876361 | 202 | 201 | 201 | 185 | 147 |
| 14 | 42 | 160.485299 | 118.688359 | 120.240742 | 198 | 199 | 198 | 199 | 157 |
| 15 | 0 | 4.733440 | 11.634247 | 14.768694 | 35 | 36 | 35 | 36 | 49 |
| 16 | 0 | 4.733440 | 11.634247 | 14.768694 | 35 | 36 | 35 | 36 | 49 |
| 17 | 0 | 4.733440 | 11.549246 | 14.424723 | 35 | 36 | 35 | 36 | 49 |
| 18 | 0 | 4.733440 | 11.227112 | 13.678492 | 35 | 36 | 35 | 36 | 49 |
| 19 | 0 | 4.733440 | 11.267838 | 14.248675 | 35 | 36 | 35 | 36 | 49 |
| 20 | 42 | 160.485299 | 109.321428 | 111.398552 | 192 | 194 | 192 | 177 | 147 |
| 21 | 36 | 146.954811 | 88.023156 | 89.037809 | 170 | 172 | 170 | 157 | 126 |
| 22 | 52 | 179.721896 | 132.078816 | 134.012721 | 217 | 218 | 217 | 216 | 170 |
| 23 | 21 | 104.923662 | 73.332963 | 73.673531 | 142 | 144 | 142 | 134 | 111 |
| 24 | 0 | 4.733440 | 11.602576 | 14.768694 | 35 | 36 | 35 | 36 | 49 |
| 25 | 50 | 176.180733 | 108.596712 | 110.678814 | 189 | 191 | 189 | 191 | 147 |
| 26 | 27 | 123.341897 | 83.429356 | 85.192975 | 162 | 162 | 162 | 151 | 122 |
| 27 | 0 | 4.733440 | 11.543471 | 14.716764 | 35 | 36 | 35 | 36 | 49 |
| 28 | 0 | 4.733440 | 11.683012 | 14.878652 | 35 | 36 | 35 | 36 | 49 |
| 29 | 22 | 108.166282 | 76.505480 | 76.894164 | 115 | 116 | 115 | 116 | 84 |
| 30 | 0 | 4.733440 | 11.663996 | 14.878652 | 35 | 36 | 35 | 36 | 49 |
| 31 | 42 | 160.485299 | 114.071727 | 116.280453 | 201 | 199 | 199 | 193 | 152 |

Totals (D-only ideal KT1/KT3/KT4): 2495.961074 / 1856.948207 / 1927.918190 bits. Actual flat P/H0/min totals: 3,489 / 3,518 / 3,484 bits. These total prices are not all-menu allocation costs.

### Exact new wire format

* Unchanged legacy P/H/C0–C3/R bit strings remain available per slot. `00` was always followed by `10` or `11` in legacy P; `000` was unused. Escape `000` plus a uniform two-bit selector gives **`00000` KT3, `00010` Frozen3, `00011` Frozen24**, with `00001` reserved. Each new mode charges all five tag bits. No legacy record gains an extra selector.
* Boundary pricing remains round-9 nonflat pricing: one presence bit, then exactly 31 old difference-coded boundary bits if nonzero; all-zero boundary needs no payload. The legacy flat D-empty record still costs 35 bits including its tag and remains available. The contextual payload describes all 225 D symbols, so no unneeded defect-count field is transmitted.
* KT3 starts each state with integer weights (1,1), adding 2 to the observed D weight; this is the symmetric KT half-count law. No favored direction is hard-coded. Frozen3 uses the same state mapping. Frozen24 multiplies by eight and adds `4*upper_right + 2*X[i−1,j−1] + previous_D`, with missing upper-right or prior-row-position D flags zero. All read cells are already reconstructed.
* All arithmetic interval endpoints use exact integer arithmetic. The encoder emits the **shortest whole dyadic cell contained in the final interval**, including any termination bits; the decoder starts from its midpoint, normalizes after every symbol, and checks entire-cell containment. It independently reconstructs the current row from boundary and running parities: after D, `h←h XOR D`, `v←v XOR D`. There is no floating rounding in the wire, no uncharged terminator, and no source grid in the decoder.
* Frozen tables are fitted by maximum likelihood over q=0..31, using `P(D=1)=(2q+1)/64` (no impossible endpoints; unobserved states use q=15). Exactly 5 bits per entry: 15 for Frozen3, 120 for Frozen24, or 135 if both used. Tables are global to the stream, transmitted only if referenced; selected record tags identify the necessary table(s). No extra population identifier is needed because the decoder reads the actual table.

### Outer table selection and optimal allocation

For each frozen mode, fit three candidate populations: all patterns, all five-scale survivors of the previous (round-9) 2,560-bit allocation, and all patterns with at least one nonzero D. Re-encode each pattern with every table and verify its independent inverse. Evaluate every individual-table scenario, with and without KT3, and every 3×3 pair of tables with KT3; keep the cheapest frontier at each score and the best feasible allocation at the budget. A table is charged iff its corresponding mode is actually selected. The outcome DP tracks exact total score, count of full noisy-parity patterns and table-use mask; at each state retain the minimum sum of actual record lengths and lexicographically first plan. Maximize nominal retained scales, then noisy-full count, then minimize total bits and tie-break by fixed mode order. The baseline allocation is also run through the unmodified round-9 bit-budget DP and required identical. Thus C(s) is a global allocation optimum **over the generated menu and tested table fits**, not all possible flip sets or all 32²⁴ probability tables.

S1 fitted tables (q values, in context-index order):

| Mode | Population | Number | Table (q) |
|---|---|---:|---|
| Frozen24 | all | 32 | `0 1 1 2 2 4 2 3 4 15 4 16 1 3 1 14 2 29 3 31 1 31 0 24` |
| Frozen24 | round9_survivors | 26 | `0 1 1 2 2 0 1 0 2 14 2 15 0 0 0 13 1 31 2 31 0 31 0 26` |
| Frozen24 | nonzero_D_population | 16 | `0 1 2 2 6 4 6 3 15 15 15 16 13 3 18 14 30 29 30 31 31 31 31 24` |
| Frozen3 | all | 32 | `1 4 4` |
| Frozen3 | round9_survivors | 26 | `1 2 2` |
| Frozen3 | nonzero_D_population | 16 | `1 15 30` |

### Deciding frontier C(s): minimum bits achieving at least s scales

Round-9 indexed slots already supply the record length and known geometry. Columns below under **indexed** include every legacy/new mode, boundary, exception, rank, arithmetic termination and transmitted table bit. For a standalone envelope, no record length is assumed: a one-byte-per-slot directory encodes `length−3` (3..258 covers every undominated option; raw at 258 bits dominates larger lossless records), then the record bits, selected tables in fixed mode order, then zero padding to a byte. Thus the separately charged physical frontier is `8*ceil((C(s)+256)/8)`; it is reallocated at the 2,560-bit physical budget. This reconciles the pre-existing indexed 147 baseline with fully self-contained byte accounting, rather than charging new framing only to new records or pretending a standalone directory is free.

| s | Round 9 indexed | KT3 + legacy | Frozen3 + legacy | Frozen24 + legacy | Augmented indexed | Savings | Single-state control | Round 9 physical | Augmented physical |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 147 | 2,555 | 2,214 | 2,146 | 2,172 | **2,146** | 409 | 2,555 | 2,816 | 2,408 |
| 148 | 2,607 | 2,238 | 2,165 | 2,191 | **2,165** | 442 | 2,607 | 2,864 | 2,424 |
| 149 | 2,663 | 2,290 | 2,217 | 2,243 | **2,217** | 446 | 2,663 | 2,920 | 2,480 |
| 150 | 2,715 | 2,342 | 2,269 | 2,289 | **2,269** | 446 | 2,715 | 2,976 | 2,528 |
| 151 | 2,775 | 2,371 | 2,292 | 2,308 | **2,292** | 483 | 2,775 | 3,032 | 2,552 |
| 152 | 2,827 | 2,423 | 2,344 | 2,360 | **2,344** | 483 | 2,827 | 3,088 | 2,600 |
| 153 | 2,892 | 2,475 | 2,396 | 2,412 | **2,396** | 496 | 2,892 | 3,152 | 2,656 |
| 154 | 2,944 | 2,512 | 2,426 | 2,435 | **2,426** | 518 | 2,944 | 3,200 | 2,688 |
| 155 | 3,012 | 2,564 | 2,478 | 2,487 | **2,478** | 534 | 3,012 | 3,272 | 2,736 |
| 156 | 3,064 | 2,616 | 2,530 | 2,539 | **2,530** | 534 | 3,064 | 3,320 | 2,792 |
| 157 | 3,134 | 2,659 | 2,567 | 2,564 | **2,564** | 570 | 3,134 | 3,392 | 2,824 |
| 158 | 3,199 | 2,711 | 2,619 | 2,616 | **2,616** | 583 | 3,199 | 3,456 | 2,872 |
| 159 | 3,269 | 2,781 | 2,689 | 2,686 | **2,686** | 583 | 3,269 | 3,528 | 2,944 |
| 160 | 3,340 | 2,809 | 2,713 | 2,698 | **2,698** | 642 | 3,340 | 3,600 | 2,960 |

The JSON records the table scenario producing every point (different targets can prefer different table populations), exact per-slot candidate prices for every table, all scenarios' outcomes, and full frontiers including scores below 147.

## Stage 2 — decoded verdicts and accounting

### Fixed-budget outcomes, including regressions

Every score below comes **from the decoded bytes**, verified against all source cells for lossless records and all identifiable counts for partial records. Nominal scoring remains one point per complete scale level (fallback Ck scores k+1; saturated finer blocks do not inflate the nominal score). Partial credit is separate.

| Stream | Menu | Indexed record bits | Tables | Indexed total | Indexed score | Full-retention indexed | Physical-budget bits | Physical-budget score | Noisy full (indexed) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 | round9 | 2,555 | 0 | 2,555 | **147/160** | 3,340 | 2,552 | 142/160 | — |
| S1 | augmented | 2,515 | 15 | 2,530 | **156/160** | 2,698 | 2,552 | 151/160 | — |
| S3 | round9 | 1,480 | 0 | 1,480 | **160/160** | 1,480 | 1,736 | 160/160 | — |
| S3 | augmented | 1,364 | 15 | 1,379 | **160/160** | 1,379 | 1,640 | 160/160 | — |
| S2 | round9 | 2,551 | 0 | 2,551 | **153/160** | 2,740 | 2,552 | 144/160 | 14 |
| S2 | augmented | 2,530 | 0 | 2,530 | **154/160** | 2,700 | 2,560 | 145/160 | 14 |

**S3 regression: PASS** (160/160). S2 noisy-parity: 153 → 154/160, with 14/16 noisy patterns retained at every scale. The unchanged round-9 records remain selectable, so the exact augmented menu cannot lower an optimum.

### Frozen24 versus Frozen3, with table costs

Each row offers the unchanged legacy menu plus only the named contextual family or families. Table overhead is already in the total; the actual selected table population is shown, not a free oracle fit. The refitted population shuffle tests below do not constitute a significance test of this outer-selected allocation.

| S1 menu | Record bits | Table bits | Total | Score | C(160) | Selected population(s) | Selected contextual records |
|---|---:|---:|---:|---:|---:|---|---|
| KT3 | 2,512 | 0 | 2,512 | 154 | 2,809 | — | KT3=14 |
| Frozen3 | 2,515 | 15 | 2,530 | 156 | 2,713 | Frozen3: nonzero_D_population | Frozen3=14 |
| Frozen24 | 2,419 | 120 | 2,539 | 156 | 2,698 | Frozen24: nonzero_D_population | Frozen24=14 |
| KT3+Frozen3 | 2,515 | 15 | 2,530 | 156 | 2,713 | Frozen3: nonzero_D_population | Frozen3=14 |
| KT3+Frozen24 | 2,419 | 120 | 2,539 | 156 | 2,698 | Frozen24: nonzero_D_population | Frozen24=14 |
| augmented | 2,515 | 15 | 2,530 | 156 | 2,698 | Frozen3: nonzero_D_population | Frozen3=14 |

### Partial-scale credit and bits per exact scale

At every pattern and scale, count the fraction of aligned scale cells (blocks) whose exact sum can be recovered, without guessing. For lossless modes all are known; for fallback, known ancestor counts and saturated all-zero/all-one blocks can determine some finer cells. Mean the five scale fractions over all 32 patterns. Equal-area blocks give the same area-weighted coverage. Full-scale score remains nominal (as in earlier rounds); bits/scale divides actual charged bits by that decoded score, not by the partial fraction.

| S1 budget contract | Menu | Scale 0 | Scale 1 | Scale 2 | Scale 3 | Scale 4 | Mean partial | Bits / exact scale |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| indexed | round9 | 100.00% | 100.00% | 96.88% | 85.74% | 85.74% | 93.67% | 17.380952 |
| indexed | augmented | 100.00% | 100.00% | 100.00% | 95.12% | 95.12% | 98.05% | 16.217949 |
| standalone physical | round9 | 100.00% | 100.00% | 82.03% | 82.03% | 82.03% | 89.22% | 17.971831 |
| standalone physical | augmented | 100.00% | 100.00% | 90.62% | 90.62% | 90.62% | 94.38% | 16.900662 |

### S1 exact itemized bill for the indexed-budget winners

| Wire field | Round 9 | Augmented |
|---|---:|---:|
| arithmetic_bits | 0 | 1,306 |
| base_prefix_bits | 52 | 32 |
| boundary_bits | 620 | 899 |
| boundary_flag_bits | 10 | 14 |
| defect_count_bits | 0 | 0 |
| defect_payload_bits | 550 | 0 |
| defect_selector_bits | 9 | 0 |
| exception_payload_bits | 624 | 0 |
| fallback_payload_bits | 422 | 158 |
| flip_count_bits | 67 | 0 |
| mode_tag_bits | 64 | 106 |
| rice_gap_payload_bits | 107 | 0 |
| rice_parameter_bits | 30 | 0 |
| Record subtotal | 2,555 | 2,515 |
| Shared probability tables | 0 | 15 |
| **Indexed charge** | 2,555 | 2,530 |
| Standalone frame directory | 256 | 256 |
| Standalone final-byte padding | 5 | 6 |
| **Standalone total for that same indexed allocation** | 2,816 | 2,792 |
| Actual bytes | 352 | 349 |

| Selected mode | Round 9 slots / bits | Augmented slots / bits |
|---|---:|---:|
| plaquette | 17 / 675 | 16 / 560 |
| hybrid | 9 / 1,446 | 0 / 0 |
| fallback0 | 0 / 0 | 0 / 0 |
| fallback1 | 1 / 29 | 0 / 0 |
| fallback2 | 5 / 405 | 2 / 162 |
| fallback3 | 0 / 0 | 0 / 0 |
| raw | 0 / 0 | 0 / 0 |
| KT3 | 0 / 0 | 0 / 0 |
| Frozen3 | 0 / 0 | 14 / 1,793 |
| Frozen24 | 0 / 0 | 0 / 0 |

Unused indexed budget: 5 / 30 bits. Actual standalone allocation SHA-256s (bytes, including directory and padding): baseline `eb6b2c875a2afd2710e235942109cdbe01f08b3fd838480961dd4d4c48f15eed`, augmented `4a283908bc08763082ad0b2ad94b4581a9ca29ae006059291346caf604ac50c6`. The JSON carries the complete serialized stream as hex, all lengths and tables, plus each decoded per-pattern score and partial coverage. The independently reallocated physical-budget winners are also stored, with their own byte strings, directory, padding and decoded scores.

## Stage 3 — nulls

### (a) Byte serialization and independent decoding: PASS

The selected allocation is emitted as actual MSB-first bytes, not a sum of estimates. Decode receives only the byte array, fixed count and geometry; the control alone has a preconfigured single-context switch. Decode parses the directory, record tags, table entries and padding, independently inverts the arithmetic interval using causal parities and calls the prior record decoders for legacy modes. It does not receive allocation choices, source cells, table fitting populations, or a length list. A separate evaluator compares decoded lossless cells and every recoverable dyadic count against the source, then returns the reported score and coverage; every nominal level is checked. The output JSON provides byte hex and SHA-256 for each winner. All generated contextual candidates undergo the independent inverse even when unselected.

### (b) Gain-statistic shuffle test

Predeclared statistic `G = Σ_patterns (KT1 ideal − KT3 ideal)` (D only). Seed `10147160`; 999 null streams. For each pattern independently draw a uniform subset of its 225 positions without replacement, with exactly the original defect cardinality and the original boundary, then reconstruct X in raster order before recomputing every context. Parity slots whose D count is zero remain fixed. The one-sided Monte Carlo p-value is `(1 + # null ≥ real)/(999+1)`, not zero when no shuffle exceeds the observed value.

| Statistic (ideal D prices) | Real gain (bits) | Null mean | Null min | Null max | # ≥ real | p |
|---|---:|---:|---:|---:|---:|---:|
| KT1_minus_KT3 | 639.012868 | -178.554539 | -192.634803 | -151.437386 | 0 | 0.001 |
| nonzero_D_Frozen1_minus_Frozen24 | 845.429682 | -98.466652 | -111.601125 | -77.481622 | 0 | 0.001 |
| nonzero_D_Frozen1_minus_Frozen3 | 833.082799 | -9.271717 | -10.000000 | -0.492542 | 0 | 0.001 |
| nonzero_D_Frozen3_minus_Frozen24 | 12.346883 | -89.194935 | -101.601125 | -67.481622 | 0 | 0.001 |
| pooled_Frozen1_minus_Frozen24 | 582.638032 | -38.324919 | -77.773459 | 10.343571 | 0 | 0.001 |
| pooled_Frozen1_minus_Frozen3 | 136.268894 | -0.489407 | -10.000000 | 13.062222 | 0 | 0.001 |
| pooled_Frozen3_minus_Frozen24 | 446.369138 | -37.835512 | -80.844992 | 9.638422 | 0 | 0.001 |

The required KT statistic tests association of incoming-edge states with defects at fixed boundary/cardinality, not a preference direction imposed by the coder. Frozen1/Frozen3/Frozen24 in the supplemental null use quantized tables freshly fitted separately on each of the 999 shuffles for both the **all-pattern** and **nonzero-D** populations (including their corresponding 5/15/120 table charges). Nonzero-D membership is invariant under the fixed-cardinality null, and is the winning frozen fit at the S1 indexed budget. These are ideal-price comparisons on fixed populations, not p-values for the joint outer selection of populations, record-wire savings, or the allocation frontier; frozen-wire gains here are observed on the fixed fixture, not claimed to generalize statistically. All 999 null gains for each statistic are stored in JSON.

### (c) Context removed

Same records, selector widths, boundary, arithmetic termination, fitting populations, 15/120-bit table overhead, DP and legacy options, but all contexts return state 0 for both encoding and decoding. The control achieves **147/160** at 2,560 bits. Full score-at-least frontier equality with round 9 (all scores, not only 147–160): **True**. See the control column in Stage 1. No residual format-only frontier improvement remains under the final uniform selector.

A pilot considered the shorter variable-width `0000` KT3 tag (four instead of five bits). It still scored 147 but lowered two noncontextual candidate prices by one bit each (slots 14 and 29), causing C(147)=2,554 and C(160)=3,338. This was a format/termination difference from old Rice/enum, not evidence for causal information. We chose a uniform two-bit mode selector for the final three contextual modes: it charges the same tag width to every mode and every control record, without a control-only penalty. The exploratory alternative is disclosed rather than treating its exact frontier agreement as given.

## Reproducibility and tests

From a checkout of the branch, run two fresh processes, then compare and publish:

```sh
python -m training.fractal.round10 --measurement /tmp/fractal10-a.json
python -m training.fractal.round10 --measurement /tmp/fractal10-b.json
python -m training.fractal.round10 --report /tmp/fractal10-a.json /tmp/fractal10-b.json
python -m pytest -q tests/test_fractal*.py
```

Python 3.13.5; Linux-6.18.64-x86_64-with-glibc2.41. Two fresh runs: 29.616s and 29.938s. Deep equality of every non-runtime measurement: **True**.

- First canonical measurement SHA-256: `d6db42f56017aaa91da46036f165fc0e4a3429c6d87ce344f0d4db459bb25073`.
- Second canonical measurement SHA-256: `d6db42f56017aaa91da46036f165fc0e4a3429c6d87ce344f0d4db459bb25073`.

Runtime and test metadata are not part of the measurement hash. JSON stores one complete measurement plus both matched canonical hashes and runtimes. Fixture hashes separately pin the actual three input streams.

### round10-tests-fractal.txt

```text
COMMAND: /workspace/HiveMIND0.2/.venv/bin/python -m pytest -q tests/test_fractal*.py
.......................................................................................................................... [ 61%]
........................................................................ [ 97%]
.....                                                                    [100%]
199 passed, 166 subtests passed in 134.73s (0:02:14)

EXIT_CODE: 0
```

### round10-tests-new-complete.txt

```text
COMMAND: /workspace/HiveMIND0.2/.venv/bin/python -m pytest -q tests/test_fractal_round10*.py
........................                                                 [100%]
24 passed in 1.11s

EXIT_CODE: 0
```

### round10-tests-full.txt

```text
COMMAND: /workspace/HiveMIND0.2/.venv/bin/python -m pytest -q tests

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
E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/fractal-round10/.github/workflows/grow.yml'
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
E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/fractal-round10/.github/workflows/grow.yml'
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
E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/fractal-round10/.github/workflows/grow.yml'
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
E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/fractal-round10/training/reports/retained-skills/work-order-cases.json'
=========================== short test summary info ============================
ERROR tests/test_gate_split.py - FileNotFoundError: [Errno 2] No such file or...
ERROR tests/test_hours.py - FileNotFoundError: [Errno 2] No such file or dire...
ERROR tests/test_slice_deadline.py - FileNotFoundError: [Errno 2] No such fil...
ERROR tests/test_talk_saved.py - FileNotFoundError: [Errno 2] No such file or...
!!!!!!!!!!!!!!!!!!! Interrupted: 4 errors during collection !!!!!!!!!!!!!!!!!!!!
4 errors in 7.92s

EXIT_CODE: 2
```

The pinned base already lacks `.github/workflows/grow.yml` and `training/reports/retained-skills/work-order-cases.json`; full-suite collection errors associated with them are documented in round 9. No unrelated workflow or retained-skills files were fabricated to make that suite pass. Round 1–9 fractal tests and the new round-10 tests are the relevant regression suites.

## Disclaimer

- **Assumptions.** The original storage machine supplies indexed slot framing (length, identity, fixed side), and charges the actual bits inside those slots plus shared tables; the standalone transport alternative explicitly pays the directory and final byte pad and assumes only known 16×16 geometry and 32 slots. No memory-address, seek index, process metadata, channel coding, physical switch count or error recovery is claimed. All scores use the legacy nominal metric; partial block knowledge is not full reconstruction. S1 replicates the pinned mixed fixture exactly, not an all-blob replacement.
- **Alternatives rejected and why.** We did not hard-code the likely D in any state, fit on the decoded source at read time, use ideal KT cross-entropy as a wire price, or hide required table/record selectors. A variable-width shorter KT selector produced a small context-free artifact (disclosed above); a fixed two-bit selector gives a simple uniform extension without changing existing tags. An uncharged physical directory would make the byte claim false, and retroactively penalizing only the old indexed benchmark would make the comparison inconsistent. KT4 is diagnostic rather than an extra record mode; unrestricted per-pattern frozen tables, all 32²⁴ tables and retuned hybrid flip searches are not the requested mechanism.
- **What could be wrong.** The DP is exact over the offered serialized records and finite candidate fits, not an exhaustive search of all flip sets, arithmetic coder formats, tables or geometries. The fitted population is an in-stream optimization, not a held-out experiment. KT and refitted frozen-population shuffle statistics test likelihood gains under the fixed-count null, not all selected-table/allocator performance; correlations from fixture selection, stream mixture, or the nonuniform boundary can affect generalization. The sampled p-value has resolution 0.001. Count fallback recovers only forced information. The claimed full-project test status is limited by missing pinned-base fixtures.
- **What evidence would change it.** A wrong decoded cell/count, illegal or ambiguous wire prefix, table or framing bit missing from the bill, non-reproducing measurement, nonmatching single-state frontier, independent cheaper allocation over the same menu, or an incorrect uniform fixed-count shuffle would refute the relevant claim. More predeclared blob/noise streams, independent codec implementations, held-out table fitting, a broader exact table/flip search, and real indexed-memory overhead measurements would test the limits of the result.
