# Round 10 — full-retention context attribution (S1)

**Result:** 32/32 grids exactly recovered, all 160/160 pattern-scales, **2,698 indexed bits = 2,578 record bits + 120 shared table bits** (138 above the 2,560-bit budget). Parity costs 560 bits; jagged sponge costs 2,138 including the table. The actual (1,1) arithmetic payload attribution is only **36.103074 bits**, or 42 bits under the integer incremental-cell convention below. The much larger counterfactual pooling excess is 609.295575 likelihood bits.

## Decoded source and selection

Base `a1df97f185f1f2aed3acd49356c2654d47f0d082` (`codex/fractal-round10`). Use the pinned S1 in `round9.streams()["S1"]`, whose `round10.digest` matches `fractal_round10.json`: `b3723d759bb05a7ea85da38bb2705b2dd3a0f096a2e0b3a92441ae6e8f340b93`.

The stored augmented indexed frontier's source at score 160 is `kt_both/Frozen3:all/Frozen24:nonzero_D_population`, **not** the budget-limited `best` allocation at score 156. Reconstructed all selection rows using the legacy candidate bitstrings in `fractal_round9.json` and the original `round10.contextual_option` encoder with this scenario's stored tables. Checked every candidate length against round 10's `candidate_record_bits`, and the available matching stored round-10 winning bitstrings against the rebuilt ones. Reran `round10_allocate.solve` with budget 2,698. Each slot's cheapest full-score record is unique; the solution uses only the Frozen24 table (not Frozen3). `round10_stream.encode_stream`, `decode_stream` and `evaluate` independently reconstructed every original grid, with the exact indexed charge above.

* Parity: 16 instances of the 35-bit flat plaquette record (prefix `0010`, all D implied zero).
* Jagged: 16 Frozen24 records (prefix `00011`); transmitted q values: `0 1 2 2 6 4 6 3 15 15 15 16 13 3 18 14 30 29 30 31 31 31 31 24` (five bits each, fitted to the nonzero-D population).
* Full-retention record lengths in slot order: `104 35 35 163 156 102 35 35 35 119 146 35 35 130 141 35 35 35 35 35 129 108 158 105 35 136 109 35 35 73 35 139`.
* Full reconstructed byte envelope: 370 bytes, SHA-256 `81da1858b76c3f72c8bc64f275299de04e73671ec2cd96b230ecf8b8dfe90cad`. Physical charge is 2,960 bits (indexed charge + 256 directory + 6 padding); that is not the indexed budget contract.

## Attribution (both splits, all five buckets)

Visits are reconstructed sites, with the number of explicitly transmitted boundary differences or arithmetic-coded D symbols in parentheses. For each bit cell, **the first number is all-in attributed charge; the parenthesized number is boundary payload + its flag, or attributed arithmetic payload alone**. Parity boundary visits are actual differences; its interior visits have no literal coded D symbols.

| Bucket | Pooled visits (coded) | Pooled bits (payload) | Parity visits (coded) | Parity bits (payload) | Jagged visits (coded) | Jagged bits (payload) |
|---|---:|---:|---:|---:|---:|---:|
| Boundary + record header | 992 (961) | 1,121 (977) | 496 (496) | 560 (496) | 496 (465) | 561 (481) |
| (0,0) | 3,578 (2,752) | 773.241727 (733.241727) | 826 (0) | 0 (0) | 2,752 (2,752) | 773.241727 (733.241727) |
| (0,1) | 1,218 (364) | 377.673837 (357.673837) | 854 (0) | 0 (0) | 364 (364) | 377.673837 (357.673837) |
| (1,0) | 1,241 (327) | 349.981361 (329.981361) | 914 (0) | 0 (0) | 327 (327) | 349.981361 (329.981361) |
| (1,1) | 1,163 (157) | 76.103074 (36.103074) | 1,006 (0) | 0 (0) | 157 (157) | 76.103074 (36.103074) |
| **Total** | **8,192 (4,561)** | **2,698 (2,434)** | **4,096 (496)** | **560 (496)** | **4,096 (4,065)** | **2,138 (1,938)** |

Exact wire ledger from `round10.record_ledger` and the parsed stream (no fractional attribution here):

| Field | Pooled bits | Parity bits | Jagged bits |
|---|---:|---:|---:|
| Boundary differences (incl. origin) | 961 | 496 | 465 |
| Boundary presence flags | 16 | 0 | 16 |
| Mode tags + base prefixes | 144 | 64 | 80 |
| Arithmetic cells (incl. termination) | 1,457 | 0 | 1,457 |
| Frozen24 table | 120 | 0 | 120 |
| **Indexed charge** | **2,698** | **560** | **2,138** |

### How the charge is assigned to states

For each decoded grid, walk all 225 interior sites in raster order. Use `round10_codec.context_symbols(grid, 4)` for state index `2*h+v`, and `context_symbols(grid, 24)` for the actual frozen table index `8*(h+v)+4*upper_right+2*north_west+previous_D`. Here h is the north horizontal incoming edge and v the west vertical incoming edge. These are determined from already reconstructed neighbors. Cross-check the counts against `round10_stats.context_counts(grid, "KT4")`. All parity D=0 are implied by the flat mode; they get zero arithmetic charge.

For each Frozen24 record r, at each site take `ell=-log2((2*q+1)/64)` if D=1 and `ell=-log2((63-2*q)/64)` otherwise, using the q read from the transmitted table at the actual 24-way index. Sum ell in the four state buckets L[r,s]. The raw likelihood totals across the jagged records are 724.028781, 353.401375, 325.966865, 35.733672 bits (sum 1,439.130692). The whole dyadic arithmetic cell has actual length A[r] from the parsed record. Attribute A[r]*L[r,s]/sum_s L[r,s] **per record**, then sum over records. That allocates the exact 1,457-bit charge, including 17.869308 bits above the ideal total; values in the table are rounded only for display. No ideal price replaces a real wire charge.

To make the five buckets all-in, the boundary bucket also carries the per-record mode/base-prefix overhead (144 bits; flags already counted with boundary). The shared table is paid by its only users (jagged): eight 5-bit entries for each h+v group, so 40 bits each to 00 and 11, and 20 each to 01 and 10, which share the middle eight entries. These are explicit overhead allocations, not extra coded sites. Slot 29 has zero boundary, hence no 31-bit difference payload.

**Integer sensitivity:** replay the exact arithmetic interval updates in `round10_codec._encode_arithmetic`; after every decoded D, call `_shortest_cell` on the intermediate interval and attribute its nonnegative length increment to that site's state. The final cell was checked bit-for-bit against every selected record. This yields 730 / 356 / 329 / 42 literal integer *length increments* (sum 1,457), or 770 / 376 / 349 / 82 with table charges. Boundary/header is unchanged.

## (1,1): pooling cost

These likelihood prices exclude the table, headers and dyadic-cell overhead so the models are compared on the same symbols. The parity record's own law is deterministic D=0, not a fitted Frozen24 parameter. Jagged records use their actual decoded 24-way q. The single pooled empirical Bernoulli fit to all (1,1) visits has P(D=1)=150/1,163=0.128976784179. For each group with n visits and k ones, its pooled cost is `-k*log2(p)-(n-k)*log2(1-p)`.

| Population | Visits | D=1 | Own likelihood bits | Own bits/site | Pooled likelihood bits | Pooled bits/site | Excess bits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Parity | 1,006 | 0 | 0.000000 | 0.000000000 | 200.412224 | 0.199216923 | 200.412224 |
| Jagged | 157 | 150 | 35.733672 | 0.227603005 | 444.617022 | 2.831955555 | 408.883350 |
| **Pooled** | **1,163** | **150** | **35.733672** | **0.030725427** | **645.029246** | **0.554625319** | **609.295575** |

Thus the cross-population single-probability excess versus the actual chosen models is **609.295575 bits (0.523899892 bit per visit)**. Restricting the pooled fit to round 10's exact probability grid, `round10.fit_entry(1013,150)=4` gives p=9/64, pooled 645.993860 bits (0.555454738/site), excess **610.260188 bits**. For a strictly population-only comparison holding coarse-state model complexity fixed, the separate empirical probabilities are 0 and 150/157; they cost 0 and 41.281170 bits, respectively. Single-pool MLE versus these two separate MLEs therefore costs **603.748077 extra bits**; the difference to 609.295575 reflects the actual Frozen24 subcontexts and quantization.

The attributed charged arithmetic length for (1,1) is 36.103074 bits, i.e. 0.031043056 across all visits or 0.229955889 per jagged visit; it is not the likelihood-only baseline in the preceding table.

## Verification

Rebuilt and independently decoded all 32 full records, matched the fixture digest and stored frontier, checked candidate prices and matching stored bitstrings, reconciled exact record and shared-table charges. Two independent attribution replays agreed. Round-10 tests: `.venv/bin/python -m pytest -q tests/test_fractal_round10_*.py` → 24 passed (exit 0). Full suite `.venv/bin/python -m pytest -q tests` → exit 2 during collection, the same four pinned-base missing-file errors as round 10 (`.github/workflows/grow.yml` and `training/reports/retained-skills/work-order-cases.json`). No codec, allocator or generation-path edits.

## Disclaimer

This is a descriptive attribution of the pinned S1 **full-retention** indexed menu optimum, not a new codec, a universal entropy lower bound, or a proof of how to close the 138-bit gap. The single pooled probability is an in-sample likelihood counterfactual holding the decoded sites fixed; it omits re-encoding, mode choices, table/selector/framing changes and generalization. The current optimum already avoids mixing the populations, so the 609.295575-bit excess is **not** an available saving from the current 2,698 bits. Its actual (1,1) arithmetic bill is small. Arithmetic bits are a whole-record cell, not physically owned by individual symbols; proportional likelihood allocation versus integer intermediate-cell increments moves some bits across contexts, and alternative assignments of shared tables, tags, flat-D signaling and boundary flags move the all-in buckets. Reporting only literal coded visits would omit the 3,600 implicit parity D sites (including 1,006 in state 11); using a quantized pooled probability or holding model complexity fixed changes the pooling comparison as shown above. The exact total, decoded counts, and unallocated wire ledger do not depend on these attribution conventions.
