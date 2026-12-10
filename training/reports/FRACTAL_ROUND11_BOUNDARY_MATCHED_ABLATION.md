# Round 11 — boundary-matched interior ablation

**Result:** on the pinned S1 stream, holding the original selected boundary components and counting history fixed, expanding the interior from one persistent KT context to the 24 causal contexts saves **895 indexed bits** (3,423 → 2,528). On the improved boundary build the same matched comparison saves **889 indexed bits** (3,349 → 2,460). Both pairs are uncapped, complete and exactly decoded. The independent decoder asserts all 32 boundary components identical in each pair. The historical 779 is reproduced as a different quantity: the original *reoptimized menu* saving. The improved reoptimized menu saves **819 indexed bits** (3,279 → 2,460).

## Pins and experiment contract

- Source base `52172e48245274104d6986604115b4289bfd4d93` (boundary recheck). Original base `2027e3d38a1ec8bd418ab8f772c6a2eb6e56c091`; previous unmatched control `896baa91669427380403aea2296d9835e5c03f4c`.
- S1 fixture canonical SHA-256 `b3723d759bb05a7ea85da38bb2705b2dd3a0f096a2e0b3a92441ae6e8f340b93`.
- Actual committed old indexed bytes SHA-256 `a0e97efee0ef83cb444f896c50a5b5f7d08a144300cf6509dd9c02da426d6abf`; actual improved sequential bytes SHA-256 `a9bd999134d381f399e0f54877bd4e69b402febf543fff7aadaa57fef34d9939`.
- Independent stdlib Fraction component reader parses sealed bytes, then verifies the fixture hash; it imports no production encoder/decoder/fixture/allocator. The two context-on encodings reproduce their corresponding committed seals byte-for-byte. The control changes only interior context to constant 0, uses the same symmetric KT initialization and advances on the same selected records in the matched full comparison.
- The boundary is not a separately transmitted field in the joint arithmetic cell. At each slot the reader asserts equality of all canonical boundary-component bits (literal field when raw, shortest boundary-only cell otherwise), exact rational boundary interval, decoded symbols, selector/tag and counter histories. Literal equality of a physical boundary substring inside joint arithmetic is not a well-defined assertion. No new boundary field is inserted to manufacture one.
- Index framing retains the old fixed externally configured control (32-slot directory, length minus 3); table widths are retained. The sequential format has a charged one-byte version field: B1 is unchanged, B2 identifies the single-context control. Both support only the original full-retention alphabet, ordered records, terminator and byte padding; no fallback or fitted/legacy hybrid record is smuggled into the sequential contract.
- Positive gain = context-off bits minus context-on bits. Percentages below, if used, name their base.

## Reading 1 — original boundary, selected records held fixed

16 flat parity records, 15 local-chain boundary counting records and slot 29 zero-selector. Both arms retain all 160 scales at full retention, without applying the 2,560 budget.

| Disjoint indexed attribution | Context on | Context off |
|---|---:|---:|
| Parity raw boundary | 496 | 496 |
| Jagged boundary | 309 | 309 |
| Mode tags + selectors (all records) | 207 | 207 |
| Interior joint-cell width increments | 1,516 | 2,411 |
| Tables | 0 | 0 |
| **Indexed record bits** | **2,528** | **3,423** |
| Indexed full-retention scales | 160 | 160 |
| Indexed physical envelope (incl. directory/pad) | 2,784 | 3,680 |
| Sequential versioned log, bits only | 2,544 | 3,432 |
| Ideal indexed bits | 2,512.259167 | 3,403.476392 |

The sequential old-boundary log rewraps the sealed indexed records in the B1/B2 alphabet; it is not the historical 2,784-bit physical directory envelope. Its physical gain is 888 bits, reflecting byte rounding; the isolated indexed gain is 895.

## Reading 2 — improved boundary, same selected-record comparison

16 flat parity records, 15 persistent boundary counting records and the same slot 29 zero-selector. Both arms retain all 160 scales at full retention. The all-zero boundary still trains the persistent boundary pair without an arithmetic boundary field.

| Disjoint indexed attribution | Context on | Context off |
|---|---:|---:|
| Parity raw boundary | 496 | 496 |
| Jagged boundary | **240** | **240** |
| Mode tags + selectors (all records) | 207 | 207 |
| Interior joint-cell width increments | 1,517 | 2,406 |
| Tables | 0 | 0 |
| **Indexed record bits** | **2,460** | **3,349** |
| Indexed full-retention scales | 160 | 160 |
| Indexed physical envelope (incl. directory/pad) | 2,720 | 3,608 |
| Sequential versioned log, bits only | **2,472** | **3,360** |
| Ideal indexed bits | 2,441.893907 | 3,333.111131 |

Identical decoded probabilities for the boundary component give 294.756996974894 ideal jagged-boundary bits in Reading 1 and 224.391736396381 in Reading 2. Both pairs have the same ideal interior gain: 2,405.719394572305 − 1,514.502170252008 = **891.217224320297 bits**. The charged 895 versus 889 difference is joint-cell containment/rounding, not a change in interior symbols/history. Context-off visits are `[2974,626]` in context 0 and zero in all other contexts.

## Separately: allocator-level consequence (not selected-boundary matched)

Use the original complete static and history-dependent menus on both arms, reprice all contextual alternatives and fitted populations under the configured context model, and optimize full retention independently of the budget. Nine table-scenario choices, actual selected table fees, and persistent selected-record history. The ordinary static menus give a feasible 160-score floor for context on and 147-score floor for context off. These cutoffs are proven feasible before restricting the DP; they cannot remove a winning budget or full-retention outcome. For each allowed table-mask solve, the original subset history enumeration retains the exact cost frontier without a beam.

The allocator is allowed to reselect types: therefore the off arm need not use the same boundary modes or history. **Do not label this comparison the isolated boundary-matched effect.** The matched decoder assertion is on the uncapped fixed-record pair above; equal physical selected-boundary attribution and free reselection are incompatible requirements in this experiment. The optimized menus give:

| Boundary/configuration | Full indexed bits | Full scales | Indexed budget bits | Budget scales | Full indexed-envelope physical bits | Sequential full bits (restricted alphabet, no fallback) |
|---|---:|---:|---:|---:|---:|---:|
| Original / context on | 2,528 | 160 | 2,528 | 160 | 2,784 | 2,544 |
| Original / context off | 3,307 | 160 | 2,548 | 147 | 3,568 | 3,432 |
| Improved / context on | 2,460 | 160 | 2,460 | 160 | 2,720 | 2,472 |
| Improved / context off | 3,279 | 160 | 2,534 | 147 | 3,536 | 3,360 |

Sequential full optimization is *not* an indexed winner with an omitted directory: all jagged records have nonzero D, and the B1/B2 alphabet's only full jagged choice is the cheapest counting escape at the forced all-counting prior history; every parity is a 35-bit flat record. There are no valid partial candidates in this alphabet. Both off sequential logs exceed budget outright; the two on logs fit. The optimized indexed off winners include modes unavailable in the sequential contract. The physical indexed envelope is separately reported and is not the sequential charge.

Full off jagged boundary attribution changes to 249 (old) and 170 (improved), versus the matched 309 and 240. Optimized context gains: **779** original, **819** improved. The missing optimizer cell (new boundary, base/no-context interior) is **3,279**, not the 3,239 forecast: +40 bits. It realizes a 28-bit boundary-enabled system saving from old off 3,307, vs 68 bits in context on. The fixed-record off cell is instead 3,349. Do not subtract the A-only 68-bit saving from the old reoptimized B cell.

### Exact budget frontier, context off

| At least scales | Original indexed bits | Improved indexed bits |
|---:|---:|---:|
| 147 | 2548 | 2534 |
| 148 | 2600 | 2586 |
| 149 | 2656 | 2642 |
| 150 | 2708 | 2694 |
| 151 | 2766 | 2746 |
| 152 | 2818 | 2798 |
| 153 | 2876 | 2854 |
| 154 | 2928 | 2906 |
| 155 | 2996 | 2974 |
| 156 | 3048 | 3026 |
| 157 | 3118 | 3095 |
| 158 | 3174 | 3147 |
| 159 | 3244 | 3217 |
| 160 | 3307 | 3279 |

## Per-record charged gain and interval

All 16 parity records have gain zero, in every comparison. Listed below are the paired jagged records, chronological slot order. The ideal interior gain is the same in both matched readings. Allocator rows are separately identified because selected record modes and histories can differ.

| Slot | Original matched | Improved matched | Ideal matched | Original optimized | Improved optimized |
|---:|---:|---:|---:|---:|---:|
| 0 | 36 | 35 | 35.0116 | 34 | 35 |
| 3 | 51 | 51 | 50.9581 | 27 | 31 |
| 4 | 59 | 60 | 59.9467 | 61 | 66 |
| 5 | 53 | 52 | 52.6882 | 40 | 44 |
| 9 | 67 | 66 | 66.1864 | 62 | 66 |
| 10 | 54 | 53 | 53.5711 | 42 | 44 |
| 13 | 65 | 65 | 64.9010 | 62 | 64 |
| 14 | 52 | 52 | 51.6729 | 53 | 51 |
| 20 | 63 | 63 | 62.4702 | 57 | 61 |
| 21 | 71 | 70 | 71.2855 | 55 | 56 |
| 22 | 57 | 55 | 56.2175 | 55 | 56 |
| 23 | 42 | 42 | 42.0396 | 34 | 38 |
| 25 | 74 | 75 | 73.8623 | 57 | 61 |
| 26 | 52 | 52 | 51.8052 | 47 | 53 |
| 29 | 45 | 45 | 45.2982 | 39 | 39 |
| 31 | 54 | 53 | 53.3027 | 54 | 54 |
| **Total** | **895** | **889** | **891.2172** | **779** | **819** |

Descriptive paired block-resampling interval: split chronological jagged records into four contiguous blocks of four, enumerate all 4^4 resamples, and take empirical linear 2.5/97.5% quantiles. This does not re-encode shuffled histories, infer a population parameter, or pretend records sharing persistent counters are independent. The actual fixed fixture sums have no sampling uncertainty.

| Comparison | Mean bits/jagged record | Range | Descriptive 95% mean interval | Scaled descriptive total interval |
|---|---:|---:|---:|---:|
| Original matched | 55.9375 | 36–74 | [51.875,58.875] | [830,942] |
| Improved matched | 55.5625 | 35–75 | [51.5,58.3125] | [824,933] |
| Original menu | 48.6875 | 27–62 | [42.9375,53.375] | [687,854] |
| Improved menu | 51.1875 | 31–66 | [46.1875,55.125] | [739,882] |

## Forecast reconciliation

- The quoted near-809 *matched* prediction undershoots the actual original matched 895 by 86 and improved matched 889 by 80. The improved allocator-level 819 is near 809 but is not the same measurement.
- Missing reoptimized cell predicted 3,239, realized 3,279 (+40). Fixed matched cell is 3,349, a different quantity.
- Relative to the 847 + delta matched forecast, original delta is +48 and improved delta +42. Neither approaches the registered −752 kill line. The historical reoptimized 779 is valid as a menu result, but not a pure interior-only cost reduction.

## Artifacts and reproduction

- `training/fractal/round11_matched_ablation.py` drives both separate readings.
- `training/fractal/round11_matched_decoder.py` independently checks the fixed-component receipts.
- `training/reports/fractal_round11_boundary_matched_ablation.json` is the complete receipt (full and budget envelopes as hex and SHA-256, each record's canonical boundary component, interval, weights, per-record gain and cost, all scenario frontiers, exact scale coverage and per-arm framing).
- Measurement canonical SHA-256 `995a8090ee287bcf6df51ef6fba1c25d07bd531282b7225f04757607dcfd401a`; file SHA-256 `3fa179a0df5a13725d332f6030debf1b0387eae4382b84cc4cfeac3e585c3870`.

From root:

```sh
python -m training.fractal.round11_matched_ablation --measurement /tmp/matched-a.json
python -m training.fractal.round11_matched_ablation --measurement /tmp/matched-b.json
cmp /tmp/matched-a.json /tmp/matched-b.json
python -m pytest -q tests/test_fractal*.py
```

First full executed stdout:

```
pricing original / context_on; exact static score floor 160
original / context_on: full indexed 2528, budget 2528/160, sequential 2544
pricing improved / context_on; exact static score floor 160
improved / context_on: full indexed 2460, budget 2460/160, sequential 2472
pricing original / context_off; exact static score floor 147
original / context_off: full indexed 3307, budget 2548/147, sequential 3432
pricing improved / context_off; exact static score floor 147
improved / context_off: full indexed 3279, budget 2534/147, sequential 3360
reading_1_original_boundary_matched: 2528 -> 3423 indexed; gain 895; boundary assertions 32
reading_2_improved_boundary_matched: 2460 -> 3349 indexed; gain 889; boundary assertions 32
measurement SHA256 995a8090ee287bcf6df51ef6fba1c25d07bd531282b7225f04757607dcfd401a
```

Both full runs exited 0; `cmp` exited 0 and the two complete JSON files had the same file SHA-256 `3fa179a0df5a13725d332f6030debf1b0387eae4382b84cc4cfeac3e585c3870`. All receipt and regression tests were executed from the branch, after producing the first receipt:

```
COMMAND: python -m pytest -q -p no:cacheprovider tests/test_fractal*.py
................................................................ [ 25%]
.................................................................................................................................. [ 76%]
..........................................................               [100%]
252 passed, 166 subtests passed in 146.71s (0:02:26)
EXIT_CODE:0
```

Full-repository `python -m pytest -q -p no:cacheprovider tests` stops at collection (exit 2) in both the unchanged pinned base and this branch. The same four collection failures were reproduced on the base: `test_gate_split.py`, `test_hours.py`, and `test_slice_deadline.py` require the absent `.github/workflows/grow.yml`; `test_talk_saved.py` requires the absent `training/reports/retained-skills/work-order-cases.json`. No substitute files were created and no full-suite pass is claimed.

## Disclaimer

The claims hold for the pinned S1 stream, selected full-retention histories, explicit coder controls and declared indexed/sequential contracts. The attribution of integer boundary width in a joint cell is a convention consistent across arms, not an independent physical subfield. No synthetic rebuild replaced the input seals. The restricted sequential alphabet excludes fallback, hybrid and fitted modes; B2 explicitly declares single-state decoding with no extra tag bits beyond its version byte. The exact subset optimizer applies to the offered finite candidate menu and verified score floor, not universal compression or an independently scored fresh ensemble. The descriptive interval cannot establish generalization; order and record histories are dependent. Alternative boundary probabilities, record orders, fresh streams and a stronger adaptive baseline may change results. Any decoder/component inequality, mismatched seal, incorrect frontier, or unseen information needed at decode would invalidate the corresponding claim.
