# Fractal store — fresh-stream n=200 verification

Commission date: 2026-12-10. This report is generated from the measured machine receipt, not from the pinned-fixture values.

**Primary indexed verdict: PASS**. 192/200 perfect, mean 159.920/160. No replication required.

## 1. Frozen harness gate — PASS

Before any new-stream measurement, checked out the published historical harness `820a20cc8e2b6ee8133bb305e558e21682f10a03` (configuration `2027e3d38a1ec8bd418ab8f772c6a2eb6e56c091`) and reran all 100 original seed pairs, not merely read or rescored the existing receipt.

- Expected 88/100 perfect and mean 159.75/160. Observed **88/100 and 159.75/160**.
- Exact historical row equality: **100/100**. Full and budget record/physical bill, score, serialized bytes and SHA fields: 100/100 each. Regenerated all 100 distinct sources and independently decoded, evaluated, and re-framed all 200 selected byte envelopes with the original verifier.
- Source digest list SHA-256: `a1bcf160efa2441456cde9cc8f3f688cd5d0b28441b2eba38caf9c8bd9b97612`; independent frozen receipt SHA-256: `3b6c08a28abd2b2a2ea86c7cd39b46a735145b3609fe42ba51db0158b9bfa346`; actual rerun receipt file SHA-256: `8c862d813f4160ec73cdf3bdcec0bf71c1c3b0336e839c67fd7cf282eac8fce4`.
- The timing-only shim enumerates all earlier counting subsets, computes the original shortest contained dyadic cell using exact GMP integer arithmetic, performs identical integer DP and exact hybrid pricing (no model changes, approximate likelihoods, pruning or choice changes). Historical equality, native-vs-Python unit tests and pinned reruns validate it. Original tracked codec, allocator and decoder modules remain unchanged.

## 2. Provenance, prespecified seeds and decision rule

- Repository: `Arnav123-s/HiveMIND0.2`; improved source branch `codex/fractal-round11-boundary-matched-ablation`, exact build `836a4b4d8482f58772b9dea3342c17c89b1f1df4`; original boundary configuration `2027e3d38a1ec8bd418ab8f772c6a2eb6e56c091`.
- Verification branch: `codex/fractal-fresh-stream-n200-verification`; pre-data protocol commit `21a0d50989aefd1b8117e5145fd6946ab849337d` (pushed before primary capture). The initial schedule commit was `591e13682beead3aa84ab2496f84eb573ba06a0b`.
- Frozen generator: roughness 5; each stream consists of 16 parity and 16 jagged 16×16 grids in seeded order, five nominal scales/grid. Seeds are standard = 3,100,000,000 + 2i and walk = 3,100,000,001 + 2i. Historical gate indices 0–99; primary 100–299; reserved replication 300–499. Source digests are unique and disjoint across runs. No cherry-picking or stopped-early verdict.
- Perfect: exact full 160 scales and exact source reconstruction at ≤2,560 indexed bits. Primary n=200: ≥188 perfect = pass; 180–187 = one additional fixed n=200 replication; ≤179 = fail. If replication was required it is separately reported under the same numerical lines; no new pooled rule or third run.
- Original and improved indexed allocators run on identical inputs with the same candidate menus, table-fit populations, budget, exact complete search and deterministic tie order; only the persistent-boundary candidate is added. Standalone B1 and fixed-record readings also share those same source streams. No shuffle null or null-adjusted excess.

## 3. Negative control: same decoded grids, changed boundary history

**EXPECTED ASSERTION FAILURE**. Two real byte logs each decode the same zero grid followed by the same all-one grid. One prefix uses a flat record; the other records the zero grid via the counting escape, which updates prior weights. Target slot 1 uses the same persistent mode and boundary symbols in both. Before-target boundary prior: `[1, 1]` versus `[61, 1]`. The exact same component-equality helper as in the positive comparison is invoked on the target only.

- Target mode `persistent`; identical boundary symbols `1000000000000000000000000000000`; identical decoded grids `True`.
- Component assertion failed: **True**. Assertion: `boundary component mismatch at slot 1: boundary_attributed_bits, boundary_cell_bitstring, boundary_ideal_bits, boundary_interval, boundary_model_weights_after, boundary_model_weights_before, boundary_probability, boundary_weights_after, boundary_weights_before`.
- Different independently decoded component fields: boundary_attributed_bits, boundary_cell_bitstring, boundary_ideal_bits, boundary_interval, boundary_model_weights_after, boundary_model_weights_before, boundary_probability, boundary_weights_after, boundary_weights_before.
- The negative fixture is measured on actual indexed and B1 wire bytes. Those bytes and exact component evidence are in the machine receipt. A non-failing assertion would be a finding, not omitted.

## 4. Primary measurements: 100–299 (n=200)

**Indexed result: 192/200 perfect (96.0%), mean 159.920/160 retained. Verdict: PASS.**

Ordered canonical source-digest-list SHA-256: `e929932cb9dd059fea9e1af5b01419b6b1297def06588619a3805ff8989f3dc8`.

### Indexed contract (full search, budget 2,560 indexed bits)

The indexed objective charges record bits plus selected fitted table bits. The serialized byte envelope additionally has a 256-bit directory and byte rounding; those are physically present but not charged to the indexed limit. Uncapped full-retention bills and the best feasible budget plan are distinct. Each selected wire was decoded, re-framed, evaluated against its regenerated source, and ledger-checked.

| Quantity | Original boundary build (paired secondary) | Improved boundary build |
|---|---:|---:|
| Perfect streams | 186/200 | 192/200 |
| Mean budgeted retained scales (of 160) | 159.845 | 159.920 |
| Uncapped full bills >2,560 indexed | 14 | 8 |
| Uncapped full indexed bits | 2388.670 (median 2378.000, min–max 2142–2764; n=200) | 2335.345 (median 2330.500, min–max 2095–2708; n=200) |
| Uncapped full physical directory-envelope bits | 2648.440 (median 2640.000, min–max 2400–3024; n=200) | 2594.840 (median 2588.000, min–max 2352–2968; n=200) |
| Budgeted indexed bits | 2381.240 (median 2378.000, min–max 2142–2559; n=200) | 2331.475 (median 2330.500, min–max 2095–2557; n=200) |
| Budgeted physical directory-envelope bits | 2640.880 (median 2640.000, min–max 2400–2816; n=200) | 2591.000 (median 2588.000, min–max 2352–2816; n=200) |
| Budgeted retained-scale histogram | `{"156": 1, "157": 4, "158": 6, "159": 3, "160": 186}` | `{"157": 1, "158": 6, "159": 1, "160": 192}` |

Paired indexed contingency: both perfect **186**, improved only **6**, original only **0**, neither **8**. The mean within-stream uncapped full indexed saving (original minus improved) is 53.325 (median 54.000, min–max 19–82; n=200) bits. The original comparator is not a second primary verdict.

### Standalone sequential contract: improved B1

B1 is the actual self-delimiting table-free flat/counting full-retention alphabet, not the indexed directory envelope. Its bill is 8 version bits + record bits + 1 terminator bit + minimal padding. It has no lossy fallback, directory, or fitted table. Every representable B1 log reconstructs all 160 scales; overflow means the complete log is too large, not zero scales. No in-budget partial-retention mean can be assigned to overflowing logs.

- Perfect: **191/200**; over-budget complete logs: **9**; unrepresentable logs: **0**.
- Complete exact logs: 200/200; mean uncapped scales per complete log: 160 /160.
- Physical B1 bits: 2348.080 (median 2344.000, min–max 2104–2720; n=200). Record bits alone: 2335.675 (median 2332.000, min–max 2095–2708; n=200).
- Same record selection as global improved indexed full winner: 174/200. The remaining cases use the separately optimal restricted B1 alphabet, never claim the global indexed winner is B1-compatible.
- Paired indexed/B1: both perfect 191; indexed only 1; B1 only 0; neither 8. The preregistered verdict uses indexed only.

### Fixed-record boundary-matched component comparisons

Both readings freeze the full-retention B1-compatible context-on selected record modes, tags, selectors, boundary components, grids and counting histories, then turn off **only** interior context (pooled context 0). Both actual indexed and standalone sequential wires are independently decoded. A separate boundary field is not invented inside a joint arithmetic cell: the independently decoded canonical boundary interval/cell and attributed width are compared exactly. Reoptimized context-off allocations are not used. If a fixed arm exceeds the allowed record length, that stream is explicitly unrepresentable and excluded from that reading’s physical-gain denominator, not treated as zero gain.

#### Original boundary (local chain)

- Boundary-build origin `2027e3d38a1ec8bd418ab8f772c6a2eb6e56c091`; comparison implementation `836a4b4d8482f58772b9dea3342c17c89b1f1df4`. The prior **pinned fixture** gain was 895 indexed bits, not a fresh-stream observation.
- Matched 185/200 attempted streams; 5920/5920 component assertions on matched streams; 2960 jagged records and 666000 interior symbols **per arm**. 113/200 restricted context-on seals also equal the global indexed full winner.
- Indexed actual gain = 605,096 pooled-off − 441,306 context-on = **163,790 bits**; per stream 885.351 (median 889.000, min–max 788–990; n=185); per matched jagged record 55.334459; per interior symbol 0.245931.
- Indexed gain as fraction of pooled-off total bill: 27.0684% (denominator 605,096 bits).
- Indexed gain / pooled-off attributed interior bits: 38.5066% (denominator 425,356 bits).
- Sequential physical gain = 607,448 pooled-off − 443,520 context-on = **163,928 bits**; per stream 886.097 (median 888.000, min–max 792–992; n=185). 26.9863% of pooled-off physical bits.
- Ideal interior diagnostic only: 885.607 (median 888.983, min–max 789.3312671660792–993.9691650945215; n=185) bits per matched stream; actual gains above are serialized bit counts.
- Unrepresentable stream indices: [100, 108, 112, 138, 153, 157, 187, 195, 211, 213, 218, 226, 249, 260, 280]. No shuffle null was run; no null-adjusted excess is reported.

#### Improved boundary (persistent difference KT)

- Boundary-build origin `52172e48245274104d6986604115b4289bfd4d93`; comparison implementation `836a4b4d8482f58772b9dea3342c17c89b1f1df4`. The prior **pinned fixture** gain was 889 indexed bits, not a fresh-stream observation.
- Matched 190/200 attempted streams; 6080/6080 component assertions on matched streams; 3040 jagged records and 684000 interior symbols **per arm**. 174/200 restricted context-on seals also equal the global indexed full winner.
- Indexed actual gain = 611,405 pooled-off − 443,074 context-on = **168,331 bits**; per stream 885.953 (median 889.000, min–max 789–996; n=190); per matched jagged record 55.372039; per interior symbol 0.246098.
- Indexed gain as fraction of pooled-off total bill: 27.5318% (denominator 611,405 bits).
- Indexed gain / pooled-off attributed interior bits: 38.5241% (denominator 436,950 bits).
- Sequential physical gain = 613,768 pooled-off − 445,416 context-on = **168,352 bits**; per stream 886.063 (median 888.000, min–max 784–1000; n=190). 27.4293% of pooled-off physical bits.
- Ideal interior diagnostic only: 885.915 (median 889.204, min–max 789.3312671660792–993.9691650945215; n=190) bits per matched stream; actual gains above are serialized bit counts.
- Unrepresentable stream indices: [112, 138, 153, 157, 187, 195, 213, 218, 249, 280]. No shuffle null was run; no null-adjusted excess is reported.

#### Common representable subset (descriptive paired check)

185/200 streams have valid fixed controls for **both** boundary builds. The two build-specific denominators above may differ; do not compare their means as though the subsets were identical. On the common subset:

- Original: 163,790 actual indexed gain bits / 605,096 pooled-off indexed bits on 185 matched streams (2960 jagged records). Mean 885.351 bits/stream.
- Improved: 163,846 actual indexed gain bits / 595,064 pooled-off indexed bits on 185 matched streams (2960 jagged records). Mean 885.654 bits/stream.

### Per-stream bill and result index

`Old` is the original indexed comparator. `Full` and `Cap` are improved indexed bills before/after applying the indexed budget; `Dir/env` is the actual uncapped indexed physical envelope. `B1` is actual standalone physical bits; B1 retains 160 only as a complete log. Gains are fixed-record **indexed** on/off comparisons. The JSON receipt has every wire, seeds, retained/dropped scales, fields, mode and counting slot histories, adaptive counts, raw/attributed component charges, boundary-component digests, and the record-by-record gains; all are separated by contract.

| ID | Old full indexed | Full indexed | Cap indexed | Dir/env | Scales (cap) | Indexed perfect | B1 bits | B1 result | Old/new matched gain |
|---:|---:|---:|---:|---:|---:|:---:|---:|:---|---:|
| 100 | 2485 | 2421 | 2421 | 2680 | 160 | yes | 2432 | perfect | N/A / 923 |
| 101 | 2408 | 2358 | 2358 | 2616 | 160 | yes | 2368 | perfect | 888 / 889 |
| 102 | 2285 | 2224 | 2224 | 2480 | 160 | yes | 2240 | perfect | 892 / 894 |
| 103 | 2691 | 2629 | 2541 | 2888 | 158 | no | 2640 | overflow | 889 / 892 |
| 104 | 2175 | 2125 | 2125 | 2384 | 160 | yes | 2136 | perfect | 797 / 801 |
| 105 | 2423 | 2378 | 2378 | 2640 | 160 | yes | 2392 | perfect | 949 / 949 |
| 106 | 2202 | 2163 | 2163 | 2424 | 160 | yes | 2176 | perfect | 842 / 841 |
| 107 | 2172 | 2130 | 2130 | 2392 | 160 | yes | 2144 | perfect | 837 / 840 |
| 108 | 2482 | 2448 | 2448 | 2704 | 160 | yes | 2464 | perfect | N/A / 932 |
| 109 | 2379 | 2335 | 2335 | 2592 | 160 | yes | 2344 | perfect | 883 / 878 |
| 110 | 2513 | 2438 | 2438 | 2696 | 160 | yes | 2448 | perfect | 973 / 972 |
| 111 | 2417 | 2359 | 2359 | 2616 | 160 | yes | 2376 | perfect | 951 / 950 |
| 112 | 2372 | 2339 | 2339 | 2600 | 160 | yes | 2352 | perfect | N/A / N/A |
| 113 | 2285 | 2233 | 2233 | 2496 | 160 | yes | 2248 | perfect | 924 / 923 |
| 114 | 2279 | 2218 | 2218 | 2480 | 160 | yes | 2232 | perfect | 805 / 805 |
| 115 | 2312 | 2261 | 2261 | 2520 | 160 | yes | 2272 | perfect | 904 / 906 |
| 116 | 2397 | 2339 | 2339 | 2600 | 160 | yes | 2352 | perfect | 901 / 895 |
| 117 | 2312 | 2267 | 2267 | 2528 | 160 | yes | 2280 | perfect | 856 / 853 |
| 118 | 2502 | 2445 | 2445 | 2704 | 160 | yes | 2456 | perfect | 928 / 924 |
| 119 | 2142 | 2095 | 2095 | 2352 | 160 | yes | 2104 | perfect | 809 / 808 |
| 120 | 2373 | 2325 | 2325 | 2584 | 160 | yes | 2336 | perfect | 806 / 801 |
| 121 | 2325 | 2269 | 2269 | 2528 | 160 | yes | 2280 | perfect | 860 / 854 |
| 122 | 2182 | 2143 | 2143 | 2400 | 160 | yes | 2152 | perfect | 861 / 861 |
| 123 | 2301 | 2247 | 2247 | 2504 | 160 | yes | 2256 | perfect | 924 / 925 |
| 124 | 2441 | 2393 | 2393 | 2656 | 160 | yes | 2408 | perfect | 947 / 944 |
| 125 | 2418 | 2361 | 2361 | 2624 | 160 | yes | 2376 | perfect | 842 / 841 |
| 126 | 2331 | 2273 | 2273 | 2536 | 160 | yes | 2288 | perfect | 887 / 886 |
| 127 | 2337 | 2273 | 2273 | 2536 | 160 | yes | 2288 | perfect | 857 / 857 |
| 128 | 2277 | 2209 | 2209 | 2472 | 160 | yes | 2224 | perfect | 900 / 902 |
| 129 | 2332 | 2286 | 2286 | 2544 | 160 | yes | 2296 | perfect | 839 / 840 |
| 130 | 2278 | 2229 | 2229 | 2488 | 160 | yes | 2240 | perfect | 849 / 849 |
| 131 | 2362 | 2311 | 2311 | 2568 | 160 | yes | 2320 | perfect | 843 / 846 |
| 132 | 2421 | 2365 | 2365 | 2624 | 160 | yes | 2376 | perfect | 845 / 842 |
| 133 | 2421 | 2368 | 2368 | 2624 | 160 | yes | 2384 | perfect | 853 / 852 |
| 134 | 2372 | 2326 | 2326 | 2584 | 160 | yes | 2336 | perfect | 844 / 845 |
| 135 | 2206 | 2157 | 2157 | 2416 | 160 | yes | 2168 | perfect | 851 / 853 |
| 136 | 2487 | 2427 | 2427 | 2688 | 160 | yes | 2440 | perfect | 912 / 912 |
| 137 | 2482 | 2433 | 2433 | 2696 | 160 | yes | 2448 | perfect | 936 / 940 |
| 138 | 2557 | 2488 | 2488 | 2744 | 160 | yes | 2504 | perfect | N/A / N/A |
| 139 | 2461 | 2409 | 2409 | 2672 | 160 | yes | 2424 | perfect | 907 / 906 |
| 140 | 2684 | 2622 | 2533 | 2880 | 158 | no | 2632 | overflow | 958 / 959 |
| 141 | 2459 | 2415 | 2415 | 2672 | 160 | yes | 2424 | perfect | 884 / 887 |
| 142 | 2374 | 2324 | 2324 | 2584 | 160 | yes | 2336 | perfect | 907 / 913 |
| 143 | 2347 | 2291 | 2291 | 2552 | 160 | yes | 2312 | perfect | 895 / 897 |
| 144 | 2578 | 2520 | 2520 | 2776 | 160 | yes | 2536 | perfect | 908 / 904 |
| 145 | 2290 | 2230 | 2230 | 2488 | 160 | yes | 2240 | perfect | 894 / 896 |
| 146 | 2381 | 2343 | 2343 | 2600 | 160 | yes | 2352 | perfect | 885 / 886 |
| 147 | 2294 | 2244 | 2244 | 2504 | 160 | yes | 2256 | perfect | 794 / 796 |
| 148 | 2212 | 2158 | 2158 | 2416 | 160 | yes | 2168 | perfect | 938 / 936 |
| 149 | 2354 | 2307 | 2307 | 2568 | 160 | yes | 2320 | perfect | 911 / 911 |
| 150 | 2490 | 2424 | 2424 | 2680 | 160 | yes | 2440 | perfect | 921 / 926 |
| 151 | 2495 | 2428 | 2428 | 2688 | 160 | yes | 2440 | perfect | 977 / 971 |
| 152 | 2324 | 2271 | 2271 | 2528 | 160 | yes | 2280 | perfect | 820 / 820 |
| 153 | 2317 | 2281 | 2281 | 2544 | 160 | yes | 2296 | perfect | N/A / N/A |
| 154 | 2299 | 2248 | 2248 | 2504 | 160 | yes | 2264 | perfect | 906 / 904 |
| 155 | 2372 | 2309 | 2309 | 2568 | 160 | yes | 2320 | perfect | 874 / 871 |
| 156 | 2585 | 2529 | 2529 | 2792 | 160 | yes | 2544 | perfect | 930 / 925 |
| 157 | 2377 | 2317 | 2317 | 2576 | 160 | yes | 2344 | perfect | N/A / N/A |
| 158 | 2253 | 2192 | 2192 | 2448 | 160 | yes | 2208 | perfect | 891 / 895 |
| 159 | 2165 | 2102 | 2102 | 2360 | 160 | yes | 2112 | perfect | 842 / 846 |
| 160 | 2500 | 2445 | 2445 | 2704 | 160 | yes | 2456 | perfect | 858 / 858 |
| 161 | 2392 | 2345 | 2345 | 2608 | 160 | yes | 2360 | perfect | 928 / 928 |
| 162 | 2204 | 2169 | 2169 | 2432 | 160 | yes | 2184 | perfect | 873 / 873 |
| 163 | 2764 | 2708 | 2540 | 2968 | 157 | no | 2720 | overflow | 922 / 922 |
| 164 | 2180 | 2149 | 2149 | 2408 | 160 | yes | 2160 | perfect | 836 / 836 |
| 165 | 2260 | 2214 | 2214 | 2472 | 160 | yes | 2224 | perfect | 869 / 872 |
| 166 | 2513 | 2471 | 2471 | 2728 | 160 | yes | 2480 | perfect | 918 / 917 |
| 167 | 2376 | 2311 | 2311 | 2568 | 160 | yes | 2320 | perfect | 845 / 846 |
| 168 | 2368 | 2314 | 2314 | 2576 | 160 | yes | 2328 | perfect | 892 / 889 |
| 169 | 2249 | 2212 | 2212 | 2472 | 160 | yes | 2224 | perfect | 844 / 844 |
| 170 | 2318 | 2268 | 2268 | 2528 | 160 | yes | 2280 | perfect | 861 / 862 |
| 171 | 2409 | 2369 | 2369 | 2632 | 160 | yes | 2384 | perfect | 827 / 832 |
| 172 | 2372 | 2314 | 2314 | 2576 | 160 | yes | 2328 | perfect | 904 / 901 |
| 173 | 2435 | 2382 | 2382 | 2640 | 160 | yes | 2392 | perfect | 881 / 879 |
| 174 | 2441 | 2397 | 2397 | 2656 | 160 | yes | 2408 | perfect | 877 / 877 |
| 175 | 2262 | 2224 | 2224 | 2480 | 160 | yes | 2240 | perfect | 879 / 882 |
| 176 | 2354 | 2312 | 2312 | 2568 | 160 | yes | 2328 | perfect | 798 / 799 |
| 177 | 2414 | 2360 | 2360 | 2616 | 160 | yes | 2376 | perfect | 865 / 866 |
| 178 | 2315 | 2252 | 2252 | 2512 | 160 | yes | 2264 | perfect | 904 / 906 |
| 179 | 2524 | 2481 | 2481 | 2744 | 160 | yes | 2496 | perfect | 873 / 870 |
| 180 | 2516 | 2465 | 2465 | 2728 | 160 | yes | 2480 | perfect | 938 / 937 |
| 181 | 2363 | 2308 | 2308 | 2568 | 160 | yes | 2320 | perfect | 879 / 877 |
| 182 | 2254 | 2186 | 2186 | 2448 | 160 | yes | 2200 | perfect | 921 / 922 |
| 183 | 2434 | 2375 | 2375 | 2632 | 160 | yes | 2384 | perfect | 924 / 920 |
| 184 | 2564 | 2501 | 2501 | 2760 | 160 | yes | 2512 | perfect | 904 / 903 |
| 185 | 2282 | 2263 | 2263 | 2520 | 160 | yes | 2272 | perfect | 844 / 845 |
| 186 | 2415 | 2347 | 2347 | 2608 | 160 | yes | 2360 | perfect | 876 / 877 |
| 187 | 2386 | 2353 | 2353 | 2616 | 160 | yes | 2368 | perfect | N/A / N/A |
| 188 | 2465 | 2399 | 2399 | 2656 | 160 | yes | 2408 | perfect | 978 / 985 |
| 189 | 2265 | 2223 | 2223 | 2480 | 160 | yes | 2232 | perfect | 805 / 808 |
| 190 | 2546 | 2488 | 2488 | 2744 | 160 | yes | 2504 | perfect | 876 / 873 |
| 191 | 2418 | 2370 | 2370 | 2632 | 160 | yes | 2384 | perfect | 896 / 896 |
| 192 | 2252 | 2191 | 2191 | 2448 | 160 | yes | 2200 | perfect | 831 / 833 |
| 193 | 2170 | 2119 | 2119 | 2376 | 160 | yes | 2128 | perfect | 838 / 836 |
| 194 | 2275 | 2223 | 2223 | 2480 | 160 | yes | 2232 | perfect | 889 / 891 |
| 195 | 2526 | 2460 | 2460 | 2720 | 160 | yes | 2472 | perfect | N/A / N/A |
| 196 | 2481 | 2418 | 2418 | 2680 | 160 | yes | 2432 | perfect | 912 / 913 |
| 197 | 2623 | 2557 | 2557 | 2816 | 160 | yes | 2568 | overflow | 893 / 888 |
| 198 | 2406 | 2347 | 2347 | 2608 | 160 | yes | 2360 | perfect | 886 / 886 |
| 199 | 2425 | 2368 | 2368 | 2624 | 160 | yes | 2392 | perfect | 882 / 887 |
| 200 | 2499 | 2435 | 2435 | 2696 | 160 | yes | 2448 | perfect | 881 / 880 |
| 201 | 2281 | 2241 | 2241 | 2504 | 160 | yes | 2256 | perfect | 919 / 917 |
| 202 | 2390 | 2338 | 2338 | 2600 | 160 | yes | 2352 | perfect | 859 / 858 |
| 203 | 2299 | 2253 | 2253 | 2512 | 160 | yes | 2264 | perfect | 941 / 935 |
| 204 | 2299 | 2222 | 2222 | 2480 | 160 | yes | 2232 | perfect | 888 / 883 |
| 205 | 2377 | 2317 | 2317 | 2576 | 160 | yes | 2328 | perfect | 869 / 871 |
| 206 | 2650 | 2604 | 2522 | 2864 | 158 | no | 2616 | overflow | 901 / 901 |
| 207 | 2460 | 2406 | 2406 | 2664 | 160 | yes | 2416 | perfect | 857 / 860 |
| 208 | 2467 | 2415 | 2415 | 2672 | 160 | yes | 2424 | perfect | 869 / 869 |
| 209 | 2403 | 2345 | 2345 | 2608 | 160 | yes | 2360 | perfect | 883 / 884 |
| 210 | 2390 | 2339 | 2339 | 2600 | 160 | yes | 2352 | perfect | 850 / 853 |
| 211 | 2331 | 2282 | 2282 | 2544 | 160 | yes | 2296 | perfect | N/A / 857 |
| 212 | 2225 | 2169 | 2169 | 2432 | 160 | yes | 2184 | perfect | 879 / 880 |
| 213 | 2527 | 2473 | 2473 | 2736 | 160 | yes | 2488 | perfect | N/A / N/A |
| 214 | 2259 | 2225 | 2225 | 2488 | 160 | yes | 2240 | perfect | 907 / 906 |
| 215 | 2410 | 2357 | 2357 | 2616 | 160 | yes | 2368 | perfect | 844 / 845 |
| 216 | 2442 | 2397 | 2397 | 2656 | 160 | yes | 2408 | perfect | 930 / 932 |
| 217 | 2439 | 2394 | 2394 | 2656 | 160 | yes | 2408 | perfect | 788 / 789 |
| 218 | 2418 | 2369 | 2369 | 2632 | 160 | yes | 2384 | perfect | N/A / N/A |
| 219 | 2439 | 2382 | 2382 | 2640 | 160 | yes | 2392 | perfect | 858 / 858 |
| 220 | 2409 | 2351 | 2351 | 2608 | 160 | yes | 2360 | perfect | 836 / 836 |
| 221 | 2360 | 2318 | 2318 | 2576 | 160 | yes | 2328 | perfect | 877 / 879 |
| 222 | 2600 | 2539 | 2539 | 2800 | 160 | yes | 2552 | perfect | 850 / 855 |
| 223 | 2198 | 2137 | 2137 | 2400 | 160 | yes | 2152 | perfect | 911 / 914 |
| 224 | 2190 | 2142 | 2142 | 2400 | 160 | yes | 2152 | perfect | 890 / 889 |
| 225 | 2448 | 2398 | 2398 | 2656 | 160 | yes | 2416 | perfect | 945 / 948 |
| 226 | 2484 | 2432 | 2432 | 2688 | 160 | yes | 2448 | perfect | N/A / 901 |
| 227 | 2261 | 2213 | 2213 | 2472 | 160 | yes | 2224 | perfect | 860 / 862 |
| 228 | 2421 | 2367 | 2367 | 2624 | 160 | yes | 2376 | perfect | 957 / 959 |
| 229 | 2357 | 2275 | 2275 | 2536 | 160 | yes | 2288 | perfect | 882 / 886 |
| 230 | 2389 | 2345 | 2345 | 2608 | 160 | yes | 2360 | perfect | 902 / 904 |
| 231 | 2701 | 2647 | 2555 | 2904 | 158 | no | 2656 | overflow | 890 / 890 |
| 232 | 2387 | 2341 | 2341 | 2600 | 160 | yes | 2352 | perfect | 904 / 902 |
| 233 | 2469 | 2418 | 2418 | 2680 | 160 | yes | 2432 | perfect | 891 / 887 |
| 234 | 2356 | 2316 | 2316 | 2576 | 160 | yes | 2328 | perfect | 831 / 831 |
| 235 | 2429 | 2352 | 2352 | 2608 | 160 | yes | 2368 | perfect | 900 / 905 |
| 236 | 2305 | 2266 | 2266 | 2528 | 160 | yes | 2280 | perfect | 917 / 914 |
| 237 | 2545 | 2479 | 2479 | 2736 | 160 | yes | 2488 | perfect | 902 / 906 |
| 238 | 2325 | 2291 | 2291 | 2552 | 160 | yes | 2304 | perfect | 888 / 889 |
| 239 | 2336 | 2271 | 2271 | 2528 | 160 | yes | 2280 | perfect | 951 / 950 |
| 240 | 2301 | 2236 | 2236 | 2496 | 160 | yes | 2248 | perfect | 839 / 846 |
| 241 | 2344 | 2294 | 2294 | 2552 | 160 | yes | 2304 | perfect | 854 / 856 |
| 242 | 2295 | 2235 | 2235 | 2496 | 160 | yes | 2248 | perfect | 893 / 885 |
| 243 | 2259 | 2201 | 2201 | 2464 | 160 | yes | 2216 | perfect | 902 / 900 |
| 244 | 2355 | 2320 | 2320 | 2576 | 160 | yes | 2336 | perfect | 854 / 853 |
| 245 | 2354 | 2292 | 2292 | 2552 | 160 | yes | 2304 | perfect | 897 / 895 |
| 246 | 2475 | 2404 | 2404 | 2664 | 160 | yes | 2416 | perfect | 839 / 842 |
| 247 | 2485 | 2431 | 2431 | 2688 | 160 | yes | 2440 | perfect | 913 / 913 |
| 248 | 2231 | 2200 | 2200 | 2456 | 160 | yes | 2216 | perfect | 850 / 848 |
| 249 | 2532 | 2492 | 2492 | 2752 | 160 | yes | 2504 | perfect | N/A / N/A |
| 250 | 2454 | 2404 | 2404 | 2664 | 160 | yes | 2416 | perfect | 856 / 853 |
| 251 | 2241 | 2189 | 2189 | 2448 | 160 | yes | 2200 | perfect | 819 / 822 |
| 252 | 2283 | 2204 | 2204 | 2464 | 160 | yes | 2216 | perfect | 924 / 929 |
| 253 | 2329 | 2275 | 2275 | 2536 | 160 | yes | 2288 | perfect | 899 / 900 |
| 254 | 2467 | 2405 | 2405 | 2664 | 160 | yes | 2416 | perfect | 981 / 982 |
| 255 | 2516 | 2440 | 2440 | 2696 | 160 | yes | 2456 | perfect | 903 / 907 |
| 256 | 2298 | 2238 | 2238 | 2496 | 160 | yes | 2248 | perfect | 957 / 955 |
| 257 | 2295 | 2241 | 2241 | 2504 | 160 | yes | 2256 | perfect | 919 / 919 |
| 258 | 2344 | 2302 | 2302 | 2560 | 160 | yes | 2312 | perfect | 895 / 892 |
| 259 | 2429 | 2362 | 2362 | 2624 | 160 | yes | 2376 | perfect | 894 / 896 |
| 260 | 2322 | 2273 | 2273 | 2536 | 160 | yes | 2288 | perfect | N/A / 872 |
| 261 | 2533 | 2472 | 2472 | 2728 | 160 | yes | 2488 | perfect | 890 / 892 |
| 262 | 2375 | 2312 | 2312 | 2568 | 160 | yes | 2328 | perfect | 851 / 850 |
| 263 | 2267 | 2224 | 2224 | 2480 | 160 | yes | 2240 | perfect | 839 / 836 |
| 264 | 2205 | 2152 | 2152 | 2408 | 160 | yes | 2168 | perfect | 851 / 849 |
| 265 | 2483 | 2404 | 2404 | 2664 | 160 | yes | 2416 | perfect | 938 / 941 |
| 266 | 2303 | 2250 | 2250 | 2512 | 160 | yes | 2264 | perfect | 831 / 834 |
| 267 | 2435 | 2374 | 2374 | 2632 | 160 | yes | 2384 | perfect | 990 / 996 |
| 268 | 2353 | 2306 | 2306 | 2568 | 160 | yes | 2320 | perfect | 884 / 884 |
| 269 | 2432 | 2380 | 2380 | 2640 | 160 | yes | 2392 | perfect | 915 / 913 |
| 270 | 2596 | 2541 | 2541 | 2800 | 160 | yes | 2552 | perfect | 892 / 893 |
| 271 | 2476 | 2417 | 2417 | 2680 | 160 | yes | 2432 | perfect | 902 / 902 |
| 272 | 2557 | 2500 | 2500 | 2760 | 160 | yes | 2512 | perfect | 893 / 892 |
| 273 | 2418 | 2368 | 2368 | 2624 | 160 | yes | 2384 | perfect | 895 / 894 |
| 274 | 2649 | 2600 | 2501 | 2856 | 158 | no | 2616 | overflow | 960 / 964 |
| 275 | 2520 | 2497 | 2497 | 2760 | 160 | yes | 2512 | perfect | 864 / 863 |
| 276 | 2293 | 2228 | 2228 | 2488 | 160 | yes | 2240 | perfect | 884 / 887 |
| 277 | 2335 | 2275 | 2275 | 2536 | 160 | yes | 2288 | perfect | 905 / 905 |
| 278 | 2295 | 2235 | 2235 | 2496 | 160 | yes | 2248 | perfect | 907 / 906 |
| 279 | 2428 | 2358 | 2358 | 2616 | 160 | yes | 2368 | perfect | 909 / 908 |
| 280 | 2525 | 2477 | 2477 | 2736 | 160 | yes | 2488 | perfect | N/A / N/A |
| 281 | 2322 | 2260 | 2260 | 2520 | 160 | yes | 2272 | perfect | 924 / 924 |
| 282 | 2268 | 2214 | 2214 | 2472 | 160 | yes | 2224 | perfect | 838 / 846 |
| 283 | 2310 | 2253 | 2253 | 2512 | 160 | yes | 2264 | perfect | 891 / 891 |
| 284 | 2541 | 2476 | 2476 | 2736 | 160 | yes | 2488 | perfect | 873 / 874 |
| 285 | 2486 | 2435 | 2435 | 2696 | 160 | yes | 2448 | perfect | 916 / 915 |
| 286 | 2310 | 2266 | 2266 | 2528 | 160 | yes | 2280 | perfect | 891 / 894 |
| 287 | 2344 | 2300 | 2300 | 2560 | 160 | yes | 2312 | perfect | 937 / 938 |
| 288 | 2379 | 2324 | 2324 | 2584 | 160 | yes | 2336 | perfect | 905 / 906 |
| 289 | 2661 | 2603 | 2547 | 2864 | 159 | no | 2616 | overflow | 837 / 838 |
| 290 | 2431 | 2381 | 2381 | 2640 | 160 | yes | 2392 | perfect | 907 / 909 |
| 291 | 2166 | 2117 | 2117 | 2376 | 160 | yes | 2128 | perfect | 869 / 870 |
| 292 | 2322 | 2255 | 2255 | 2512 | 160 | yes | 2264 | perfect | 890 / 893 |
| 293 | 2326 | 2274 | 2274 | 2536 | 160 | yes | 2288 | perfect | 851 / 853 |
| 294 | 2431 | 2373 | 2373 | 2632 | 160 | yes | 2384 | perfect | 873 / 874 |
| 295 | 2456 | 2401 | 2401 | 2664 | 160 | yes | 2416 | perfect | 911 / 910 |
| 296 | 2395 | 2352 | 2352 | 2608 | 160 | yes | 2368 | perfect | 886 / 887 |
| 297 | 2666 | 2611 | 2511 | 2872 | 158 | no | 2624 | overflow | 906 / 907 |
| 298 | 2537 | 2482 | 2482 | 2744 | 160 | yes | 2496 | perfect | 823 / 825 |
| 299 | 2358 | 2313 | 2313 | 2576 | 160 | yes | 2328 | perfect | 915 / 908 |

## Independent validation and regression checks

Focused Round-11 and new measurement regression suite (not a claim of a full-repository test run), exit 0:
```text
.....................................                                    [100%]
37 passed in 28.71s
```

Independent final receipt readback, exit 0:
```text
{
  "gate_sources": 100,
  "primary_sources": 200,
  "primary_verdict": "pass",
  "replication_sources": 0,
  "replication_verdict": null,
  "scope": "independent sealed-byte/scale/history/component and aggregate readback; allocator optimality not re-solved",
  "verified": true
}
```

## Reproduction and deliverables

- Machine-readable `fractal_fresh_stream_n200_receipt.json`, SHA-256 `cd2e17a97c2e20907d3b09836e588791d8b129981dfa291ce8dd7306cc394140`. It embeds the complete frozen-gate receipt, per-stream independent byte evidence, negative fixture and aggregate tables; distinguish `indexed` (improved), `original_indexed` (paired), `standalone_sequential`, and `fixed_components`.
- Drive receipt copy: `fractal_fresh_stream_n200_receipt.json.gz`, gzip SHA-256 `8a8a33343dfe63d3cb6cf6ec1f12c762bf798748884b7c4eda118048cc06acb2`. Losslessly decompress with `gzip -dc`; its JSON SHA-256 is the same as the canonical receipt above.
- `training/fractal/round11_fresh_gate.py`: exact rerun instructions using historical runner checkout. `training/fractal/fresh_stream_verification.py`: gate-checked paired run, atomic checkpoints and one conditional replication. `training/fractal/fresh_stream_verify_receipt.py`: independent readback of measurement bytes and aggregates. `training/fractal/fresh_stream_report.py`: render this report from receipt.

Run from verified branch root (Python 3, g++, GMP development library):
```sh
python -m training.fractal.fresh_stream_verification --workers 4 --checkpoint-dir /tmp/fractal-fresh --receipt /tmp/receipt.json
python -m training.fractal.fresh_stream_verify_receipt --receipt /tmp/receipt.json --workers 4
```

## Disclaimer

- **Assumptions:** The published frozen generator and deterministic disjoint seed continuation represent the requested fresh-stream population. The 2,560-bit indexed verdict excludes the physically present directory/padding as originally defined. B1 is evaluated only within its declared complete-record alphabet. The historical gate and same-source original comparator use the old candidate switch.
- **Alternatives rejected:** Reusing the historical receipt as a rerun; treating the indexed physical directory envelope as B1; reoptimizing context-off and calling it boundary-matched; imputing a partial score for B1 overflow; using a purported shuffle null without running shuffles through the wire pipeline. All would conflate distinct measurements or make unjustified claims.
- **What could be wrong:** A shared error in generator/evaluator or exact acceleration, a limited synthetic source population, or a systematic mismatch between complete B1 and the unrestricted indexed menu. Exact historical bytes, pinned checks, independent rational component decode and the negative control reduce but do not eliminate these risks. Gains are conditional on the selected full-record history, not evidence of a shuffle-adjusted causal effect or generalization outside the generating distribution.
- **Evidence that would change the approach:** A historical rerun discrepancy, a different independently registered seed manifest, failed independent re-decoding/charge reconciliation, component-equality false negative, an alternate authorized B1 alphabet, or a measured shuffle experiment using the full wire pipeline. Such evidence would be disclosed and would reopen the appropriate verification rather than retroactively alter these runs.
