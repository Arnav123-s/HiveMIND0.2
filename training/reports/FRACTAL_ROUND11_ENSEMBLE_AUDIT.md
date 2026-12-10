# Round 11 — fresh-stream ensemble transfer audit

**PASS — reaches the predeclared ensemble transfer bar.** The frozen round-11 combined arm retains a mean of **159.75/160** nominal scales at the 2,560-bit indexed budget across **100** fresh streams. The median is **160/160**; **88/100 (88.0%)** reach full retention.

The decision lines were set in advance: mean ≥158 passes, mean <154 kills transfer, and 154 ≤ mean <158 is intermediate. No thresholds or seeds were selected after viewing results.

## Aggregate distribution

All costs below are bits. Population SD describes these 100 streams; sample SD uses the n−1 denominator.

| Quantity | Mean | Median | Min | Max | Population SD | Sample SD |
|---|---:|---:|---:|---:|---:|---:|
| Nominal scales at budget | 159.75 | 160.0 | 156 | 160 | 0.77 | 0.77 |
| Full retention, indexed | 2,412.37 | 2,410.0 | 2,125 | 2,724 | 123.23 | 123.85 |
| Full retention, standalone | 2,671.68 | 2,672.0 | 2,384 | 2,984 | 123.36 | 123.98 |
| Budget winner, indexed | 2,401.41 | 2,410.0 | 2,125 | 2,555 | 106.12 | 106.66 |
| Budget winner, standalone | 2,660.96 | 2,672.0 | 2,384 | 2,816 | 106.70 | 107.23 |

| Scales retained at budget | Streams | Share |
|---:|---:|---:|
| 156 | 2 | 2.0% |
| 157 | 1 | 1.0% |
| 158 | 5 | 5.0% |
| 159 | 4 | 4.0% |
| 160 | 88 | 88.0% |

## Where scales drop

25 of 16,000 nominal pattern-scales are not retained, across 12 streams. Scale indices are coarse to fine (0 = 16×16 whole-grid count, 1 = 8×8, 2 = 4×4, 3 = 2×2, 4 = 1×1 cells). The metric is the original **nominal** score: extra complete scales implied by saturation of fallback counts do not add to it. Actual incomplete scales are separately recorded in the JSON.

| Family | Scale 0 | Scale 1 | Scale 2 | Scale 3 | Scale 4 | Total lost | Patterns with any loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| parity | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| jagged | 0 | 0 | 1 | 10 | 14 | 25 | 14 |

Loss counts summed by within-family arrival index (zero-based, indices 0–15):

- parity: `0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0`
- jagged: `2 0 2 4 1 0 0 1 3 2 0 3 4 3 0 0`

## Allocator choices

Persistent counting = `StreamKT24`; fitted-table = `Frozen3`, `Frozen24`, `CodedFrozen3`, `CodedFrozen24`. Local adaptive counting (`KT3`, `CodedKT3`) is shown separately, so it is not confused with the new persistent coder. Each arm has 3,200 selected records (1,600 per family).

| Record group | Budget records | % all records | Budget streams using ≥1 | Full records | % all records | Full streams using ≥1 |
|---|---:|---:|---:|---:|---:|---:|
| Persistent counting | 1,460 | 45.62% | 100 | 1,474 | 46.06% | 100 |
| Fitted table | 87 | 2.72% | 15 | 85 | 2.66% | 14 |
| Local adaptive counting | 38 | 1.19% | 31 | 40 | 1.25% | 32 |
| Other | 1,615 | 50.47% | 100 | 1,601 | 50.03% | 100 |

Among the 1,600 jagged slots, persistent counting is selected in 91.25% of budget winners and 92.12% of full-retention winners; fitted-table records account for 5.44% and 5.31%, respectively.

| Wire mode | Budget parity | Budget jagged | Full parity | Full jagged |
|---|---:|---:|---:|---:|
| `CodedFrozen3` | 0 | 62 | 0 | 61 |
| `CodedKT3` | 0 | 31 | 0 | 32 |
| `Frozen3` | 0 | 25 | 0 | 24 |
| `KT3` | 0 | 7 | 0 | 8 |
| `StreamKT24` | 0 | 1460 | 0 | 1474 |
| `fallback1` | 0 | 1 | 0 | 0 |
| `fallback2` | 0 | 9 | 0 | 0 |
| `fallback3` | 0 | 4 | 0 | 0 |
| `hybrid` | 0 | 1 | 0 | 1 |
| `plaquette` | 1600 | 0 | 1600 | 0 |

## Every stream

Both standalone costs use the actual serialized byte envelope: indexed bits (records + referenced tables) + 256-bit directory + 0–7 zero padding bits. The full-retention standalone cost refers to the *minimum indexed full-retention* winner, not the possibly lossy budget winner. We report both to remove ambiguity. `P/F/L/O` counts persistent/fitted/local/other record selections. Drops are `slot:family[within-family index]→lost scales`; all indices zero-based. `J` = jagged, `P` = parity. A dash means no loss.

| Stream | Standard seed | Walk seed | Retained /160 | Budget indexed | Full indexed | Full standalone | Budget standalone | Budget P/F/L/O | Full P/F/L/O | Nominal drops |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 00 | 3100000000 | 3100000001 | 160 | 2345 | 2345 | 2608 | 2608 | 16/0/0/16 | 16/0/0/16 | — |
| 01 | 3100000002 | 3100000003 | 160 | 2471 | 2471 | 2728 | 2728 | 15/0/1/16 | 15/0/1/16 | — |
| 02 | 3100000004 | 3100000005 | 160 | 2342 | 2342 | 2600 | 2600 | 16/0/0/16 | 16/0/0/16 | — |
| 03 | 3100000006 | 3100000007 | 160 | 2319 | 2319 | 2576 | 2576 | 14/0/1/17 | 14/0/1/17 | — |
| 04 | 3100000008 | 3100000009 | 160 | 2184 | 2184 | 2440 | 2440 | 15/0/1/16 | 15/0/1/16 | — |
| 05 | 3100000010 | 3100000011 | 160 | 2402 | 2402 | 2664 | 2664 | 16/0/0/16 | 16/0/0/16 | — |
| 06 | 3100000012 | 3100000013 | 160 | 2410 | 2410 | 2672 | 2672 | 16/0/0/16 | 16/0/0/16 | — |
| 07 | 3100000014 | 3100000015 | 159 | 2555 | 2600 | 2856 | 2816 | 15/0/0/17 | 15/0/1/16 | 20:J[11]→4 |
| 08 | 3100000016 | 3100000017 | 160 | 2510 | 2510 | 2768 | 2768 | 14/0/2/16 | 14/0/2/16 | — |
| 09 | 3100000018 | 3100000019 | 160 | 2387 | 2387 | 2648 | 2648 | 15/0/1/16 | 15/0/1/16 | — |
| 10 | 3100000020 | 3100000021 | 158 | 2495 | 2568 | 2824 | 2752 | 14/0/1/17 | 15/0/1/16 | 26:J[12]→3,4 |
| 11 | 3100000022 | 3100000023 | 160 | 2386 | 2386 | 2648 | 2648 | 15/0/1/16 | 15/0/1/16 | — |
| 12 | 3100000024 | 3100000025 | 160 | 2393 | 2393 | 2656 | 2656 | 8/7/1/16 | 8/7/1/16 | — |
| 13 | 3100000026 | 3100000027 | 160 | 2258 | 2258 | 2520 | 2520 | 16/0/0/16 | 16/0/0/16 | — |
| 14 | 3100000028 | 3100000029 | 160 | 2482 | 2482 | 2744 | 2744 | 16/0/0/16 | 16/0/0/16 | — |
| 15 | 3100000030 | 3100000031 | 160 | 2358 | 2358 | 2616 | 2616 | 16/0/0/16 | 16/0/0/16 | — |
| 16 | 3100000032 | 3100000033 | 160 | 2287 | 2287 | 2544 | 2544 | 16/0/0/16 | 16/0/0/16 | — |
| 17 | 3100000034 | 3100000035 | 160 | 2418 | 2418 | 2680 | 2680 | 16/0/0/16 | 16/0/0/16 | — |
| 18 | 3100000036 | 3100000037 | 160 | 2514 | 2514 | 2776 | 2776 | 16/0/0/16 | 16/0/0/16 | — |
| 19 | 3100000038 | 3100000039 | 160 | 2451 | 2451 | 2712 | 2712 | 12/4/0/16 | 12/4/0/16 | — |
| 20 | 3100000040 | 3100000041 | 160 | 2434 | 2434 | 2696 | 2696 | 16/0/0/16 | 16/0/0/16 | — |
| 21 | 3100000042 | 3100000043 | 160 | 2448 | 2448 | 2704 | 2704 | 16/0/0/16 | 16/0/0/16 | — |
| 22 | 3100000044 | 3100000045 | 160 | 2484 | 2484 | 2744 | 2744 | 15/0/1/16 | 15/0/1/16 | — |
| 23 | 3100000046 | 3100000047 | 160 | 2220 | 2220 | 2480 | 2480 | 16/0/0/16 | 16/0/0/16 | — |
| 24 | 3100000048 | 3100000049 | 158 | 2514 | 2606 | 2864 | 2776 | 14/0/1/17 | 16/0/0/16 | 22:J[8]→3,4 |
| 25 | 3100000050 | 3100000051 | 160 | 2372 | 2372 | 2632 | 2632 | 16/0/0/16 | 16/0/0/16 | — |
| 26 | 3100000052 | 3100000053 | 160 | 2368 | 2368 | 2624 | 2624 | 15/0/1/16 | 15/0/1/16 | — |
| 27 | 3100000054 | 3100000055 | 160 | 2272 | 2272 | 2528 | 2528 | 10/6/0/16 | 10/6/0/16 | — |
| 28 | 3100000056 | 3100000057 | 160 | 2449 | 2449 | 2712 | 2712 | 16/0/0/16 | 16/0/0/16 | — |
| 29 | 3100000058 | 3100000059 | 160 | 2378 | 2378 | 2640 | 2640 | 15/0/1/16 | 15/0/1/16 | — |
| 30 | 3100000060 | 3100000061 | 158 | 2511 | 2600 | 2856 | 2768 | 15/0/0/17 | 16/0/0/16 | 12:J[3]→3,4 |
| 31 | 3100000062 | 3100000063 | 160 | 2284 | 2284 | 2544 | 2544 | 16/0/0/16 | 16/0/0/16 | — |
| 32 | 3100000064 | 3100000065 | 160 | 2308 | 2308 | 2568 | 2568 | 14/0/2/16 | 14/0/2/16 | — |
| 33 | 3100000066 | 3100000067 | 160 | 2397 | 2397 | 2656 | 2656 | 10/6/0/16 | 10/6/0/16 | — |
| 34 | 3100000068 | 3100000069 | 160 | 2510 | 2510 | 2768 | 2768 | 16/0/0/16 | 16/0/0/16 | — |
| 35 | 3100000070 | 3100000071 | 160 | 2324 | 2324 | 2584 | 2584 | 16/0/0/16 | 16/0/0/16 | — |
| 36 | 3100000072 | 3100000073 | 160 | 2174 | 2174 | 2432 | 2432 | 15/0/1/16 | 15/0/1/16 | — |
| 37 | 3100000074 | 3100000075 | 160 | 2363 | 2363 | 2624 | 2624 | 6/10/0/16 | 6/10/0/16 | — |
| 38 | 3100000076 | 3100000077 | 160 | 2495 | 2495 | 2752 | 2752 | 16/0/0/16 | 16/0/0/16 | — |
| 39 | 3100000078 | 3100000079 | 160 | 2234 | 2234 | 2496 | 2496 | 10/6/0/16 | 10/6/0/16 | — |
| 40 | 3100000080 | 3100000081 | 160 | 2554 | 2554 | 2816 | 2816 | 15/0/1/16 | 15/0/1/16 | — |
| 41 | 3100000082 | 3100000083 | 156 | 2531 | 2719 | 2976 | 2792 | 14/0/0/18 | 16/0/0/16 | 19:J[9]→3,4; 23:J[12]→3,4 |
| 42 | 3100000084 | 3100000085 | 160 | 2457 | 2457 | 2720 | 2720 | 16/0/0/16 | 16/0/0/16 | — |
| 43 | 3100000086 | 3100000087 | 160 | 2387 | 2387 | 2648 | 2648 | 16/0/0/16 | 16/0/0/16 | — |
| 44 | 3100000088 | 3100000089 | 160 | 2435 | 2435 | 2696 | 2696 | 14/0/2/16 | 14/0/2/16 | — |
| 45 | 3100000090 | 3100000091 | 160 | 2311 | 2311 | 2568 | 2568 | 16/0/0/16 | 16/0/0/16 | — |
| 46 | 3100000092 | 3100000093 | 159 | 2548 | 2568 | 2824 | 2808 | 7/7/1/17 | 7/8/1/16 | 20:J[8]→4 |
| 47 | 3100000094 | 3100000095 | 160 | 2410 | 2410 | 2672 | 2672 | 16/0/0/16 | 16/0/0/16 | — |
| 48 | 3100000096 | 3100000097 | 160 | 2538 | 2538 | 2800 | 2800 | 16/0/0/16 | 16/0/0/16 | — |
| 49 | 3100000098 | 3100000099 | 160 | 2399 | 2399 | 2656 | 2656 | 16/0/0/16 | 16/0/0/16 | — |
| 50 | 3100000100 | 3100000101 | 156 | 2553 | 2724 | 2984 | 2816 | 14/0/0/18 | 16/0/0/16 | 7:J[3]→3,4; 27:J[11]→3,4 |
| 51 | 3100000102 | 3100000103 | 160 | 2346 | 2346 | 2608 | 2608 | 15/0/1/16 | 15/0/1/16 | — |
| 52 | 3100000104 | 3100000105 | 160 | 2125 | 2125 | 2384 | 2384 | 15/0/1/16 | 15/0/1/16 | — |
| 53 | 3100000106 | 3100000107 | 160 | 2336 | 2336 | 2592 | 2592 | 16/0/0/16 | 16/0/0/16 | — |
| 54 | 3100000108 | 3100000109 | 160 | 2280 | 2280 | 2536 | 2536 | 16/0/0/16 | 16/0/0/16 | — |
| 55 | 3100000110 | 3100000111 | 160 | 2533 | 2533 | 2792 | 2792 | 15/0/1/16 | 15/0/1/16 | — |
| 56 | 3100000112 | 3100000113 | 160 | 2537 | 2537 | 2800 | 2800 | 16/0/0/16 | 16/0/0/16 | — |
| 57 | 3100000114 | 3100000115 | 160 | 2526 | 2526 | 2784 | 2784 | 16/0/0/16 | 16/0/0/16 | — |
| 58 | 3100000116 | 3100000117 | 160 | 2471 | 2471 | 2728 | 2728 | 16/0/0/16 | 16/0/0/16 | — |
| 59 | 3100000118 | 3100000119 | 158 | 2499 | 2590 | 2848 | 2760 | 15/0/0/17 | 16/0/0/16 | 1:J[0]→3,4 |
| 60 | 3100000120 | 3100000121 | 160 | 2343 | 2343 | 2600 | 2600 | 16/0/0/16 | 16/0/0/16 | — |
| 61 | 3100000122 | 3100000123 | 160 | 2453 | 2453 | 2712 | 2712 | 16/0/0/16 | 16/0/0/16 | — |
| 62 | 3100000124 | 3100000125 | 159 | 2528 | 2571 | 2832 | 2784 | 11/4/0/17 | 11/5/0/16 | 15:J[7]→4 |
| 63 | 3100000126 | 3100000127 | 160 | 2375 | 2375 | 2632 | 2632 | 12/4/0/16 | 12/4/0/16 | — |
| 64 | 3100000128 | 3100000129 | 160 | 2537 | 2537 | 2800 | 2800 | 16/0/0/16 | 16/0/0/16 | — |
| 65 | 3100000130 | 3100000131 | 160 | 2406 | 2406 | 2664 | 2664 | 12/4/0/16 | 12/4/0/16 | — |
| 66 | 3100000132 | 3100000133 | 160 | 2322 | 2322 | 2584 | 2584 | 11/5/0/16 | 11/5/0/16 | — |
| 67 | 3100000134 | 3100000135 | 160 | 2144 | 2144 | 2400 | 2400 | 15/0/1/16 | 15/0/1/16 | — |
| 68 | 3100000136 | 3100000137 | 160 | 2236 | 2236 | 2496 | 2496 | 16/0/0/16 | 16/0/0/16 | — |
| 69 | 3100000138 | 3100000139 | 159 | 2546 | 2568 | 2824 | 2808 | 15/0/0/17 | 15/0/1/16 | 10:J[4]→4 |
| 70 | 3100000140 | 3100000141 | 160 | 2429 | 2429 | 2688 | 2688 | 16/0/0/16 | 16/0/0/16 | — |
| 71 | 3100000142 | 3100000143 | 160 | 2400 | 2400 | 2656 | 2656 | 16/0/0/16 | 16/0/0/16 | — |
| 72 | 3100000144 | 3100000145 | 160 | 2420 | 2420 | 2680 | 2680 | 14/0/2/16 | 14/0/2/16 | — |
| 73 | 3100000146 | 3100000147 | 160 | 2360 | 2360 | 2616 | 2616 | 16/0/0/16 | 16/0/0/16 | — |
| 74 | 3100000148 | 3100000149 | 158 | 2509 | 2625 | 2888 | 2768 | 10/4/1/17 | 14/0/2/16 | 5:J[2]→3,4 |
| 75 | 3100000150 | 3100000151 | 160 | 2337 | 2337 | 2600 | 2600 | 16/0/0/16 | 16/0/0/16 | — |
| 76 | 3100000152 | 3100000153 | 160 | 2286 | 2286 | 2544 | 2544 | 13/0/3/16 | 13/0/3/16 | — |
| 77 | 3100000154 | 3100000155 | 160 | 2492 | 2492 | 2752 | 2752 | 16/0/0/16 | 16/0/0/16 | — |
| 78 | 3100000156 | 3100000157 | 160 | 2511 | 2511 | 2768 | 2768 | 14/0/2/16 | 14/0/2/16 | — |
| 79 | 3100000158 | 3100000159 | 160 | 2518 | 2518 | 2776 | 2776 | 15/0/1/16 | 15/0/1/16 | — |
| 80 | 3100000160 | 3100000161 | 160 | 2283 | 2283 | 2544 | 2544 | 16/0/0/16 | 16/0/0/16 | — |
| 81 | 3100000162 | 3100000163 | 160 | 2339 | 2339 | 2600 | 2600 | 16/0/0/16 | 16/0/0/16 | — |
| 82 | 3100000164 | 3100000165 | 160 | 2272 | 2272 | 2528 | 2528 | 9/7/0/16 | 9/7/0/16 | — |
| 83 | 3100000166 | 3100000167 | 160 | 2213 | 2213 | 2472 | 2472 | 16/0/0/16 | 16/0/0/16 | — |
| 84 | 3100000168 | 3100000169 | 157 | 2525 | 2671 | 2928 | 2784 | 14/0/1/17 | 15/0/1/16 | 29:J[13]→2,3,4 |
| 85 | 3100000170 | 3100000171 | 160 | 2473 | 2473 | 2736 | 2736 | 16/0/0/16 | 16/0/0/16 | — |
| 86 | 3100000172 | 3100000173 | 160 | 2411 | 2411 | 2672 | 2672 | 16/0/0/16 | 16/0/0/16 | — |
| 87 | 3100000174 | 3100000175 | 160 | 2449 | 2449 | 2712 | 2712 | 16/0/0/16 | 16/0/0/16 | — |
| 88 | 3100000176 | 3100000177 | 160 | 2555 | 2555 | 2816 | 2816 | 15/0/1/16 | 15/0/1/16 | — |
| 89 | 3100000178 | 3100000179 | 160 | 2475 | 2475 | 2736 | 2736 | 9/7/0/16 | 9/7/0/16 | — |
| 90 | 3100000180 | 3100000181 | 160 | 2278 | 2278 | 2536 | 2536 | 16/0/0/16 | 16/0/0/16 | — |
| 91 | 3100000182 | 3100000183 | 160 | 2426 | 2426 | 2688 | 2688 | 16/0/0/16 | 16/0/0/16 | — |
| 92 | 3100000184 | 3100000185 | 160 | 2325 | 2325 | 2584 | 2584 | 15/0/1/16 | 15/0/1/16 | — |
| 93 | 3100000186 | 3100000187 | 160 | 2528 | 2528 | 2784 | 2784 | 16/0/0/16 | 16/0/0/16 | — |
| 94 | 3100000188 | 3100000189 | 160 | 2246 | 2246 | 2504 | 2504 | 15/0/1/16 | 15/0/1/16 | — |
| 95 | 3100000190 | 3100000191 | 160 | 2269 | 2269 | 2528 | 2528 | 16/0/0/16 | 16/0/0/16 | — |
| 96 | 3100000192 | 3100000193 | 160 | 2263 | 2263 | 2520 | 2520 | 15/0/1/16 | 15/0/1/16 | — |
| 97 | 3100000194 | 3100000195 | 160 | 2436 | 2436 | 2696 | 2696 | 16/0/0/16 | 16/0/0/16 | — |
| 98 | 3100000196 | 3100000197 | 160 | 2464 | 2464 | 2720 | 2720 | 10/6/0/16 | 10/6/0/16 | — |
| 99 | 3100000198 | 3100000199 | 160 | 2477 | 2477 | 2736 | 2736 | 16/0/0/16 | 16/0/0/16 | — |

## Frozen implementation and seed provenance

Base: `codex/fractal-round11-boundary-counting` at `2027e3d38a1ec8bd418ab8f772c6a2eb6e56c091`. Audit branch: `codex/fractal-round11-ensemble-audit`. Existing generator, plaquette/hybrid/fallback/raw candidates, KT3, Frozen3/Frozen24, boundary-chain variants, persistent StreamKT24 coder, tables/fees, exact solver, stream order, objective/tie-breaks, serialization and nominal score are unchanged. Measurement-only code calls the existing functions. The audit duplicates `round11.menus`' input-dependent construction because that function asserts prices/fits against the pinned S1 report; it omits only those S1 assertions and keeps all nine original table-population combinations. The numerical table entries are computed for each stream by the original data-dependent coding procedure (all, round-9 survivors, nonzero-D population), with the original quantizer and transmitted fees. This is not retuning the design or replacing the allocator with a frozen fixture table.

The original 156 score-search floor was a proven feasible floor on the pinned fixture, not a codec setting. The audit first runs the exact same solver with floor 156. If no scenario has a feasible budget result, it searches down to the score of a feasible legacy round-9 allocation using the **same** solver and menu, so <156 results cannot be censored. The same solver returns the full-retention minimum separately even when over budget.

Streams requiring an expanded search: none. Exact bound(s) for every stream and its high-score cost frontier are in the JSON.

Stream `i = 0…99` uses standard seed `3100000000 + 2*i` and walk seed `3100000001 + 2*i` (all 200 seeds listed above). `round2_sieve.generate_stream` makes the same shuffled 16 parity/16 clumped slots with its unchanged PRNG draw sequence; each clumped slot is replaced in arrival order with `round7_part_b.walk_blob` at roughness 5 (radius 0) from `walk_paths` (256 clipped cardinal steps, 16 paths). Same 16×16 grid geometry and five nominal scales. We checked that the adaptation with the original seeds 20261212/20261215 reproduces the original S1 SHA-256 exactly. No stream was filtered or resampled.

Prior-seed check covered the 14 fetched `origin/codex/fractal-*` refs: claims-verify (`9d836e1`), discovery-test (`2419393`), round2 (`0655e67`), round3 (`3dcd81e`), round4 (`02b5818`), round5 (`df99559`), round6 (`ddfee5e`), round7 (`85bb7ce`), round8 (`fb15fd6`), round9 (`51e8658`), round10 (`a1df97f`), round10-artifact-audit (`a23598e`), round10-context-attribution (`bf21dc9`), round11-boundary-counting (`2027e3d`). We inspected generator-seed/Random call sites and relevant reachable fractal-history diffs, including round2 depth 20261220…20261229, round4 `202612090400 + 10000*L + t` (L=16/32/64, t=0…19), claims verifier `20261210 + side`, and all 200 regenerated 64-bit discovery trial seeds drawn from `Random(20261210)` and `Random(20261211)`. Across 12 unique prior JSON artifacts, 288 numeric values under seed-related keys were checked. No intersection with the declared 200-seed range was found in the available record.

All 100 source hashes are distinct and different from pinned S1. Canonical SHA-256 of the ordered list of fresh source digests: `a1bcf160efa2441456cde9cc8f3f688cd5d0b28441b2eba38caf9c8bd9b97612`.

## Reproducibility and validation

Machine-readable measurements: [fractal_round11_ensemble_audit.json](fractal_round11_ensemble_audit.json). Includes seeds, ordered source digests, full/budget winning scenarios, costs including table/directory/pad, mode counts and per-slot modes, exact drop locations including actual completeness, serialized wire hex and SHA-256, and search frontiers. The original `_verify` serializes selected records, decodes from bytes, checks grids and all known block counts against source, checks the decoded nominal score and charged bits, verifies canonical re-encoding and persistent-state replay. No reconstruction errors were accepted.

From the repository root, using Python 3.13.5 (the original venv in the audit environment):

```sh
python -m training.fractal.round11 --measurement /tmp/r11-original.json
cmp /tmp/r11-original.json training/reports/fractal_round11.json
python -m training.fractal.round11_ensemble_audit --pinned-check --workers 1 --output-dir /tmp/r11-control
python -m training.fractal.round11_ensemble_audit --workers 4 --output-dir /tmp/r11-audit
python -m training.fractal.round11_ensemble_report --input-dir /tmp/r11-audit --report-dir training/reports
python -m training.fractal.round11_ensemble_verify
python -m pytest -q tests/test_fractal_round11*.py
python -m pytest -q tests/test_fractal*.py
python -m pytest -q tests
```

The original control replay reproduced the committed entire round-11 measurement byte-for-byte (`cmp` exit 0; file SHA-256 `6860f45ee19213a48155702d8e320faf5ce17f23c5f8372c0d888e4f2510d29a`), including 160/160 at 2,528 indexed bits and 2,784 standalone bits. The separate audit wrapper’s pinned check also exited 0: all nine full menu scenarios (including every candidate record and table entry) matched the original, and both complete verified winning-allocation dictionaries matched the committed original JSON. Its stdout was `-1: 160/160, full 2528 indexed bits, 2784 standalone bits, search bounds [156]`.

Additional validation: the separate verifier regenerates each source stream from its seeds without importing the audit runner or report generator, decodes and re-encodes both stored byte envelopes, checks ledger fields and source counts, re-derives referenced table values under the original scenario, verifies the loss/selection details, and independently recomputes every aggregate statistic and verdict. It checks frontier consistency, not an independent rerun of the exponential solver.

The ensemble measurement process completed with exit 0 (100 per-stream files); canonical measurement SHA-256 `a68e7b29d027c0601ac11dbf7a003de261ce7e38d0bb275685da5ccc1313bacb`. The separate report verifier completed with exit 0:

```text
PASS: 100 distinct independently regenerated sources, 200 byte envelopes decoded, evaluated, and reframed; frontier consistency and aggregate metrics verified (verdict pass, mean 159.75/160).
```

Test results on the frozen baseline (tests were not edited):

```text
python -m pytest -q tests/test_fractal_round11*.py
15 passed in 0.61s
EXIT_CODE: 0

python -m pytest -q tests/test_fractal*.py
238 passed, 166 subtests passed in 190.70s (0:03:10)
EXIT_CODE: 0

python -m pytest -q tests
4 errors in 7.18s (collection)
EXIT_CODE: 2
```

The full project suite remains blocked at collection, as in the pinned round-11 report: `tests/test_gate_split.py`, `tests/test_hours.py`, and `tests/test_slice_deadline.py` require the absent `.github/workflows/grow.yml`; `tests/test_talk_saved.py` requires the absent `training/reports/retained-skills/work-order-cases.json`. No unrelated files were fabricated or restored, and this is not a full-suite pass.

## Disclaimer

- This result rests on the precise frozen finite round-11 menu and synthetic S1 distribution with the declared seed schedule, not all data distributions or all compression methods. Source-aware candidate gating and the original per-stream fitted table procedure remain part of the experiment; this is not transfer of a learned, fixed fitted probability table.
- The nominal five-scale retention criterion is exact for its original contract; incidental additional complete fallback scales do not improve the score. The indexed contract excludes the slot directory and byte padding (reported in the physical costs), assumes geometry/version and slot count are known, and does not charge working memory, random-access KT checkpoints, extra outer transport headers, or error correction. Standalone physical costs are the original framing, not a wholly self-describing file format or a physical 2,560-bit budget claim.
- Exact selection means exact within the offered candidates and table scenarios, not a universal optimum. Counting histories are exponentially enumerated across the 16 eligible jagged patterns. A new family, different ordering, larger geometry, or different roughness may change results. Seed freshness is established against the accessible checked-in history, not undocumented or private runs.
- Silent errors could survive if shared encoder/decoder or source and verifier logic have a common bug, the menu wrapper missed an original rule that only affects fresh inputs, the allocator has an unnoticed state/dominance/tie-break bug, or PRNG/library differences alter generator draws. The pinned byte replay, menu regression, fresh serialized-byte validation and aggregate checks reduce, but cannot eliminate, those risks. No broader compression guarantee or production-storage claim follows.
