# Switch organization results

Completed 5 results (25 expected for canonical grid). Partial/noncanonical grid; no kill verdicts.

NR = not reached (or undefined for other metrics). Costs count switches added in the current phase at first 90% crossing.

| Arm | Seed | A | B | C | C-disjoint | C-compositional | A acc after A/B/C | Final gaps A/B/C (pp) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| pyramid | 11 | NR | NR | NR | NR | NR | 0.650/0.600/0.525 | 30.000/43.000/40.000 |
| columns | 11 | NR | NR | NR | NR | NR | 0.500/0.350/0.250 | 49.000/33.500/39.500 |
| stack | 11 | NR | NR | NR | NR | NR | 0.800/0.725/0.625 | 9.000/15.000/20.500 |
| random | 11 | NR | NR | NR | NR | NR | 0.625/0.675/0.600 | 33.500/43.500/44.000 |
| pyramid_reverse | 11 | NR | NR | NR | NR | NR | 0.750/0.725/0.600 | 23.000/43.000/46.000 |

## Aggregate seed spread

Means ± sample SD across completed seeds. NR costs are never imputed; hit counts are shown.

| Arm | Target | Hits | Switch cost mean ± SD (all seeds must reach) |
|---|---|---:|---|
| pyramid | A | 0/1 | NR |
| pyramid | B | 0/1 | NR |
| pyramid | C | 0/1 | NR |
| pyramid | C-disjoint | 0/1 | NR |
| pyramid | C-compositional | 0/1 | NR |
| columns | A | 0/1 | NR |
| columns | B | 0/1 | NR |
| columns | C | 0/1 | NR |
| columns | C-disjoint | 0/1 | NR |
| columns | C-compositional | 0/1 | NR |
| stack | A | 0/1 | NR |
| stack | B | 0/1 | NR |
| stack | C | 0/1 | NR |
| stack | C-disjoint | 0/1 | NR |
| stack | C-compositional | 0/1 | NR |
| random | A | 0/1 | NR |
| random | B | 0/1 | NR |
| random | C | 0/1 | NR |
| random | C-disjoint | 0/1 | NR |
| random | C-compositional | 0/1 | NR |
| pyramid_reverse | A | 0/1 | NR |
| pyramid_reverse | B | 0/1 | NR |
| pyramid_reverse | C | 0/1 | NR |
| pyramid_reverse | C-disjoint | 0/1 | NR |
| pyramid_reverse | C-compositional | 0/1 | NR |

## B/C end metrics

| Arm | Seed | Phase | Held-out | A retained-correct | Guard reject | Pair crosstalk | Switch crosstalk | Winning-margin decay | Signed-margin decay |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| pyramid | 11 | B | 0.400 | 0.846 | 0.351 | 0.043 | 0.750 | -0.375 | -0.175 |
| pyramid | 11 | C | 0.350 | 0.731 | 0.397 | 0.046 | 0.584 | -0.225 | 0.850 |
| columns | 11 | B | 0.525 | 0.650 | 0.116 | 0.015 | 0.427 | -0.125 | 0.325 |
| columns | 11 | C | 0.425 | 0.450 | 0.136 | 0.019 | 0.532 | -0.050 | 0.750 |
| stack | 11 | B | 0.600 | 0.875 | 0.331 | 0.156 | 0.968 | -0.825 | -0.725 |
| stack | 11 | C | 0.325 | 0.750 | 0.470 | 0.169 | 0.968 | -1.150 | 0.050 |
| random | 11 | B | 0.475 | 0.880 | 0.391 | 0.038 | 0.768 | -0.450 | -0.475 |
| random | 11 | C | 0.250 | 0.800 | 0.402 | 0.045 | 0.766 | -0.400 | 0.050 |
| pyramid_reverse | 11 | B | 0.400 | 0.833 | 0.385 | 0.030 | 0.565 | -0.575 | 0.050 |
| pyramid_reverse | 11 | C | 0.200 | 0.733 | 0.459 | 0.040 | 0.644 | -0.100 | 0.825 |

## Kill lines

Pending all 25 canonical runs; smoke/partial results cannot test five-seed spread.

## Disclaimer

The report uses first crossing, not sustained 90%; NR is censored by the stream/budget, not an exact cost. One paired SD is a descriptive seed-spread rule, not a significance test. Retention refers to independent Phase A test accuracy, not guard accuracy; the retained-correct fraction also measures the original correct subset. The 300 held-out examples are split 100 guard/200 assessment; no test labels are used for growth. See REPORT.md for assumptions, rejected alternatives and evidence that would change the approach.
