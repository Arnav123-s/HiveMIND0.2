# Switch organization results

Completed 5 results (25 expected for canonical grid). Partial/noncanonical grid; no kill verdicts.

NR = not reached (or undefined for other metrics). Costs count switches added in the current phase at first 90% crossing.

| Arm | Seed | A | B | C | C-disjoint | C-compositional | C same-bank | C cross-bank | A acc after A/B/C | Final gaps A/B/C (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| pyramid | 11 | NR | NR | NR | NR | NR | NR | NR | 0.775/0.700/0.550 | 20.500/36.000/39.500 |
| columns | 11 | NR | NR | NR | NR | NR | NR | NR | 0.650/0.600/0.575 | 35.000/39.500/60.500 |
| stack | 11 | 27 | NR | NR | NR | NR | NR | NR | 0.950/0.825/0.725 | 3.000/23.000/19.000 |
| random | 11 | NR | NR | NR | NR | NR | NR | NR | 0.700/0.675/0.575 | 29.000/30.500/51.000 |
| pyramid_reverse | 11 | NR | NR | NR | NR | NR | NR | NR | 0.400/0.550/0.450 | 55.000/39.000/55.500 |

## Aggregate seed spread

Means ± sample SD across completed seeds. NR costs are never imputed; hit counts are shown.

| Arm | Target | Hits | Switch cost mean ± SD (all seeds must reach) |
|---|---|---:|---|
| pyramid | A | 0/1 | NR |
| pyramid | B | 0/1 | NR |
| pyramid | C | 0/1 | NR |
| pyramid | C-disjoint | 0/1 | NR |
| pyramid | C-compositional | 0/1 | NR |
| pyramid | C-compositional-same-bank | 0/1 | NR |
| pyramid | C-compositional-cross-bank | 0/1 | NR |
| columns | A | 0/1 | NR |
| columns | B | 0/1 | NR |
| columns | C | 0/1 | NR |
| columns | C-disjoint | 0/1 | NR |
| columns | C-compositional | 0/1 | NR |
| columns | C-compositional-same-bank | 0/1 | NR |
| columns | C-compositional-cross-bank | 0/1 | NR |
| stack | A | 1/1 | 27.00 ± 0.00 |
| stack | B | 0/1 | NR |
| stack | C | 0/1 | NR |
| stack | C-disjoint | 0/1 | NR |
| stack | C-compositional | 0/1 | NR |
| stack | C-compositional-same-bank | 0/1 | NR |
| stack | C-compositional-cross-bank | 0/1 | NR |
| random | A | 0/1 | NR |
| random | B | 0/1 | NR |
| random | C | 0/1 | NR |
| random | C-disjoint | 0/1 | NR |
| random | C-compositional | 0/1 | NR |
| random | C-compositional-same-bank | 0/1 | NR |
| random | C-compositional-cross-bank | 0/1 | NR |
| pyramid_reverse | A | 0/1 | NR |
| pyramid_reverse | B | 0/1 | NR |
| pyramid_reverse | C | 0/1 | NR |
| pyramid_reverse | C-disjoint | 0/1 | NR |
| pyramid_reverse | C-compositional | 0/1 | NR |
| pyramid_reverse | C-compositional-same-bank | 0/1 | NR |
| pyramid_reverse | C-compositional-cross-bank | 0/1 | NR |

## B/C end metrics

| Arm | Seed | Phase | Held-out | A retained-correct | Guard reject | Pair crosstalk | Switch crosstalk | Winning-margin decay | Signed-margin decay |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| pyramid | 11 | B | 0.500 | 0.871 | 0.357 | 0.036 | 0.636 | -0.075 | 0.100 |
| pyramid | 11 | C | 0.225 | 0.677 | 0.371 | 0.052 | 0.630 | -0.250 | 0.875 |
| columns | 11 | B | 0.525 | 0.846 | 0.078 | 0.010 | 0.333 | 0.025 | 0.150 |
| columns | 11 | C | 0.225 | 0.808 | 0.116 | 0.015 | 0.467 | 0.175 | 0.525 |
| stack | 11 | B | 0.550 | 0.842 | 0.340 | 0.148 | 0.968 | -0.075 | 0.050 |
| stack | 11 | C | 0.250 | 0.763 | 0.774 | 0.153 | 0.953 | -0.150 | 0.425 |
| random | 11 | B | 0.575 | 0.821 | 0.381 | 0.033 | 0.667 | -0.425 | -0.225 |
| random | 11 | C | 0.250 | 0.643 | 0.408 | 0.046 | 0.787 | -0.075 | 0.525 |
| pyramid_reverse | 11 | B | 0.450 | 0.875 | 0.448 | 0.029 | 0.556 | -0.175 | -0.225 |
| pyramid_reverse | 11 | C | 0.225 | 0.688 | 0.510 | 0.030 | 0.603 | -0.475 | 0.225 |

## C composition diagnostic

The composition subtype describes the two ingredients' A/B source domains. Same-bank uses their common domain; cross-bank uses an exclusive source domain.

| Arm | Seed | C-disjoint | C-compositional | Same-bank accuracy | Cross-bank accuracy |
|---|---:|---:|---:|---:|---:|
| pyramid | 11 | 0.300 | 0.150 | 0.000 | 0.300 |
| columns | 11 | 0.250 | 0.200 | 0.200 | 0.200 |
| stack | 11 | 0.400 | 0.100 | 0.100 | 0.100 |
| random | 11 | 0.400 | 0.100 | 0.000 | 0.200 |
| pyramid_reverse | 11 | 0.250 | 0.200 | 0.300 | 0.100 |

## Phases mastered (reported only; not a kill line)

Count initial consecutive phases with simultaneous phase-end target >=90% and every earlier phase's current accuracy >=90% of its own end-of-phase accuracy. A transient first crossing does not count as sustained mastery.

| Arm | Seed | Phases mastered (0–3) | A/B/C joint success | Earlier retention at phase end (current / reference) |
|---|---:|---:|---|---|
| pyramid | 11 | 0 | no/no/no | B:A 0.700/0.775; C:A 0.550/0.775; C:B 0.350/0.500 |
| columns | 11 | 0 | no/no/no | B:A 0.600/0.650; C:A 0.575/0.650; C:B 0.475/0.525 |
| stack | 11 | 1 | yes/no/no | B:A 0.825/0.950; C:A 0.725/0.950; C:B 0.475/0.550 |
| random | 11 | 0 | no/no/no | B:A 0.675/0.700; C:A 0.575/0.700; C:B 0.500/0.575 |
| pyramid_reverse | 11 | 0 | no/no/no | B:A 0.550/0.400; C:A 0.450/0.400; C:B 0.425/0.450 |

## Raw-wire recoverability audit

Structural proposal support is checked at every example and after freeze transitions, before guard or common budget restrictions. Wire numbers below are 1-based. Columns never allow selector wires in vote proposals; a fully frozen stack has no legal proposal. These are audit violations, not additional kill lines.

| Arm | Seed | Status | First structural failure (phase:examples completed; layer; missing wires) |
|---|---:|---|---|
| pyramid | 11 | PASS in observed stream | none |
| columns | 11 | FAIL | A:0; layer 0; 34, 37 |
| stack | 11 | FAIL (reachable state) | not observed; forced plateau test reaches layer 5 below budget, all 64 wires lost |
| random | 11 | PASS in observed stream | none |
| pyramid_reverse | 11 | PASS in observed stream | none |

## Kill lines

**Pre-decision:** equal retention with faster learning counts as beating the baseline. Speed benefit must exceed one paired seed SD; retention mean benefit must be nonnegative at both A retention endpoints (equality qualifies, a negative mean does not). The new subtype and mastery diagnostics do not change any other kill line.

Pending all 25 canonical runs; smoke/partial results cannot test five-seed spread.

## Disclaimer

**Assumptions.** Switch cost uses first crossing; phases mastered uses the simultaneous phase-end test. Held-out rows are split 100 guard/200 assessment. Retention is independent test accuracy, and the speed win requires one paired SD with nonnegative mean retention. Cross-bank means one ingredient was not positive in the active A/B bank. Recoverability refers to structural proposal support, not guard acceptance or common budget exhaustion.

**Rejected alternatives and why.** No oracle routing, weighted votes, or relabeling an unconditioned composition as cross-bank: those would change the primitive or not test true transfer. No imputed cost for NR, and no silent widening of column masks or unfreezing of layers to make the audit pass; these would alter the tested organization.

**What could be wrong.** NR is censored, not an exact cost; one paired SD is descriptive, not a significance test. Selector-domain conditioning may affect other arms too. Local raw wire copies can learn cross-bank pairs directly, and terminal stack freeze may block all future proposals. Small or partial grids do not establish an organization advantage.

**Evidence that would change the approach.** Full paired threshold hit rates, retention differences, same/cross-bank gaps and actual freeze failures would determine whether a separate preregistered shared-wire, selector-learning, or capacity-preserving stack ablation is warranted. See REPORT.md for the complete protocol and assumptions.
