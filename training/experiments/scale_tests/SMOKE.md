# Scale mechanism tests

**SMOKE — NOT EVIDENCE**
Seeds: 11. CLEAR means only that the specified kill line did not fire.

## T1 PROBATION

Clean prequential accuracy on return, macro-averaged across the two rare rule IDs. Retention uses separate clean stable/overlap probes.

| Seed | Noise | Arm | Flips/labels | Return macro | Rare A right/n | Rare B right/n | Retention before → after | Retained correct | Blocked/attempted | Capacity blocked | Guard rejected candidates | Appended/graduated/rejected/pending |
|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| 11 | 0% | immediate | 0/352 | 62.50% | 4/4 | 1/4 | 71.88% → 93.75% | 100.00% | 2/26 (7.69%) | 2 | 140 | 24/24/0/0 |
| 11 | 0% | evidence | 0/352 | 87.50% | 4/4 | 3/4 | 96.88% → 100.00% | 100.00% | 0/20 (0.00%) | 0 | 145 | 20/8/11/1 |
| 11 | 0% | sham | 0/352 | 62.50% | 4/4 | 1/4 | 71.88% → 93.75% | 100.00% | 2/26 (7.69%) | 2 | 140 | 24/24/0/0 |
| 11 | 10% | immediate | 35/352 | 62.50% | 4/4 | 1/4 | 62.50% → 62.50% | 100.00% | 45/69 (65.22%) | 44 | 70 | 24/24/0/0 |
| 11 | 10% | evidence | 35/352 | 50.00% | 3/4 | 1/4 | 71.88% → 90.62% | 95.65% | 0/49 (0.00%) | 0 | 254 | 49/12/33/4 |
| 11 | 10% | sham | 35/352 | 62.50% | 4/4 | 1/4 | 62.50% → 62.50% | 100.00% | 45/69 (65.22%) | 44 | 70 | 24/24/0/0 |

Kill lines: 10% noise paired lower 95% CI ≥ +1.00 pp versus **both** comparators (thus also the stronger); 0% noise mean loss < 0 pp versus either kills. Sham matching evidence at 10% (no demonstrated ≥1 pp lower-bound gain) also kills.

- Evidence − immediate at 0%: mean 25.00 pp; paired SD NR (one seed); 95% CI NR (requires five seeds).
- Evidence − sham at 0%: mean 25.00 pp; paired SD NR (one seed); 95% CI NR (requires five seeds).
- Evidence − immediate at 10%: mean -12.50 pp; paired SD NR (one seed); 95% CI NR (requires five seeds).
- Evidence − sham at 10%: mean -12.50 pp; paired SD NR (one seed); 95% CI NR (requires five seeds).
- **Evidence probation: PENDING — NOT EVIDENCE.**

## T2 FREEZE BYPASS

Legal singleton or wider exact matches; exact minimal witness cost before budget. UNREACHABLE is not a timeout or over-budget cost.

| Seed | Configuration | Frozen wires (0-based) | Phase 1 accuracy | Remaining votes | Legal additions | Status |
|---:|---|---|---:|---:|---:|---|
| 11 | unfrozen | [] | 100.00% | 2 | 1 | REACHED |
| 11 | frozen_no_bypass | [1] | 100.00% | 2 | NR | UNREACHABLE |
| 11 | frozen_live_bypass | [1] | 100.00% | 2 | 1 | REACHED |
| 11 | frozen_all_paths | [1, 4] | 100.00% | 2 | NR | UNREACHABLE |
| 11 | reachable_over_budget | [] | 100.00% | 0 | 1 | OVER_BUDGET |

Kill line: any frozen configuration with UNREACHABLE and remaining switch budget >0.
- Observed offending configurations: frozen_all_paths, frozen_no_bypass.
- **Unconditional per-wire freeze: PENDING — NOT EVIDENCE.**

## T3 RETIREMENT LONG-GAP

All rare answers evaluated before any returning example can update the machine. Blocked rate = failed recycle / mistaken-example addition attempts.

| Seed | Pressure | Arm | Initial → first return | Rules scored | Stable retention | Blocked/attempted | Trunk recycled? | Retired slots | Live/capacity |
|---:|---|---|---:|---:|---:|---|---|---|
| 11 | T3 | recent_hit | 100.00% → 0.00% | 4 | 100.00% | 0/2 (0.00%) | True | [0, 1] | 8/8 |
| 11 | T3 | dependency_preserving | 100.00% → 50.00% | 4 | 100.00% | 0/2 (0.00%) | False | [1, 2] | 8/8 |
| 11 | T3_saturated | recent_hit | 100.00% → 0.00% | 4 | 100.00% | 0/5 (0.00%) | True | [0, 1, 2, 3, 4] | 8/8 |
| 11 | T3_saturated | dependency_preserving | 100.00% → 0.00% | 4 | 100.00% | 1/5 (20.00%) | False | [1, 2, 3, 4] | 8/8 |

Kill lines: paired mean loss strictly greater than one paired sample SD (seed spread). Return collapse uses moderate pressure; recycling uses either moderate or saturated pressure (a separate paired copy, rare rules + 1 novel arrivals).
- Return accuracy (dependency preserving − recent hit): mean 50.00 pp; paired SD NR (one seed); 95% CI NR (requires five seeds).
- **Recent-hit retirement: PENDING — NOT EVIDENCE.**
- Blocked-addition rate (dependency preserving − recent hit), moderate: mean 0.00 pp; paired SD NR (one seed); 95% CI NR (requires five seeds).
- Blocked-addition rate (dependency preserving − recent hit), saturated: mean 20.00 pp; paired SD NR (one seed); 95% CI NR (requires five seeds).
- **Dependency-preserving retirement: PENDING — NOT EVIDENCE.**

## Build verification

- Smoke runner: exit 0 (one reduced seed, 11; no canonical grid run).
- Focused mechanics + original switch_org tests: exit 0. `52 passed, 2 xfailed in 3.09s` (the two pre-existing strict expected failures in switch_org).
- Repository-wide `python -m pytest -q tests`: exit 2, **4 collection errors** in 8.42s. `tests/test_gate_split.py`, `tests/test_hours.py`, and `tests/test_slice_deadline.py` require `.github/workflows/grow.yml`; `tests/test_talk_saved.py` requires `training/reports/retained-skills/work-order-cases.json`. Both paths are absent from the requested base commit 0280e1a. No base files restored or modified to manufacture a pass. Full-suite verification remains missing; the new mechanics suite passes.
- No Kaggle or Colab session, full grid, or generation job launched.

## Disclaimer

**Assumptions.** Binary labels use the original unit-vote winner and lowest-label tie break. T1 probation votes immediately but reserves capacity until its fixed later-evidence window closes; minimum independent matching hits and strict majority of noisy labels determine graduation. Pending votes at stream end are reported, not forced to graduate. T1 clean no-loss means paired mean difference ≥0 versus both controls. Each noisy arm shares the same seeded Bernoulli flips, distinct from clean truth. T2 freezing removes proposal access, not existing votes; a live cached exact-match relay is an explicit structural control. T3 is a capacity-filled constructed DAG, not a learned topology; retirement uses zero hits in the last idle window and ties by slot ID, not full LRU. New additions use raw-only exact matches. A hot stable leaf references the false trunk output, so saturated pressure can exhaust eligible leaves without freeing the trunk. Recycle preserves slot IDs and appends immutable versions; downstream references are live. Seed spread means one paired sample SD, descriptive rather than significance testing.

**Alternatives rejected and why.** No clean labels in admission or probation, no guard bypass, no delayed voting in sham (would confound evidence with timing). No stochastic timeout called UNREACHABLE, no imputed infinite cost, and no automatic unfreeze. No cascaded deletion in the recent-hit arm (would change the retirement mechanism), no pre-return repair, no growth beyond capacity.

**What could be wrong.** Synthetic distributions and selected mask widths may favor one policy; correlated repeated observations or guard selection could weaken effective independence. T2 proves reachability only for the declared legal proposal grammar and fixed configurations, not learned freeze schedules. T3 isolates retirement with a prebuilt trunk, and slot-order tie-breaks and pressure may dominate; blocked rates condition on each arm's mistakes and do not establish general learning throughput. Smoke values and smoke SDs are not evidence. Full grids have not been run by this build.

**What evidence would change the approach.** The five canonical paired seeds and their preregistered kill lines; a replicated evidence advantage over sham with clean noninferiority; a legal witness for a previously unreachable frozen pair; robustness of first-return/blocked tradeoff under alternative preregistered hit windows, graph topologies, tie-breaks and pressure. No mechanism is accepted merely for passing a smoke run.
