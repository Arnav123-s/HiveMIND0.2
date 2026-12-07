# Addition memory — cycle 2: guarded probation expiry

**Status:** completed the same 20 paired seeds (0–19) + 5 diagnostic seeds (0–4), 45 runs / 90,000 events, on the local Codex Cloud CPU environment (4 workers; **not Kaggle**). Parent: [cycle 1, `24933a7`](https://github.com/Arnav123-s/HiveMIND0.2/blob/24933a7cc694111aaa8e2bf280defd609fb4ed3e/training/reports/addition_memory.md). This remains a standalone experiment, not connected to the trainer or generation path.

**Decision: the lifecycle invariant is repaired, but the cycle-2 bars are not all met.** There were zero correct-to-wrong ledger transitions from either guarded additions or probation settlements across all 45 runs. At matched B acquisition, gross blind-probe churn fell 48.27% in the full arm (short of the 50% bar) and 51.70% in no-links (meets the bar). Held-out A retention was worse in both arms. There is no link advantage: the statistically significant matched churn difference is in the opposite direction, favoring no-links.

## Pre-stated bars and cycle-1 versus cycle-2 matched comparison

The gross probe metric is the sum of correct-to-wrong transitions at each Phase B event boundary, including repeated losses of the same recovered probe; gains are not subtracted. For each paired seed, use the highest **exact** held-out B correct count both arms attained at or below both final B counts, comparing each arm at its first attainment (the unchanged cycle-1 matching rule). All 20 pairs matched in each cycle. Accuracies are medians over seeds; drop is median per-seed pre-minus-post accuracy in percentage points (pp).

| Matched B metric | Cycle 1 full | Cycle 2 full | Cycle 1 no-links | Cycle 2 no-links |
|---|---:|---:|---:|---:|
| Matched median B accuracy (shared within cycle) | 84.1% | 84.3% | 84.1% | 84.3% |
| Median B events to match | 583 | 591.5 | 581 | 488.5 |
| **Gross probe correct-to-wrong to match** | **10,667** | **5,518** | **10,646** | **5,142** |
| Reduction vs cycle 1 | — | 48.27% | — | 51.70% |
| Half-churn bar (maximum integer count) | — | 5,333 | — | 5,323 |
| Held-out A immediately before B | 100.00% | 100.00% | 100.00% | 100.00% |
| Held-out A at match | 90.05% | 86.55% | 90.10% | 87.30% |
| Held-out A drop at match | 9.95 pp | 13.45 pp | 9.90 pp | 12.70 pp |

| Bar | Judgment |
|---|---|
| (1) Zero ledger C2W on guarded additions and expiries, all phases and arms | **Met — 0** |
| (2) At least half the gross matched probe C2W vs the stated cycle-1 figures | **Not met overall** — full misses by 185 transitions; no-links passes |
| (3) Report paired retention at matched B acquisition; claim a link advantage only with paired Wilcoxon p < 0.05 | **Reported; no link advantage** |

Two-sided paired Wilcoxon signed-rank tests use the unchanged exact sign-permutation distribution, average ranks for ties, and remove zero differences. Differences are full minus no-links (positive churn/drop is worse).

| Endpoint | Cycle 1 p | Cycle 2 W | Cycle 2 nonzero pairs | Cycle 2 p |
|---|---:|---:|---:|---:|
| Final gross probe C2W | 0.9200 | 69.5 | 19 | 0.3172 |
| Final held-out B correct count | 0.9436 | 90 | 19 | 0.8518 |
| **Matched-B gross probe C2W** | 0.8911 | 50 | 20 | **0.0391** |
| Matched-B held-out A drop | 0.7742 | 62.5 | 19 | 0.1989 |

At match, full has 376 more gross losses than no-links (median within-pair difference +27). The nominal p=0.0391 supports a **no-links churn advantage**, not a link advantage; the paired A-retention drop itself is not significant. The endpoint tests are descriptive, not corrected for multiple comparisons.

As a sensitivity check, the within-cycle matched targets differ slightly. Requiring the highest exact B count attained by **all four** seed-specific curves (both arms and both cycles, at or below all final counts) also matched all 20 seeds, with median target 837/1,000. At that four-way target, cycle-1 → cycle-2 gross losses were 9,563 → 5,234 full (45.27% reduction) and 9,363 → 4,929 no-links (47.36% reduction); median A drops were 9.15 → 12.75 pp and 9.70 → 12.95 pp respectively. Neither arm halves churn under this stricter comparison. This is a sensitivity analysis, not a replacement for the pre-stated bar.

## The single change: guard removal and defer unsafe expiry

The unchanged addition guard computes active packed-bitset reach and signed ledger headroom. For a due provisional group with shared scope and unit vote `v`, a removal is the signed dose `-v * group_size` on its active reach. It must satisfy `ledger.headroom(reach, -v) >= group_size` against the **current** live margins, using the exact conservative margin-minus-one convention (including protected negative-label ties). The trial removal is calculated in scratch margins; checks for simultaneous due groups are sequential against the newly committed live margins.

**Chosen rule:** retain the normal freeze decision if its existing criteria pass; otherwise, if removal is unsafe, defer settlement by one existing TTL window (75 events). Do not force-freeze an unqualified switch. Its prediction votes, mint identity, accumulated fresh distinct hits, provisional pool slot and ledger margins remain unchanged; observation continues, and the same criteria are checked at the next scheduled window. There is no fallback to unguarded removal or cap increase. This preserves the pre-existing evidentiary standard for permanent admission rather than freezing a provisional solely because later votes depend on it.

Normal freeze still requires at least two distinct firing examples at least eight Hamming bits from the mint, precision at least 0.80 and a counterfactual re-addition check. Link ablation/widening is unchanged and still requires the counterfactual guard. If freeze fails and removal passes, the entire group expires atomically. Mutes remain frozen, as in cycle 1; provisional groups cannot be muted by repair. No guard or learner sees blind banks.

### Expiry telemetry

Each due group is logged in `lifecycle`; `expiry_outcomes` records counts per event, aggregated by phase, run and arm in JSON. The three expiry outcomes are:

- `expiry_committed`: guard passed, normal freeze did not; votes removed.
- `expiry_blocked_into_freeze`: removal would fail, but existing freeze criteria pass; freeze normally (no forced freeze).
- `expiry_blocked_and_deferred`: removal and freeze checks both fail; votes retained for the next 75-event settlement window. Repeated deferrals count as separate **attempts**, not distinct groups.

A normal freeze whose removal guard would pass has lifecycle outcome `frozen` and null expiry outcome. Each receipt includes group IDs, frozen switches, next settlement when deferred, and audited ledger losses for the group. Repair dose, realized votes and lifecycle net vote delta remain separate.

| Group settlement attempts | Full A | Full B | No-links A | No-links B | Diagnostic A | Diagnostic B |
|---|---:|---:|---:|---:|---:|---:|
| Expiry committed | 36 | 286 | 38 | 267 | 11 | 97 |
| Expiry blocked into freeze | 60 | 623 | 55 | 594 | 16 | 141 |
| Expiry blocked and deferred | 65 | 12,037 | 61 | 11,419 | 5 | 2,802 |

The per-group assertion audits every actual lifecycle transition (including freezes and any widening), not merely net damage over the whole event. Cycle 1's B settlement losses were 11,561 / 11,639 / 2,887 for full/no-links/diagnostic. Cycle 2 has **0 / 0 / 0** on settlement and **0 / 0 / 0** on repair across both phases. End-state scalar predictions independently reproduce every live ledger margin and blind probe score.

## End-of-stream and capacity consequences

The main arms have 20 seeds each; the bystander arm has five (do not compare unnormalized diagnostic transition totals with main-arm totals).

| Metric | Cycle 1 full | Cycle 2 full | Cycle 1 no-links | Cycle 2 no-links | Cycle 1 diagnostic | Cycle 2 diagnostic |
|---|---:|---:|---:|---:|---:|---:|
| Gross probe C2W | 14,903 | 6,007 | 15,051 | 5,831 | 3,659 | 1,448 |
| Gross probe W2C | 13,355 | 3,804 | 13,437 | 3,602 | 3,298 | 960 |
| Probe net loss | 1,548 | 2,203 | 1,614 | 2,229 | 361 | 488 |
| A immediately after B | 90.10% | 86.15% | 89.30% | 85.80% | 91.00% | 86.90% |
| A drop median | 9.90 pp | 13.85 pp | 10.70 pp | 14.20 pp | 9.00 pp | 13.10 pp |
| B final | 84.45% | 85.05% | 84.30% | 84.95% | 84.50% | 84.50% |
| Phase B cap exceeded | 0.165% | 6.685% | 0.225% | 7.790% | 0.020% | 5.600% |
| Phase B headroom rejected | 27 | 10 | 33 | 8 | 6 | 5 |
| Frozen votes (end) | 644 | 1,531 | 678 | 1,513 | 147 | 344 |
| Provisional votes (end) | 293 | 2,558 | 307 | 2,559 | 63 | 638 |
| Expired votes (total) | 4,720 | 434 | 4,830 | 413 | 1,064 | 136 |

All 45 runs reached the unchanged 128-vote provisional pool cap at some point; 18/20 full, 19/20 no-links and 4/5 diagnostic ended at it. Blocking expiry reduces repeated loss/recovery swings, not net loss on novel A examples; the surviving provisional votes occupy scarce slots and the B cap-exceeded rates increase substantially. End-of-stream B medians remain comparable or slightly higher, but there is no evidence that the guard solves retention: the recorded ledger invariant is not a guarantee on unseen probes. The counterfactual and blind-bank evidence distinguishes these statements.

## Stream and diagnostic controls

No stream generation, q target, scoring, search, caps, link controls, thresholds, or seed counts changed. Each seed draws disjoint 64-bit inputs: 1,000 A and 1,000 B training events, 1,000 independent held-out examples per phase, and 800 blind A probes (rare tag when all four low wires active). A is positive iff wires 0 and 1 are both set, and B reverses that label on the field where wires 2 and 3 are both set. No phase identifier reaches the predictor; contradictory labels are intrinsic. The ledger is consulted only for safety checks, and A synthesis history is reset at B.

- Verified all 45 stream SHA-256 values, q values, held-out vectors and tagged probe banks against the parent JSON: **identical across cycles**; main arm streams also pair exactly within each seed. Measured q remains 24,127 / 96,000 = 0.251323 (20 unique stream draws). All 45 q assertions pass. Joint learned histogram reference median A/B remains 88.05% / 86.35%; the phase-blind equal-regime theoretical ceiling is `1-q/2` (87.43%).
- The B rare-slice final signed-margin (5th percentile, median) medians are (-6, 1.75) full, (-6, 1.25) no-links, and (-6.5, 1) diagnostic; cycle 1 was (-2, 0), (-1.9, 0), (-1, 0).
- Frozen-switch fresh-event firing precision is 94.81% / 94.63% / 94.80% (full/no-links/diagnostic); probation hit precision of frozen votes is 97.22% / 97.66% / 97.54%. The original bystander intervention replaces only the eight specified B training noise wires on five seeds (independent Bernoulli 0.90): two of 74 distinct B link definitions involve a synthetic bystander; zero of 161 final frozen link-bearing votes involve one. This is limited evidence, not zero false-positive probability.
- Link-kill (removing link-bearing votes at the final prediction state without learning) changes median A/B accuracy by -22.05/-23.75 pp in full and -17.00/-15.90 pp diagnostic; no-links changes by zero. Reliance on links does not establish a unique information or retention advantage.

## Reproduction and verification

Local Cloud CPU, Python 3.13.5, NumPy 2.5.5, pytest 9.2.0. From the repository root using its existing virtualenv:

```sh
.venv/bin/python -m pytest -q tests/test_addition_memory.py
.venv/bin/python -m training.experiments.addition_memory --seeds 20 --diagnostic-seeds 5 --workers 4
```

- Grid exit 0; canonical [results JSON](addition_memory.json), SHA-256 `24f1b0d4e6c8ebf3e33942e74808a671ec5012673b22fd08f0248a6a91c64386`. All 45 per-run receipts, streams, event logs, outcomes, matched points, paired tests, curves and diagnostics remain included. Parent JSON SHA-256 `21825d6b65a1820ed2f8b294c694d0a6a49e08b7cd52487c22473e3e5ecf2136`.
- Independent full-size seed 0/full rerun: byte-identical canonical **entire run receipt** (`canonical(run_arm(0, "full"))` versus the grid row, compared with `cmp`, exit 0). Receipt SHA-256 `138b858a376907f2c26ee9eefd205f021b39e8092c9d22c0607fc62dab995591`; event log SHA-256 `14a87963c4d255b8dcbc159baa566f0866756f8a83c6b57b27eaa7b6de757e35`.
- Focused suite: **14 passed**, exit 0. New cases cover guarded group removal, blocked defer with unchanged votes/margins and exact next-window retry, blocked normal freeze, cumulative dose/conservative negative ties; independent event replay now preserves deferred switches and checks lifecycle losses. Existing purity, ledger reach, repair atomicity, blind-bank separation and probe accounting remain tested.

### Repository pytest

Baseline on the unmodified cycle-1 experiment (`24933a7`, before edits) and cycle 2 both ran `.venv/bin/python -m pytest -q tests`. Exit 2 for both; exact collection-error set identical:

```text
ERROR tests/test_gate_split.py - FileNotFoundError: [Errno 2] No such file or...
ERROR tests/test_hours.py - FileNotFoundError: [Errno 2] No such file or...
ERROR tests/test_slice_deadline.py - FileNotFoundError: [Errno 2] No such fil...
ERROR tests/test_talk_saved.py - FileNotFoundError: [Errno 2] No such file or...
!!!!!!!!!!!!!!!!!!! Interrupted: 4 errors during collection !!!!!!!!!!!!!!!!!!!!
```

The first three require `.github/workflows/grow.yml`; the last needs `training/reports/retained-skills/work-order-cases.json`. These are pre-existing missing files, unchanged. No green full suite is claimed.

As in cycle 1, separately excluded exactly the four collection-error modules and ran the remaining tests on the cycle-1 parent worktree and current branch (same environment/interpreter, concurrently):

```text
cycle 1: 80 failed, 1061 passed, 21 skipped, 45 warnings in 493.37s (0:08:13); exit 1
cycle 2: 80 failed, 1064 passed, 21 skipped, 45 warnings in 501.86s (0:08:21); exit 1
```

The complete sets of 80 failing test node IDs are identical (zero new, zero removed); the three additional passes are the net new focused tests. The parent count includes all 11 cycle-1 focused tests. This corroborates the original baseline without hiding the four collection errors.

## Disclaimer

- Assumptions: groups are homogeneous by construction (same scope and vote, unique IDs); mutes target only frozen switches; the removal guard uses the conservative original headroom rather than a relaxed tie convention. Deferred groups keep all evidence and retain their original TTL spacing and priority. This is one concrete policy, not proof that a different expiry schedule, ledger policy, or freeze rule will produce the same result.
- A correct recorded row cannot be turned wrong by these guarded commits, but the 2,000-event streams never stress the 20,000-row ledger capacity. That invariant does not cover evicted rows, wrong rows, unrecorded inputs or all future streams. Deferral can indefinitely occupy the pool; the measured capacity failures and A-retention losses matter. One quarter of the stream family has intrinsic contradictory labels, so perfect A and B simultaneously is impossible without a phase signal.
- Gross probe churn is measured across the same event boundaries as cycle 1, not between multiple within-event transitions on the blind bank. The paired milestone is first exact attainment, not sustained performance; the four-way sensitivity comparison is post hoc. Neither 20 paired seeds nor five diagnostics proves generalization. Exact signed-rank p values are nominal, and no favorable link claim is justified.
- I would distrust the result if any full-size rerun differed byte-for-byte, the pair/cross-cycle stream hashes or blind-bank inputs changed, q fell outside tolerance, a deferred receipt changed a provisional vote, a correct ledger example became wrong during any individual guarded commit, scalar predictions disagreed with the ledger/batch evaluator, or the result failed to reproduce on independently drawn held-out banks at the same B acquisition. The pre-existing full-suite collection errors remain visible; this is not evidence of a green repository.
