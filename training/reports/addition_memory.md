# Addition memory — deciding experiment

**Status:** standalone experiment complete, 20 paired seeds + 5 diagnostic seeds, 90,000 training events in total. No existing trainer or generation path changed. Base: main `edc550fae8cac1378d33feea304f834c0c7c24b9`.

**Decision: not validated.** The full system exhibited substantial old-behaviour churn and a median 9.9-point retention loss. Links did not demonstrate a retention advantage at equal Phase B performance. A guarded commit never directly turned a correct retained ledger example wrong, but probation expiry still undid past behaviour. This is a negative result for the tested configuration, not a claim about all possible append-only learners.

## Decision table

The primary metric counts **every** correct-to-wrong probe transition, including repeated losses of a previously recovered probe. Gains are separately counted; neither count is netted for the primary comparison. Accuracy and acquisition are medians over seeds; retention loss is the per-seed before-minus-after difference, in percentage points (pp). The diagnostic arm has only five seeds, so its transition totals must not be compared unnormalized to the 20-seed arms.

| Metric | Full (20) | Matched no-links (20) | Bystanders (5) |
|---|---:|---:|---:|
| **Probe correct-to-wrong, total** | **14,903** | **15,051** | **3,659** |
| Probe wrong-to-correct, total | 13,355 | 13,437 | 3,298 |
| Probe net loss | 1,548 | 1,614 | 361 |
| Held-out A immediately before B | 100.00% | 100.00% | 100.00% |
| Held-out A immediately after B | 90.10% | 89.30% | 91.00% |
| A retention drop, median | 9.90 pp | 10.70 pp | 9.00 pp |
| A retention drop, worst seed | 13.50 pp (11) | 12.20 pp (1) | 11.40 pp (2) |
| Held-out B, after 1,000 events | 84.45% | 84.30% | 84.50% |
| B acquisition cost, first event at or above own final level | 557.5 | 641.5 | 772 |
| B acquisition cost, last crossing (sustained to end) | 994 | 993.5 | 991 |
| B cap_exceeded fraction | 0.165% (33/20,000) | 0.225% (45/20,000) | 0.020% (1/5,000) |
| B headroom_rejected count | 27 | 33 | 6 |
| All-event cap_exceeded fraction | 0.085% | 0.115% | 0.020% |
| All-event headroom_rejected count | 27 | 33 | 6 |
| Frozen-switch fresh-event firing rate | 15.23% | 14.72% | 15.15% |
| Frozen-switch post-freeze firing precision | 96.83% | 96.84% | 97.27% |
| Frozen-switch probation hit precision | 99.42% | 99.29% | 99.46% |
| Ledger C2W during guarded B repair commits | 0 | 0 | 0 |
| Ledger C2W during B probation settlement | 11,561 | 11,639 | 2,887 |

The ledger loss result is decisive about this implementation's distinction between safe *addition* and safe *lifecycle*: removing a provisional vote can reverse a correction even when all forward additions passed headroom checks. Mutes are frozen and are not removed on provisional expiry.

## Matched acquisition and link value

Retention is credited only against an exactly matched held-out B count. For each paired seed, take the highest B count at or below both final B counts that both curves actually attain. Compare each arm at its first attainment of that exact count (not an interpolated estimate or an above-target overshoot). All 20 pairs match; median target: 841/1,000 (84.1%). The matching steps and raw counts are saved for every pair.

| Matched B metric | Full | No-links |
|---|---:|---:|
| Probe correct-to-wrong cumulative total to match | 10,667 | 10,646 |
| A retention drop at match (median) | 9.95 pp | 9.90 pp |

The unadjusted end-of-stream difference is 148 fewer probe losses with links. At exactly matched acquisition it reverses (21 more losses with links); thus the unadjusted gain is not credited as retention evidence.

Two-sided paired Wilcoxon signed-rank tests (exact sign-permutation distribution with average ranks for ties and zero differences removed):

| Comparison (Full minus No-Links) | W | Nonzero pairs | p |
|---|---:|---:|---:|
| Final probe correct-to-wrong (primary) | 102 | 20 | 0.9200 |
| Final held-out B correct count | 93 | 19 | 0.9436 |
| Matched-B probe correct-to-wrong | 101 | 20 | 0.8911 |
| Matched-B held-out A drop | 87.5 | 19 | 0.7742 |

No tested endpoint supplies evidence of a link advantage. These are descriptive paired tests, not proof of equivalence.

Median B learning curves (full per-event and per-seed curves in JSON):

| B events | Full | No-links | Bystanders |
|---:|---:|---:|---:|
| 0 | 74.45% | 74.45% | 74.40% |
| 100 | 75.90% | 75.95% | 76.50% |
| 200 | 80.50% | 80.15% | 79.70% |
| 400 | 81.35% | 81.50% | 82.00% |
| 600 | 82.90% | 83.10% | 82.30% |
| 800 | 83.55% | 83.80% | 83.20% |
| 1,000 | 84.45% | 84.30% | 84.50% |

## Stream, reference, and q

- Each seed draws disjoint 64-bit vectors uniformly. The A rule is positive iff wires 0 and 1 are both set. B reverses A on the fixed field where wires 2 and 3 are both set. Neither predictor receives a phase identifier: conflicting labels on the same input are genuine ambiguity.
- 1,000 A and 1,000 B training events, independently held-out 1,000 A and 1,000 B, 800 blind A probes. The rare A/shared B slice is the positive A field intersecting the B flip field (all four low wires set); 42–65 probes per seed. No probes or held-out examples enter learner state. The synthesis history resets at B; A ledger rows are consulted only for safety checks. No A event is replayed.
- **Measured q = 24,127 / 96,000 = 0.251323** across 20 independent stream draws (training, held-out and blind-bank vectors, each paired stream counted once). Seed range 0.240833–0.263542. Each seed asserts `abs(q - 0.25) < 0.04`; all assertions passed, including diagnostic runs. The analytically expected q is 1/4. Stream hashes of the two main arms match on every seed.
- The joint reference trains a four-feature empirical majority histogram on both 1,000-event training sets, selecting four wires solely by joint-label mutual information. It sees the same 64-bit x at prediction time (no phase, labels or ledger). Its median held-out A is 88.05%, B is 86.35%. With equally weighted regimes and no phase signal, the noise-free theoretical joint-accuracy ceiling is `1 - q/2` (87.43% at the measured q); simultaneous perfect A and B accuracy is impossible. The empirical joint reference is not an oracle or the matched no-links arm.

## Diagnostic readings

Rare A/shared B signed-margin trajectory; cells are the across-seed medians of the within-bank (5th percentile, median) signed integer margins. A positive margin is correct on this all-positive tagged slice.

| B events | Full | No-links | Bystanders |
|---:|---:|---:|---:|
| 0 | (1, 1.5) | (1, 1.5) | (2, 2) |
| 100 | (-1, 2) | (-1, 1) | (0, 2) |
| 200 | (-1.10, 1) | (-1.65, 1) | (-1, 1) |
| 400 | (-2, 1) | (-2, 0) | (-1, 0) |
| 600 | (-1.08, 0) | (-2, 0) | (-1.95, 0) |
| 800 | (-1.50, 0) | (-1.62, 0) | (-1, 0) |
| 1,000 | (-2, 0) | (-1.90, 0) | (-1, 0) |

**Link-kill reliance:** suppressing all link-bearing frozen and provisional switches at the final prediction state, without retraining, causes median A/B accuracy changes of -17.25/-16.80 pp (full) and -11.90/-12.80 pp (diagnostic). Full probe transitions on kill: 2,862 C2W, 21 W2C; diagnostic: 579 C2W, 8 W2C. No-links control: zero changes. The full system relies heavily on these switches, but reliance is not evidence of unique informational value because the ordinary baseline can express their underlying conjunctions.

**Bystanders:** eight independent Bernoulli(0.90) wires (56–63) replace only B training noise wires on seeds 0–4; all other wires, labels, held-outs and probes match the corresponding main seeds. Their observed training firing rates are 88.2–92.0%; true population lift is zero by independence. Of 75 distinct seed-specific link definitions used by successful B provisional commits, one involved a synthetic bystander (1.33%). None of 51 final frozen link-bearing switch votes involved a bystander (0%); 0 of 40 possible seed-wire admissions remained frozen. This distinguishes temporary admission from durable admission; it does not establish a zero false-positive probability. The normal full arm uses ordinary noise wires 56–63 in 41/346 B link definitions; they are not persistent bystanders there.

Final frozen/provisional/expired switch votes: full 644/293/4,720; no-links 678/307/4,830; diagnostic 147/63/1,064. Three provisional link groups collapsed before freeze in full and three in diagnostic. No-link had none.

## Implementation and verification

- Module: `training/experiments/addition_memory.py`, no connection to any existing trainer; immutable prediction dataclasses and separate mutable training state. Integer score >0 predicts +1, zero predicts -1. Conjunction thresholds equal literal counts. Link flags are deterministic pair conjunctions, expanded to raw wire masks for ledger reach; link and no-link arms differ only in searching gated pair flags before ordinary candidate pairs.
- Packed uint64 input columns, label/margin/phase columns and per-wire row bitsets. Capacity 20,000; the reserve takes up to half lowest-margin correct rows balanced by phase and label; remaining rows are retained by phase-stratified random priority. The actual run never exhausts capacity (2,000 events); small-capacity tests exercise retention.
- Headroom is the minimum protected opposite-label margin minus one. Trial mute gates and unit-vote switch groups are staged in temporary margins, checked, scored by pure `predict`, then committed atomically or discarded entirely. The cap is six new votes after shrink; bounded provisional pool (128 votes) overflow is also a cap failure. Correct-negative zero-margin rows are protected conservatively. The search starts with the 15 pairs of the six highest-MI wires and tightens only on a guard collision, using at most four extra literals. After two cap/guard failures without score-magnitude relief, the input key (the exact packed vector) is quarantined. Unique stream vectors mean quarantine is exercised by unit tests, not by the main runs.
- Probation settles after 75 events. Requires two distinct firing examples at least eight Hamming bits from mint, at least 0.80 precision, and a recheck using counterfactual margins without the provisional group. Link admission requires joint and contrast support of at least 12 and precision lift of 0.10 over the better single wire; high-marginal wires need contrast. Single-wire pre-freeze ablation can collapse a link if fresh support and precision match, subject to the guard. Expiry reverses the provisional switch delta. An emotional training register only selects the order of due probation checks, and never votes.
- Per-event JSON records requested dose, realized signed-repair net vote (by pure prediction), separate lifecycle vote change, outcome class, exact immutable additions/mutes and freezing/expiry transitions, and B probe C2W/W2C counts. Every successful repair asserts zero direct damage to correct ledger rows; every run ends with scalar pure-predict recomputation of all live ledger margins and the blind probe bank. The event receipt can be replayed independently.
- Unit tests: dose classes including threshold no-op, non-firing no-op, aborted cap including trial mute rollback, rejection/quarantine, purity fuzz under mutated training state, packed reach, retention, probation expiry, link lift/contrast, paired-stream determinism, and independent replay of scalar predictions and probe transitions. Tests: **11 passed**.
- Full-size seed 0 full arm was run again independently: its entire canonical run receipt and event log were byte-identical. Event log SHA-256: `1b375b757bfdc6c8326dd70ebff0f338e15a322115cdedc7e5a84ca47c9118f6`.
- Reproduction:
  ```sh
  python -m pytest -q tests/test_addition_memory.py
  python -m training.experiments.addition_memory --seeds 20 --diagnostic-seeds 5 --workers 4
  ```
  The run used Python 3.13.5, NumPy 2.5.5. Full report: [addition_memory.json](addition_memory.json), SHA-256 `21825d6b65a1820ed2f8b294c694d0a6a49e08b7cd52487c22473e3e5ecf2136`. It contains config, all 45 individual runs, event logs, tagged banks, held-outs, curves, q, reference, matched points, diagnostics and paired tests.

### Repository pytest

The full repository command `python -m pytest -q tests` returned exit 2 on both the untouched main tree and this branch. The exact collection-error set is identical:

```
ERROR tests/test_gate_split.py - FileNotFoundError: [Errno 2] No such file or dire...
ERROR tests/test_hours.py - FileNotFoundError: [Errno 2] No such file or dire...
ERROR tests/test_slice_deadline.py - FileNotFoundError: [Errno 2] No such file or dire...
ERROR tests/test_talk_saved.py - FileNotFoundError: [Errno 2] No such file or dire...
!!!!!!!!!!!!!!!!!!! Interrupted: 4 errors during collection !!!!!!!!!!!!!!!!!!!!
```

The first three require `.github/workflows/grow.yml`; the fourth requires `training/reports/retained-skills/work-order-cases.json`. Neither file is present at the main base revision. No new full-suite collection errors; a green full suite cannot be claimed. An additional comparison excluding just the four pre-existing collection-error modules completed on both trees:

```text
main:   80 failed, 1050 passed, 21 skipped, 45 warnings in 411.38s (0:06:51); exit 1
branch: 80 failed, 1060 passed, 21 skipped, 45 warnings in 389.31s (0:06:29); exit 1
```

The sets of 80 failing test node IDs are identical (zero newly failing and zero removed). The branch subset run collected ten new focused tests; the subsequent independent receipt-replay test was added during that run and the final focused suite passed all eleven (`11 passed`). No unrelated files were changed to conceal baseline defects.

## Disclaimer

- The test fixes concrete choices where the design left degrees of freedom: rule pair and flip field, tie convention, cap, TTL and pool, ranked search width, lift/contrast support, Hamming criterion, emotion scheduling, and matched-B milestone definition. These are explicit settings, not tuned against the blind bank. Other regimes (especially ones with observable phase or non-overlapping target concepts) could behave differently.
- The conflict field makes the task intrinsically nonstationary: on roughly one quarter of inputs, no phase-blind classifier can be correct under both rules. Thus perfect preservation plus perfect B acquisition is not an attainable criterion. The useful evidence is the amount of churn and the paired comparison at equal B acquisition. A single synthetic stream family and 20 paired seeds cannot settle generalization to other substrates.
- A 2,000-event stream does not stress 20,000-row retention or long-term proliferation. Priority retention is online over currently available rows; evicted examples cannot later be recovered when their margins change.
- Link flags are deterministic conjunctions, not extra information. The link-kill test disables the associated votes, rather than proving those votes could not have been implemented using individual wires. The joint reference is a simple learned histogram, not a maximally tuned reference. Conditional lift on finite data can admit chance associations; the five diagnostic runs have limited power. Provisional switches affect predictions immediately, and their required reversal can create losses despite forward guard checks; the results make that limitation visible.
- Matching by first exact B attainment uses the fixed held-out B as a measurement, not a training input. It is sensitive to transient attainment and repeated measurement; sustained acquisition is also reported. No significance threshold or acceptable loss budget was supplied; the negative verdict means the evidence does not validate retention or link superiority, not a formal equivalence or universal impossibility claim.
- I would distrust these results if repeated full-size runs disagreed byte-for-byte, if paired stream hashes differed, if any blind-bank input entered training, if the q assertion failed, if scalar predictions disagreed with the batch evaluator or live ledger, if a rejected repair left a vote/mute behind, or if an exact B-matched comparison meaningfully disagreed under new independent held-out samples. The full repository test baseline is not green because of missing files; that limitation must remain visible.
