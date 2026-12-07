# Addition memory — cycle 3: redesigned links

**Completed:** 80 training runs, 20 paired seeds (0–19), 160,000 consecutive training events, four arms, on the local Cloud CPU (4 workers; Python 3.13.5, NumPy 2.5.5). Branch `codex/addition-memory-link-redesign` from cycle 2 `c6fc07818e53b103eb252629f880a1d27a4001dc`. Standalone experiment; nothing changes on the generation path.

**Verdict: Exact passes equivalence, but is slower. Tie-locked is killed by the churn line. Muting passes the literal endpoint bars by a very small amount; the evidence is not strong enough to recommend adoption.**

| Arm | Decision | Governing line |
|---|---|---|
| 0 — matched no-links | Control | Reproduces cycle 2 exactly on all 20 seeds |
| 1 — exact shortcut | **PASS** | Zero discrepancies in either vote total across 56,056,000 inputs/checkpoints, all 20 paired vote hashes equal; scoring wall time **1.782×** the reference (78.2% slower) |
| 2 — tie-locked | **KILL** | Gross previously-right → wrong probe churn **5,832 > 5,831** (+1, one seed worse), even though final B improves by one correct answer across the grid |
| 3 — muting | **PASS, narrowly** | Churn **5,829 ≤ 5,831** (−2, no seed worse), and aggregate A retention improves by 7 correct answers / 20,000 (+0.035 pp); aggregate B improves by 1 / 20,000 (+0.005 pp). No material advantage established. |

The fixed churn bar is the total gross C2W over the entire B stream, paired by seed; we also give the number of individually worse pairs and the earlier exact-matched B comparison. The benefit line is a strict improvement in an endpoint point estimate, not a significance threshold (none was specified). Report both mean/aggregate and cycle-2 median accuracy. The muting result has essentially no effect at typical-seed scale; the median A and B accuracies are unchanged, the median *total object* count is 1.5 lower but aggregate storage grows and median paired pool change is zero. The numerical pass is not a practical or statistical win.

## Controls and definition of the arms

- The actual cycle-2 harness has 64 binary input wires, 1,000 A and 1,000 B training cases, two 1,000-case held-out banks and an 800-case blind A probe bank; it flips the A rule on bits 2 and 3 both on. This is **25%, not 30%** theoretical changed labels; observed q = 0.251323 on the unchanged 96,000 unique cases. To preserve the requested same stream/settings, no correction to 30% was made. All 80 stream hashes match the parent no-links receipt for their seed. No phase bit reaches scoring. A synthesis history resets at B. Blind banks never participate in learning or link discovery.
- All arms retain cycle-2 guard, support 12, lift 0.10, CAP 6, POOL 128 provisional votes, TTL 75 events, maximum 6 literals, up to 4 rewires, Hamming distance 8, ledger capacity 20,000. The baseline already has scoped ordinary mute gates, separate from the old LINK feature. They are retained in all arms, including both diagnostics, for comparison. Numeric signed integer score = positive-answer votes minus negative-answer votes; exact zero defaults negative. A positive score of 1 beats the negative answer by 1.
- **Exact:** picks a frequently co-firing pair of distinct frozen-switch patterns (at least 12 phase-local training hits), at the existing TTL cadence and pre-B boundary. Of pairs choose greatest support × masked count, deterministic order. Snapshot every then-active switch (including provisionals) at N0; immutable skip IDs identify the prefix even across expiry or group migration. A pattern contradicted by P cannot fire, one implied by P contributes a constant; otherwise evaluate normally. Baseline ordinary mute gates are considered: a necessarily muted switch is zero, a potentially muted switch is free, and a necessarily unmuted implied switch is pre-summed. The tally stores the two class vote totals, not just their difference. The trigger also checks parent ordinary gates. If a masked ID expires or its gate configuration changes, the shortcut falls back to ordinary scoring — never uses a stale tally. The latest shortcut alone is tried, to avoid double counting intersecting masks; all definitions are saved. This arm never influences training or creates a voting switch.
- **Tie-locked:** tier 1 is current ordinary signed score; nonzero strictly wins regardless of links. At tier-1 zero, sum link votes and default negative on a residual tie. On a training error with base zero only, consider co-firing frozen parents and admit one link only if the observed tie is resolved to truth, predictive lift is ≥0.10 above the better single parent, joint and each exclusive parent support are ≥12, and no previously-right tied ledger row becomes wrong. Every ordinary guarded addition and expiry also receives an extra exact ledger winner check in the presence of tie links; unsafe expiry defers. Ordinary repair is used if no qualifying link or when base score is nonzero.
- **Muting:** on a true-negative error with positive ordinary score, consider a firing numeric +1 frozen switch A and a second firing frozen switch B. Keep the same support/lift controls, comparing precision of A∧B for true negative against A alone. Reject if even one ledger row (right or wrong) with true answer +1 satisfies A∧B; also guard the current effective contribution with the ordinary ledger headroom. Commit at most one link at the event, then use ordinary repair for residual error. Store a separate link definition and a scoped mute gate, so the effective A output on A∧B is zero, not a negative vote. Other gates compose by union, not by repeated subtraction. Existing ordinary gates are left intact. The binary benchmark's signed −1 switches are not targets of this specific +1 experiment.
- Predictive parents are frozen (settled), not expiring probationary votes, so both referenced switches retain their patterns for the lifetime of the link. Predictive trigger conjunctions refer to raw watched patterns (logical firing); admission additionally requires both parents' effective firing on the current training case. A clamp suppresses A's output but does not rewrite its watched pattern. Raw pattern overlap is conservative for the muting ledger gate.

## Final endpoint metrics

Gross C2W is the same cycle-2 measure: sum of all right-to-wrong transitions at Phase B event boundaries, counting repeat losses after recovery, not subtracting gains (W2C). Pre-B A accuracy is 100% in every run and every diagnostic. Accuracy entries below are median per-seed percentages, with aggregate correct counts separately reported.

| Metric (full B stream) | 0 no-links | 1 exact | 2 tie-locked | 3 muting |
|---|---:|---:|---:|---:|
| Gross probe C2W (total) | 5,831 | 5,831 | 5,832 | 5,829 |
| C2W median per seed | 281 | 281 | 281 | 281 |
| Margin 0 | 2,590 | 2,590 | 2,590 | 2,600 |
| Margin 1 | 1,872 | 1,872 | 1,873 | 1,867 |
| Margin ≥2 | 1,369 | 1,369 | 1,369 | 1,362 |
| Gross W2C | 3,602 | 3,602 | 3,602 | 3,606 |
| Probe net loss | 2,229 | 2,229 | 2,230 | 2,223 |
| Held-out A post (median) | 85.80% | 85.80% | 85.75% | 85.80% |
| A drop (median pp) | 14.20 | 14.20 | 14.25 | 14.20 |
| A correct out of 20,000 | 17,202 | 17,202 | 17,201 | 17,209 |
| Held-out B final (median) | 84.95% | 84.95% | 84.95% | 84.95% |
| B correct out of 20,000 | 16,989 | 16,989 | 16,990 | 16,990 |
| Rare signed-margin (5th %ile, median), median by seed | −6, 1.25 | −6, 1.25 | −6, 1.25 | −6, 1.25 |
| Final ordinary pool (median) | 204.5 | 204.5 | 204.5 | 204.5 |
| Final ordinary pool (total frozen + provisional) | 4,072 | 4,072 | 4,072 | 4,074 |
| Frozen votes (total) | 1,513 | 1,513 | 1,513 | 1,515 |
| Provisional votes (total) | 2,559 | 2,559 | 2,559 | 2,559 |
| Expired votes (total) | 413 | 413 | 413 | 413 |
| Ordinary mute gates (total) | 1,069 | 1,069 | 1,069 | 1,069 |
| New predictive links | 0 | 0 | 1 | 6 |
| Shortcut definitions stored | 0 | 207 | 0 | 0 |
| **All active pool objects** (median) | **255** | **263.5** | **255** | **253.5** |
| All active pool objects (sum) | 5,141 | 5,348 | 5,142 | 5,149 |
| B cap exceeded | 7.790% | 7.790% | 7.785% | 7.730% |
| B headroom rejected | 8 | 8 | 8 | 8 |
| B expiry committed | 267 | 267 | 267 | 267 |
| B expiry blocked into freeze | 594 | 594 | 594 | 597 |
| B expiry blocked and deferred | 11,419 | 11,419 | 11,419 | 11,443 |
| Ledger C2W, guarded commits & settlements (A+B) | 0 | 0 | 0 | 0 |
| B events to first final count (median) | 619 | 619 | 619 | 622.5 |
| B events to sustained final count (median) | 774.5 | 774.5 | 774.5 | 821.5 |

Margin buckets use the **absolute ordinary/base score immediately before each flipped probe transition**, with the redesigned link effects disabled on that arm's contemporaneous state. They sum to gross C2W, not unique cases. A link may change a tier-1 tie at a later event even if the prior state was non-tied; thus the split is not an attribution of direct link effects. Ordinary pool counts active frozen and provisional vote switches only; all objects adds ordinary gates and redesigned link objects (a muting link and its gate count once), plus stored shortcut definitions, including stale ones. These are counts, not equal-byte storage comparisons.

### Exact equality and scoring wall time

All 20 seeds reproduce the entire cycle-2 no-links training receipts (after stripping prior evaluator-only probe fields). Arm 1's training receipts are identical to arm 0; at each of 1,001 pre-B/Phase-B evaluation checkpoints, both independent held-out banks and the probe bank were scored (2,800 inputs per checkpoint). Integer vote vectors matched exactly against ordinary evaluation on **56,056,000** case/checkpoint pairs; zero mismatch in either vote total implies equality of signed score, margin and deterministic winning answer. All 20 vote-vector stream hashes also match independently rerun arm 0; exact triggers were active on 3,293,300 row/checkpoints (5.88%, not a vacuous fallback-only test). Tests separately enumerate small truth tables, suffix additions, probation expiry, and mute-gate invalidation.

| Timing (sum over seed-local evaluation timers) | seconds |
|---|---:|
| Ordinary evaluator in arm 1 (same states, same process) | 2.368 |
| Exact shortcut evaluator | 4.221 |
| **Exact / ordinary wall-time ratio** | **1.782×** |
| Arm 0 ordinary evaluator, independent rerun | 2.488 |
| Exact / arm 0 ratio (secondary, different worker scheduling) | 1.697× |

This times scoring only, using the same grouped NumPy vote-tally engine and evaluator-local immutable-pattern caches; shortcut construction/discovery, training, ledger checks and diagnostic work are excluded. Both scorers use state memoization. It is not an end-to-end latency estimate nor a speed claim for a scalar hardware implementation. Mask dispatch, validation and exterior-row selection cost more than saved evaluation on this small, frequently changing pool.

## Paired comparisons

All differences are arm minus its same-seed arm 0. Positive C2W is worse; positive correct count is better. The exact two-sided Wilcoxon signed-rank function is unchanged from cycle 2 (zeros removed, exact sign permutation with averaged ties). No significance threshold was added to the fixed verdict lines. p values are descriptive.

| Endpoint | Arm 1 Δ total / median | Arm 2 Δ total / median | Arm 2 p | Arm 3 Δ total / median | Arm 3 p |
|---|---:|---:|---:|---:|---:|
| Gross probe C2W | 0 / 0 | +1 / 0 | 1.00 | −2 / 0 | 1.00 |
| A correct after B | 0 / 0 | −1 / 0 | 1.00 | +7 / 0 | 0.50 |
| B correct final | 0 / 0 | +1 / 0 | 1.00 | +1 / 0 | 1.00 |
| Ordinary pool objects | 0 / 0 | 0 / 0 | — | +2 / 0 | — |
| All pool objects | +207 / +11 | +1 / 0 | — | +8 / 0 | — |

| Gross C2W paired direction | 1 exact | 2 tie-locked | 3 muting |
|---|---:|---:|---:|
| Less / same / greater | 0 / 20 / 0 | 0 / 19 / 1 | 1 / 19 / 0 |

The only tie-locked admission was seed 19 (C2W +1, A correct −1, B correct +1, total pool +1). Muting admitted six links across four seeds (1, 5, 6, 9), rejected ten proposed links on zero overlap. Nonzero endpoint differences:

| Seed | Muting link count | Δ C2W | Δ W2C | Δ A correct | Δ B correct | Δ ordinary pool | Δ all objects |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | +0 | +1 | -1 | +1 | -1 | -3 |
| 5 | 1 | +0 | +0 | +0 | +0 | +0 | +1 |
| 6 | 1 | -2 | +6 | +6 | +3 | +0 | +1 |
| 9 | 3 | +0 | -3 | +2 | -3 | +3 | +9 |

Remaining seeds have no predictive link admissions or endpoint differences. All 20 paired differences and per-run counts are in [summary.json](addition_memory_links/summary.json) and [metrics.json](addition_memory_links/metrics.json).

### Matched B acquisition (cycle-2 method)

Use the highest exact held-out B correct count both members of a pair attained at or below both final counts, at each member's first attainment. All 20 pairs match for each comparison. Different paired targets make the baseline totals differ slightly between rows.

| Arm vs paired control | Median B accuracy at match | Gross C2W arm / control | A drop median pp arm / control | B events median arm / control | C2W p |
|---|---:|---:|---:|---:|---:|
| 1 exact | 84.95% | 5,604 / 5,604 | 13.45 / 13.45 | 651 / 651 | 1.00 |
| 2 tie-locked | 84.95% | 5,603 / 5,604 | 13.45 / 13.45 | 651 / 651 | 1.00 |
| 3 muting | 84.95% | 5,602 / 5,603 | 13.70 / 13.35 | 689.5 / 650.5 | 1.00 |

At matched B, muting's tiny churn reduction remains but retention is worse by the median drop measure and acquisition is later. This makes the narrow endpoint pass less compelling. The previous cycle's full vs no-links churn totals were 6,007 vs 5,831 at final B, and 5,518 vs 5,142 at their own exact-matched B targets; the current matched target is different. No comparison to old full LINK is used for the decision.

## Scoring-only diagnostic (links switched off; no relearning)

For each trained arm 2/3 trajectory, rescore every pre-B and B checkpoint with only the redesigned link effects off. Keep every ordinary switch, ordinary mute, guarded expiry/freeze, and training-path decision unchanged. This yields the same gross churn, margin split, retention and B-accuracy metrics rather than just a final-state score delta. Storage and lifecycle metrics are unchanged from the on run; turning off has no effect on the saved trained state. The rows below use the same denominator of 20 seeds.

| Endpoint | Control | Tie ON | Tie OFF | Mute ON | Mute OFF |
|---|---:|---:|---:|---:|---:|
| Gross probe C2W | 5,831 | 5,832 | 5,831 | 5,829 | 5,833 |
| Margin 0 | 2,590 | 2,590 | 2,590 | 2,600 | 2,603 |
| Margin 1 | 1,872 | 1,873 | 1,872 | 1,867 | 1,867 |
| Margin ≥2 | 1,369 | 1,369 | 1,369 | 1,362 | 1,363 |
| Gross W2C | 3,602 | 3,602 | 3,602 | 3,606 | 3,596 |
| Net probe loss | 2,229 | 2,230 | 2,229 | 2,223 | 2,237 |
| Held-out A pre (median) | 100% | 100% | 100% | 100% | 100% |
| Held-out A post (median) | 85.80% | 85.75% | 85.80% | 85.80% | 85.80% |
| A drop (median pp) | 14.20 | 14.25 | 14.20 | 14.20 | 14.20 |
| A correct / 20,000 | 17,202 | 17,201 | 17,202 | 17,209 | 17,197 |
| B final (median) | 84.95% | 84.95% | 84.95% | 84.95% | 84.95% |
| B correct / 20,000 | 16,989 | 16,990 | 16,989 | 16,990 | 16,979 |
| Ordinary pool sum | 4,072 | 4,072 | 4,072 | 4,074 | 4,074 |
| All objects sum | 5,141 | 5,142 | 5,142 | 5,149 | 5,149 |
| Rare signed-margin (5th %ile, median) | −6, 1.25 | −6, 1.25 | −6, 1.25 | −6, 1.25 | −6, 1.25 |

Differences vs control, OFF: tie Δ(C2W, A, B) = (0, 0, 0), muting = (+2, −5, −10). Thus the single tie link explains the entire endpoint difference directly. The muting path without its clamps is slightly worse on the three endpoints; the direct effect of the clamps offsets that path degradation.

| OFF trajectory exact-matched B | Median B at match | C2W off / control | A drop pp off / control | B events off / control |
|---|---:|---:|---:|---:|
| Tie | 84.95% | 5,604 / 5,604 | 13.45 / 13.45 | 651 / 651 |
| Mute | 84.95% | 5,604 / 5,595 | 13.75 / 13.70 | 686.5 / 650.5 |

Final-state ablation (rescore the **same final** trained states, ON → OFF, no more training), independently reconstructed from serialized state:

| Direct ablation | Tie | Mute |
|---|---:|---:|
| Probe correct→wrong | 0 | 14 |
| Probe wrong→correct | 1 | 0 |
| Δ A correct (OFF minus ON) | +1 | −12 |
| Δ B correct (OFF minus ON) | −1 | −11 |

This is different from trajectory churn — turning off the final muting links directly removes 14 correct probe predictions. The paired OFF trajectories show the remaining path effects. No claim that the ledger guarantees the OFF counterfactual; training was guarded with links ON.

## Reproduction, artifacts and audit

From the repository root:

```sh
.venv/bin/python -m pytest -q tests/test_addition_memory.py tests/test_addition_memory_links.py
.venv/bin/python -m training.experiments.addition_memory_links --seeds 20 --workers 4
.venv/bin/python -m training.experiments.addition_memory_links_report
```

- Grid exit 0 (80/80), report audit exit 0. [Source](../experiments/addition_memory_links.py), [independent report verifier](../experiments/addition_memory_links_report.py), [metrics](addition_memory_links/metrics.json), [summary with all paired deltas and artifact SHA-256 manifest](addition_memory_links/summary.json), and [80 trained state artifacts](addition_memory_links/) (gzip JSON; one per seed/arm; pre-B and final prediction states, link definitions, probation groups, ledger, phase-local history, mint inputs, event receipts and metrics). These are self-contained prediction snapshots; the included trainer fields are forensic, not a supported mid-stream resume format.
- Verified all 80 stream hashes against parent, all 80 event-receipt hashes against saved artifacts, 40 entire training logs for arm 0/1 against cycle 2 (excluding its evaluator-added fields), all final scalar/ledger scores at run time, and all 80 saved-state predictions via the report verifier. For the five runs with admitted predictive links, independently replayed **834** actual additions, gate commits and lifecycle transitions against every then-recorded ledger case, checking zero C2W, the link's two parent triggers, empirical lift/support, tied-case resolution and muting zero overlap. No blind-bank information is used in the admission logic.
- Focused tests: **19 passed in 1.37s**, exit 0. Five new tests cover exact totals for every input on small truth tables, post-cutoff suffix/expiry/gate changes, ordinary mute-aware exact free classification, tier lock / tied-ledger guard, real lift admission and rejection, muting zero-overlap even on an already-wrong ledger row, and clamp idempotence.
- Full repository pytest exit 2, same four pre-existing collection failures documented by cycle 2:

```text
ERROR tests/test_gate_split.py - FileNotFoundError: [Errno 2] No such file or...
ERROR tests/test_hours.py - FileNotFoundError: [Errno 2] No such file or...
ERROR tests/test_slice_deadline.py - FileNotFoundError: [Errno 2] No such fil...
ERROR tests/test_talk_saved.py - FileNotFoundError: [Errno 2] No such file or...
!!!!!!!!!!!!!!!!!!! Interrupted: 4 errors during collection !!!!!!!!!!!!!!!!!!!!
4 errors in 11.02s
```

The first three require `.github/workflows/grow.yml`, the last `training/reports/retained-skills/work-order-cases.json`. No green full-suite claim. No generation was dispatched or changed. The prior cycle already reported these missing files; this isolated experiment does not attempt to restore unrelated repository artifacts.

## Disclaimer

- **Assumptions:** exact same stream and settings means preserving the actual 25% harness shift, not imposing 30%; binary signed votes map to two nonnegative class tallies. Gross churn is end-to-end across unchanged Phase B event boundaries, with matched acquisition reported separately. Margin strata use pre-update base score magnitudes; a later tier-1 tie need not have been a tie at the prior boundary. The benefit gate uses strict paired aggregate point-estimate improvement because the request gives no minimum effect or confidence/significance bar. Accuracy medians and per-seed changes are separately visible.
- **Alternatives considered and rejected:** changing to 30% or regenerating blind banks would destroy pairing; removing cycle-2 ordinary mute gates would alter the common learning mechanism; using expirable provisional parents for persistent predictive links would require a new link-lifecycle guard when a parent expires, confounding the link redesign. Frozen parents are stable but reduce candidate coverage. Allowing raw link votes to override nonzero margins would violate tier lock. Repeated subtraction for multiple clamps would violate zero-clamp semantics. Using a stale shortcut after gate change/expiry or summing overlapping shortcuts would risk incorrect tallies; the chosen implementation uses one valid shortcut and ordinary fallback. Using a full scoring pass with precomputed full-row masked contributions would fail to test actual skipping; this evaluator computes masked contributions only outside trigger rows.
- **What could be wrong:** switch-pair admission is deliberately conservative and only one tie link and six muting links were accepted. This limits evidence: the result does not establish that other legitimate pairing, support, parent-lifecycle policies or multiclass scoring would behave alike. The baseline has pre-existing mute gates, so this is the marginal gain of redesign over that baseline. Muting targets numeric +1 switches only; symmetrically targeting negative-class votes would be another experiment. Raw trigger overlap is conservative but might reject useful links. A ledger of observed rows is not protection of unseen cases; no ledger capacity eviction was exercised. Off diagnostics are counterfactual scoring rather than a counterfactual training run; they separate aggregate path/direct effects but not all causal interactions. Exact equality is guaranteed by immutable pattern classification and invalidation assumptions, tested on the full specified evaluation stream, not by brute-force enumeration of all 2^64 inputs. Timing is sensitive to cache hits, worker contention and pool size; it excludes discovery and is not hardware latency. All p values are nominal. A gain of 7 retained answers and 1 newly correct B answer across 20,000 each is negligible evidence, and the matched-B retention median worsens.
- **Evidence that would change the approach:** any nonzero exact vote discrepancy, including after expiry or gate changes, kills the shortcut; reproducible speedup at substantially larger pools under a matched uncached or hardware scoring benchmark would justify reconsidering its performance. Any correct ledger row lost in an actual link, ordinary commit or lifecycle transition would invalidate the guard, regardless of held-out metrics. Reproducing muting's churn advantage and a practically meaningful benefit on independently drawn seeds/banks, with paired uncertainty and matched B retention, would justify expanding it; negative replication would kill it. A prespecified test allowing provisional parents under a fully audited lifecycle or symmetric targets could test whether stringent admission is the bottleneck. If "better" is required to be statistically defensible rather than a literal point-estimate gain, the current muting evidence does **not** clear that bar.
