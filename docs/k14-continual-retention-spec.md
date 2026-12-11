# K14 · Continual retention with a fixed replay budget

> **Historical design.** The [K14-F build and run instructions](k14-f-reservoir.md) supersede this proposal on this branch.

**Can one binary learner match growing replay on A, B and C after learning D?** Screen two policies on A → B → C → D. F shares a fixed reservoir across tasks. X adds a renewable switch mask. Advance X only if support-based placement also beats F and random placement. A pass earns a longer stream test. Four tasks cannot establish indefinite retention.

## Evidence and scope

The [December 11 digest](../workspace/hivemind-record/STATE-DIGEST.md) reports 97.9–100% A retention with K9 replay versus 2–6% bare at micro scale. At width 192, [K11b](../training/experiments/CORE_K11B.md) (`6ac3084`) improved A bits per byte (bpb) over ordinary and control replay on all three seeds. For seed 101, replay scored 2.7319 versus 2.8136 ordinary and 2.7846 control. Promotion awaited reconciliation at the digest cutoff. Its 4,096-slot reservoir supplied an extra 64-window update every 16 B ticks, reusing the schedule tick.

[K13](../training/experiments/CORE_K13.md) (`a892d07`) instead mixes four old windows into 64 fresh ones per update. Use that clock throughout K14. K13 specifies a fixed top eighth after A, with 400 A and 512 B updates. Its 0.640 CPU-hour projection covered that design. The digest records the run in flight. R6's 95.83% switch-only recovery used an oracle at width 64 after three updates. It motivates testing placement but gives no long-horizon guarantee.

Respect the [ledger](../workspace/hivemind-record/LEDGER.md). Exclude keyed Q1/K2 lookup (24), RawGate (32), guarded addition, links, dose steering and the old write-gate (34). There is no retrieval at inference, task head, second model, answer oracle or panel feedback.

## One paired stream

- Freeze seeds **101, 202, 303, 404, 505, 606, 707, 808**. One deterministic CPU thread, FP32 compute, K1 `736ec1b` Tiny, width 128, three layers, four heads, vocabulary 256. Keep synchronous MuonBiVote, orthogonalized votes, γ = 0.98, τ = 64, AdamW, scales, offsets and governor. The 589,824 binary switches have int16 evidence. Include all floating state in memory accounting.
- Verify [K11's manifest](../training/experiments/core_k11_corpus_manifest.json), archive and all 18 members with `k13.data.verified_data`. In that ZIP take `gutenberg/<name>.txt` for the first four strict UTF-8 books of at least 466,292 bytes excluding K11's reserved distractor `austen-sense`. No transcoding, filtering, seams or deduplication. D here is a new task.

| Task | Member stem | Updates | Global endpoint | Data RNG offset |
|---|---|---:|---:|---:|
| A | austen-emma | 400 | 400 | 10000 |
| B | austen-persuasion | 112 | 512 | 20000 |
| C | bible-kjv | 112 | 624 | 70000 |
| D | edgeworth-parents | 112 | 736 | 80000 |

Per document use bytes `[0,408005)` for training and `[408005,466292)` for evaluation. Initialize one Python `Random(seed+offset)` per task and arm. For each ordinary batch call `randrange(407997)` 64 times to sample starts with replacement. Each nine-byte occurrence supplies eight causal next-byte labels. Average cross-entropy over **all** positions and rows of the combined batch. One optimizer and schedule step per batch, `total=736`, `done=tick/736`. Never reset at a boundary.

Use the [K14 adapter](../training/experiments/k14_contract.py) for four sources, batch widths and clock. Leave K13's A/B restrictions and 912-step preset intact. Train A once per seed. Fork the A400 checkpoint into serial fresh workers in `NRLFXH` order, left-rotated by zero-based seed index modulo six. Preserve gradients, counters, optimizer, installed switches, governor, modes and all training RNGs. Restore identical ordinary tapes. Fork the same A reservoir and insertion RNG only to replay arms. Reconstruct current-task inputs independently of replay draws. Discard past training sources at each transition. Only the evaluator retains panels. Use external tapes for C and D. Hash their states, replay RNGs, reservoir bytes, counts, mask and tie RNG alongside the engine digest at forks and probes. Abort on divergence from expected state.

## Intervention at each task boundary

All replay arms run Algorithm R separately on the **actual fresh draws** of the current task. Fill 4,096 nine-byte slots, then for occurrence n (one-based) replace slot `j=randrange(n)` if j < 4,096. Stage without reading until close. Never insert replays. Use separate continuous Python RNGs seeded with seed plus 30000 for insertion, 40000 for uniform slot draws with replacement and 60000 for mixing. Build and charge the final D boundary too.

| Arm | Old rows appended per B / C / D update | Protection during the next task |
|---|---|---|
| N · naive | 0 / 0 / 0 | None |
| R · plain replay | 4 / 8 / 12 | Freeze one reservoir per completed task. Draw four from each in chronological order. |
| L · static lock | 0 / 0 / 0 | Permanently union a fresh top eighth at each close. |
| F · candidate 1 | 4 / 4 / 4 | Draw from one fixed history reservoir. No locks. |
| X · candidate 2 | 4 / 4 / 4 | Same history as F, plus support-ranked mask renewal. |
| H · sham | 4 / 4 / 4 | Same history as X. Apply X's quota formula on H's own state, sampling uniformly within each eligible set. |

### Fixed history in F, X and H

Adopt A's reservoir. At the end of task t ≥ 2, visit history slots in ascending order. Replace slot j with current slot j iff `mix.randrange(t)==0`. Free staging. Each past task has expected share `(1/(t−1))·(1−1/t)=1/t`, despite unequal lengths. Individual tasks can vanish. Log realized shares offline. F/X/H see identical replay bytes. B also matches R. At D, R stores 12,288 old windows and reads 12 per step. F/X store 4,096 and read four. Across B–D that is 1,344 replay draws versus 2,688.

### Switch allocation in L, X and H

Start with empty masks. After each final task probe, visit matrices in trainer order, then current bit b = 0, 1. For group size n let k = floor(n/8). Rank by descending signed int16 support `(2b−1)·evidence`. Sample cutoff ties uniformly from ascending flat indices using one continuous `Random(seed+55000)` per ranked arm. H samples without replacement using seed + 50000.

- L keeps all incumbents and takes the best min(k, free count) previously free switches per group. The first close reproduces K13’s rule. At fixed group sizes roughly three eighths are unavailable during D, approaching saturation after eight closes.
- X retains the highest-scoring min(floor(k/2), incumbent count) incumbents. Fill the remaining quota from previously free switches, up to availability. Release all remaining incumbents without immediate reselection. H draws incumbents first, then free switches. Log realized counts by group because X and H can diverge. Replace the sole packed mask. At least seven eighths remain writable.
- During training use K13 `PackedPolicy` with `accepted=~mask`, `rejected=False`. A veto retains clamped evidence and adds no flip, reset or governor flip count. Scales and offsets keep learning.

## Readout and frozen decision

For each held-out panel, occurrence j = 0…4095 starts at `408005+floor(58279·j/4096)`. Use the final prediction, lowest-byte ties and finite double log-softmax. Report top-1 fraction and mean negative log₂ probability. Probe the incoming task before training and 16 steps before its end. At each end probe all seen tasks. Read B's initial panel once at the shared fork. Require unchanged state and RNG hashes around every probe.

For arm m write p(j,i) for full-panel accuracy on i after j and b(i) for bpb immediately after learning i. Report all ten cells, final four-task mean and forgetting `p(i,i)−p(D,i)` for each old task. Define O as the mean of p(D,i) over A/B/C. Freeze A occurrences wrong initially and correct at both A384 and A400. Q is the fraction of these IDs correct after D. Report analogous within-arm cohorts for B/C diagnostically. Full panels credit newly correct answers. Q checks that specific early acquisitions survive. Report empty diagnostic cohorts as unavailable.

Require ≥128 acquired A IDs and ≥32 of those lost by N at D **per seed**, plus mean N bpb reduction from entry to exit ≥0.05 separately for B, C and D. Otherwise the scientific result is inconclusive. These count floors halve K13's thresholds to match the smaller panel.

Compute each contrast **within seed** for m = F and X. Fractions below use 0.01 for one percentage point.

| Paired statistic, higher is better | Minimum |
|---|---:|
| O_m − O_N | +0.005 |
| O_m − max(O_R, O_L) | −0.005 |
| Worst p_m(j,i) − p_R(j,i) over all six i earlier than j | −0.015 |
| Q_m − Q_N | +0.030 |
| Minimum b_N(i) − b_m(i) over B/C/D | −0.020 bpb |
| Minimum p_m(i,i) − p_N(i,i) over B/C/D | −0.005 |
| X only, O_X − max(O_F, O_H) | +0.0025 |

Use eight equally weighted seed effects, bounds `mean ± 2.3646242516·sample_SD/√8` (t₇, one-sided 97.5%, two candidates). Constant rows have zero radius. No pooling occurrences across seeds. The current-task lines guard against stalled learning. The worst old-task difference catches a temporary collapse that disappears at D. X must earn its extra memory against F and beat its sham. This screen tests retention under a resource limit, with no claim of source specificity.

1. **KILL** for a verified candidate cost breach, even if the run stops. Otherwise mark a broken control, missing pair, interrupted comparison or insufficient signal **INCONCLUSIVE**.
2. On qualified data **PASS** when every lower bound meets its line. **KILL** if any upper bound falls strictly below its line. All other outcomes are **INCONCLUSIVE**.
3. Report both verdicts. Advance X if it passes, else F if it passes, else neither. No seed replacement, tuning or fallback.

## Resource contract

Charge sampling, all reservoir operations including A preparation, masks, staging, updates and boundary work. Exclude common A learning, harness I/O, probes and checkpoint transport equally from the paired wall comparison. Include **everything** in job CPU and RAM. Require each candidate's summed charged wall ≤1.20× N, equal optimizer counts, and each candidate peak below 1,000,000,000 bytes and at most 50,000,000 bytes above paired N. Compare integer nanosecond sums. Attribute shared A preparation time once to each replay arm. For each arm use the larger of its worker peak and the shared A worker peak.

F needs 73,728 raw bytes including staging. X adds 73,728 mask bytes. Retain fixed RNG state and a 64-bit task count. Keep no growing task index. Assert the two-buffer limit, at most four old rows per step and at most 73,728 locked switches for candidates. Any excess fails the cost contract. Boundary work is O(4096 + switches) using partition. Count temporary tensors, Python objects, trainer and supervisor. Reuse K13's patched Linux tree meter (20 ms, procfs and wait4, live plus reaped CPU, zero swap). Enter `k14_contract.supervised_job()` once in the coordinator before pre-flight. It sets the process-local job guard to 9,000,000,000 bytes with inherited address-space limits. Run fresh workers serially. Abort on unreadable live measurements. The wrapper sets `Budget(hard_seconds=3600,reserve_seconds=60)`. Stop and reap workers at 3,540 CPU or wall seconds. Never reach 10 GB or exceed one CPU-hour.

The eight seeds require `8·(400+6·336)=19,328` updates, `8·(4+6·14)=704` panels, 56 workers and at most 192 arm boundaries. Before launch benchmark the actual host, unscored. Time eight updates per arm at its maximum width with sampling and logging, a full panel with checks, cold start including verification and checkpoint I/O, and full reservoir/mask closes. Discard pilot state. Count all validation and pilot time as incurred. Project CPU and wall time separately using the same counts.

```
incurred + 1.10 × (19328 × update + 704 × panel + 56 × startup + 192 × close)
```

Use worst observed component seconds in `projected` and require `may_launch` to return true. Example allowances (80 incurred, 0.110, 0.65, 2.5, 0.125) give **3,102.448 CPU-seconds**. A local one-thread Xeon 8573C sizing fixture peaked at 357,609,472 bytes and observed ≤0.077 CPU-seconds/update. This is a planning estimate. Block launch above 3,240 projected seconds on either clock, on swap, a failed test or a memory stop.

## Executable pre-flight

From the branch root with CPU Torch and NumPy, use the [pinned ZIP](../training/experiments/CORE_K11_CORPUS.md). This command assumes the K11 reproduction path.

```sh
K13_ARCHIVE=/tmp/k11-gutenberg.zip python -m unittest discover -s tests -p 'test_k1[34]_preflight.py' -v
```

Require all 17 K13 and 11 [K14 tests](../tests/test_k14_preflight.py), zero skips. Run under the same job budget. The future screen runner must import the tested primitives and refuse launch on failure. This command runs fixtures only.

- `test_sources_and_panels`, `test_tapes` check pins, corruption, split crossings, four panel digests and independent ordinary draws.
- `test_replay`, `test_capacity` check replay provenance and widths, deterministic replacement, 64 closes, static saturation and bounded turnover.
- `test_signed_ties`, `test_replacement_and_deferral`, `test_fork_and_widths` check K13 identity at A, quotas, a forced crossing, packed bytes, identical restores, probe purity and all four batch widths.
- `test_effects`, `test_lines`, `test_fail_closed`, `test_budget` exercise worst cells, equality, straddling, kills, missing pairs, timing and RAM. K13 adds live child allocation and exit races.

Write one immutable run directory with revision, environment, source hashes, preset, per-seed/arm JSONL and a recomputed summary. Include ordinary/replay hashes and counts, mask churn and ties, vetoes, committed flips, clocks, loss, correctness bitsets, bpb, CPU, wall, peak bytes, all paired bounds and reasons. Reject mismatched tapes, missing cells, nonfinite scores or broken clock/flip identities before reduction.
