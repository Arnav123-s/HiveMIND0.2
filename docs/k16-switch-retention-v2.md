# K16 · Restoring switch patterns without task labels at inference

**Frozen design for a CPU screen.** Can a learner recover what it learned from Austen after training on Melville, the King James Bible and Edgeworth? K16 knows when training tasks change. At prediction time it gets only a byte prefix. It reconstructs up to three earlier switch patterns with today's floating parameters and weights each by how well it predicted the prefix.

## Why restore a pattern?

[State digest](../workspace/hivemind-record/STATE-DIGEST.md) predates the December 11 returns in `hivemind-team/sessions/`. Use the later measurements.

- `core-k13-switch-retention/k13-run3-return-2026-12-11.md` (pin `7ba02f8`). After 512 B updates at width 128, restoring A switches recovered 58.00% of natural losses, **+53.64 percentage points over sham** (lower bound +45.31). Recovery passed. The top-eighth lock gained 0.10 points over the better of ordinary training and sham locking. Its upper bound of 1.02 fell below the 3-point floor. The lock was killed.
- `core-k14-f-reservoir/k14-f-screen-return-2026-12-11.md` (pin `4290e582`). Fixed replay F was INCONCLUSIVE. The anchor gain averaged 2.439 points against 3 required. On old tasks F beat ordinary training (N) by 0.760 points on average. The lower bound was +0.214 against +0.5 required. Plasticity cleared every line.

K13's evaluator knew to restore A. That recovered behavior may depend on many switches acting together. A support ranking can miss those interactions. Packing the entire pattern preserves the option to read it later while every switch keeps learning. K16 tests whether a short prefix can identify when that pattern helps. The [ledger](../workspace/hivemind-record/LEDGER.md) exclusions stand. No locks, flip vetoes, evidence gates, dose steering, added votes, links, keyed Q1/K2 memory, learned retrieval or bank calibration. The convex mixture affects predictions only.

## S · switch restoration at read time

Train exactly as F. Immediately **after** the next task's entry probe and **before** its first update, pack the preceding endpoint's 12 `bi.state` matrices in trainer order, C-flat, little bit first. Store the newest frame first, then its XOR with the preceding frame, then the previous XOR if present. Evict any older delta. The first insertion stores only A. During D the tuple is

$$
(C,\ C\oplus B,\ B\oplus A).
$$

Decode by cumulative XOR. D stays live through its exit probes. On E entry, advance to $(D,D\oplus C,C\oplus B)$ after probing. Fixed-width XOR needs no sparsity assumption and saves no bytes over packing three snapshots. It makes each boundary's changes reversible and auditable. Retention beyond three prior tasks remains open. No past float state, optimizer, evidence or task identifier travels with the bits.

For live view 0 and each decoded view $j=1,\ldots,h$, use current row parameters

$$
W^{(j)}_{rc}=\exp(\text{log\_a}_r)\,b^{(j)}_{rc}+\beta_r .
$$

Share the current embeddings, norms and remaining parameters. Override only QLinear weights via `torch.func.functional_call` under eval/no-grad. Rebuild at each probe, discard on return and restore mode. Never write the trainer or its installed cache.

For bytes $x_0,\dots,x_8$, let $p_{jt}$ be view $j$'s distribution for $x_{t+1}$ given $x_0,\dots,x_t$. For $h=0$ return live. Otherwise give live half the prior and each old view $1/(2h)$. For $t=0,\dots,7$ use

$$
w_{jt} \propto \pi_j \prod_{u=0}^{t-1}p_{ju}(x_{u+1}),
\qquad
p_{St}(y)=\sum_j w_{jt}\,p_{jt}(y).
$$

Normalize over views in FP64 log space. Reset per window. Predict before observing the next byte. For example, during D, A starts at 1/6. If A gives the visible prefix nine times the likelihood assigned by each other view, A's weight rises to 9/14 for the next prediction. The window likelihood telescopes to the prior mixture of whole-window likelihoods, so S loses at most **one bit per window** to live F. That bound permits 0.125 bpb of damage and guarantees nothing about top-1. Short, ambiguous prefixes or drift in shared floats can still defeat S.

## Paired stream and controls

Extend [K14-F](k14-f-reservoir.md) at `28d1624` using [its adapter](../training/experiments/k14_contract.py). Verify K1, the K11 manifest, Gutenberg ZIP and all 18 shards. Use these four distinct sources verbatim. Enforce Melville for B, rejecting the older two-Austen fixture.

| Task | Member stem | Updates | Exit tick | Fresh RNG offset |
|---|---|---:|---:|---:|
| A | austen-emma | 400 | 400 | 10000 |
| B | melville-moby_dick | 112 | 512 | 20000 |
| C | bible-kjv | 112 | 624 | 70000 |
| D | edgeworth-parents | 112 | 736 | 80000 |

Seeds **101, 202, 303, 404, 505, 606, 707, 808**. One deterministic CPU worker per seed, serial. Train A once. Restore A400 exactly for N, R, F in `NRF` order rotated left by zero-based seed index modulo three. Check gradients, optimizer, counters, governor, clocks, modes and RNG digests. Only R/F receive A's reservoir and insertion tape.

Use Tiny width 128, three layers, four heads, vocab 256, FP32, int16 evidence, synchronous orthogonalized MuonBiVote, γ=0.98, τ=64, AdamW rates 0.001/0.0003 and active governor. Base vote rate $12-10.5\min(t,400)/736$ at one-based tick $t$. No resets. Per task `Random(seed+offset)` draws 64 starts via `randrange(407997)` per update from bytes `[0,408005)`. Take one update on mean cross-entropy over all eight causal targets of every nine-byte row. Release completed training sources.

| Readout | Intervention |
|---|---|
| N | 64 fresh rows only. |
| R | K14-F's growing control. Append four rows total sampled uniformly with replacement over concatenated prior 4,096-slot reservoirs. |
| F | Live null. Append four rows from K14-F's single 4,096-slot history. |
| S | Apply the causal mixture above to the same F updates and replay bytes. |
| H | Same mixture, randomized restorations. |
| U | Use S's genuine views with fixed prior weights at every position. |

R and F stage 4,096 slots per task with Algorithm R on fresh occurrences only. Fill sequentially. For occurrence n beyond 4,096, draw j uniformly from 0 through n−1 and overwrite j only if j < 4,096. Use continuous insertion and replay RNGs seeded at seed +30000 and +40000 respectively. Freeze each R bank. F adopts A. At each subsequent close, including D, visit slots in ascending order. Draw once per slot from a continuous `Random(seed+60000)` and replace that slot from the same staging index when `randrange(task_number)==0`, counting B as 2. Replay with replacement. Each replay path sees **1,344** old rows across B–D. R and F must match byte for byte during B.

Compute F/S/H/U on one immutable state with a shared live forward. For H use [K13 diagnostic_sham](../training/experiments/k13/engine.py) from live to each decoded target with horizon `1000000 + 4*tick + age`, newest age 1. Uniformly resample changed positions without replacement per matrix and live bit, matching both directional counts and final density. Verify hashes. S must beat both a potentially damaging sham and untouched F. U tests whether adapting the weights adds value. No readout receives panel identity, task labels, loss IDs, future bytes or another row's state.

## Frozen decision

For each book use 4,096 held-out windows in `[408005,466292)` starting at $408005+\lfloor58279j/4096\rfloor$ for $j=0,\ldots,4095$. Score **32,768** predictions in window-major order, lowest byte on ties, finite double log probabilities. Probe incoming at entry and 16 updates before exit, then every seen task at exit. Keep correctness bitsets and mean negative log₂ probability (bpb).

Write $P_X(DA)$ for readout X's top-1 fraction on A after D. $O_X$ averages DA, DB, DC equally. Freeze IDs (8 × window index + position, both zero-based) wrong at A entry and correct at A384 and A400. $Q_X$ is their correct fraction at DA. $Z_X$ is correctness on the subset F loses at DA, fixed across readouts. Report recovered and newly broken IDs separately. A high rescue rate can coexist with net harm.

Require all eight complete paired seeds. Each needs ≥128 acquired IDs and ≥32 losses each for N and F. N's mean entry-to-exit bpb reduction must be ≥0.05 separately on B, C and D. Test each listed comparison separately within seeds. Accuracy floors are absolute fractions.

| Contrast | Lines | Minimum |
|---|---:|---:|
| $O_S-O_X$ for X in N, R, F, H | 4 | +0.005 |
| $O_S-O_U$ | 1 | +0.001 |
| $Q_S-Q_N$ | 1 | +0.030 |
| $Q_S-Q_F$ | 1 | +0.010 |
| $Z_S-Z_H$ | 1 | +0.050 |
| $P_S-P_R$ at BA, CA, CB, DA, DB, DC | 6 | −0.015 |
| $P_S-P_N$ at BB, CC, DD | 3 | −0.005 |
| Exit bpb N minus S on B, C, D | 3 | −0.020 |

Keep K14-F's anchor, current-task and individual old-task protections. Require an extra half point over R to justify the read cost. If F loses 20% of the cohort, five points of extra rescue on those losses yield one cohort point before collateral damage. If S only beats H, it cannot pass. If U matches S precisely enough to rule out 0.1 points of benefit, kill the routing claim even if restoration helps.

Per line use the paired mean and sample SE = SD/√8. Set lower = mean − 2.3646242516 SE, upper = mean + 4.594638202685227 SE (Student t₇, one-sided 0.025 for the conjunction, 0.025/20 for any kill). No pooling predictions as independent trials.

- **PASS** only if every lower bound meets its floor and all costs qualify. Advance to a longer stream.
- **KILL** if any upper bound is strictly below its floor on valid data. Any verified candidate cost breach independently kills, even on interruption.
- **INCONCLUSIVE** otherwise, including weak signal, missing pairs, broken controls, nonfinite scores or job stops without a proven breach. No retuning, fallback arm or seed replacement.

## CPU and memory envelope

**Zero GPU.** Each frame takes 589,824 bits = 73,728 bytes. Three frames (221,184 bytes) plus F's two 4,096 × 9 buffers have a **294,912-byte payload** including staging. The live trainer stores switch tensors as FP32. Three temporary FP32 weight sets cost 7,077,888 bytes, doubled with H. Serve S in at most four forwards per batch of 64 windows. Discard logits per batch. Count trainer, full fork, floats, gradients, optimizer, RNGs, metadata, scratch, controls and supervisor in actual RSS.

Candidate cost limits apply to each shared A and F/S phase (<1,000,000,000 bytes each), and per seed F/S child peak minus N child peak (≤50,000,000 bytes). Sum integer wall nanoseconds across seeds. Require S/N ≤1.20 for B–D training including sampling, replay, staging, closes and all frame captures. Charge A replay preparation once in A–D totals. Separately require S/N ≤5.00 over DA–DD inference, including reconstruction, live forward, posterior and scoring. Time S before U/H within each batch. Count every control in job time and the full F/S phase in its RSS.

**Work per screen.** Eight workers, 5,888 updates of 64 rows and 5,376 of 68. Per seed, four shared panels and 14 each for N/R give 32 plain panels. F/S/H/U share 14 panels at depths 1/2/3 in counts 4/5/5 (entry C still has depth 1, entry D depth 2). Each costs $1+2h$ forwards per batch. Total **832 panel forwards**. Budget 112 boundaries including A, N's empty close, nine B–D closes and three captures per seed.

**Planning estimate** from [K14-F component costs](../training/experiments/K14_F_LOCAL_RECEIPT.json) with these counts, 1.40× per combined-panel forward, the original 10% reserve, then scaling each clock by K14-F Colab actual/local projection (3673.59/2699.00 CPU, 2923.42/2212.13 wall) plus 120 s for extra pilot and shutdown. Round up to **4,387 CPU s (1.22 h), 3,506 wall s**. On one Xeon 8573C thread (Torch 2.15.0+cpu), one synthetic 4,096-window panel at width 128 with 25% expected switch changes took 0.513 s live, 2.291 s S at depth three and 4.452 s with controls. Whole sizing job peak was 445,243,392 bytes. These are sizing checks only.

**Launch gate.** Use K14-F's Linux tree supervisor, one thread, 20 ms procfs samples and wait4. Stop and reap on swap, unreadable meters or reaching 9,000,000,000 bytes. Hard limits are **5,400 CPU s (1.5 CPU-h) and 4,200 wall s**. Reserve the last 60 s on both clocks for shutdown. Charge setup, tests, pilot, audits, logging and monitor CPU. Short RSS spikes can escape phase sampling.

Run the unscored seed-101 A/N pilot (≥64 A losses and D gain ≥0.10 bpb), eight real B steps each for R/F, full closes and one full synthetic combined panel per depth. Use independent 25%-flip copies for timing. Discard pilot state. For each clock project incurred plus 1.10 times

```text
5888 u64 + 5376 u68 + 256 plain + 32 h1 + 40 h2 + 40 h3 + 112 boundary + 8 worker
```

Use count-weighted arm medians for updates and median plain panel, measured combined panels including all controls, slowest boundary and residual startup/restore/audit per worker. Include monitor overhead. Refuse launch if projected CPU exceeds 5,340 s, wall exceeds 4,140 s or any guard fails. Apply the reserve to the live watchdog too.

## Executable preflight

Use the [K16 branch](https://github.com/Arnav123-s/HiveMIND0.2/tree/core/k16-switch-retention-v2) root on Linux with Python 3.11+, CPU PyTorch and NumPy. Fetch the [pinned ZIP](../training/experiments/CORE_K11_CORPUS.md) once. The screen must repeat this discovery in a supervised child.

```sh
export K13_ARCHIVE=/tmp/k11-gutenberg.zip
curl -fLsS https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/gutenberg.zip -o "$K13_ARCHIVE"
python -m unittest discover -s tests -p 'test_k1[346]*preflight.py' -v
```

Require **50/50, zero skips**. The 41 inherited checks cover pins, authors, splits, tapes, replay dose, forks, clocks, scoring, log tampering and live resource stops. [Nine K16 checks](../tests/test_k16_preflight.py) exercise the [reference contract](../training/experiments/k16_contract.py).

- `test_ring_and_eviction`, `test_switch_only_and_null`, `test_sham_directions_and_rng` verify 64 transitions, K13 installation parity, next-update identity and matched edits.
- `test_future_and_other_windows_hidden`, `test_sequential_identity_and_bound` check suffix isolation, independent posterior arithmetic and the one-bit bound.
- `test_losses_net_rescue_and_six_cells`, `test_all_lines_and_multiplicity`, `test_invalid_incomplete_and_cost_priority`, `test_counts_and_launch` check denominators, signs, equality, uncertainty, missing data and resource edges.

**Local verification.** All 50 passed under supervision with zero skips, exit 0, 17.29 CPU s, 29.23 wall s, 568,254,464 bytes peak and zero swap. No scored K16 run.

A scored runner must extend K14-F's worker, meter and auditor to the three trajectories. Save revision, pins, environment, step/tape hashes, frame and sham hashes, directions, probe-state digests, bitsets, bpb, timings, peaks and paired bounds. Independently rebuild the tapes and contrasts from logs. Reject state mutation or missing evidence before reduction.
