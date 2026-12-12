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

Seeds **101, 202, 303, 404, 505, 606, 707, 808**. Five fresh single-thread CPU workers per seed, serial. Train A once. Restore A400 exactly for N, R, F in `NRF` order rotated left by zero-based seed index modulo three. Check gradients, optimizer, counters, governor, clocks, modes and RNG digests. Only R/F restore A’s reservoir and insertion tape. A fifth worker evaluates the controls after every training worker exits.

Use Tiny width 128, three layers, four heads, vocab 256, FP32, int16 evidence, synchronous orthogonalized MuonBiVote, γ=0.98, τ=64, AdamW rates 0.001/0.0003 and active governor. Base vote rate $12-10.5\min(t,400)/736$ at one-based tick $t$. No resets. Per task `Random(seed+offset)` draws 64 starts via `randrange(407997)` per update from bytes `[0,408005)`. Take one update on mean cross-entropy over all eight causal targets of every nine-byte row. Release completed training sources.

| Readout | Intervention |
|---|---|
| N | 64 fresh rows only. |
| R | K14-F's growing control. Append four rows total sampled uniformly with replacement over concatenated prior 4,096-slot reservoirs. |
| F | Live null. Append four rows from K14-F's single 4,096-slot history. |
| S | Apply the causal mixture above to the same F updates and replay bytes. |
| H | At DA, replace only A’s pattern with a matched sham under S’s genuine posterior. |
| U | Mix the genuine views at fixed prior weights. |
| L | Leave out the evaluated book’s archived view and renormalize the remaining causal weights. |

R and F stage 4,096 slots per task with Algorithm R on fresh occurrences only. Fill sequentially. For occurrence n beyond 4,096, draw j uniformly from 0 through n−1 and overwrite j only if j < 4,096. Use continuous insertion and replay RNGs seeded at seed +30000 and +40000 respectively. Freeze each R bank. F adopts A. At each subsequent close, including D, visit slots in ascending order. Draw once per slot from a continuous `Random(seed+60000)` and replace that slot from the same staging index when `randrange(task_number)==0`, counting B as 2. Replay with replacement. Each replay path sees **1,344** old rows across B–D. R and F must match byte for byte during B.

### Identifying restoration

F and S share the live forward. The predictor never receives a book, panel ID, target age or correctness label. Log **every** pre-prediction posterior in little-endian FP64, window × position × view (live, newest first), with a SHA-256 per panel. With no archive the weight is exactly one.

Only the offline evaluator knows which view to remove. On BA, CA, CB, DA, DB and DC compute U and L from the existing expert log probabilities, with **zero additional forwards**. Remove ages 1, 2, 1, 3, 2 and 1 respectively. For omitted age $a$, use $w_j/(1-w_a)$ for $j\ne a$, normalized in log space. This preserves relative prior odds. L at BA equals F. At DA it retains live, C and B, so generic ensembling or rejecting Austen cannot establish restoration.

At DA, use [K13 diagnostic_sham](../training/experiments/k13/engine.py) from live to A with horizon `1000000 + 4*tick + 3`. Match both directional counts and density per matrix. Hold the other three distributions and **all genuine S weights** fixed while substituting the sham probabilities for A. Recomputing H’s posterior would eject the scrambled expert almost immediately. This intervention isolates content at matched exposure. The live and coherent omission controls guard against winning merely by damaging H. Record hashes and directions.

## Frozen decision

Each book has 4,096 held-out windows in `[408005,466292)` starting at $408005+\lfloor58279j/4096\rfloor$. Score all 32,768 predictions in window-major order, lowest byte on ties, finite double log probabilities. Probe incoming at entry and 16 updates before exit, then every seen task at exit. Keep correctness bitsets, prediction hashes and mean negative log₂ probability (bpb).

$P_X(DA)$ is X’s accuracy on A after D. $O_X$ averages DA, DB, DC equally. Freeze prediction IDs (8 × window index + position) wrong at A entry and correct at A384 and A400. $Q_X$ is their correct fraction at DA. $Z_X$ is accuracy on the subset F loses there. Report recoveries and newly broken IDs separately.

Require all eight complete pairs in order. Per seed require ≥128 acquired IDs, ≥32 losses each for N and F, and **100 × F losses ≥ 3 × acquired**. N’s mean entry-to-exit bpb reduction must reach 0.05 separately on B, C, D. Require matching bits, predictions and bpb across shared probes and between R and F at early_B, BA, BB and entry_C.

| Within-seed contrast | Lines | Lower limit required |
|---|---:|---:|
| $O_S-O_X$ for X in N, R, F | 3 | ≥ +0.005 |
| $O_S-O_U$ | 1 | ≥ +0.001 |
| $P_S-P_H$ at DA | 1 | ≥ +0.005 |
| $P_S-P_L$ separately at DA, DB, DC | 3 | **> 0** |
| $P_S-P_U$ separately at DA, DB, DC | 3 | ≥ +0.001 |
| $Q_S-Q_N$ | 1 | ≥ +0.030 |
| $Q_S-Q_F$ | 1 | ≥ +0.010 |
| $Z_S-Z_H$ | 1 | ≥ +0.050 |
| $P_S-P_R$ at BA, CA, CB, DA, DB, DC | 6 | ≥ −0.015 |
| $P_S-P_N$ at BB, CC, DD | 3 | ≥ −0.005 |
| Live plasticity, exit bpb N minus F on B, C, D | 3 | ≥ −0.020 |
| Mixture tax, exit bpb F minus S on B, C, D | 3 | ≥ −0.100 |

Keep the 50/50 prior. A 0.25 bpb live advantage can itself cost S about 0.085 bpb. The 0.100 allowance admits that specialization while remaining stricter than the 0.125 worst case. The **retention verdict** uses the first 20 bounds, including S’s own floors over F. A plasticity miss can block advancement without killing retention. Require the routing contrasts for each final old book so gains on the Bible cannot hide a miss on Austen.

For each of **29** lines take the paired mean and sample SE = SD/√8. Lower = mean − 2.3646242516 SE. Upper = mean + 4.9146334976266 SE (Student t₇, one-sided 0.025 for the conjunction and 0.025/29 for any kill). No pooling predictions as trials.

1. **INCONCLUSIVE** for missing evidence, invalid controls, nonfinite scores, weak signal or interruption. Check validity before any peak or time comparison. Only an independently audited `verified_breach=True` can override invalidity. The runner can certify an absolute or relative memory breach from a completed audited seed.
2. **KILL** on valid data for a cost breach or any upper bound strictly below its floor.
3. **PASS** only when all lower limits qualify and costs pass. Otherwise **INCONCLUSIVE**, including an exact L tie. No seed replacement or tuning.

## CPU and memory envelope

**Zero GPU.** Three 73,728-byte frames plus two 4,096 × 9 replay buffers including staging give **294,912 bytes**. Three temporary FP32 weight sets cost 7,077,888 bytes. Count full process peaks, including trainer, fork, scratch and allocator overhead. Require both A and F/S below 1,000,000,000 bytes and F/S minus N ≤50,000,000 bytes per seed. Use each fresh child’s procfs and wait4 peak. The controls’ process counts only toward job costs.

Use integer wall nanoseconds summed across seeds. Require **S/N ≤1.20** for B–D training. Both paths include fresh sampling, staging, replay, updates and three closes. Each F close charges one measured 4,096-slot merge. Add each of three frame captures once. Neither `s_ns` nor `n_ns` includes A. In A–D totals add A learning to both and the measured A stage allocation, insertions and close once to R and F/S only. N pays its own empty A close. The job executes A once.

Require **S/N ≤5.00** over DA–DD. Use the same scoring path from eval setup through mode restoration, including reconstruction, all genuine forwards, mixing and one served score. Pause for diagnostic F scoring, posterior logging and streaming expert outputs to disk. Keep one microbatch in RAM. U/L/H run later in their own process, verifying replayed live and S scores and posterior hashes. Budget 1,342,177,280 temporary bytes per seed for the six old F panels. Remove spool and fork files after audit. All I/O, controls and monitoring count toward the job.

### Launch guard

Run the [supervised pilot](../training/experiments/k16/runner.py) on Linux with Python 3.11+, CPU PyTorch and NumPy. Include prior setup time via `--prior-cpu-seconds` and `--prior-wall-seconds` when applicable.

```sh
export K13_ARCHIVE=/tmp/k11-gutenberg.zip
curl -fLsS https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/gutenberg.zip -o "$K13_ARCHIVE"
python -m training.experiments.k16 PILOT --archive "$K13_ARCHIVE" --out runs/k16-pilot
```

Require **62/62 checks, zero skips**, including 41 inherited and [21 K16 checks](../tests/test_k16_preflight.py). Test functional output parity against installed switches, causality, sham exposure, omission, paired gates, invalid denominators, timing and launch refusal. `SCREEN` repeats preflight and pilot in its own fresh directory. The Linux watchdog samples the tree every 20 ms and reaps workers on swap, unreadable meters, 9 GB or exhausted budget. Reserve 60 seconds on both clocks. Refuse launch above **5,340 CPU seconds or 4,140 wall seconds**. Hard caps are **1.5 CPU-h and 4,200 wall seconds**.

Use one full unscored seed 101. Require ≥64 acquired A losses by N and D gain ≥0.10 bpb. Run all 1,408 updates. After the fork use synthetic panels for R/F and independent 25%-flip copies for serving. Time the full tape audit, log serialization and readback. Time the cross-seed reduction once with eight copies of the timing record, discarding the result. Never promote pilot data into the screen.

For each clock project incurred time plus 1.10 times the following sum of counts × measured unit means.

```text
5888 u64 + 5376 u68 + 256 plain + 32 h1 + 40 h2 + 40 h3
+ 64 close + 24 merge + 24 capture + 40 workers + 8 controls + 8 audit + 1 cross_seed
```

Depth $h$ costs $1+h$ panel forwards, plus one DA sham per seed, **608 total**. The 64 ordinary closes cover A, N’s four and R’s three per seed. The worker residual includes imports, staging, restores, logging and supervisor CPU after subtracting measured components and the full control child. For a boundary category below CPU clock resolution, allocate its measured wall duration from that residual. Always require positive wall time. Project peak as at least the largest child plus supervisor high-water. Retain the manifest, process meters, step and state digests, posterior traces, bitsets, audit and bounds.

**Local sizing, 2026-12-12.** On AMD EPYC 9V74 with CPU Torch 2.15.0, the supervised pilot passed 62/62 checks with zero skips. Projected **2,082.70 CPU s (0.5785 h), 1,693.81 wall s, 497,676,288 bytes peak**. Observed job peak 479,424,512 bytes, zero swap. A full audit and serialization took 0.6212 wall s, the cross-seed reduction 0.00168 s and a merge 1.320 ms. Pilot train/read ratios were 0.975× and 4.013×. These are local estimates. No scored screen ran.
