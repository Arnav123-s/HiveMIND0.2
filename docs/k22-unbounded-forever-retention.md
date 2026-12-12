# K22 · Correcting conditional drift with two fading moments

**Frozen CPU screen.** Can a binary next-byte learner retain earlier behavior by estimating which continuations have been displaced by recent training? Test a single correction to the live logits. Its state, update work and prediction work do not grow with the number of books. Four books can falsify the proposal. They cannot establish indefinite recall.

## Why this mechanism

The Drive [digest](../workspace/hivemind-record/STATE-DIGEST.md) reports strong K9 replay and short-horizon R6 switch recovery. The December 11 K13 return found 58% recovery but the lock gained only 0.10 points against three required. K14-F's fixed reservoir got 2.439 points on the anchor, inconclusive. K19's attack identified an identity on correct hard decisions and reinforcement of errors elsewhere. Respect the [ledger](../workspace/hivemind-record/LEDGER.md), including Move 2.

K22 estimates a **change in the relationship between prefix and continuation**, discounting changes in prefix frequency. A byte pair may become less common while its usual continuation stays the same. An unadjusted difference of co-occurrence matrices confuses those changes. The proposal combines a shared conditional fit, residual contrast and a bounded correction to the current network. The novelty claim is relative to this record. Ridge regression and exponential weighting are established tools.

T consumes only the fresh training batch, once. No saved examples, sampled history, teacher decisions, switches, deltas, auxiliary networks, keys, retrieval, vote additions, links, locks, vetoes, changes to gradients or readout routing. Every prefix uses the same dense coefficients. The only table indexed by input contains fixed random signs independent of all training. Training and inference receive neither task labels nor boundary events. Disabling the correction yields ordinary N exactly.

## Rule

Make three fixed binary matrices of widths 63, 64, 64 with 256 rows. In that order fill row-major using a private Python Random(22001), each sign 2 getrandbits(1) − 1. For visible prefix ending in b, φ is a bias of one, the first code of b, then the elementwise product of the second code of the preceding byte and the third code of b. Zero the product at the window start. The last two symbols provide stable coordinates even when the transformer's hidden representation moves.

After each ordinary update, X stacks the 512 causal feature rows from that batch. Y is the observed one-hot next byte. Let B = Xᵀ[X,Y]/512. Starting at zero, maintain two FP64 sums and masses

    S ← ρ S + B       m ← ρ m + 1
    [G,C] = S / m     ρslow = 4095/4096     ρfast = 31/32

At read time use zero correction for empty history. Otherwise bars denote the arithmetic mean of the two normalized estimates and Δ denotes slow minus fast. Solve in FP64

    M = Ḡ + 0.05 I
    W = solve(M, C̄)
    D = solve(M, ΔC − ΔG W)
    zT = zlive + 0.6 tanh(10 φ D)

W is a nuisance fit, discarded with D after a panel. The term ΔG W estimates how much continuation mass moved just because different contexts appeared. More precisely, let W(u) fit the ridge problem with weight u on slow moments and 1−u on fast. Differentiate its normal equation at u=½ to get **D = W′(½)**. Thus D vanishes exactly when ΔC = ΔG W. Ridge bias and feature collisions can leave spurious corrections even under pure frequency drift. Identical normalized moments give exactly zero. For one direction with unit variance in both periods and a +0.05 shift toward an old continuation, its logit rises by about 0.266. The absolute change to any pairwise log odds is at most 1.2. The live network supplies all longer context.

Two 128 × 384 arrays and two masses take **786,448 bytes** plus 48,896 int8 sign bytes, **835,344 bytes** total tensor payload. Masses stay ≤4096 and ≤32. There is no book counter or growing integer in this rule. All transient work is bounded by the batch, vocabulary and feature dimensions. Logs, held-out panels and intervention reconstructions belong to a finite experiment only. K14's trainer clock is for the screen. The correction can keep accepting batches unchanged. In steady state a batch k steps back has weight (1−ρ)ρᵏ. The slow half-life is about 2,839 updates (25 subsequent 112-step books). Rare patterns fade. Prefixes ending in the same byte pair receive the same correction, so conflicting continuations can cancel. A finite state cannot remember arbitrary independent facts forever. The bet is on recurring conditional structure surviving many more updates than the live learner remembers.

## Stream and evidence

Use [K16](k16-switch-retention-v2.md) at 52816b6 for measurement, [K14](../training/experiments/k14_contract.py) for verified K1 files, K11 manifest, ZIP and 18 shards. Eight paired seeds in order **101, 202, 303, 404, 505, 606, 707, 808**. Independently initialize N, F and T with the same seed in fresh single-thread CPU processes. Rotate NFT left by seed index modulo three. A fourth process evaluates controls after training ends.

| Book | Gutenberg member stem | Steps | Exit tick | Random seed offset |
|---|---|---:|---:|---:|
| A | austen-emma | 400 | 400 | 10000 |
| B | melville-moby_dick | 112 | 512 | 20000 |
| C | bible-kjv | 112 | 624 | 70000 |
| D | edgeworth-parents | 112 | 736 | 80000 |

Per book draw 64 starts per tick via Random(seed + offset).randrange(407997) in [0,408005). Release that source on completion. Use Tiny width 128, three layers, four heads, vocabulary 256, FP32, int16 evidence, synchronous orthogonalized MuonBiVote γ=.98, τ=64, active governor, AdamW rates .001/.0003, vote rate 12−10.5 min(t,400)/736 at one-based tick t. No resets. One mean cross-entropy update on all eight causal labels per nine-byte row. Only comparator F uses K14-F, staging 4,096 fresh occurrences by Algorithm R, merging with probability 1/book number per slot and drawing four prior rows per B–D update, 1,344 total. Use K14 insertion/draw/merge offsets 30000/40000/60000.

Probe incoming at entry and exit minus 16, then all seen books at exit. BA means A after B. Held-out windows start at 408005 + floor(58279 j/4096), j=0…4095 within [408005,466292). Score all 32,768 predictions window-major, lowest byte on ties, FP64 log-softmax for bits per byte (bpb). Predict before observing the next byte. No cross-window adaptation or probe writes. Save correctness bits, prediction hashes, bpb, state digests and timing. Check N/T live identity, shared N/F through B entry, update tapes, exposures, clocks, optimizer and switch accounting. Check probe purity and independently regenerate T moments from the registered fresh tapes.

### Attribution

For BA, CA, CB, DA, DB, DC stream the raw T live logits to the evaluator. Reproduce T and live scores. For each target rebuild the moments with its fresh batches omitted, still multiplying sums and masses by ρ at every omitted tick. Fit afresh on the remaining normalized data. This L removes only the target's contribution to the mechanism. The underlying learner always studied the book.

For each prefix compute δ = zT − zL. Sort byte IDs by descending **live** score, breaking ties by smaller ID. In each consecutive quartet rotate δ left once. Add the result to zL for H. Thus H preserves the exact multiset, norm and exposure of the intervention within each rank quartet. No rerouting, future information or training cascade. Require nontrivial perturbations and record their hashes. H may itself cause damage. Require independent gains over L and N.

## Decision frozen before scoring

Freeze IDs wrong at N entry A and correct at both A384 and AA. Q is their retained fraction at DA. Report rescues and newly broken IDs against N separately. Require all eight audited seeds, ≥128 acquired per seed and **both N and F losing ≥32 and ≥3%** of acquired at DA in every seed. Require mean N entry-to-exit bpb improvement ≥0.05 separately for B,C,D.

| Within-seed difference | Count | Required lower bound |
|---|---:|---:|
| Equal-weight final old accuracy T−N, T−F | 2 | ≥.005, ≥0 |
| Q of T minus N, F, L | 3 | ≥.030, ≥−.010, ≥.005 |
| Accuracy T−N separately at DA, DB, DC | 3 | ≥−.005 |
| Accuracy T−L separately at DA, DB, DC | 3 | **>0** |
| Accuracy T−H separately at DA, DB, DC | 3 | ≥.001 |
| Current accuracy T−N separately at BB, CC, DD | 3 | ≥−.005 |
| Current bpb N−T separately at BB, CC, DD | 3 | ≥−.020 |

Use paired seed means and sample SE = SD/√8. Student t₇ lower = mean − 2.3646242516 SE for the intersection of all requirements (.025). Upper = mean + 4.5946382026852 SE for any kill (.025/20). **Only the kill tail is corrected.** No pooling predictions or selecting seeds.

1. Invalid, incomplete, nonfinite, interrupted, weak or unaudited evidence gives **INCONCLUSIVE** before any cost or effect ruling.
2. With valid evidence **KILL** on any upper strictly below its floor or a product cost breach.
3. **PASS** only if every lower qualifies and costs pass. Otherwise **INCONCLUSIVE**, including exact omission ties. Report retention (first 14) separately from plasticity (last six). No retuning.

## Costs and launch

Use summed integer wall nanoseconds. Require T/N ≤1.25 for training both A–D and B–D, ≤2.00 serving DA–DD. Charge initialization of the correction to A, all sampling, updates, moment work and closes to training. Charge serving from eval setup through solve, forward, correction, scoring and mode restoration. Exclude diagnostic logging and controls from product times. Require T peak minus N ≤50,000,000 bytes per seed. Include everything in job cost.

Linux CPU-only Torch, NumPy, Python 3.11+. With K13_ARCHIVE pointing to [the pinned ZIP](https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/gutenberg.zip), use fresh output directories.

    python -m training.experiments.k22 PREFLIGHT --archive "$K13_ARCHIVE" --out runs/k22-check
    python -m training.experiments.k22 PILOT --archive "$K13_ARCHIVE" --out runs/k22-size

Require every registered check, zero skips. PILOT repeats preflight and times one complete seed 101 including 2,208 updates, controls, audit and serialization. N/F use real panels to check signal. All T and intervention panels are synthetic. No pilot efficacy verdict. Require validity counts above with ≥64 N losses, D gain ≥.10 bpb and pilot product ratios and memory inside limits.

SCREEN repeats both stages before any fresh seed. Supply earlier setup charges via --prior-cpu-seconds and --prior-wall-seconds. Project each clock as incurred + 1.10 × 8 × full timing seed + 1 second for reduction. Require ≤5,340 CPU seconds and ≤4,140 wall seconds, reserving 60 seconds to stop. Hard caps **1.5 CPU-hours, 4,200 wall seconds, zero GPU, zero swap and whole job strictly below 1,000,000,000 bytes**. Use procfs tree sampling and wait4, including supervisor high-water plus largest child. Refuse launch on an unverified meter or failed gate.

### Local sizing · 2026-12-12 UTC

On AMD EPYC 9V74 with Python 3.13.5 and Torch 2.15.0+cpu, both standalone and pilot preflight passed **100/100 with zero skips** at a9b3bbc. The unscored pilot projects **3,042.04 CPU s (0.8450 h), 2,451.82 wall s, 496,001,024 bytes peak, zero GPU**. This includes allowances of 3 CPU s and 5 wall s for setup. The pilot seed alone took 306.93 CPU s and 247.01 wall s. Observed tree peak was 477,605,888 bytes with zero swap. T/N was 1.182× training A–D, 1.096× B–D and 1.248× serving. These estimates are machine-specific. No scored screen ran.

Separately, 16,384 successive synthetic batches left all six persistent tensors at their original addresses with the same 835,344-byte total. Fits stayed finite at every power-of-two checkpoint. This checks storage and numerical stability only.
