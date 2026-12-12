# K19b · Can a soft teacher beat equally strong plain rehearsal?

**Decision order.** Freeze this protocol before looking at the diagnostic. Qualify the implementation and size the screen with an unscored pilot. Run one A→B diagnostic. A tie or loss to W2 means **DROP**. A win goes to hostile review only. No full screen in this assignment.

## Hypothesis and limits

A single preferred byte discards the model's relative confidence in competing continuations. If that byte is correct, extra hard supervision merely repeats the label. If it is wrong, extra supervision rewards the error. K19b tests whether preserving the relative probabilities of four plausible continuations improves later accuracy at a fixed replay gradient norm.

A weak teacher may preserve a bad ordering, especially on short prefixes or after only 112 updates. Conditional matching discards tail probabilities and total mass on the four bytes. The history still dilutes each book as more arrive. Four books cannot establish indefinite retention.

## Paired stream

Start from the K14-F harness at `28d1624`. Verify the K1 files, K11 manifest, Gutenberg ZIP and 18 shards. Use its FP32 causal Tiny on CPU, width 128, three layers, four heads, vocabulary 256. All 589,824 switches stay writable. Keep int16 evidence, synchronous orthogonalized MuonBiVote, governor, γ = 0.98, τ = 64, AdamW rates 0.001 and 0.0003. At tick t the base vote rate is 12 − 10.5 min(t,400)/736. No resets or vetoes.

| Task | Gutenberg stem | Updates | Exit tick | Fresh seed offset |
|---|---|---:|---:|---:|
| A | austen-emma | 400 | 400 | 10000 |
| B | melville-moby_dick | 112 | 512 | 20000 |
| C | bible-kjv | 112 | 624 | 70000 |
| D | edgeworth-parents | 112 | 736 | 80000 |

Sample 64 nine-byte training windows per tick with Python Random, starts uniform in [0,407997). Each row supplies eight causal predictions. Score prefixes through byte t against byte t+1. No suffix, label, task, teacher, buffer or panel feedback enters inference. Only the live learner serves. The training harness knows boundaries.

Stage fresh occurrences with Algorithm R. Fill 4,096 slots, then on occurrence n replace slot j if a uniform integer j in [0,n) is below capacity. Adopt A. At close k ≥ 2 independently replace each history slot from the same staging index with probability 1/k. Draw four old rows per B–D step uniformly with replacement. Separate insertion, draw and merge tapes use offsets 30000, 40000 and 60000. Each completed book has expected share 1/k. Eviction can eliminate a book.

## Soft targets and strength

At A, B and C close, run the endpoint on staged training windows under no-grad, restoring mode and checking state equality. For a fixed horizon, simulate only the seeded slot draws and replacements in advance. Capture each distinct source slot that will actually be read before eviction exactly once. No access to future text. No D capture. The diagnostic captures only A. Verify slot ownership independently by reconstructing all tapes.

For each position, take the four largest logits with smaller byte ID first on ties. Let q be their softmax at temperature τs = 2. Store four uint8 IDs and four positive uint8 counts totaling 255. Give each rank one count, floor 251q and award remaining counts in descending fractional remainder order, breaking ties by rank. Decode q̂ = counts/255. History payload is 4,096 × (9 + 64) = 299,008 bytes, plus a 36,864-byte staging bank, schedule, RNGs and temporary work. Only slots scheduled for use need valid entries.

Use ordinary mean cross-entropy on A. On later updates let h be full-vocabulary hard cross-entropy for one position, z the student's logits and I the four stored IDs. Define

    p = softmax(z[I] / 2)
    u = h + 4 KL(q̂ || p)
    r = stop_gradient(‖∇z h‖₂ / ‖∇z u‖₂) u
    loss_T = (Σfresh h + 2 Σold r) / 576

Use h if the denominator norm vanishes. Compute fused cross-entropy on all 512 fresh positions. Only 32 replay positions require auxiliary work. One backward pass and optimizer step. The KL gradient adds 2(p − q̂) on I, including when the teacher's top byte is correct. Matching the per-position logit-gradient norm to W2 at the same logits removes a scalar strength advantage there. Gradient directions, parameter gradients and realized switch changes can differ.

| Arm | Intervention |
|---|---|
| N | 64 fresh rows only |
| R | Growing bank per book, uniform over all slots, unit row weight |
| F | Fixed history, unit row weight (5.88% replay) |
| W | Same F draws, hard weight four, matching the nominal two hard plus two distillation coefficients (20%, denominator 640) |
| W2 | Same draws, hard weight two (11.11%, denominator 576), the effective-strength control |
| S | W2 with 10% uniform label smoothing on replay, norm matched to W2 as above |
| T | Soft loss above |
| L | During D omit A's teacher only, substituting W2 on those rows |
| H | During D scramble A's teachers only, preserving the exact multiset of vectors |

For H stably sort A occurrences by slot and rotate donors by half the count rounded down. Reject self donors or an unchanged sequence. L and H fork T's complete C state, including table, tapes, gradients and optimizer. This isolates the final intervention without poisoning earlier teachers. Report both DA contrasts descriptively. Beating a corrupted teacher alone proves little.

## Evidence and cheap diagnostic

Hold out 4,096 starts per book at 408005 + floor(58279 j/4096), j = 0…4095. Record 32,768 correctness bits in window-major order, top-1, prediction and panel hashes, and mean negative log₂ probability (bpb) with double log-softmax. BA denotes A after B. Verify probe state equality. Reconstruct update clocks, rows, optimizer receipts, trace bytes, masks and sham permutations. Reject partial, contaminated or unmatched evidence.

Use diagnostic seed **1901**, outside the screen. Train A once, restore the identical A400 state and replay bank into W, W2 and T. Run the registered 112 B steps and stop. **PASS iff T makes strictly more correct BA predictions than W2.** Report W, BA bpb and BB accuracy/bpb as secondary checks. No seed replacement, tuning, or claim of significance.

## Frozen screen, only after separate review

Use 12 paired seeds 101, 202, …, 1212. Train A once per seed. Rotate N,R,F,W,W2,S,T left by seed index modulo seven, then run L,H. Share entry A, A384, AA and entry B. Probe N,T at BB,CC,DD and DA,DB,DC. Probe N at entry C and D for learning checks. R,F check B96, BA, BB and entry C for parity and cover DA,DB,DC. W,W2,S cover all three final old books and BB,CC,DD. L,H probe DA.

Freeze IDs wrong at A entry and correct at both A384 and AA. Q is their fraction correct at DA. Report retained IDs broken and F losses rescued. Require ≥128 acquired and ≥32 lost by each of N and F per seed. For **each** control require the equal-seed mean lost/acquired ≥3%. Require N's mean entry-to-exit bpb improvement ≥0.05 on each new book. Failed validity or incomplete evidence makes the screen INCONCLUSIVE before judging effects or cost.

Compute differences within seed in accuracy fractions. Old means weight DA, DB and DC equally. Worst exits take the minimum over BB, CC, DD within seed. Show individual book and control scores separately.

| Family | Contrast | Floor |
|---|---|---:|
| Retention | Old T minus each of N, R, F | +0.005 |
| | Old T minus each of W, W2, S | +0.001 |
| | Q of T minus N, F respectively | +0.030, +0.010 |
| | Q of T minus W, W2 separately | +0.001 |
| Plasticity | Worst T minus N exit accuracy | −0.005 |
| | Worst N minus T exit bpb | −0.020 |

For each of 12 contrasts use sample SD/√12 and Student t with 11 df. All lower bounds must clear their floors, so the intersection-union PASS uses 0.025 unadjusted (mean − 2.20098516 SE). Any upper bound strictly below its floor kills, so apply Bonferroni only there (mean + 3.60044671 SE, tail 0.025/12). Judge retention, plasticity and costs separately. Any KILL kills overall, all PASS passes, otherwise INCONCLUSIVE. The small sample and worst-exit distribution limit the t approximation.

## Meter and launch

One supervised Linux CPU process per arm. Compare sums of wall nanoseconds T/N. Charge sampling, insertion, replay, updates and closes. B–D includes B,C captures. A–D adds common A training and each arm's A preparation including T's plan and A capture exactly once. Charge state checks, audit, serialization, startup and monitoring to the job. Compare DA–DD serving and isolated worker lifetime peaks. The screen kills above 1.25× on either training clock, 1.20× serving or 50,000,000 extra bytes per seed.

PILOT runs a complete unscored seed 101 with real A,N,R,F panels for signal and parity, synthetic post-A panels elsewhere. It must meet both forgetting floors, learning thresholds, serving and memory limits and **≤1.15× on both training clocks**. Project incurred cost plus 1.10 × 12 pilot durations with 60 seconds reserved on each clock. Hard caps are 5,400 CPU seconds, 4,200 wall seconds, strictly below 1,000,000,000 resident bytes, zero swap and zero GPU. Sample the process tree every 200 ms with kernel high-water and wait4 checks. Count supervisor high-water plus largest serial worker. Virtual address space has a separate 3 GB backstop.

From the repository root use Python 3.12, CPU Torch 2.15, NumPy and fresh output directories.

```sh
export K13_ARCHIVE=/tmp/k19b-gutenberg.zip
curl -fLsS https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/gutenberg.zip -o "$K13_ARCHIVE"
python -m training.experiments.k19b PILOT --archive "$K13_ARCHIVE" --out runs/k19b-pilot
python -m training.experiments.k19b DIAGNOSTIC --archive "$K13_ARCHIVE" --out runs/k19b-diagnostic
```

Every mode requires live preflight with zero skips. PREFLIGHT stops there. SCREEN additionally requires a re-audited PASS via `--diagnostic-dir` with matching source hashes and repeats the cost pilot before launching fresh pairs. Record outside setup charges via `--prior-cpu-seconds` and `--prior-wall-seconds`. Pilot results never enter the paired verdict.
