# K19 · Rehearsing the learner’s own next-byte decisions

**Frozen CPU screen, 2026-12-12.** Does replaying the decisions of a binary language model at each task boundary preserve more of its earlier behavior than replaying exactly the same examples with the same total loss weight? Can it still learn the next book? A four-book pass warrants a longer test. A fixed reservoir cannot guarantee indefinite recall of arbitrary facts.

## Why test this

The December 11 Drive records in `hivemind-team/team/` motivate two choices. STATE-DIGEST reports K9’s strong micro-scale replay and R6’s short-horizon restoration of behavior. Replay keeps the training examples, but a single observed continuation can disagree with the trained model’s preferred continuation. Retaining both lets later gradients rehearse what the model inferred. The prediction can also be wrong. Reinforcing a bad prediction or overemphasizing common bytes could reduce plasticity.

Use the K14-F harness at `28d1624`. K16 at `52816b6` informs the controls, causal tests, metering and inference statistics only. T stores no switch patterns, deltas, masks or earlier networks. All 589,824 switches stay writable. The optimizer sees one loss and commits all crossings. There are no write gates, keyed prediction lookups, added votes, links or auxiliary readouts. The exclusions in LEDGER stand.

## One learner, bounded rehearsal

T knows training boundaries. On closing a task, evaluate the live causal model on 4,096 sampled **training** windows, in batches of 64 with gradients off. For each nine-byte window x, store eight unsigned bytes

    d[t] = argmax_y pθ(y | x[0] … x[t]),   t = 0 … 7.

Use the lowest ID on ties. Restore the original mode. Each decision is an endpoint prediction on a training example, potentially seen before. It is never an evaluation label. For example, if the row continues with “a” while the learner favors “e”, a replayed position gives each half the old-row target mass.

Sample 64 fresh rows on every update. Stage fresh occurrences by Algorithm R, filling sequentially, then on occurrence n drawing j uniformly in [0,n) and replacing slot j if j < 4096. Adopt A’s staging. At task number k ≥ 2, independently replace each historical slot from the same staging index with probability 1/k, moving the nine bytes and eight decisions together. This gives each completed book expected share 1/k. Close D too, ready for E. A book can eventually disappear. The product carries 69,632 bytes of history and up to another 69,632 bytes of staged payload, plus RNGs, counters and transient work. Only diagnostic arms track slot origin.

For each B–D step sample four historical rows uniformly with replacement. With CE summed over eight positions per row, minimize

    [sum_fresh CE(x) + 2 sum_replay CE(x) + 2 sum_replay CE(d)] / 640.

Every arm makes one optimizer step. On A use ordinary mean CE. **Inference** always runs a single live Tiny with its causal attention mask. Inputs are prefix bytes only. No access to the replay buffer, task, source, age, future bytes, evaluation feedback or correctness. Batched evaluation scores each next byte after computing its logits. Prefix tests alter every unseen suffix and require exact equality through the prediction.

## Paired protocol

Use the K1 CPU port, width 128, three layers, four heads, vocabulary 256, FP32, int16 evidence, synchronous orthogonalized MuonBiVote, γ 0.98, τ 64, active governor and AdamW rates 0.001/0.0003. Base vote rate at one-based tick t is 12 − 10.5 min(t,400)/736. No resets. Verify the K1 files, K11 manifest, ZIP and 18 shards. Use these Gutenberg members and independent Python Random tapes.

| Task | Member stem | Updates | Exit | Fresh seed offset |
|---|---|---:|---:|---:|
| A | austen-emma | 400 | 400 | 10000 |
| B | melville-moby_dick | 112 | 512 | 20000 |
| C | bible-kjv | 112 | 624 | 70000 |
| D | edgeworth-parents | 112 | 736 | 80000 |

Draw starts with randrange(407997) inside [0,408005). Continuous insertion, replay and merge tapes use offsets 30000, 40000 and 60000. Every replay path sees 1,344 old rows. Seeds in order are **101, 202, 303, 404, 505, 606, 707, 808**. Train A once per seed and restore its complete A400 state in each fresh worker, including optimizer, gradients, evidence, modes and RNGs. Rotate the following order left by zero-based seed index.

| Arm | Training intervention |
|---|---|
| N | Ordinary, 64 fresh only |
| R | K14 growing replay over all earlier 4,096-row reservoirs, equal weight per row |
| F | Single K14-F history, equal weight per row |
| W | F rows, same loss as T with d replaced by actual next bytes everywhere |
| T | Endpoint decisions as specified |
| LA, LB, LC | Leave the designated book’s teacher signal out of all future updates. Substitute hard labels at unchanged weight, retaining all rows and other teachers |
| HA, HB, HC | Sham for that book alone, at the same exposures and weight |

For each sham, before a subsequent phase, clone the historical draw RNG. Sort target occurrences by slot, stable in draw order. Rotate their eight-byte decision vectors by floor(count/2). Preserve the exact multiset at every position within that phase, including repetitions. Require different donor slots and at least one changed vector. The controls train independently after intervention, so downstream changes to later teachers are part of the measured effect. W guards against a win caused solely by the higher replay mass. L guards against winning merely by damaging H.

## Evidence and validity first

Each panel has 4,096 held-out starts 408005 + floor(58279 j/4096), j = 0…4095. Score all 32,768 predictions in window-major order. Save correct bits, prediction and panel hashes, accuracy and mean negative log₂ probability (bpb) with double log-softmax. BA means A after B. A common worker probes entry A, A384, AA and entry B. N and T probe each incoming book at entry and exit minus 16, then all seen books at each exit. R covers all six old cells. R and F cover early B, BA, BB and entry C identically. F and W cover DA, DB, DC. Each L/H probes its own final target.

Require eight complete audited pairs in order, finite scores, positive meters, matching input tapes and doses, identical shared probes, R/F parity through entry C, W/LA state parity after B and matched T/control states and teacher bytes through target close. Reconstruct draws, provenance, mergers, sham permutations and every training label from logs. Require target exposure in each later phase. Check validity **before** judging costs or effects. Missing evidence, failed checks, interrupted execution or insufficient signal give INCONCLUSIVE.

Freeze IDs wrong at A entry and correct at both A384 and AA. Per seed require ≥128 such IDs, with N and F **each** losing ≥32 and ≥3% at DA. Require N’s mean entry-to-exit bpb reduction ≥0.05 on each of B, C, D. Q is the fraction of frozen IDs correct at DA. Report F losses rescued and retained IDs broken separately.

## Frozen pass and kill lines

Compute within-seed differences first. Old mean weights DA, DB, DC equally. Accuracy and Q are fractions. For **all 27** paired bounds use mean ± 4.852100589040425 × sample SD/√8, Student t with 7 df and Bonferroni 0.025/27 in each tail. Seeds are the replicates. Small samples may leave meaningful effects unresolved.

| Family | Contrast | Count | Required lower bound |
|---|---|---:|---:|
| Retention | Old mean T minus each of N, R, F | 3 | ≥0.005 |
| | Old mean T minus W | 1 | ≥0.001 |
| | Q of T minus N, F respectively | 2 | ≥0.030, ≥0.010 |
| | T minus R separately at BA, CA, CB, DA, DB, DC | 6 | ≥−0.015 |
| | T minus corresponding L separately at DA, DB, DC | 3 | **>0** |
| | T minus corresponding H separately at DA, DB, DC | 3 | ≥0.001 |
| | T minus W separately at DA, DB, DC | 3 | ≥0 |
| Plasticity | T minus N accuracy separately at BB, CC, DD | 3 | ≥−0.005 |
| | N minus T exit bpb separately on B, C, D | 3 | ≥−0.020 |

Judge each family independently. PASS requires all its lower bounds. KILL requires any upper strictly below its floor. Otherwise INCONCLUSIVE, including an exact omission tie. Costs pass or kill separately. Overall PASS requires all three passes, any kill gives overall KILL, otherwise INCONCLUSIVE. No replacement seeds or tuning.

## Costs and launch

Run serially in separate single-thread Linux CPU subprocesses. Compare summed integer wall nanoseconds for T/N. Require **≤1.25×** for both B–D and A–D training and **≤1.20×** for serving DA–DD. B–D includes sampling, staging, replay, optimizer, closes and all four captures, including A immediately after restore. A–D adds common A learning to both and A replay preparation once to T. N pays its empty A close. Serving includes evaluation setup through mode restoration. Exclude audit, logging, source verification and process setup from product times. Charge everything to the job. T’s isolated lifetime peak must exceed N’s by at most 50,000,000 bytes per seed.

Hard limits **5,400 CPU seconds, 4,200 wall seconds, zero GPU, zero swap, whole job strictly below 1,000,000,000 bytes**. Use procfs tree monitoring at 20 ms plus wait4, inherited limits and shutdown on meter failure. Project at least supervisor high-water plus largest child.

Use Python 3.12, CPU Torch 2.15 and NumPy on Linux. Run from repository root with fresh output paths.

```sh
export K13_ARCHIVE=/tmp/k19-gutenberg.zip
curl -fLsS https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/gutenberg.zip -o "$K13_ARCHIVE"
python -m training.experiments.k19 PILOT --archive "$K13_ARCHIVE" --out runs/k19-pilot
```

PREFLIGHT runs just the 76 checks, zero skips required. PILOT adds a full unscored seed 101, 12 workers, 4,096 updates, 57 panels, 28 teacher extractions, full audit, serialization and dry cross-seed reduction. Only A and N use real evaluation panels. Require ≥128 acquired, N losses ≥64 and ≥3%, D gain ≥0.10 bpb. SCREEN repeats both stages then starts eight fresh pairs only if each projected clock (incurred plus 1.10 × eight full pilot durations) fits 5,340 CPU and 4,140 wall seconds with valid memory and signal. Supply external setup charges using `--prior-cpu-seconds` and `--prior-wall-seconds`. Pilot outcomes never enter the verdict.
