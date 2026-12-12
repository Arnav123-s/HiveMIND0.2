# K18 · Untie the next-byte readout

**Question.** Can the binary decoder compress held-out *Persuasion* better if it
learns separate vectors for reading and predicting each byte? Change one
parameter-sharing constraint. The primary endpoint is bits per byte (bpb)
immediately after training on that book.

## Why this could move real text

A space tells the decoder that the next word may be starting. Predicting a
space requires recognizing that a word has probably ended. The stock model
uses the same vector for both jobs. Its gradient sums an input contribution
from occurrences of that byte and a classifier contribution from every
supervised position. AdamW then accumulates a single pair of moments.

On a training-only probe (stock seed 977, 128 *Emma* updates, next batch),
the two gradient contributions had cosine +0.0218. Their dot product was
negative for 19 of 42 active input rows. Coordinates where the summed
gradient reversed the classifier gradient's sign carried 9.65% of its absolute
mass. These observations are consistent with nearly orthogonal gradients.
They do not establish destructive interference. The test independently
verifies that both gradients sum exactly to stock.

Separate moments let the classifier sharpen next-byte odds without needing to
preserve the input representation in the same row. Every byte competes in
every softmax. A +0.030 bpb gain requires a 2.10% increase in geometric mean
probability of the true byte, or 491.52 bits saved across the B panel. The
K15-C1 shift bought +0.00924 bpb. This hypothesis concerns a different
constraint on the entire predicted distribution. Tying may help rare bytes
through regularization, and a wider model may already have room for both
jobs. The gradient probe predicts no effect size.

There is also a direct path from input to output along the residual stream.
Before final normalization the tied dot products E[x]Eᵀ are symmetric and
favor self-matches. Independent I and O can learn asymmetric byte-pair
preferences even if the binary blocks contribute nothing. At width 64 the
new table adds roughly 95% to the FP32 parameter count. Its raw bits are
3.56 times the binary trunk's bits, compared with 0.074 times at width 768.
This makes a direct bigram shortcut a particular risk in the small screen.

## Exact intervention

Use Wave 3's binary trainer at `d2504bd` and the text protocol of
`876f661`. Start from main `95ad061`. Reuse the isolated K17 harness pattern
from `cb90185`. The full Git pins live in `training/experiments/k18/sources.py`.
Production defaults stay unchanged.

1. Control is stock Tiny with tied matrix E. K18 makes a trainable, disjoint
   copy I of E after stock initialization, consuming no random draw. Retain
   E as the sole output matrix O. At step zero the two arms have identical
   logits. Only the lookup in `hidden` changes.
2. For input byte x at position t, begin with I[x]. Apply the stock causal
   blocks, base-10000 rotary encoding and final normalization. Logit v is
   the dot product of the resulting hidden vector and O[v]. Train with the
   original detached margin-weighted next-byte loss. Both tables receive
   the shared group's stock AdamW settings and independent moments. All
   binary matrices, scales, offsets, counters, vote rules, governors, fast
   sync and batched NS3 follow stock.
3. Export the input matrix in the ordinary embedding slot and O as
   `head.bin` (row-major FP32) for K18. Control uses its embedding twice.
   Both packed engines apply the head only after final normalization. A
   head-only replacement cannot affect cached keys or values. Discard caches
   on a new sequence or backbone change.

This adds 256d FP32 parameters to an already mixed-precision model.
At d=64 it adds 16,384 values (9.95% of Tiny's parameter count). At d=768
it adds 196,608 (0.23%), 0.75 MiB in the export and 3 MiB for parameter,
gradient and two Adam moments before temporaries. The 84,934,656 full-size
binary switches stay binary. Any gain includes the extra float capacity.
There is no extra projection, position table or context-dependent state.
The same rule works through position 511.

There is no K15 channel shift, vote projection or second target, and no K17
frequency change. The Drive ledger and Revival addendum exclude memory banks,
calibration, guarded additions, links, self-read, switch organization or
protection, vote and write gates, residual gains, alternate bit objectives,
ensembles and tiled updates. None enter K18. Replay and locks remain off.

## Frozen screen

- **32 matched pairs**, seeds 101 × k for k = 1 through 32. Each arm starts
  in a fresh CPU process with one Torch thread, deterministic FP32 and CUDA
  hidden. Seed Torch and BiVote alike. Hash the initial model, optimizer,
  bits, evidence, scales, offsets, governors and RNG states. Verify clone
  independence and equality before removing only the redundant copy and
  its parameter index from the initial comparison.
- Pin two interleaved lanes to distinct physical cores. Select allowed CPUs
  with disjoint Linux `thread_siblings_list` sets, each containing its own
  CPU. For zero-based round r = 0…15 and lane j = 0,1,
  use k = 2r + j + 1. Run control first if r+j is even. Both lanes finish
  their first arms before either starts its second, then both finish the
  round. Each phase contains one arm of each kind. Each lane runs each order
  eight times. Check affinity, recorded times, round, order and barriers.
  If two physical cores cannot be established, use one pinned lane for all
  32 pairs in seed order, alternating control first and K18 first, 16 each.
  Lock the selected CPUs across PLAN, PREFLIGHT, VERIFY and SCREEN.
- Tiny(3,64), four heads, batch 16, context 64. K13 `a892d07` verifies the
  raw Gutenberg ZIP, manifest and book hashes. Start each book at byte 0.
  Run 384 sequential updates on A (*Emma*) then 384 on B (*Persuasion*).
  Carry training state, reset context, use global zero-based step / 768.
  Check both K15 tape hashes and no wrap. Each book supplies targets at
  offsets 1…393216, followed by 14,788 unused bytes before its panel.
- Reshape raw [408005,424645) from each book into 256 disjoint 65-byte
  rows. Check the locked panel hash. Average ordinary unweighted next-byte
  cross-entropy over all 16,384 targets per book and divide by ln 2, with
  no gradients or updates. Score A after A and again after B. Score the
  full model on B once after B. No auxiliary task, reserved D, optional
  stopping, seed changes, extra pairs or checkpoint choice.
- For each trained arm, rescore that same B panel after B with every binary
  block's residual contribution zeroed. Bypass the blocks, retaining the
  input lookup, final normalization and output head. Restore the blocks
  before timing. Log both arms' scores, the paired control-minus-K18 gain
  with blocks zeroed and the full gain minus that gain. This last difference
  includes interactions with the trunk. These diagnostics do not affect
  the quality verdict.

## Frozen decision

For each seed let G be control minus K18 B bpb after B. For Emma let P be
K18 minus control A bpb after B, and F be P minus that same difference
after A. Form separate one-sided 95% Student limits for each paired vector
using its sample SD, mean ± 1.6955187825458649 × SD / √32.

Always apply the final Emma guard P. Log raw excess forgetting F, its
limits and whether the bound applied. Enforce the F bound only when mean
P > 0 across all 32 pairs. When mean P ≤ 0, F cannot kill or downgrade.

| Decision on valid data | Required evidence |
|---|---|
| PASS | Lower G ≥ +0.030 bpb and upper P ≤ +0.020 bpb and (mean P ≤ 0 or upper F ≤ +0.020 bpb) |
| KILL | Upper G < +0.030 bpb or lower P > +0.020 bpb or (mean P > 0 and lower F > +0.020 bpb) |
| INCONCLUSIVE | All other valid cases, including lower G < +0.030 and upper G = +0.030 with clear guards |

Only B can earn a pass. For example, Emma penalties of −0.050 after A and
−0.020 after B give F = +0.030 bpb. K18 still leads, so only the final
Emma bound applies. Incomplete, nonfinite, mismatched, over-budget or
failed correctness evidence stops adjudication without a quality verdict.

**Promotion.** A Tiny(3,64) PASS is a filter only. Promotion requires
independent replication at width 256 or above on non-Austen text.
A Tiny(3,64) KILL is decisive. The planned replication uses context 512.

**Power check.** With paired SD 0.019, the planned half-width is 0.005695
bpb versus 0.015630 at six pairs. At that observed spread, PASS requires
mean G ≥ 0.035695 and primary KILL requires mean G < 0.024305 (rounded).
For independent normal paired gains with mean μ, evaluate the noncentral
t upper tail at the critical value with 31 df and noncentrality
(μ−0.030)√32/0.019. For KILL use the lower tail at the negative critical
value with the same noncentrality. The preflight integrates over sample variance.

| True gain (bpb) | Marginal primary decision probability |
|---:|---:|
| 0 | >99.999% KILL |
| +0.00924 | >99.999% KILL |
| +0.020 | 89.73% KILL |
| +0.025 | 42.51% KILL |
| +0.030 | 5.00% PASS and 5.00% KILL |
| +0.040 | 89.73% PASS |
| +0.045 | 99.67% PASS |

These probabilities assume the planning SD from six K15-C1 seeds, before
guard and cost checks. All seeds share the same two books. The limits
cover initialization and BiVote noise on these tapes. An interval that
straddles the threshold can still leave the primary inconclusive.

## Cost and correctness gates

Every K18/control time ratio must be **≤1.08×**. SCREEN divides summed
wall times separately for all 768 loss-through-update steps and 200
no-grad forwards (first B panel input, 1 × 64, after 20 warmups) per arm.
Pilots and SCREEN use the same pinned lanes. In each two-lane phase both
workers must finish training and scoring and exchange readiness before
either begins forward warmup. Audit the timestamps. In single-lane mode
the workers run serially. Hashing, scoring, barrier waits and startup count
toward the overall budget.

- Require exact stock-off and independent stock-with-lookup-hook reference
  state and logits through 30 updates alternating context 64 and 512,
  including reload after step 15. Check every future suffix cut at both
  lengths, row isolation, zero future gradients, active readout, plain CE,
  schedule, decision boundaries, guard failures, lane order and receipts.
- At screen width alternate order on one core for 128 timed updates after
  eight warmups and 20 forward blocks. At 12 layers, width 768, train
  2 × 512 and time 1 × 512 forwards in isolated workers. Alternate order
  over two warmup and eight measured steps, four forwards per step.
  Gate training and forward time separately on the K18 median divided by
  the control median across the eight measured steps.
  Require exact readout and prefix causality. Export both trained arms.
- Exercise packed A (`0f5f174`) and scalar B (`9b43f4f`, 24 bitplanes,
  avoiding its known AVX packer defect). Warm both arms. Time two full
  512-token incremental runs each, alternating 16-token blocks in A and
  eight-token blocks in B, reversing order across runs. Charge loading the
  separate head each run. Check reset, causal prefixes and matching export
  hashes. Require exact A dense reconstruction versus trainer, exact A
  incremental replay and KV, exact B independent head and full versus
  incremental logits. Separately cap native FP32 absolute differences at
  1e−5 for A full versus incremental and 1e−4 for either engine versus
  trainer across the entire sequence.
- Log each SCREEN pair's peak RSS difference (K18 minus control) as a
  diagnostic. Gate the mean of all 32 differences at **≤16 MiB**.
  Keep the same cap separately for pilots, full-width workers and each
  packed engine. Sample full-width glibc live allocations at each step
  boundary outside both timers and cap the difference of sampled peaks
  at **≤16 MiB**. Use Linux high-water RSS, zero swap and <10 decimal GB
  per arm and for the aggregate screen.

**SCREEN ceiling** is **1.80 CPU-hours** (6,480 aggregate CPU seconds),
**4,200 s wall, zero GPU**. Preflight is separate. Time two fresh seed-977
pilots with 128 updates and all scoring work on training bytes. Multiply
only the update loop by six, pad the slower total 50% and round up to
whole seconds. Budget 64 arms for CPU, 32 for wall (64 on one lane), plus
30 s each for coordination. Reserve 128 MiB for the parent and the larger pilot peak
plus 64 MiB per lane. Reject excessive projections. Enforce 120 seconds per
worker. Take the end timestamp on process completion before JSON parsing.
Reserve each active worker's CPU budget before each phase and check total
elapsed, aggregate CPU and summed lane peaks plus parent.

2026-12-12 — pre-screen host-class ceiling amendment (0 prior screen runs; Kaggle CPU 2-physical-core projection 5,726 s vs the old 5,400 s cap).

## Reproduce

Use Linux x86-64, glibc 2.33+, Git, GNU patch, taskset, g++ with OpenMP,
Python 3.10+, CPU Torch and NumPy. Set `K13_ARCHIVE` to the verified ZIP
for offline data. Missing upstream Git objects are fetched by branch and
read at pinned commits. Run from the root in a fresh receipt directory.

```bash
lab=training/experiments/k18/run.py
python "$lab" PLAN --out runs/k18
python "$lab" PREFLIGHT --out runs/k18
python "$lab" VERIFY --out runs/k18
```

The separate record command is `python "$lab" SCREEN --out runs/k18`.
It verifies source, environment, plan and preflight checksums, then writes
an exclusive launch plan before starting workers. Keep receipts even on
failure. Hashes detect drift and do not establish authorship.
