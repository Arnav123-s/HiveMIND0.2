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
mass. This is local interference on one batch. Global cancellation was small.
The test independently verifies that both gradients sum exactly to stock.

Separate moments let the classifier sharpen next-byte odds without needing to
preserve the input representation in the same row. Every byte competes in
every softmax. A +0.030 bpb gain requires a 2.10% increase in geometric mean
probability of the true byte, or 491.52 bits saved across the B panel. The
K15-C1 shift bought +0.00924 bpb. This hypothesis concerns a different
constraint on the entire predicted distribution. Tying may help rare bytes
through regularization, and a wider model may already have room for both
jobs. The gradient probe predicts no effect size.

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
- Two fixed, distinct cores. For zero-based round r = 0…15 and lane j = 0,1,
  use k = 2r + j + 1. Run control first if r+j is even. Both lanes finish
  their first arms before either starts its second, then both finish the
  round. Each phase contains one arm of each kind. Each lane runs each order
  eight times. Check affinity, recorded times, round, order and barriers.
- Tiny(3,64), four heads, batch 16, context 64. K13 `a892d07` verifies the
  raw Gutenberg ZIP, manifest and book hashes. Start each book at byte 0.
  Run 384 sequential updates on A (*Emma*) then 384 on B (*Persuasion*).
  Carry training state, reset context, use global zero-based step / 768.
  Check both K15 tape hashes and no wrap. Each book supplies targets at
  offsets 1…393216, followed by 14,788 unused bytes before its panel.
- Reshape raw [408005,424645) from each book into 256 disjoint 65-byte
  rows. Check the locked panel hash. Average ordinary unweighted next-byte
  cross-entropy over all 16,384 targets per book and divide by ln 2, with
  no gradients or updates. Score A after A and again after B. Score B once
  after B. No auxiliary task, reserved D, optional stopping, seed changes,
  extra pairs or checkpoint choice.

## Frozen decision

For each seed let G be control minus K18 B bpb after B. For Emma let P be
K18 minus control A bpb after B, and F be P minus that same difference
after A. F measures excess forgetting. Form separate one-sided 95% Student
limits for each paired vector using its sample SD, mean ±
1.6955187825458649 × SD / √32.

| Decision on valid data | Required evidence |
|---|---|
| PASS | Lower G ≥ +0.030 bpb and upper P and upper F each ≤ +0.020 bpb |
| KILL | Upper G < +0.015 bpb or either Emma lower limit > +0.020 bpb |
| INCONCLUSIVE | All other cases, including upper G exactly +0.015 with clear guards |

Only B can earn a pass. The Emma vetoes use K15's original noninferiority
margin. A weak initial A score cannot conceal a bad final score, and a
strong initial score cannot conceal excessive forgetting. Incomplete,
nonfinite, mismatched, over-budget or failed correctness evidence stops
adjudication without a quality verdict.

**Power check.** With paired SD 0.019, the planned half-width is 0.005695
bpb versus 0.015630 at six pairs. At that observed spread, PASS requires
mean G ≥ 0.035695 and primary KILL requires mean G < 0.009305 (rounded).
For independent normal paired gains with mean μ, evaluate the noncentral
t upper tail at the critical value with 31 df and noncentrality
(μ−0.030)√32/0.019. For KILL use the lower tail at the negative critical
value with 0.015 replacing 0.030. The preflight integrates over sample variance.

| True gain (bpb) | Marginal primary decision probability |
|---:|---:|
| 0 | 99.67% KILL |
| +0.00924 | 51.30% KILL |
| +0.030 | 5.00% PASS |
| +0.040 | 89.73% PASS |
| +0.045 | 99.67% PASS |

These are conditional on the books, before guard and cost checks. Close
effects can remain inconclusive. A pass warrants independent replication
at context 512 and larger width on other texts. Preflight tests feasibility
at that scale.

## Cost and correctness gates

Every K18/control time ratio must be **≤1.08×**. SCREEN divides summed
wall times separately for all 768 loss-through-update steps and 200
no-grad forwards (first B panel input, 1 × 64, after 20 warmups) per arm.
Hashing, scoring and startup count toward the overall budget.

- Require exact stock-off and independent stock-with-lookup-hook reference
  state and logits through 30 updates alternating context 64 and 512,
  including reload after step 15. Check every future suffix cut at both
  lengths, row isolation, zero future gradients, active readout, plain CE,
  schedule, decision boundaries, guard failures, lane order and receipts.
- At screen width alternate order on one core for 128 timed updates after
  eight warmups and 20 forward blocks. At 12 layers, width 768, train
  2 × 512 and time 1 × 512 forwards in isolated workers. Alternate order
  over two warmup and four measured steps, four forwards per step.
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
- Maximum extra peak RSS **16 MiB** per matched pair, pilots, full-width
  workers and each packed engine. Apply the same limit to full-width
  glibc live allocations sampled every 5 ms. Use Linux high-water RSS,
  zero swap and <10 decimal GB per arm and for the aggregate screen.

**SCREEN ceiling** is **1.5 CPU-hours** (5,400 aggregate CPU seconds),
**4,200 s wall, zero GPU**. Preflight is separate. Time two fresh seed-977
pilots with 128 updates and all scoring work on training bytes. Multiply
only the update loop by six, pad the slower total 50% and round up to
whole seconds. Budget 64 arms for CPU, 32 for wall, plus 30 s each for
coordination. Reserve 128 MiB for the parent and the larger pilot peak
plus 64 MiB per lane. Reject excessive projections. Enforce 120 seconds per
worker, reserve both workers' CPU budgets before each phase, and check
total elapsed, aggregate CPU and summed lane peaks plus parent.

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
