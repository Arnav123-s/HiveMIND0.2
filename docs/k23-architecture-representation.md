# K23 · Pair the switches in the last binary projection

**Question.** Can the last feed-forward layer write more useful next-byte
evidence into the residual stream if two switches can select between two
features? The only primary outcome is paired held-out *Persuasion* bits
per byte (bpb) after learning *Persuasion*.

## The intervention

Start from `core/k18-capability-v3` at `bf75b86`. Control is the stock
Wave 3 decoder from `d2504bd`. In treatment, change exactly **the final
block's binary 4d → d projection**. For each token independently, let
z = GELU(fc1(LN2(x))) where x already includes the attention residual.
Split z into contiguous halves a and b of length 2d. Replace fc2(z) by

    u = concatenate(a + b, a − b) × float32(1/√2)
    output = x + fc2(u)

Each pair j, j+2d undergoes a two-point orthonormal Hadamard transform.
Add and subtract before scaling. The fixed transform is classical. The
change here is how two physical switches in a calibrated binary row
jointly control the two post-GELU features at the last residual write.

For a row with levels β and α+β, a switch pair p,q ∈ {0,1} now supplies

    [(α(p+q)+2β) a_j + α(p−q) b_j] / √2.

Initially β ≈ −α/2. In exact centered arithmetic 00 selects −a, 11
selects +a, 10 selects +b and 01 selects −b, each at magnitude α/√2
per unit feature. One flip can redirect a connection. With learned
calibration the common offset can leak a into the unequal cases.
Equal bits still cancel b exactly in the algebra. The implementation
never rounds the effective coefficients back into binary weights.

**Why this might buy compression.** Near a word boundary one hidden
feature might favor letters while another responds to punctuation.
Stock has to give both features a level in every output row. K23 lets
one row ignore the second feature while another uses it with either
sign. For instance, two pairs can yield coefficients proportional to
(1,0,0,−1). A stock row with two levels cannot express all three
values on these same four features. A dense real matrix could absorb
the rotation. A row of binary switches generally cannot, and moving it
through GELU also changes the function. Pairing is fixed, so learning
must organize useful features into the available pairs. Unrelated
features may compete, calibration can drift and preceding blocks may
already compensate. There is no predicted gain from the algebra.

The final block directly shapes the normalized vector consumed by the
tied classifier. This placement costs one linear pass over 4d features
per token and cannot change any key or value at fixed weights. A
training-input timing check of mixing every block exceeded the small
forward cap, so only the last block enters this design. No quality
data selected the placement. A +0.030 gain requires 491.52 bits saved
over 16,384 targets, about 2.10% higher geometric mean target probability.

**Scope.** The Drive STATE-DIGEST records 1.9011 bpb for Wave 3 and
2.170343 for the CPU reference. The different runs provide context
only. The LEDGER records the failures of guarded additions, links,
readout calibration and keyed banks, and the limited reopening of
switch recovery at width 64. K23 stores no examples or auxiliary state,
protects no bits and adds no lookup, rehearsal, decoder rule or loss.
K15's previous-byte channels, vote projection and two-step prediction,
K17 frequency changes and K18 untying are absent. Base-10000 RoPE,
causal attention, residual paths, tied byte table, LayerNorm and all
other projections are stock. Keep detached margin training, BiVote
with fast sync and batched NS3, evidence, stochastic rounding,
governors and AdamW unchanged. Gradients flow through both branches.
There are no new parameters, RNG draws or optimizer slots. The
84,934,656 full-size switches still occupy 10,616,832 packed bytes.
The export adds a boolean architecture flag. At 2 × 512 × 3072 the
trainer writes both halves into one 12 MiB tensor. Its backward pass
scales gradients first and reuses that output buffer with up to 0.75 MiB
of scratch per 128 rows. No input is saved by the mixer. The mixed-precision
trainer still uses floating-point activations and row calibration.

## Frozen experiment

Use K18's text setup, isolated under `training/experiments/k23/`.
`sources.py` pins the actual trainer, data verifier and two engines.
Only the experimental runner opts in.

- **32 matched pairs**. Seed s = 101k for k = 1…32. Fresh deterministic
  CPU FP32 process per arm, CUDA hidden, one Torch thread. Seed Torch and
  BiVote with s. Require matching initial hashes of all parameter values,
  optimizer, bits, scales, offsets, counters, governors and RNG states.
  Initial logits may differ. No extra seeds, checkpoint selection, early
  quality stops or other tasks.
- Use two disjoint physical cores verified by sibling lists. For
  zero-based round r = 0…15 and lane j = 0,1 use k = 2r+j+1. Control
  leads if r+j is even. Each phase contains one of each arm and each
  lane leads eight times per arm. Synchronize before forward warmup.
  Finish both first arms before either second arm and both second arms
  before advancing. If only one core is verifiable, use one pinned lane
  with alternating order in seed order, 16 each. Lock cores, audit
  timestamps, affinity, order and barriers.
- Tiny(3,64), four heads, batch 16 × 64. K13 verifies the raw Gutenberg
  archive, manifest and book hashes. Train 384 sequential updates on A
  (*Emma*) then 384 on B (*Persuasion*). Start each book at zero with
  fresh context. Carry model and trainer state, use global step i/768
  for i = 0…767. Each book contributes targets 1…393216 without wrap.
  Check both batch tape hashes. No reserved D or Emma suffix.
- Leave 14,788 bytes unused before each panel. Reshape raw bytes
  [408005,424645) into 256 disjoint rows of 65. Lock the panel hash.
  With gradients off and no updates, average plain next-byte cross-entropy
  over 16,384 targets per book and divide by ln 2. Score A after A
  and after B. Score B once immediately after B.

## Frozen decisions

Per seed define G = control minus K23 B bpb after B, P = K23 minus
control A bpb after B, F = P minus the same A difference after A.
Use separate one-sided 95% Student limits, mean ±
1.6955187825458649 × sample SD / √32. Seeds are the units of inference,
conditional on these two books. Higher G helps. Higher P or F hurts.

| Valid evidence | Decision |
|---|---|
| Lower G ≥ +0.030 bpb | Primary PASS |
| Upper G < +0.015 bpb | Primary KILL |
| Anything else, including upper G exactly +0.015 | INCONCLUSIVE |

**Retention veto only.** Always enforce P. Report F always and enforce
it only when mean P > 0. Require each enforced upper bound ≤ +0.020 bpb
to keep a PASS. An enforced lower bound > +0.020 kills the candidate.
Otherwise an uncertain guard downgrades PASS to INCONCLUSIVE. A primary
KILL stands. For example, moving from a 0.050 Emma advantage to a
0.020 advantage cannot trigger a forgetting veto. Publish primary and
guard results separately. Missing, nonfinite, mismatched, over-budget
or failed correctness evidence invalidates adjudication.

At a planning paired SD of 0.019 (K15-C1), the half-width is 0.005695
bpb. Under independent normal gains the marginal probability of PASS
at +0.040 is 89.73%. KILL probability is 99.67% at zero and 51.30%
at +0.00924. This screen can readily be inconclusive. A small-model
PASS only warrants independent replication at width ≥256 on non-Austen
text. A valid KILL ends this candidate.

## Correctness, scaling and cost

- Require exact stock-off and independent on-reference logits and
  complete training state through 30 alternating 64/512 updates,
  including reload after step 15. Check input and weight gradients,
  all 63 and 511 future suffix cuts, row isolation, zero future
  gradients, schedule, plain CE, corruption, thresholds and receipts.
- Every treatment/control time ratio must be **≤1.08×** separately.
  Small preflight alternates arms on one core for 128 updates after
  eight warmups and 20 forward blocks. SCREEN divides summed wall
  times across seeds for all 768 loss-through-update steps and,
  separately, 200 no-grad forwards per arm on the first B panel input
  (1 × 64, 20 warmups).
- Probe 12 layers, width 768, context 512 on training bytes. Alternate
  isolated arms on one core, two warmup and eight measured updates at
  2 × 512 with four 1 × 512 forwards per step. Gate the ratios of
  medians separately. Check exact mixer and readout, causal prefix
  invariance and both trained exports.
- Time two incremental 512-token runs per arm per packed engine,
  alternating 16-token blocks on A and eight on B, reversing across
  runs. Gate total decode ratio separately for each. Use scalar B,
  24 bitplanes, avoiding its documented AVX packer defect. Require
  matching packed hashes, active mixing, cache reset and causality,
  exact A dense reconstruction versus trainer, exact A incremental
  logits and KV replay, and exact B full versus step logits. Independent
  FP32 reductions also have K18's absolute error ceilings of 1e−5 for
  A full versus step and 1e−4 for either native engine versus trainer.
- Require zero swap, <10 decimal GB per worker and aggregate screen,
  and **≤16 MiB** extra peak RSS for each screen pair, pilot pair,
  full-width pair and each packed engine. Also cap the difference in
  full-width peak live allocations sampled outside timers at step
  boundaries at 16 MiB. Samples can miss transients. Use high-water
  RSS as well.
- **SCREEN only** ≤5,400 aggregate CPU s (1.5 CPU-hours), ≤4,200 s
  wall, zero GPU. Time both seed-977 pilots with 128 updates and
  training-only stand-ins for all scoring. Multiply just the update
  loop by six, pad the slower total by 50% and round up. Charge 64 arms
  for CPU and 32 for wall (64 serial), plus 30 s each. Reserve 128 MiB
  for the parent plus the higher pilot peak and 64 MiB per lane.
  Reject excessive projections. Enforce 120 s per worker, reserve CPU
  before each phase and audit elapsed wall, aggregate CPU and the sum
  of parent and per-lane peaks.

## Reproduce

Use Linux x86-64, glibc 2.33+, Git, GNU patch, taskset, g++ with
OpenMP, Python 3.10+, CPU Torch and NumPy. Missing pinned objects are
fetched by branch. Set K13_ARCHIVE for an offline copy of the verified
ZIP. From the repository root in a fresh receipt directory run

```bash
lab=training/experiments/k23/run.py
python "$lab" PLAN --out runs/k23
python "$lab" PREFLIGHT --out runs/k23
python "$lab" VERIFY --out runs/k23
```

The separate SCREEN mode requires matching source, environment,
plan and preflight receipts and writes an exclusive launch record
before starting. Preserve failed attempts. Checksums detect drift
and do not authenticate an author.
