# K20c | Does learning improve on a fixed match-copying read?

This protocol revises `core/k20c-learned-long-range` at
`7c10bc2a2459a0f131820af677e0261e10d7a4f6`. The [K20b model, binary trainer,
lagged read and null-preserving mask](k20b-learned-long-range.md) are unchanged.
K20c is an offline experiment. The original build receipts in
`results/k20c-learned-long-range` belong to the previous protocol.

## Matched triples

* **Bare** uses the untreated four-block width-128 Tiny.
* **Fixed** uses the existing read with its 128 × 128 binary switch table set
  to the identity before step 1. At the matched initial row scales, the
  projection on a centered embedding is α times that embedding because the
  common β term multiplies a sum of zero. Slot s uses the key q[s−1] and
  the signed, gated value of byte s. Identical four-byte histories therefore
  match at maximum normalized dot product. This copies a following-byte
  feature through the original attention operation. The backbone, including
  its byte embeddings, continues learning.
* **Trained** uses the stock learned read and the original initialization.

Check the shared initialization, batches, evaluation panel and common final
RNG across all three arms. Match both heads' original draw, initial α and β
and final head RNG. The fixed table replaces its draw before the first forward,
so the two heads can have different first losses. Suppress votes on the fixed
table and remove its α and β from Adam along with their moments. Preserve
backpropagation through the read. Outside the step timer, count every bit,
α and β transition after every update. Abort on any fixed movement. Validate
the identity digest, scale digests and complete histories again from receipts.
A separate 256-step training-only test checks every installed weight and
reconciles all trainer flips against the backbone alone.

## Exposure and evaluation

Each arm gets 128 sequential updates on Emma (A), then 128 on Persuasion (B),
two 512-target rows per update, using the first 256 ticks of the same 768-step
anneal. Alice (C) is evaluation-only. Score the final 256 targets per independent
513-byte row with unweighted FP64 cross-entropy in bits per byte (bpb). The
primary loss L weights B and C equally after B. Score Emma after A and B
with the normal read and again after B with the read bypassed via span zero.
Bare already has no read. The causal ablation for trained on B+C sets span
to 128, preserving slot zero and ages 0 through 127. Restore the intact
read after each intervention.

Pilot 977 keeps its 16 rows per book and stays outside inference. Register
32 fresh screen seeds 23001 + 10i, i = 0…31. Keep 96 rows per book per seed.
For each book, take 32 contiguous strata of 1,987 bytes ending immediately
before the pilot. Each stratum supplies three adjacent rows. With zero-based
stratum j and book b (A = 0, B = 1, C = 2), start at byte offset

    7 + 14 × (((2 × (j + b) + 1) × i + j + 7 × b) mod 32)

within the stratum. Each offset occurs once per stratum across seeds and once
per book within a seed. No complete row repeats. The pool is disjoint from
the original 393,217 reserved training bytes per training book and the pilot.
Check all literal 128-byte runs and the SHA-256 of each selected panel.
Different seeds can share source bytes. Inference covers initialization and
slice variation in these books. It cannot establish generalization to other
authors.

## Decision

Compute each paired contrast within seed first. Use one-sided 95% paired t
bounds over all 32 seeds, mean ± 1.695518782545865 × sample SD / √32.
A partial run cannot advance. Apply the following checks in order.

1. Compare L(bare) − L(trained) and L(fixed) − L(trained) to the same
   **+0.030 bpb** line. If either upper bound falls below it, return
   `KILL`. If either lower bound falls below it without a kill, return
   `DROP_BOUND_CROSSES`. Both lower bounds must reach the line.
2. Require the lower bound on trained distant-off loss minus intact loss
   to reach **+0.015 bpb**. Otherwise return `DROP_ATTRIBUTION`.
3. Require the upper bound on head-off trained Emma after B minus bare Emma
   after B to be **≤ +0.020 bpb**. Otherwise return `DROP_GUARD`. Head-on
   penalty, raw and excess forgetting and distant shuffle are diagnostic.
4. Require **≤ 1.08×** on each of the trained/bare pooled mean step ratio,
   mean of matched step ratios and pooled mean forward-only replay ratio.
   These are point estimates. Otherwise return `DROP_COST`.

Only `PASS` advances. Invalid evidence, swap or budget overruns abort.
The pilot reports point estimates only. Admission checks positive pilot gains
against both controls, the three timing limits on both the pilot and the
12 × 768 scale probe, native parity, all preflight tests and absolute budgets.
Pilot admission is separate from a screen verdict.

## Timing and admission

Keep the two physical CPU lanes and crossover every 32 updates. Time all
256 full steps and 96 single-row forward replays, with 10 warmups then 48
timed calls on each placement. Bare and trained run simultaneously. Pair
adjacent fixed arms for 32 + 16 waves in a screen. The pilot's fixed worker
has a passive barrier peer. Sum coordinator and both worker RSS watermarks
within a wave, then take the maximum. Require < 10,000,000,000 bytes and
zero observed swap.

For the sixfold panel expansion add five times the measured CPU of the
required evaluations, charging extra scoring serially on wall time. For
each fixed pair charge two fixed evaluations, floor baseline wall at the
busy bare/trained wave, and use the greater of twice the fixed wave CPU or
the busy wave CPU. Include all startup, synchronization and snapshot costs
in measured waves. Enclosing clocks measure overhead outside waves.

Apply 25% padding to measured wave and setup costs. Reserve at least 60 seconds
for setup in each aggregate. Apply **2.2×** to the entire projection, including
that reserve, and separately to padded per-arm and measured setup time. Use
the same margin for every processor. Reject if a stressed projection exceeds
21,600 seconds wall, 30,000 seconds CPU, 450 seconds per arm (wall or CPU)
or 60 seconds of measured setup. Keep the 300-second live wave limit and
the remaining aggregate budgets at each launch. CPU model names are metadata.

**Pre-screen ceiling amendment · 12 December 2026.** At `42a2b6e`, Kaggle
refused admission before any screen seed ran. Pilot 977 projected 16,632.37 s
wall and 346.64 s per arm after the 2.2× margin. The reviewer approved raising
only the stressed wall ceiling from 15,000 to 21,600 s and the stressed
per-arm ceiling from 300 to 450 s. The live limits (15,000 s wall and 300 s
per wave), CPU and setup caps, three arms, 32 rotated panels and all decision
thresholds remain unchanged.

## Reproduce without starting a screen

Use Linux with two physical cores, g++ 14, Python 3.13, CPU torch 2.15.0,
NumPy 2.5.5 and pytest 9.2.0. Supply the pinned
[Gutenberg archive](https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/gutenberg.zip).
Preflight runs both test suites and the training-only full-width and native
probe. It also accepts a matching independent K20b scale record in `$R/scale`.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export K13_ARCHIVE=/path/to/gutenberg.zip
M=training.experiments.k20c.run
R=$(mktemp -d)
python -m "$M" preflight "$R"
python -m "$M" pilot "$R"
python -m "$M" verify "$R"
python -m "$M" admit "$R"
python -m "$M" audit "$R" --seed 977
```

Only the explicit `screen` stage trains screen seeds. The screen scores only
the intact primary, trained distant-off and required Emma panels. Pilot shuffle
is recorded separately. The `audit` stage restores the two hashed head-arm
snapshots for the requested completed seed and replays the gradient, bypass,
reset, rotation, near and shuffle diagnostics without training. It checks
the intact rows, both Emma scores and trained distant-off rows against the
receipts. For a screen seed it first requires a verified complete screen.
Keep the per-arm .pt files alongside the wave receipts for audit.
`verify`, `admit` and `verify-screen` use the original receipts without the
corpus. SHA-256 bindings detect corruption and source drift.
