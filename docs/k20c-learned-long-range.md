# K20c | Does learning the switches pay for the long-range read?

K20c starts from `core/k20b-falsifier` at `3dfea6b250ddceae01127f0c8f2e57677fbadfcb`.
It imports the [K20b model, trainer, pinned corpus and intervention definitions](k20b-learned-long-range.md)
unchanged. This document specifies the new comparison, decision and execution protocol.
The experiment is offline and has no effect on the deployed engine or training defaults.

## Matched triples

For each seed, run each arm once. **Bare** is the untreated four-block, width-128 Tiny.
**Frozen** and **trained** add the same 16,384-switch lagged read before the last block.
The only difference between the heads is the zero binary vote multiplier on the frozen
matrix. Both learn row parameters, embeddings and backbone, compute gradients and consume
the same random streams. Check the shared initialization, batches, panel and final common
RNG across all three. Also match both heads' initial state, initial bit digest, first
training loss and final head RNG. Count individual transitions against the previous
step on each update, outside the timer. Abort immediately on any frozen change. Preflight
also runs 256 full frozen updates on the training text and independently reconciles
the entire flip counter against backbone flips after each step.

Every arm sees 128 sequential updates on Emma (A) then 128 on Persuasion (B), with
two 512-target rows per update and the original 768-step anneal. Alice (C) is never
trained. Score A after each book, and B and C after B. Each score is unweighted
FP64 cross-entropy in bits on the last 256 targets in each independent 513-byte row.
Loss L is the mean over B and C with equal weight. Seed 977 uses only the disjoint
16-row-per-book pilot. The fixed screen uses 96 rows per book and 32 seeds
22001 + 10i, i = 0 through 31. No pilot pooling, partial verdicts or extensions.

## Decision

Compute differences **within seed first**. Use one-sided 95% paired t bounds across
the 32 seeds for each contrast, mean ± 1.695518782545865 × sample SD / √32.
Positive gains mean fewer bits per byte (bpb) for trained.

* **KILL** if either upper bound on L(bare) − L(trained) or L(frozen) − L(trained)
  is below +0.030. Test both uppers first. Both lower bounds must reach +0.030 for
  PASS. If an interval straddles the single threshold without a kill, stop with
  `DROP_BOUND_CROSSES`. No second effect threshold or additional sampling.
* **Attribution** requires a strictly positive lower bound on trained shuffle cost
  minus frozen shuffle cost. Each cost is that arm's distant-shuffle loss minus
  its own intact loss. Reverse only values assigned to slots 1 through t−128,
  retaining keys, mass, the null and nearby slots. Bare has no read to shuffle
  and is replayed unchanged. Keep the near-only null fix, reset, rotation and
  bypass diagnostics. The independently trained frozen arm is the comparator.
* **Retention** requires the upper bound on trained minus bare Emma loss after B
  to be ≤ +0.020 bpb. Report each arm's raw forgetting (Emma after B minus Emma
  after A) and excess forgetting versus bare as diagnostics only.
* **Cost** requires both pooled trained/bare mean step time and the mean of
  matched step ratios ≤ 1.08. Report medians and forward-only replay separately.
  Require peak RSS < 10,000,000,000 bytes, zero observed swap and complete,
  matched evidence. Invalid evidence or budget overrun aborts. Only PASS advances.

A pilot has no confidence bounds or screen verdict. Admission checks positive point
gains against both comparators, both training cost limits, the full-width K20b scale
and native checks, the full test record and absolute projections.

## Two physical cores

Keep the K20b two-process barriers and crossover every 32 updates. Each timed bare
worker runs alongside its same-seed trained worker. For each adjacent pair of seeds,
run two such waves followed by one wave of their two frozen arms. This occupies
two lanes for 48 waves and gives 96 training runs across 32 matched triples. The pilot's second
wave pairs frozen with a passive barrier peer. Charge its resources too. Frozen
timing ratios are descriptive because their peers differ. Use all 256 complete
updates per arm and 96 single-row forward replays (10 warmups then 48 timed on
each placement). Sum parent and both worker RSS watermarks within each wave,
then take the maximum across waves.

Reserve 120 EPYC seconds per full-panel arm. Pad 25% and allow 2× slowdown on
a Xeon 2.20 GHz host. Enforce **300 seconds per arm** (wall and CPU), a shared
300-second wave wall limit, **15,000 wall seconds** and **30,000 CPU seconds**
for the screen. The totals round up from 48 × 300 + 60 and 96 × 300 + 60.
The enclosing clocks include work between waves. Every launch also receives
the remaining absolute time.

For measured admission add five times pilot evaluation CPU for sixfold panel
expansion. Charge the extra work serially for wall time. For a frozen wave,
double the frozen pilot CPU bill and both extra scoring charges while counting
the overlapped baseline wall once. Multiply by wave counts, apply 25% padding
and allow 60 seconds of setup on each total. Check the 2× projection for an EPYC
pilot. A pilot measured on the target Xeon already reflects the slower clock.
The screen records its own host and CPU assignments, bound to the verified build
plan and pilot. Pilot and screen measurements never share an inference sample.

## Reproduce without starting a screen

Use Linux with two physical cores, g++ 14, Python 3.13, CPU torch 2.15.0,
NumPy 2.5.5, orjson 3.13.0 and pytest 9.2.0. The only corpus is the pinned
[Gutenberg archive](https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/gutenberg.zip).
Supply it locally and use a fresh directory. Preflight runs both experiment
test suites and the training-only 12 × 768 scale and native probe. A matching
independent K20b scale record in `$R/scale` is also accepted.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export K13_ARCHIVE=/path/to/gutenberg.zip
M=training.experiments.k20c.run
R=$(mktemp -d)
python -m "$M" preflight "$R"
python -m "$M" pilot "$R"
python -m "$M" verify "$R"
python -m "$M" admit "$R"
```

The last two commands also work on the filed receipts without the corpus.
Only the separate `screen` stage trains screen seeds. It requires admission and
a fresh screen directory. The `verify-screen` stage recomputes from all original
waves and the enclosing clocks. SHA-256 bindings detect corruption and source
drift. They do not authenticate the operator.
