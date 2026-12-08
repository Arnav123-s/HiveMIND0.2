# Scale mechanism tests

Build-only synthetic falsification package based on the `switch_org` chassis at
`0280e1a`. It imports the original immutable `Switch`, exact-match firing,
unit-vote winner/tie break, guarded proposal scoring, paired seed set and atomic
JSON writer. No change to `switch_org`, production training, jobs, or notebooks.
Python 3.10+, NumPy, PyTorch; pytest for mechanics. CPU only.

## Commands (from repository root)

```sh
# Mechanics, including the existing chassis tests
python -m pytest -q training/experiments/scale_tests/test_scale_tests.py \
  training/experiments/switch_org/test_switch_org.py

# One paired seed at reduced scale — NOT EVIDENCE
python -m training.experiments.scale_tests.run --smoke

# Canonical real experiment — NOT run as part of this build
python -m training.experiments.scale_tests.run

# Regenerate and print a report without starting training
python -m training.experiments.scale_tests.report --output runs/scale_tests
```

Use `--output PATH` for a fresh directory. The runner writes atomic
`results.json` after each complete seed, then prints and saves `report.md`.
It refuses to overwrite an existing results file. The report validates seed
uniqueness, complete arm/configuration pairs and stream/label digests. It issues
kill verdicts only for the exact canonical config and seeds 11, 23, 37, 53, 71;
a partial run or smoke is explicitly pending. The build's captured local smoke
is [SMOKE.md](SMOKE.md), with raw results in [smoke_results.json](smoke_results.json).

## Declared protocol

### T1 — Probation

Nine raw bits; ordered stable bit-0 labels, two overlapping two-bit exceptions and
two rare three-bit exceptions that overlap other rules and each other. Each rare
rule is sampled once per 32 initial training examples, absent entirely for 2,048
steps, then comes back in balanced return blocks (512 steps, half are rare).
Random nuisance bits and rule categories are sampled from exclusive clean truth
pools. Per seed, the exact same training, independent evidence and clean retention
probe examples are used throughout the six arms (three policies × 0%/10% noise).
Noise is independent Bernoulli label flips on training and evidence rows; the
clean truth is never given to the learner. Separate clean probe rows are scored
but never admitted into guard/training/evidence.

On each mistaken prequential answer, sample up to 96 masks (width 1–3, without
oracle rule identity); use the chassis guarded chooser with up to 128 revealed
training rows and 24 previous independent evidence rows as guard. Every accepted
switch casts one vote immediately. Both probation arms reserve active capacity
for exactly 64 subsequent independent evidence rows. Evidence probation
requires ≥3 matching hits and a strict majority supporting its label; otherwise
remove only the provisional vote and append a rejection event. Sham always
graduates, including zero hits. Immediate admission incurs no pending state;
sham is expected to have identical prediction/admission behavior to immediate
because provisional votes have full weight and occupy the same capacity. This
is an intentional placebo for the evidence gate, not a delayed-voting arm.
256 live vote slots; a rejected provisional slot becomes available; historical
switch versions are never changed or deleted. Pending at end is not adjudicated
using future or clean data.

Primary outcome is the mean of the returning rare rules' clean prequential
accuracies (not frequency-weighted). Report per-rule counts, independent
retention before/after and fraction of formerly correct retained, blocked
mistake-triggered additions (including distinct capacity and candidate guard
counts), appends/graduations/rejections/pending and noise flips. Kill if the
paired two-sided Student-t 95% lower limit of evidence minus immediate or sham
is below +1 pp at 10% noise (five seeds, df=4), or the paired mean at zero noise
is negative versus either. Requiring both bounds tests the stronger control
without post-hoc selection; sham matching evidence means the advantage is not
established at the same 1 pp threshold.

### T2 — Freeze bypass

Phase 1 learns a stable binary raw bit on a balanced 4-bit exhaustive sample;
physical bit roles rotate with seed. The designated other bit is irrelevant in
phase 1. Phase 2's exception is label 1 instead of label 0 solely when that bit
is set, on a matched pair with the stable bit zero. Test unfrozen, frozen with
no bypass, frozen with a declared preexisting live exact-match relay of the
bit, both raw and relay frozen, and reachable with zero budget. Freezing a wire
restricts future switch reference masks (not existing firing). The relay is an
explicit structural control, not a learned phase-2 feature. Legal proposals in
this test are nonempty exact matches on subsets of the eligible wires, including
singletons; every switch is still a unit vote. Exact minimal cost is computed
from the two signed vote margins, allowing shared and private votes. A concrete
witness is checked with the original Machine. UNREACHABLE (no legal sequence
even with unlimited capacity) is distinct from OVER_BUDGET (finite cost exceeds
remaining budget). Any unreachable frozen configuration with free budget kills
unconditional per-wire freeze. Does not model a dynamic freeze-selection policy.

### T3 — Retirement long-gap

A constructed, already-correct DAG of 24 live slots, one shared raw-bit trunk
feature and 12 rare-rule dependent unit votes, plus stable votes (one hot stable
leaf also references the trunk's false output). Explicit initial topology, not
learned discovery. The shared trunk itself is feature-only; switch firing still
uses the original exact-match primitive. Freeze no wires in T3. All rare cases
are initially observed, then absent during 1,024 stable/negative examples.
Novel distinct positive rules arrive at capacity, interleaved with stable and
negative rows. Retirement triggers on an erroneous answer; eligible slots had
zero fires in the past 64 steps, ties by slot ID. Recent-hit considers every
idle slot; dependency-preserving forbids recycling a slot until all downstream
references are gone. Every replacement appends an immutable version to the
history, but slot identity remains the same, so recent-hit reuse can change
referenced semantics. Replacements are raw-only exact matches on actual
mistakes; capacity stays constant. Both arms run identical streams.

Moderate pressure (4 novel arrivals) tests first answers on return from a
read-only rare-rule batch, before **any** relearning, with per-rule counts and
stable retention. A second paired saturation copy (13 novel arrivals = rare
leaves + 1) tests whether the dependency-protected trunk can cause a capacity
stall when idle leaves run out. Report first answers for both pressures and
blocked / attempted additions. Recent-hit dies if dependency-preserving's
moderate first-return accuracy advantage exceeds one paired sample SD.
Dependency-preserving dies if its blocked-addition rate exceeds recent-hit by
more than one paired sample SD under either pressure. This predeclared
stress-control is deliberately harsh: it distinguishes retaining references
from guaranteeing sufficient recyclable capacity. Seed spread is descriptive,
not a significance test. A CLEAR only means a kill line did not fire.

## Scope and build status

All three mechanics and report paths are implemented. The five seed real grid
is intentionally unrun; smoke is not evidence. T2 and T3 isolate structural
counterexamples, not general freeze discovery or DAG learning. No Kaggle or
Colab sessions, production training, or generation jobs were used.
