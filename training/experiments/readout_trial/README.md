# Append-only readout micro-trial

This is an isolated synthetic experiment, not a change to the live generation
path. The same seeded inputs and switch proposals are replayed through each
arm. No model, network service, or dataset download is needed. NumPy and pytest
are available in the project's usual Python environment.

## Run

From the repo root:

```sh
python -m pytest -q tests/test_readout_*.py
python -m training.experiments.readout_trial.runner --smoke --output /tmp/readout-smoke
python -m training.experiments.readout_trial.runner --full --seeds 10 --output /tmp/readout-full
python -m training.experiments.readout_trial.report /tmp/readout-full/results.json --output /tmp/readout-full/report.md
```

The full mode is opt-in and enforces at least ten paired seeds; default first
seed is 31000. It uses 10,000 unrelated updates, 200,000 survival words, 100
correlated words, 24 held-out inputs per subtype and 256 cue probes per seed.
Smoke reduces these sizes to 12, 64, 8, 4 and 48 respectively, with one seed;
word capacity, bank size, thresholds, fanout and miss history are **unchanged**.
The runner checkpoints each completed paired seed to JSON and regenerates the
Markdown report. The full grid has **not** been run. The checked-in
[smoke report](smoke/report.md) is a pipeline receipt, not an effect estimate.

## Modules

- `stream.py`: immutable exact-pattern switches and seeded wire inputs.
  The same bank of 1,024 unrelated inputs is stored as seeds; per-wire background
  values are generated deterministically and projected onto each word. A
  single-wire true pattern has background firing probability 0.05. Sparse
  overrides plant class/subtype signals. Each random phase has its own seed
  namespace so arm-specific decisions never advance the shared stream.
- `calibration.py`: floor 11; FLAT's specified Bin(64, .05) tail gives 13;
  CMEM and CMEM-PAIRS use the largest observed count on the bank, floored at 11.
  Contamination replaces 10 distinct bank rows (nearest integer to 1%) with
  randomly drawn ordinary same-subtype positives.
- `readout.py`: the one signed scorer; summation, max, or the two largest
  excesses per side. The two largest nonnegative excesses are exactly the
  best over every singleton/unordered distinct-word pair. Top-1 uses the full
  signed scores; a tied maximum is incorrect.
- `machine.py`: append-only switch lists; each word seals once at 64. FLAT
  fills the oldest open word for that class/polarity. CMEM's half-hit gate
  and exact rational rank select eligible words; a fanout failure refuses
  that candidate and tries the next, otherwise opens a word. Oldest wins
  exact ties. Misses store the input and the firing masks of sealed words
  present at the miss; the last 32 are retained per class. A donor qualifies
  on an individual buffered miss with intersection >=5, and the union of
  qualifying intersections is copied into a fresh affirmative word, up to
  48 switches, deduplicated by exact pattern and respecting fanout.
  Donors are never modified.
- `trial.py`: learning/correction/delay protocol, survival, correlated cue,
  latent bit, contamination, weak-cue composition and split-recurrence screen.
- `report.py`, `runner.py`: raw JSON and markdown with seed-level tables,
  exact per-seed cue score histograms, and paired 95% percentile bootstrap CIs
  (10,000 resamples of paired seed differences, not of individual examples).
  With one seed the interval is explicitly unavailable.

## Explicit design choices

The specification does not define open-word visibility. FLAT uses the base
threshold until seal, when its tail threshold replaces 11; the two CMEM arms
publish only sealed words. This is necessary to guarantee monotonicity under an
arbitrary bank-calibrated threshold increase: increasing a visible word's
threshold after publication could reduce its score. The probe observer
incrementally re-scores after **each** append and each seal, with identical
results to a full re-score (tested). Inhibitory seals are measured separately
because subtracting inhibitory evidence can legitimately lower the class score.
The monotonicity requirement is for affirmative-only changes.

FLAT sums affirmative excesses minus inhibitory excesses (the signed extension
of the flat baseline, needed for the common correction protocol/full signed
scores). Learning uses three classes, two subtypes each, 20 planted core wires
and eight randomly selected additional wires per positive. Each of 12 learning
rounds proposes eight active switches per subtype in shuffled order.
Corrections append affirmative switches for the correct class and inhibitory
switches for its cyclic rival; actual leads are recorded on separate fixed
probes before unrelated updates. Each unrelated update proposes a distinct
64-wire pattern for one randomly selected class. The delayed held-out inputs
and calibration positives are independently seeded from the learning/probe
inputs. Placement counts refused ranked candidates, not dropped switches;
a refused switch may fit another or a new word.

Contamination targets affirmative words started for class 0/subtype 0 (the
word's creation subtype is its calibration provenance). Their bank draws are
replaced only when they seal, rerunning CMEM on the same proposals. Recall is
top-1 on held-out subtype 0/0, clean versus contaminated.

Survival uses an isolated correction fixture: two actual independent words
selected to have CMEM threshold 11; their fixed probe counts 20 and 16 yield
lead +4 in every arm. The target's correction word is appended after the
rival's. For the subsequent 200,000 disjoint, independent 64-single-wire words,
the calibration bank is represented by its exact per-word/per-bank-row
Bin(64,.05) count projection. This is a lossless sufficient statistic for
threshold/readout here, not an approximation to the maximum, and avoids
materializing 13.1 billion individual wire values. Probe counts are independent
of those bank counts. Each count is processed by the shared scorer. Since rival
affirmative scores never decrease, final lead >0 is equivalent to survival.

The correlated shared cue occupies two slots in each rival word (the cap);
the other 62 wires are distinct across words. Its bank is cue-free. In the
latent variant these 62 distinct wires carry one shared Bernoulli(.05) bit
on cue-bearing inputs and are off in the unrelated calibration bank. The
same latent draw is used for every rival word on a given input. The composition
fixture has two disjoint 16-hit weak words for the target and one 18-hit
distractor. Split recurrence repeats two 8-hit pieces after a gap measured in
class-miss history (1, 4, 16, 32, 33, 64); one controlled opportunity per gap and
seed, with non-overlapping intervening misses. It checks the buffer horizon,
not a general estimate of real-world consolidation prevalence.

## Scope and limitations

The planted data are a mechanism check; accuracy can saturate, and a ten-seed
bootstrap may be imprecise for rare events. Correlations beyond the explicit
cue/latent conditions, multiwire-pattern distributions, different open-word
visibility, tie policies, and contamination provenance are alternative
protocols that could change the results. The full-grid outputs, and comparisons
on a non-synthetic stream, are needed before generalizing the findings.

## Verification receipt

- Trial suite: `39 passed` (tests written and run module-by-module, then composed).
- Smoke: seed 31000; generated both artifacts and independently rendered the
  JSON back to an identical report. FLAT/CMEM/CMEM-PAIRS accuracy 1/1/1;
  affirmative monotonicity falls 24/0/0. All three survived the **64-word**
  smoke survival fixture, not the 200,000-word test.
- The existing repository-wide `python -m pytest -q tests` is blocked at
  collection by four missing-file errors in `test_gate_split.py`,
  `test_hours.py`, `test_slice_deadline.py` and `test_talk_saved.py`.
  The same four errors reproduce in a clean worktree at base `edc550f`:
  the expected `.github/workflows/grow.yml` and
  `training/reports/retained-skills/work-order-cases.json` are absent.
  No unrelated repository files are repaired by this trial.

## Full-grid discrepancy audit

The [targeted audit](audit_results/AUDIT.md) and
[replayed records](audit_results/targeted_replay.json) are distinctly labeled
reconstructions of the default ten seeds, not the original Colab results.
The full grid was not relaunched. The report command accepts both legacy
and newly generated results. It uses distinct metric column headers, checks
the stored candidate-refusal rate against counts, and reports rival score
histograms and pooled score statistics in integer excess units. Future
records also store distinct positive proposals encountering any fanout
refusal (a different denominator) and affirmative falls before/during delay.

To compare a saved Colab file, without rerunning primary accuracy or survival:

```sh
python -m training.experiments.readout_trial.report /path/to/results.json --output /tmp/readout-fixed.md
python -m training.experiments.readout_trial.audit --results /path/to/results.json --include-delay --jobs 3 --output /tmp/readout-audit.json
```

Omit `--include-delay` for an even shorter audit limited to fanout, pre-delay
monotonicity, composition and cue/latent probes. The audit compares the
actual saved metric fields; it exits nonzero on a mismatch. No composition
fixture or readout rules were changed: the original fixture discriminates
on all ten default seeds at either smoke or full probe count.
