# Frozen specialist cross-test

From the repository root, with the micro-lab environment (Torch and NumPy):

```sh
# Full, 2,000-step schedule for each of the five specialists
python -m training.experiments.micro_lab_crosstest --output crosstest.json
# Functionality smoke; all exam rows, shorter training horizon
python -m training.experiments.micro_lab_crosstest --steps 200 --output crosstest-smoke.json
```

The entry is opt-in. It does not change the existing single-task or mix5
training, generators, evaluation, or default experiment schedules. No weights
are updated after specialist training.

## Protocol

- Each specialist sees only its own task, using the mix5 marked prompt
  format (including the neutral `|` arithmetic separator), original task
  generators, calibrated `mix_mul_example` for MUL (2,1), and
  the unchanged mix5 per-example answer loss, including the NL terminator.
  The underlying Tiny model and synchronous MuonBiVote update are unchanged:
  dimension 64, three blocks, batch 256, gamma .98, tau 64, raw-gradient gate
  and margin gate off, seed 101 for initialization, data stream and trainer.
  Each schedule starts afresh and uses its own private data RNG.
- Generate the calibration panel with seed 777001. After all five models are
  frozen, extract only each model's own task's full Stage A 120-feature
  pre-answer activity summary (instantaneous activity, fixed-point EMAs,
  fast-minus-slow, at the equals sign), and label each row with greedy
  free-running exact match. Fit one binary error-predicting linear softmax
  probe using Stage A's standardization, L2 loss and optimizer. The Stage A
  fitting function is exposed separately from scoring so the same fitted
  probe is reused for every task and both variants.
- Set a single threshold per cell: with `n` correct calibration answers,
  sort their error probabilities descending and select the zero-based
  index `floor(n/10)`. Flag strictly above the threshold, not at equality,
  so ties cannot cause more than 10% of correct answers to flag. If no
  calibration answer is correct, the rate is undefined (JSON null); use
  threshold 1.0, which disables flags rather than pretending to calibrate.
- Only after all five thresholds are locked, generate test prompts with
  seed 777000. Both panels contain 2048 distinct rows per non-MUL task and
  1000 MUL rows. Ordinary prompts use the mix5 encodings; marker-stripped
  prompts remove the leading task byte only, retaining the neutral separator
  and reference answer. Test both variants with the same frozen weights and
  the same five probes; preserve row order between variants and across cells.
- The calibration and test seeds differ, but the panels are not guaranteed
  disjoint. The calibrated MUL support is exhaustive, hence all 1000 MUL
  prompts necessarily appear in both splits. Other tasks can overlap too.
  The JSON records actual overlap counts. No split is a training blacklist.

## JSON contract and replay

`cell_order` and `task_order` define matrix rows (serving specialists) and
columns (true tasks). `locked_thresholds` and `calibration` are keyed by cell
and apply unchanged to both variants. Calibration includes the correct
denominator, false-flag count and rate; `test_n` records exam sizes.

Under each of `variants.ordinary` and `variants.marker_stripped`:

- `correctness_matrix` and `flag_rate_matrix` are 5 by 5 fractions.
- `prompts[task][i]` stores the prompt and reference answer in exam order;
  `records[cell][task].correct[i]` and `.flagged[i]` store booleans for
  that prompt. The same index identifies the true-cell response in the
  diagonal record. This permits independent replay without model evaluation.
- `rescue_replay` pools all 20 ordered off-diagonal serving-cell/task pairs
  (four wrong serving cells per test prompt; 36,768 misrouted evaluations
  per variant). Flagged wrong-cell rows are escalated to their diagonal
  true-cell response for that same variant. A rescue is incorrect -> correct;
  a spoil is correct -> incorrect. Net = rescues - spoils; divide by the
  number of misrouted evaluations, or by the extra cell evaluations (one
  per escalation), respectively. Undefined ratios are JSON null.
- Correct-cell wasted escalations are all flags on diagonal records divided
  by all diagonal evaluations, since routing to the same cell again is
  redundant. Also report literal false-flag rates conditioned on correctly
  answered diagonal prompts, pooled and per cell.

These are oracle replay numbers, not performance of a learned router and
not timing measurements. The one-cell-evaluation cost abstraction does not
include the work of the activity hook, probe, or routing. Do not interpret
the 200-step smoke as evidence for efficacy at the 2,000-step horizon.

## Build-only smoke receipt

Torch 2.15.0+cpu, one thread, 200-step schedule for each specialist. Exit 0.
The JSON was read back and independently checked: both 5x5 matrices,
50 cell/task records across the two variants, 91,920 aligned per-prompt
correctness/flag pairs, calibration false-flag caps, exact marker removal,
and replay arithmetic. No smoke rows or model weights are committed.

| Cell | Locked threshold | Calibration false flags / correct |
|---|---:|---:|
| ADD | 0.899996453 | 36 / 362 |
| SUB | 0.856034676 | 30 / 302 |
| MUL | 0.446808328 | 75 / 754 |
| LOGIC | 0.00000377388306 | 202 / 2023 |
| COPYREV | 0.0441170208 | 201 / 2011 |

| Replay metric | Ordinary | Marker stripped |
|---|---:|---:|
| Misrouted evaluations | 36,768 | 36,768 |
| Escalations (extra cell evaluations) | 23,839 | 20,591 |
| Rescues | 14,433 | 136 |
| Spoils | 36 | 29 |
| Net rescues | 14,397 | 107 |
| Net / misrouted evaluation | 0.391563 | 0.002910 |
| Net / extra cell evaluation | 0.603926 | 0.005196 |
| Correct-cell wasted escalation rate | 3045/9192 | 1994/9192 |
| False flag rate given a correct diagonal answer | 592/5416 | 6/117 |

Correct-cell exact answers fell from 5,416/9,192 to 117/9,192 on removing
the marker. This is evidence of a severe distribution shift in the smoke,
not an estimate of the full schedule's performance. Calibration/test overlap
(ADD, SUB, MUL, LOGIC, COPYREV): 201, 286, 1000, 390, 1 rows respectively.

All ten single-task state digests (five tasks x raw-gradient gate off/on)
match the exact parent 481f03b in the same environment. The legacy Stage A
binary and five-class probabilities were also checked against the parent on
identical synthetic feature arrays and were bit-identical.


## Full 2,000-step receipt

Executed the unchanged entry at implementation commit
`39f4d4b27ecd8c208d546ec59b285a0d9ad02eb1` with:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m training.experiments.micro_lab_crosstest \
  --steps 2000 --output micro_lab_crosstest_results.json
```

Torch 2.15.0+cpu, one thread, exit 0, wall time 19m41.471s.
All five specialists trained for 2,000 steps, froze, then locked their
calibration thresholds before test evaluation. The exact, unmodified
output is committed beside this document as
[`micro_lab_crosstest_results.json`](micro_lab_crosstest_results.json).

SHA-256: `88fa57d9ea228aff1f3f36cd4ea1c396d65167bc59202d5f22485ab7f7f31ce0`.
Independent validation regenerated both held splits and checked the exact
test prompts/answers, stripped alignment, all five calibration caps, the
four matrices, all 91,920 per-prompt records, and all replay arithmetic.

| Cell | Locked threshold | Calibration false flags / correct | Calibration wrong |
|---|---:|---:|---:|
| ADD | 0.101670801529 | 196/1965 | 83 |
| SUB | 0.160671453788 | 190/1902 | 146 |
| MUL | 0.00226864302936 | 99/996 | 4 |
| LOGIC | 4.04398053189e-09 | 204/2048 | 0 |
| COPYREV | 6.7488989067e-09 | 204/2048 | 0 |

Matrix rows are serving cells; columns are true tasks. All entries below
are percentages, rounded to two decimal places. The JSON preserves full
precision.

### Ordinary: correctness

| Cell / task | ADD | SUB | MUL | LOGIC | COPYREV |
|---|---:|---:|---:|---:|---:|
| ADD | 96.39 | 1.76 | 0.70 | 0.00 | 0.00 |
| SUB | 1.32 | 92.29 | 0.70 | 0.10 | 0.00 |
| MUL | 0.10 | 0.83 | 99.60 | 0.05 | 0.00 |
| LOGIC | 0.00 | 0.49 | 8.30 | 100.00 | 0.00 |
| COPYREV | 0.63 | 0.24 | 0.80 | 0.00 | 99.95 |

### Ordinary: probe flag rate

| Cell / task | ADD | SUB | MUL | LOGIC | COPYREV |
|---|---:|---:|---:|---:|---:|
| ADD | 13.48 | 35.16 | 0.00 | 9.33 | 79.98 |
| SUB | 10.69 | 12.16 | 0.00 | 1.27 | 41.31 |
| MUL | 41.11 | 51.81 | 10.30 | 99.95 | 48.83 |
| LOGIC | 1.71 | 3.66 | 0.80 | 8.01 | 1.07 |
| COPYREV | 0.63 | 2.00 | 0.00 | 1.51 | 10.89 |

### Marker stripped: correctness

| Cell / task | ADD | SUB | MUL | LOGIC | COPYREV |
|---|---:|---:|---:|---:|---:|
| ADD | 0.54 | 0.73 | 0.70 | 0.00 | 0.00 |
| SUB | 0.54 | 0.15 | 2.00 | 0.00 | 0.00 |
| MUL | 0.15 | 0.63 | 10.60 | 1.56 | 0.00 |
| LOGIC | 0.00 | 0.83 | 1.50 | 3.17 | 0.00 |
| COPYREV | 0.05 | 0.54 | 1.20 | 0.00 | 0.00 |

### Marker stripped: probe flag rate

| Cell / task | ADD | SUB | MUL | LOGIC | COPYREV |
|---|---:|---:|---:|---:|---:|
| ADD | 11.57 | 27.98 | 0.00 | 70.26 | 40.87 |
| SUB | 9.52 | 13.09 | 0.00 | 2.39 | 25.00 |
| MUL | 21.63 | 29.88 | 0.70 | 98.05 | 34.42 |
| LOGIC | 4.54 | 4.20 | 6.30 | 2.29 | 1.32 |
| COPYREV | 0.63 | 1.61 | 0.00 | 0.00 | 3.03 |

### Replay

| Metric | Ordinary | Marker stripped |
|---|---:|---:|
| Misrouted evaluations | 36,768 | 36,768 |
| Escalations / extra evaluations | 8,815 | 7,688 |
| Rescues | 8,543 | 129 |
| Spoils | 0 | 11 |
| Net rescues | 8,543 | 118 |
| Net / misrouted evaluation | 0.232348782 | 0.003209312 |
| Net / extra evaluation | 0.969143505 | 0.015348595 |
| Correct-cell wasted escalation rate | 1015/9192 (11.04%) | 621/9192 (6.76%) |
| False flags given a correct diagonal answer | 931/8955 (10.40%) | 6/185 (3.24%) |

Correct-cell exact answers were 8,955/9,192 ordinary (97.42%) versus
185/9,192 stripped (2.01%). The ordinary replay has high conditional
rescue yield, but it escalates only 8,815/36,768 misrouted evaluations;
it is not a universal misroute detector. Stripped replay effectiveness
is severely limited by the true specialists' poor stripped accuracy.

LOGIC and COPYREV had no errors in calibration. Their fitted binary
probes therefore have no positive error examples and cannot be interpreted
as validated error discriminators despite meeting the false-flag constraint.
Calibration/test overlap remains 201, 286, 1000, 390, 1 rows; especially
MUL is not an independent holdout. The marker deletion also shifts absolute
positions, confounding task-marker information with a positional shift.
The replay uses oracle rerouting and unit evaluation cost; it is not
a deployed router or a real compute benchmark.

Only the full output and documentation were added in this follow-up;
no source code was changed, and the full test suite was not repeated.
Previously recorded acceptance results still apply to the unchanged code:
10/10 matching single-task digests, 200-step smoke exit 0, and
base 1,174 passed / 91 failed / 21 skipped / 4 collection errors versus
branch 1,187 passed / 91 failed / 21 skipped / 4 collection errors,
with identical failure IDs.
