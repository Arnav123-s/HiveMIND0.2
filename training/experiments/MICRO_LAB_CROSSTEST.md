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
and replay arithmetic. No generated rows or weights are committed.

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
