# Mixed-task micro-lab bench (mix5)

Opt-in to the existing cell harness; no trainer or mechanism changes:

```python
from training.experiments import micro_lab as lab
# Supply the same seed and schedule in each future paired arm.
# lab.run_cell(task="mix5", trainer="bin-muonbivote", steps=..., seed=0,
#              gamma=0.98, tau=64, raw_grad_gate=False)
# lab.run_cell(task="mix5", trainer="bin-muonbivote", steps=..., seed=0,
#              gamma=0.98, tau=64, raw_grad_gate=True)
```

The CLI also accepts the explicit filter `--only mix5/bin-muonbivote` and
the existing `--raw-grad-gate` flag. Ordinary stage sweeps are unchanged.

## Protocol

- Default model: dim 64, 3 layers, 48 context, 256 byte vocabulary.
- Every batch has 256 independently sampled examples, with exactly 77 MUL,
  56 ADD, 56 SUB, 41 COPYREV and 26 LOGIC. Shuffle the task positions before
  sampling examples using the private seeded data RNG. Evaluation and the
  fixed loss probe have independent RNGs; the trainer never uses the data RNG.
- Marker bytes 1–5 respectively identify ADD, SUB, MUL, LOGIC, COPYREV.
  Each marker is prepended once; arithmetic prompts share the ASCII `|`
  separator. Generator operand distributions and other task formats are
  unchanged.
- Mask all targets through the prompt's equals sign and padding. Average
  answer-token cross-entropy (including the existing NL terminator) inside
  each example, then average the 256 example losses.
- With the default held seed 777000, draw 2,048 distinct prompt/answer rows
  per task via the existing held-set generator. Evaluate greedy free-running
  exact match separately and take the equal-weight macro mean.
- The marker probe uses seed 777001 and 1,000 distinct operand pairs drawn
  from the MUL generator restricted to `b <= a` (common arithmetic support).
  Present each pair under ADD, SUB and MUL markers with otherwise identical
  prompts. For pairs with at least one correct presentation, divide the
  number of correct presentations by three times the number of eligible
  pairs. Report the numerator and eligibility count; accuracy is JSON
  null if no pair is eligible. Coincident correct answers count as correct.
- At step 500, every subsequent 500 steps, and the final step, print a
  structured `MIX5 EVAL` record and append it to `task_curve`, including
  `per_task_em`, `macro_em`, and `marker_obedience`. The result repeats
  the final values; the existing `curve` reports rounded macro EM.
- `held_n`, `held_seed`, `dim` and `eval_every` retain their explicit
  harness override semantics for small unit tests. The default protocol uses
  the values above. Only mix5 changes the default evaluation interval and gamma.

## Interpretation limits

The neutral separator eliminates the literal arithmetic operator signal, not
all statistical task cues: the unchanged SUB generator constrains `b <= a`,
MUL uses at most two digits, and LOGIC and COPYREV have recognizable formats.
Strict indistinguishability would require changing the existing generators,
which this build deliberately does not do. The counterfactual probe controls
the arithmetic surface text exactly at a common operand pair. Held-out means
a separately seeded, internally deduplicated exam (as in single-task mode);
it is not a blacklist of examples that a fresh training draw can never repeat.

## Build-only smoke

One ungated 200-step functionality smoke, seed 0, batch 256, dim 64,
gamma .98, tau 64, default held exam and probe, Torch 2.15.0+cpu, one thread:

| Task | Exact match |
|---|---:|
| ADD | 54/2048 |
| SUB | 96/2048 |
| MUL | 223/2048 |
| LOGIC | 469/2048 |
| COPYREV | 65/2048 |
| Macro | 907/10240 |

Wall time: 37.3 s (training plus final exam); total flips: 62,799.
Marker obedience: 241/504 (168 eligible of 1,000 pairs).
No deciding experiment or paired efficacy comparison was run.
