# Binary micro-lab readability probes

Measurement only; nothing is installed in training. Use the module from the
repository root with the existing micro-lab Python environment (Torch and NumPy):

```sh
# Deciding experiment (not run during this build)
python -m training.experiments.micro_lab_readability --output readability.npz
# Short functionality smoke
python -m training.experiments.micro_lab_readability --steps 200
```

The default trains one mix5 cell for 3,000 steps, dim 64, 3 blocks, batch 256,
bin-muonbivote, gamma 0.98, tau 64, margin gate and raw-gradient gate off,
seed 101, held seed 777000. The benchmark's stratification, marker bytes,
neutral arithmetic separator, answer loss, optimizer, schedule, and periodic
evaluation are reused directly. Only the explicit `mix_mul_21=True` option
changes the MUL generator: choose 1 or 2 digits for A as before, then choose
B uniformly in 0–9. This option also enumerates all 1000 MUL pairs in the
held exam (shuffled with the held seed), avoiding rejection-sampler exhaustion.
The common-support counterfactual marker panel is separately capped at its
955 possible pairs (B <= A). Other held panels retain 2048 examples each.
Default uncalibrated benchmark and single-task paths are unchanged.

## Signal and probes

The harness saves the final checkpoint with the existing bench API, restores
only the model state into a separate frozen Tiny model, and discards the
temporary checkpoint. No hooks or probe computation run during training.
The extractor observes the input to each block's fc2 (actual post-GELU MLP
output, 256 channels at dim 64). It partitions channels into eight contiguous
equal groups and uses fraction strictly positive as the activation rate.
For group g, normalized rate is `8 * positive_count_g / total_positive_count`,
zero when the layer is silent. Thus non-silent rates sum to eight, up to
rounding error. Rates are nearest-rounded into Q20 fixed-point integers.

For each group, the recurrence is `avg += (rate - avg) >> shift` with
shifts 2, 5, 8 (approximate time constants 4, 32, 256 tokens). Every example
starts with zero state, including when batched with other same-length prompts;
there is no cross-example history, padding, or answer token in the features.
Capture the snapshot at the equals sign immediately before predicting the
first answer token. The full vector has 120 features (3 layers × 5 channels ×
8 groups: instantaneous, fast, medium, slow, fast-minus-slow). The instantaneous
variant is a strict subset with 24 features (3 × 8). Feature order is layer,
signal, group.

A separate bench free-running greedy exact-match evaluation labels each row
wrong=1/right=0; the extractor never sees either generated or reference answers.
The bench evaluator's 14-token cap and exact-match definition are unchanged.
Train/test rows are disjoint, jointly stratified by task and correctness
(~70/30 split, seed 777002; singleton strata stay in train). The same split is
used for all probes. Both task and error probes use L2-regularized linear
softmax regression (including the binary case), fitted with full-batch L-BFGS
and training-only standardization. The regularization is fixed, with no tuning
on test rows. Majority task is selected on training labels and evaluated with
the same five-class macro-F1 on test rows. Wrong AUROC uses held-out
probabilities and half credit for ties; undefined when a class is missing
from either split (JSON null).

The final `READABILITY` JSON prints the four requested scores plus majority
macro-F1, train/test and wrong counts, per-task counts and bench EM, and the
training state digest. Optional NPZ stores prompts, reference answers, task
IDs (see task_names), wrong labels, both feature matrices, train/test row
indices, and the JSON report. No weights or generated data are committed.

## Build-only smoke

Torch 2.15.0+cpu, one thread, 200 steps (schedule horizon 200, not a partial
3,000-step run), seed 101, full held panel. Exit 0. 9,192 rows; 6,435 train
(5,800 wrong), 2,757 test (2,486 wrong).

| Probe | Full | Instantaneous only |
|---|---:|---:|
| Task macro-F1 | 0.9983566613 | 0.9056903378 |
| Wrong AUROC | 0.9048264376 | 0.8292890371 |

Majority macro-F1: 0.0728567191 (SUB). Bench macro EM: 0.1179515625.
MUL EM 288/1000. All extracted wrong labels reproduce the bench's per-task
EM. Smoke training digest:
`343649897859be7763b4ec7b1503f403c880dc59e282333cca8379e5e3635149`.

Ten sampled calibrated mixed batches contained 770 MUL examples; all second
operands were single digits, all ten digits appeared, both first-operand
lengths appeared, and all answers and batch counts matched.

## Non-interference check

On the exact parent 2e5a785 and this branch, with Torch 2.15.0+cpu,
one thread, uncalibrated mix5, seed 101, dim 16, batch 256, 8 steps,
held_n=8 and eval_every=4, the bench state digests are identical:
`f0df9177154d644c31f3b29b63e0dbb2f198cfcb3292e1de4d992583ad20af47`.
The same-environment comparison also matched all ten single-task
(raw gate off/on) digests. The existing older golden single-task digests
did not match this environment on either the parent or this branch;
the actual same-environment digests did match exactly.

## Disclaimer

- Assumptions: activation rate means the fraction of strictly positive post-GELU channels; groups are contiguous and equal-sized. I used the specified (2,1) operand distribution, a zero initial EMA state, the equals-sign snapshot and the bench's greedy exact-match definition. “Held-out” means independently seeded and deduplicated as in mix5, not guaranteed unseen during network training; the probe fit and test rows are disjoint.
- Alternatives considered and rejected: editing the training forward or optimizer (would risk changing training); teacher-forced or post-answer summaries (would leak the answer); unequal probe splits or nonlinear classifiers (would confound the linear readability comparison). I used the existing checkpoint and read-only hooks instead.
- Risks and limits: explicit task markers, prompt format, length and task-specific error prevalence may explain some or all of the scores; short reset-delimited prompts cannot exercise the slow EMA at equilibrium. The exhaustive MUL panel can overlap training draws. One seed, one split and a 200-step smoke do not establish efficacy, generalization or a causal error signal. State digests are sensitive to runtime differences.
- Evidence that would change my approach: the 3,000-step run, repeated seeds/splits, marker/length-matched controls, within-task or task-conditioned error AUROC, and comparison against an untrained net. Evidence that a different calibrated RNG sequence or activation-rate definition was intended would warrant a matching rerun.
