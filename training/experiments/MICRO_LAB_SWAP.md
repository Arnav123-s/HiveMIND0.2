# Checkpoint-swap retention harness

This is an opt-in diagnostic driver, not a retention verdict or a change to
the default single-phase micro-lab. The supported task pairs are `add-mul`
and `copyrev-logic`. The CLI fixes synchronous bin-muonbivote, dim 64, batch
256, gamma 0.98, tau 64, margin gate off, held seed 777000 and 4096 task-A
held examples. Both phase lengths, seed and the savings cap are explicit.

Requested functional smoke command (not a deciding experiment):

```sh
python -m training.experiments.micro_lab_swap \
    --pair add-mul --seed 101 --phase1 300 --phase2 300 \
    --savings-max 300 --jobs 4 --output /tmp/micro-swap-smoke
```

## Protocol

- One phase-1 trajectory, saved to `S1.pt`. Each arm loads an independent
  copy of that full checkpoint, including model tensors, bits, evidence
  counters, alpha/beta, AdamW groups and moments, clock, governor, flip
  state, and RNGs. The training update is shared with `run_cell`.
  Checkpoints are between optimizer updates; transient optimizer-owned
  gradients will be cleared at the beginning of the next training update.
  Use only trusted checkpoint files.
- The vote-eta horizon is phase 1 + phase 2, with no schedule reset between
  phases. P and R train B; C and C2 train A. P/R share the same B examples
  and C/C2 the same A examples, from S1's data RNG. R independently draws
  new counters uniformly from the trainer's original integer [-32, 32]
  distribution with seed + 1000003, leaving bit/float state and the vote
  and data RNGs untouched.
- C2 masks the whole example if all scored tokens (including EOS) are
  correct with margin >= 2.0. With causal teacher forcing this implies
  exact free-running correctness. Non-skipped tokens retain their original
  CE gradient scale (original scored-token denominator); an all-skipped
  batch advances the step clock but performs no parameter/counter update.
- Snapshot steps are 10, 30, 100, 300, 1000 and the final phase-2 step,
  deduplicated and clipped to the phase length. Files `<arm>-<step>.pt`
  contain the unmodified training state. The JSON report includes each
  digest and the full factorial of task-A held scores. The row labels are:

| Result key | Bits | α/β | Other floats |
|---|---|---|---|
| as_is | S2 | S2 | S2 |
| s1_bits | S1 | S2 | S2 |
| s1_floats | S2 | S1 | S1 |
| s1_ab | S2 | S1 | S2 |
| s1_other | S2 | S2 | S1 |
| s1_bits_ab | S1 | S1 | S2 |
| s1_bits_other | S1 | S2 | S1 |
| s1_all | S1 | S1 | S1 |

  Here S2 denotes the current snapshot. Other floats include embeddings
  (the tied output head), normalizations and other shared model tensor
  state, and corresponding float optimizer/governor state. The effective
  QLinear weight cache is re-derived as alpha * bit + beta; optimizer
  moments follow the corresponding float group. Counters, clocks and RNGs
  remain S2 in all hybrids. No hybrid is trained. Evaluation restores the
  exact original snapshot.
- Final snapshots additionally undergo a **50-step scales-only refit** on
  task A. The refit uses the snapshot's alpha/beta AdamW group and moments;
  none of the shared trainable weights, bits, counters, their optimizer
  states, governor, clock or training RNGs are updated. The same independent
  data stream (seed + 2000003) is used for all arms, with the same batch
  size and generator as phase 1. Refit is performed on a copy, not the
  saved final state used for savings.

## Logging and savings

Hamming is an absolute count for each named QLinear layer. Flips and
flips/step are accumulated over phase 2; a back-flip is a committed bit
change toward its own S1 value (not the four-step reversal proxy). A null
fraction means zero flips. Relative alpha uses the actual exp(log_a);
relative changes are Euclidean norms across concatenated rows divided by
the S1 norm. Vote magnitudes are absolute incoming evidence before leaky
counter addition, rounding and saturation. The streaming histogram uses
0.125-unit bins up to 128 (overflow counted separately); its mean uses
the actual magnitudes, quantiles are bin midpoints or the overflow lower
bound. Zero votes are included; a fully skipped batch contributes no votes.

Savings uses the unrefitted P final state and continues training A without
resetting optimizer/counters; the schedule is at its terminal eta. The
from-scratch comparison replays the exact phase-1 initialization, stream
and horizon, only up to phase 1's length. Both measure the first step
(including zero) at or above 0.95 * unrounded S1 exact match. For efficiency,
the per-step scan checks every supervised token including EOS by teacher
forcing (causal prefix equivalence to greedy generation), then verifies
candidate crossings with the standard free-running evaluator. A not-reached
target is censored (`steps: null`) and the cap and last score are retained.
Because teacher-forced and greedy forward shapes differ, very close
floating-point argmax ties could in principle affect the scan; canonical
scores are used for the swap/refit results and reported crossing.

The smoke originally ran before the split/refit amendment; to add the
amendment measurements to saved checkpoints without redoing training,
original evaluations or savings, call `augment_report(output_directory)`
in the driver. It verifies each saved digest, preserves existing scores,
adds only missing swap combinations, and refits only if not already done.

## Functional smoke receipt

The complete 16-snapshot report (all eight swap scores, every per-layer
Hamming count, vote summaries, state digests and final refits) is in
`MICRO_LAB_SWAP_SMOKE.json`. It comes from seed 101, add→mul, 300/300,
with 50-step scales-only refits added from the original saved snapshots.
All 16 `s1_all` scores equal the original S1 score, 0.52978515625; every
snapshot also satisfies sum(layer Hamming) = total flips − 2 × back flips.

Final step 300, task-A exact match (%):

| Bits / αβ / other | P | C | R | C2 |
|---|---:|---:|---:|---:|
| S2 / S2 / S2 | 0.2441 | 79.3457 | 0.0488 | 81.1768 |
| S1 / S2 / S2 | 30.0781 | 40.2588 | 34.0820 | 36.3770 |
| S2 / S1 / S1 | 0.0977 | 65.1367 | 0.0488 | 63.5986 |
| S2 / S1 / S2 | 0.1221 | 73.5352 | 0.0488 | 72.0947 |
| S2 / S2 / S1 | 0.1465 | 77.5879 | 0.0488 | 79.1748 |
| S1 / S1 / S2 | 50.6592 | 50.3174 | 50.3906 | 49.6582 |
| S1 / S2 / S1 | 39.6240 | 44.7510 | 43.9209 | 42.7002 |
| S1 / S1 / S1 | 52.9785 | 52.9785 | 52.9785 | 52.9785 |
| 50-step αβ-only refit from S2 | 1.0986 | 81.0547 | 0.4639 | 82.5439 |

At the 0.5032958984375 target, the smoke's first observed crossing was
step 197 for P→A relearning (EM 0.511962890625), and step 295 for the
phase-1 replay (EM 0.51025390625); both within the explicit 300-step cap.
These are functional measurements, not evidence of retention or savings
efficacy.

### Verification

PyTorch 2.15.0+cpu, one Torch thread per cell.

- Base HEAD `3f9dfa4`: four 12-step state digests (ungated MuonBiVote,
  raw-gated MuonBiVote, STE and phased PWM) matched after the change.
  The full-size 10-step ungated run at the requested config also matched
  the base digest exactly:
  `1cb894246e2970c4282b5ddf97fbb7abd8fac1122cfb85cc90abb7a34d8a0fa2`.
- `python -m pytest -q tests/test_micro_lab*.py` (before amendment): exit 0,
  115 passed, 2 warnings in 365.82s. This includes the legacy 2000-step
  regression test, not a new deciding experiment.
- `python -m pytest -q tests/test_micro_lab_swap.py` (after split/refit
  amendment): exit 0, 19 passed in 24.09s.
- `python -m pytest -q 'tests/test_micro_lab_swap.py::test_checkpoint_50_plus_50[harness]'`:
  exit 0, 1 passed in 31.22s. The full-size 50+50 checkpoint fork matched
  uninterrupted 100-step digest and held-out score exactly, including
  the immediate reload at step 50. This is in addition to the small-shape
  round-trip test.
- `python scripts/lean_tests.py` (started before amendment): exit 0,
  1172 passed, 21 skipped, 80 deselected, 47 warnings in 853.48s.
  Its existing reviewed exclusions were not changed. The amended
  swap suite and full-size gate were then checked separately, replacing
  the old swap tests and adding two cases without restarting the long
  suite. Combined distinct passing coverage: 117 focused, 1174 lean.
