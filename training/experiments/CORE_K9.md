# Core K9 — plain experience replay only

Preregistered before the run. This arm tests the claim that the borrowed memory
design's retention effect is due to its bank. Both must hold:
- Mean A retention half-life >= 5 x 20.6666667 = 103.3333333 ordinary B steps.
- End-of-B forgetting gap reduction >= 30%, defined as
  (mean replay final retention - mean bare final retention) /
  (1 - mean bare final retention). Bare mean = 4.1666667%; replay mean must
  reach >= 32.9166667%.

Meeting both is the stipulated evidence that the bank is doing nothing on this
retention axis. No adoption call. The K1 validity lines remain in force;
a blocked or invalid run is not evidence. Censored half-lives remain censored:
the exact mean/SD are undefined; the conservative mean lower bound uses step
397 for a missing 5-step sustained crossing over 400 steps.

## Protocol

K1's A, probe/restore, B and joint controls, model, trainer, data, hyperparameters,
seeds, and reducer are unchanged. Run the opt-in arm with
`--plain-replay`; the original invocation is still bare K1. No bank, overrides,
gates, new inference path, altered trainer, or B exemplars in the reservoir.

Use the 25,600 A training-window occurrences (64 per step x 400) whose causal
targets are verified by the fixed A oracle and K1 contradiction audit.
Algorithm R (uniform replacement reservoir) with 4,096 slots processes those
occurrences in observed order. It is populated from the A trace at the
boundary, independent of model predictions, then frozen. Duplicate windows
may occupy different slots; no eval-only examples are inserted. A dedicated
seeded Python RNG is used for the reservoir and sampling, so the original
A and B batch RNG and probe/restore are untouched. During B only, after B
steps 16, 32, ..., 400, sample a full batch of 64 reservoir entries uniformly
with replacement and perform one additional ordinary trainer update. This
is 25 extra updates over 400 B steps, or 6.25% additional updates in B.
The trainer's existing update-indexed schedule is not modified or retuned;
extra updates advance the optimizer and trainer clocks normally. The original
800-step schedule length is fixed, so A is not altered.

Retention is measured at each ordinary B step after any scheduled extra
update (including step 400), with the original five-step sustained crossing.
The original joint control is restored from A and remains unchanged.
Each extra batch and prediction is logged separately in the B trace row.
Offline verification rebuilds the reservoir, checks every draw/cadence and
reconstructs the unchanged ordinary A/B sample sequence. The JSON and CSV
comparison give paired seed metrics and preset-line checks. The boundary
reservoir and RNG are also saved for inspection.

Colab T4 only, using the pinned code. Offline reduction:
`python -m training.experiments.core_k1 --out /path/to/run --plain-replay --replay`.
