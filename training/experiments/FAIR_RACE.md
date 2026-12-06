# Fixed-step binary / ternary race

This is a new reference trainer, not the historical ternary chassis. The
historical 1.8573 BPB is **not** a matched result.

From the repository root, with the exact raw byte corpus used for both arms
and a persistent output directory:

```sh
python training/experiments/run_fair_race.py --smoke --seed 4101 --data-file /content/bytes.u8 --out /content/fair-race
python training/experiments/run_fair_race.py --seed 4101 --data-file /content/bytes.u8 --out /content/fair-race
```

The first command runs both arms for 300 steps; it must pass before the
second can run either arm for 3084 steps. Choose six seeds in advance (for
example 4101 through 4106) and run one full pair per seed. Keep the same data,
software, hardware, and output root across pairs; no omitted or selectively
replaced seed pairs. A failed or interrupted attempt leaves its directory for
inspection; to retry, use a fresh root and repeat the smoke.

The race is locked to 12 layers, context 512, batch 12, sequential stream,
2 MB held tail, the existing fixed 256-block eval subset, and the unchanged
BiVote configuration (dim 768, gamma .98, tau 64, no opt-in speed or margin
flags). The ported fixed-step scheduler uses step / budget as its progress
fraction; the smoke compresses the same anneal shape over its 300-step budget
and is not a checkpoint at step 300 of a full pair. Layered (dim 1088) uses median-gated sign votes at threshold 32,
one trit per projection weight, a learned log-row-scale (micro_lab.Vote),
and fresh gradients every step. The historical comps=2 constructor argument
is retained only for compatibility. The two models share the decoder and
loss implementation, but their widths and trainers necessarily differ.

## What is actually counted

`trainer_state_bytes` counts actual tensor bytes (numel times element size)
of the authoritative discrete projection state, evidence, scale parameters
and anchors, shared model parameters, optimizer state (including moments and
step tensors), and the binary trainer's RNG state. The ternary value and
signed pre-threshold counter are stored losslessly together in one uint8
tensor per projection. The low two bits are trit + 1; the high six bits
are count + 31. A threshold hit resets to zero, including an outward hit
at a saturated endpoint, so a persisted count never exceeds 31 in magnitude.
No secondary per-weight trainable shadow is retained.

The dense QLinear parameters used for forward/backward are derived mirrors
of the native projection state; they are **not** an independent learned
state. They are nevertheless real allocated tensors and are reported as
`dense_projection_mirror_bytes`, and the sum is
`trainer_plus_mirror_bytes`. The two widths do **not** match on that latter
metric, nor is this a peak-device-memory or equal-FLOP race. If equal bytes
means all resident copies rather than native trainer state, the supplied
widths are not matched and these results cannot establish that claim.
The earlier runner's `mech_state_bytes` and `packed_weight_bytes` are legacy
mechanism/logical inference storage fields, not the actual race total.

Each arm appends a record in the pair directory and the output root
(`results.jsonl`). The final checkpoint contains the installed model's
state_dict plus the native projection representation and row scales.
These are final weights, not full resumable optimizer checkpoints.
Curves include step zero and final held BPB. The runner checks completion,
step count, observed stream position/passes, target count, data and held
subset fingerprints, fixed settings, and actual native byte totals (within
2% relative to binary). It requires finite scores for both arms. For smoke,
both scores must improve and the absolute final gap must be <= 0.35 BPB.
A full pair requires a matching passing smoke record and both smoke
checkpoints; the record is bound to the data and chassis code hashes.

The result compares these two particular learning algorithms under matched
native state and exposure, not the intrinsic capacity of the alphabets in
isolation. Report all six paired BPB differences (ternary minus binary),
their mean and spread; don't compare to unrelated historical scores.
