# O4 prospective natural-correction census release

This directory contains the actual released event catalogue and raw factual
committed-update tapes, not a simulated replacement. The instrument is
**pilot-only**. The input trainer revision is
`3b1df6c7f1ecba47771de0b1d8e84e6b272ccf9d`, gamma 0.98, CPU Torch
2.15.0, one thread per trajectory.

## Read independently from the released bytes

From repository root:

```sh
python -m training.experiments.o4_catalogue_verify training/reports/o4-census --released --output /tmp/o4-verified.json
python -m training.experiments.o4_diagnostic_verify training/reports/o4-census --output /tmp/o4-diagnostics-verified.json
python -m training.experiments.o4_receipt training/reports/o4-census --output /tmp/o4-receipt.json
```

The first command independently reconstructs the complete event population,
first failures, absolute support values and reversion counts from the data
below. It does not need trainer or checkpoint files. The diagnostic verifier independently checks the full ledger, assignments and controls. The third command
aggregates the filed diagnostic receipts; it does not train or evaluate.

- `manifest.json`, `manifest.sha256`: preregistration, including fixed
  seed batches, 1100-update observation endpoint on the 2000-step schedule,
  panel and selection rules. Source hashes bind the capture source and Gate 0.
- `<task>-<seed>/trajectory.json`: panel, tensor topology, native endpoint
  and sparse-checkpoint digests. `steps.jsonl.gz`: every committed endpoint
  from step zero; initial packed bitplanes, sorted little-endian uint32
  realized flip indices, per-case native greedy output bytes and correctness,
  step/batch/state/Python RNG fingerprints, and prospective primary target.
  Bit addresses flatten the listed tensors in native row-major order;
  initial pack order is little-endian within each byte.
- `catalogue.jsonl.gz`: every wrong-to-right event with stable ID
  `task-seed:fix_step:target_index`, first loss or censor, support size,
  realized reverted count, loss age, primary/admission flags.
  Every birth's support and absolute post-values are exactly reconstructible
  from its fixing update and the bitplane tape, including never-lost births.
- `all_admitted_sham.jsonl.gz`: direction-matching capacity checks for every
  admitted complete loss.
- `diagnostic_events.jsonl.gz`: actual selected 256, complete support/value
  objects and replay checkpoint references; `diagnostics/` contains frozen
  per-shard manifests, full event outcomes, timings and resource receipts.
- `verification.json` and `checkpoint_verification.json`: full local
  verification receipts; `released_verification.json` independently checks
  the smaller release without the bulky checkpoint files.
- `gate0.json`, `gate0_natural_correction.bin`,
  `stock_control.json`: the executed native installation/continuation tests.
- `receipt.json`: machine-readable census and routing results.

## Regenerate the native checkpoint tape

The sparse 4 MB checkpoint payloads and derived fork checkpoints were used
during execution and independently checked; they are not duplicated in git.
The release contains their SHA/digest receipts, complete seeds/config and
all observed tapes. To regenerate them in a new output root (with the exact
source and CPU environment), run:

```sh
mkdir -p /tmp/o4-replay
cp training/reports/o4-census/manifest{.json,.sha256} /tmp/o4-replay/
for pair in 'add 810000' 'sub 810001' 'add 810002' 'sub 810003'; do
  set -- $pair
  python -m training.experiments.o4_census capture --root /tmp/o4-replay --task "$1" --seed "$2"
done
python -m training.experiments.o4_census catalogue --root /tmp/o4-replay
python -m training.experiments.o4_catalogue_verify /tmp/o4-replay --output /tmp/o4-replay/verification.json
python -m training.experiments.o4_replay --root /tmp/o4-replay
```

For byte-independent comparisons, compare decompressed JSONL row values and
canonical state digests, not gzip timestamps or torch serialization metadata.
The replay module validates native parent/batch/RNG fingerprints at every
replayed committed step and emits new native checkpoint paths for
diagnostics. Use the corresponding frozen shard manifests for seeds and
resource limits; path-dependent receipt hashes will change when relocated.

The original Gate 0 calibration used the actual audited seed-101 add step-32
checkpoint, shipped here as `gate0_parent_step32.pt` (whose byte SHA and
canonical digest are in gate0.json). It was not a census trajectory. The
frozen Gate 0 source intentionally asserts that HEAD is the certified
trainer revision. To rerun that exact fixture, use a separate checkout of
`3b1df6c7f1ecba47771de0b1d8e84e6b272ccf9d`, copy the released
`training/experiments/o4_gate0.py` into its experiments directory without
committing, and run `python -m training.experiments.o4_gate0 --checkpoint
/path/to/gate0_parent_step32.pt --out-dir /tmp/o4-gate0`.

The full-repository test suite is blocked during collection by four
pre-existing missing-artifact errors, independently reproduced on the pinned
source base; targeted census verifier tests pass. Do not treat the pilot as
a confirmatory B success or failure.
