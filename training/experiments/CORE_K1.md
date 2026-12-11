# Core K1 retention harness — preregistration

The Move 1 reference is commit 5cca0d7ec27b2463e76cca00ffa2f8cb6d45cb21.
No production-path or trainer changes. The byte-valued Tiny (dim 64, vocab
256) and the original BiVote(ortho=True, gamma=0.98, tau=64) are used directly.
CUDA T4 computes logits and gradients, which are passed to the unmodified
CPU MuonBiVote update, preserving its seeded CPU stochastic rounding and
exact install semantics. All three seeds use the same fixed byte windows.

Two independent periodic 48-byte streams have disjoint input byte alphabets.
Enumerate every cyclic 9-byte window and check every causal input prefix
against its target byte (including intra-stream conflicts). This is a bounded
synthetic retention measurement, not evidence about natural language.
Train next-byte cross entropy over all eight causal positions; evaluate
last-byte exact correctness for every pattern, after every update. The trace
also contains the input windows and per-window pre-update last-byte
predictions/correctness. Logged windows make the entire sequence of batches
replayable, independent of a random generator.

- A: 400 updates, then two identical full evaluations without training.
- B: 400 updates, no A mixing, starting from A's complete checkpoint.
- Replay preflight: one B update then restore the complete A checkpoint,
  install and repeat that exact update; compare the resulting full state
  digest and observed outputs. This probe is logged, but not counted.
- Reachability control: restore A (including switches, evidence, log row
  scales, offsets, optimizer, gradients, schedules and RNGs), install,
  then train 400 steps of 50/50 A+B. Restore digest must match the boundary.
  No test-time selection or alteration of the B-only trajectory.

Let S be A patterns correct at the A boundary. Churn is the fraction of all A
patterns whose correctness changes between the two no-update evaluations.
Directional false loss is the fraction of S that becomes incorrect on the
repeat. Retention after k B updates is 1 - max(0, fraction of S incorrect at
k minus directional false loss). Half-life is the first B step of five
consecutive steps with corrected retention <= 0.5; if not observed, report
right-censored >400 (or not confirmed by horizon for a late short crossing).
No interpolation or fabricated finite value. Mean and sample SD are
reported if all three crossings are observed; otherwise undefined.
Best sequential retention is max corrected retention when B is >=90%;
best reachable is max of sequential and mixed control at that same B
mastery constraint. These are observed maxima, not a theoretical bound.

Pass/fail lines (frozen before any run): see core_k1_manifest.json.
The experiment explicitly rejects a non-Colab or non-T4 runtime.
Offline score recomputation: python -m training.experiments.core_k1
--out /path/to/run --replay (no Torch or GPU required).
A separate folder contains this run's trace files, checkpoints, manifest,
patterns, contradiction audit, results JSON and CSV. See the notebook for
Colab launch and billing measurements.
