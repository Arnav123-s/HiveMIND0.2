# S-W8b drift containment

This is an opt-in P3b experiment. The ordinary S-W8 commands and the generation
path keep their original behavior. See [S-W8](S-W8.md) for the export files,
thread settings, scoring protocol and loader. Use a fresh candidate path.

```sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
make -C bench/cpu check-engine
python training/experiments/ondevice.py "$P3B" "$STREAM" candidate.npz --threads 4 --rescue
python bench/cpu/bench_device.py "$P3B" "$RESULTS" --threads 4 --rescue
```

The second Python command independently starts every run at P3b. It measures
five alternating pairs per seed and checks state equality against the voting
control at every step. It also writes the full domain and peak RSS summaries.
Omit `--rescue` to reproduce the original run in a separate directory.

## Replaying the failure

With the S-W8 `verification.json` and three `seed-*.json` files in `$W8`, run

```sh
python bench/cpu/diagnose_drift.py "$P3B" "$W8" ablation.json --threads 4
```

This checks all 24 S-W8 parameter hashes and the input fingerprints. It
replays the largest final regression per seed, the first CSV step and the
two endpoints of the failed cold-share check. For each fitted state, the
`*_only` scores install a single change onto P3b. The `without_*` scores
remove it from the full update. These are counterfactual bpb differences
from P3b on the same eight blocks. Interactions make them non-additive.

For row bits B with density p, write W = α(B − p) + (β + pα). A change in
the second term shifts the output by that change times the sum of the
inputs. Fresh AdamW normalizes the correlated α and β gradients separately.
At step one each move is approximately the group rate times the gradient's
sign, even for a weak gradient. The margin gate modifies the loss and the
bit votes but imposes no bound on that common shift.

For example, on seed 9 CSV the row means alone caused +0.04559 bpb and
the LayerNorms alone caused +0.02415. The full change was +0.07550. On
seed 8 psychiatry bibliography, restoring the projection means reduced
step-two damage from +0.00161 to +0.00019. These effects arise even with
exact voting replay and zero bit flips.

## What S-W8b changes

Freeze both LayerNorms and all QKV parameters. Keep computing the raw
QKV gradient for the original four-projection voting control. Optimize
only the 4,608 α values in projections 45–47. For each row use

```
gα = sum(G * B) − p * sum(G)
β  = β_base − p * (α − α_base)
```

This holds the mean at its checkpoint value to FP32 precision. The
intersection of the original α and β clamps keeps both levels legal.
The NPZ still contains the full 16,896-value overlay. Loading it requires
no new model code, calibration samples or additional inference state.

The first two of eight Adam steps update both moments with zero learning
rate. The next six change the weights. Every step uses the next 128
targets exactly once and contributes to the optimizer state, loss trace
and cold-step curves. An unchanged candidate scores identically to P3b.
The step records expose actual weight changes via `overlay_changed`.

The two residual outputs use the trainer's α rate times sqrt(8/6) during
the six moving steps. This preserves the sum of squared scheduled rates
of eight full-rate steps. Projection 46 receives half that rate to limit
changes entering GELU. This is a fixed schedule, with no stream, seed
or domain selection. The schedule and active set were developed with
feedback from the known S-W8 failures. Treat the suite as regression
evidence. Independent new streams and multi-session behavior remain untested.
