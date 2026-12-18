# Binary equal-bytes runner

This standalone experiment does not touch the HiveMIND generation path.

## Original micro-lab (source-backed)

The supplied original `micro_lab.py`, `BINARY_SPEC.md`, and
`run_binary_chassis.py` are preserved as reference files. Run the winner
unchanged from the repository root with PyTorch installed:

```sh
python training/experiments/micro_lab.py --stage A --steps 500 --only bin-pwm
```

The original CLI appends completed cells to `training/experiments/results.json`
and prints a DONE line for each cell. It runs on CPU with one Torch thread.
For incremental, fsynced interval results use the aligned runner instead:

```sh
python training/experiments/run_binary.py --smoke --out smoke.jsonl
```

The smoke path calls the original `Tiny`, `make_batch`, `held_set`,
`exact_match`, and `BiVote(ortho=True, pwm=True)` directly, including its
original seeds, learned position embeddings, tied token head, row-RMS
votes, raw-gradient alpha/beta updates, annealed eta, stochastic rounding,
Schmitt reset, flip governor, and hashed binary PWM comparator. It also
preserves the original answer-only cross-entropy and separate fixed
256-example probe batch (seed 31337 + task index). The original evaluator
generates without padding in prompt-length buckets. Defaults: dim 64,
3 layers, 4 heads, context 48, batch 256, 500 updates per task, 256 held,
init seed 1234, train seed 555+task index, held seed 9000+task index.
The original micro reference arms are available with `--arm all`.
No reconstruction opt-in is needed for these CPU smoke paths.

Expected published winner targets (see PR #22 for measured reproduction):

| Task | EM | Probe loss |
|---|---:|---:|
| add | .055 | 1.381 |
| sub | .094 | 1.371 |
| mul | .160 | 1.217 |
| logic | .551 | .284 |
| copyrev | .051 | 1.610 |

Use `--steps 1 --batch 8` only for a wiring diagnostic, not a reproduction.

## Full scale remains an exploratory port

The original `run_binary_chassis.py` documents the actual full-scale stream
(FineWeb-Edu sample-10BT, 350 MB UTF-8 bytes by default, 2 MB held tail,
first 256 nonoverlapping blocks) and trainer setup. It imports the original
140 KB `train.py` which has not yet been supplied, so it is a **reference,
not runnable in this PR**. Its BiVote call does not explicitly select NS/PWM;
the missing chassis must be checked for the winner configuration.
Do not run the 80-minute jobs in this environment.

The current standalone full-scale path of `run_binary.py` retains its
previous exploratory port, including rotary attention, provisional counter
update/quantizers, RNG/window sampling, and evaluation. These differ from
the original micro-lab and/or the chassis reference. It still requires
`--allow-reconstruction` and must not be used to claim a reproduction or
compare to the parked 1.8573 BPB. Route D is rejected until the missing
chassis implementation arrives.

After the original chassis arrives and is verified, use its commands
from `BINARY_SPEC.md` (not the exploratory port). For reference, the
standalone port accepts an immutable byte stream and held length:

```sh
# Exploratory port commands, not the original Colab experiment.
for DIM in 768 1088; do
  python training/experiments/run_binary.py --allow-reconstruction --arm bivote --dim "$DIM" --layers 12 --batch 12 --minutes 80 --data "$DATA" --held-bytes 2000000 --out "bin${DIM}.jsonl"
done
# Equal-step exploratory controls (choose N beforehand).
for DIM in 768 1088; do
  python training/experiments/run_binary.py --allow-reconstruction --arm all --dim "$DIM" --layers 12 --batch 12 --steps "$N" --data "$DATA" --held-bytes 2000000 --out "matched${DIM}.jsonl"
done
```

The equal-bytes comparison is **binary 1088 vs ternary 768**; binary
768 vs ternary 768 is equal params. Equal-step and equal-wall-clock
protocols are distinct. The exploratory decoder has pre-LayerNorm, rotary
causal attention, 4x GELU FFN and untied byte embedding/head. Linear counts
match 84,934,656 and 170,459,136, but total parameter counts may differ from
the spec because the original remaining tensor layout is unknown.
Theoretical packed linear sizes are 10,616,832 and 21,307,392 bytes;
ternary 768 is 21,233,664 bytes. The lab convention is 1.125 bytes/weight
for packed bits + one-byte evidence, or 1.1328 at dim 768 including fp32
alpha/beta. Neither the micro-lab (float bits and int16 evidence) nor the
exploratory full-scale port actually realizes these packed resident sizes.
GPU/T4 fit and speed remain unverified.

The aligned runner writes append-only JSONL, flushed and fsynced after
every probe interval and completion. Use a fresh output path per experiment.
Elapsed wall time includes training and probes after initialization.
No checkpoint/resume is implied; use persistent storage on Colab.
