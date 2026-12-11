# S-W6 — grouped FP32 BiVote NS-3

Base: `cb3909eaee8dd3aee69f972aab0ebeba32c65287` (`codex/wave2-combined`).
Tested implementation: `dbf8bcfb45828d17104c06397c575e688f952123`.

`BiVote(..., fast_ns3=True)` / `run_binary_chassis.py --fast-ns3` is the
independent, **default-off** switch already present at the base. S-W6 makes
its shape-group plan reusable and its GEMMs explicitly batched. The full
12-block, width-768 chassis has 12 matrices in each of four groups:
`[2304,768]`, `[768,768]`, `[3072,768]`, `[768,3072]`. Each iteration's three
GEMMs run via `torch.bmm` with group size 12 (36 batched GEMM calls across the
three iterations, instead of 432 separate matrix GEMMs). The norm is still
per-matrix, with the scalar NS-3 transpose rule, coefficients, FP32 polynomial,
and independent gradients. The rest of `finish` (raw alpha/beta gradients,
RNG draws, evidence, flips, governor, AdamW, clamps and install) remains in the
original layer order. Missing gradients are skipped, and an entirely inactive
shape group is not evaluated. The scalar `ns3` and flag-off path are unchanged.

## 200-step exact SHA check — PASS on CPU

This executor has PyTorch `2.15.0+cpu` and no CUDA device. The correctness
fixture retained all 12 blocks and 48 projections, but used width 64, context
32 and batch 4, FP32, seed 0, the S-W1 fixture seed 12345, all other flags off
(including the margin gate), and one CPU thread. The script reads both trainer
sources directly from their pinned Git commits; candidate-off is an extra
control. It confirms deterministic algorithms (enabled, not warning-only),
cuDNN deterministic true and benchmark false, highest FP32 matmul precision,
and the S-W1 cuBLAS configuration `:4096:8` **before** creating the fixture or
trainer. The environment setting was confirmed, but cuBLAS itself was not
exercised by this CPU run.

The SHA-256 covers installed model parameters and buffers, live gradients,
bits/evidence, alpha/beta and alpha anchors, AdamW moments/steps/param groups,
eta multipliers, step and flip counts, anneal and margin state, and trainer and
global Torch RNG states. The immutable grouping plan and implementation
selector are excluded. No numerical tolerance or post-result tuning is used.

| Arm | Step 200 SHA-256 | Flips |
|---|---|---:|
| Actual base, flag off | `e5b69bdace0ec5fad76f4b6bbc2125751f66bd03331b9dca05b0062f819a7acb` | 291518 |
| Candidate, flag off | `e5b69bdace0ec5fad76f4b6bbc2125751f66bd03331b9dca05b0062f819a7acb` | 291518 |
| Candidate, flag on | `e5b69bdace0ec5fad76f4b6bbc2125751f66bd03331b9dca05b0062f819a7acb` | 291518 |

All three matched at initialization and **every step 1–200** (201/201
checkpoints); initial digest:
`f6bb85c47e3ef825cfd33d93567c8252fe3859e547708198dbc37a8cbf72d62d`.
See `fast_ns3_parity_cpu.json` for actual source hashes, effective flags,
fixture hash, and every checkpoint digest.

Reproduce the CPU result from the branch root:

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python training/experiments/check_fast_ns3_parity.py \
    --candidate dbf8bcfb45828d17104c06397c575e688f952123 \
    --device cpu --dim 64 --ctx 32 --batch 4 --seed 0 --hash-every 1 \
    --out /tmp/w6-parity.json
```

The process exited **0** with this exact combined stdout/stderr:

```text
DETERMINISM CONFIRMED {"cublas_workspace_config": ":4096:8", "cudnn_benchmark": false, "cudnn_deterministic": true, "deterministic_algorithms": true, "deterministic_warn_only": false, "fp32_matmul_precision": "highest"}
baseline initial f6bb85c47e3ef825cfd33d93567c8252fe3859e547708198dbc37a8cbf72d62d final e5b69bdace0ec5fad76f4b6bbc2125751f66bd03331b9dca05b0062f819a7acb flips 291518
candidate_off initial f6bb85c47e3ef825cfd33d93567c8252fe3859e547708198dbc37a8cbf72d62d final e5b69bdace0ec5fad76f4b6bbc2125751f66bd03331b9dca05b0062f819a7acb flips 291518
fast_ns3 initial f6bb85c47e3ef825cfd33d93567c8252fe3859e547708198dbc37a8cbf72d62d final e5b69bdace0ec5fad76f4b6bbc2125751f66bd03331b9dca05b0062f819a7acb flips 291518
PARITY PASS fast_ns3 PASS default_off PASS first_fast_mismatch_step None
```

Missing `CUBLAS_WORKSPACE_CONFIG` was separately rejected before training
(exit 1); a digest mismatch exits 1 and writes the individual digests and
first differing checkpoint. This is **not** a GPU or full-width parity claim.
The separate exact check can be run on a CUDA machine at the full geometry:

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 python training/experiments/check_fast_ns3_parity.py \
  --candidate dbf8bcfb45828d17104c06397c575e688f952123 \
  --device cuda --dim 768 --ctx 512 --batch 12 --hash-every 200 \
  --out /tmp/w6-parity-cuda.json
```

## Focused and repository tests

`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_binary_train.py`
exited 0: `26 passed in 43.94s` (includes seven new tests for dispatch, four
independent shape formulas, and missing gradient / RNG order). The complete
`pytest -q tests` command exited 2 at collection on the branch **and** the
unmodified base: the same four `FileNotFoundError`s (`test_gate_split.py`,
`test_hours.py`, `test_slice_deadline.py`: absent `.github/workflows/grow.yml`;
`test_talk_saved.py`: absent `training/reports/retained-skills/work-order-cases.json`).
No claim of a green repository-wide suite; these files are already absent
from the pinned base. No generation/exam was run.

## Colab paired timing — not run

Download `colab/fast_ns3_t4_race.ipynb`, open in Colab, select a T4 runtime and
run in order. It pins the same base and tested implementation commit; the
candidate's only enabled speed flag is `fast_ns3`. It uses 12×768, context
512, batch 12, FP32. A fresh process per arm, three complete matched pairs,
ordered A/B, B/A, A/B; a fixed synthetic-byte fixture and identical initial
state within each pair. Five untimed warmup steps precede each 100-step
whole-step timed window. CUDA synchronization brackets the window; timing
includes the transfer, forward/loss, backward, all trainer updates and the
last GPU drain. It reports every pair's ms/step and speedup, medians, and JSON
and CSV receipts with runtime/fixture checks. The notebook JSON and all code
cell syntax were validated; its cells have no executions or outputs. No T4
race, throughput measurement, or GPU parity run was performed here.
