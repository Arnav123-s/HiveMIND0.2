# S-W7 — one-pass BiVote counter / bit / flip update

**Base:** `cb3909eaee8dd3aee69f972aab0ebeba32c65287` (`codex/wave2-combined`).
**Tested implementation:** `19a11d46e569ed42a16be9ccc32badb00c49c1f7`.
This is an independent branch from the pinned base; it incorporates neither
S-W3 nor S-W6.

## Single opt-in change

`BiVote(..., bivote_fuse=True)` / `run_binary_chassis.py --bivote-fuse`.
The flag defaults to false. It is independent of `--fast`, which retains its
original three switches. When disabled, the eager arithmetic and existing
runner settings remain unchanged; no fused-kernel import or build occurs.

When enabled, the post-NS-3 clipped FP32 vote and one original `torch.rand`
draw enter one fused update per active matrix:

- leak the signed int8 evidence, add the vote (including existing optional
  margin compensation), stochastic-round using the **original generator and
  layer order**, and clamp to `[-127,127]`;
- decide upward/downward Schmitt flips, write the new logical binary weight
  and reset flipped evidence to `+32`/`-32` (the locked default);
- accumulate the integer flip count while writing both outputs, without a
  separate matrix-sized mask/reduction pass.

CPU uses a compiled native C loop with `-ffp-contract=off -fno-fast-math`;
CUDA uses one explicit Triton kernel with `enable_fp_fusion=False`, a block
integer reduction and a scalar atomic sum. A CUDA scalar is zero-initialized
before launch, not a separate matrix pass. FP32 multiplies and adds preserve
rounding boundaries; no eager fallback is allowed with the switch enabled.
Transposed NS-3 vote strides are read directly. The RNG draw, NS-3, row-RMS,
raw alpha/beta gradients, per-layer Python governor, AdamW, clamps and weight
installation retain the base's order and formula. The host flip-count sync is
unchanged unless the base's independent `fast_sync` was already selected.

The pinned base stores each logical binary weight as a uint8 0/1 in training;
S-W7 does **not** change the storage layout. The canonical serialized packed
bit stream is `np.packbits` in layer and row-major order, MSB first, matching
the S-W1 packed-bit receipt. Both logical-bit and packed-byte differences are
reported.

## Exact 200-step proof — PASS (CPU)

PyTorch `2.15.0+cpu`; no CUDA device. Before any fixture/model/trainer setup,
the parity script confirms deterministic algorithms (enabled, not warning
only), `CUBLAS_WORKSPACE_CONFIG=:4096:8` (S-W1 configuration), cuDNN
deterministic true/benchmark false and highest FP32 matmul precision. The
cuBLAS environment setting was verified, not a cuBLAS execution claim. The
script loads the actual source files from both pinned Git objects, including
the candidate's exact compiled C and Triton sources, in isolated packages.

Fixture: 12 blocks / all 48 matrices, width 64, context 32, batch 4, seed 0,
byte fixture seed 12345, one CPU thread, fixed 200 updates, all other speed
flags off. Evidence and logical bits contain 589,824 entries each (73,728
packed bytes); the rounding generator holds 5,056 bytes. The fused arm
executed **9,600** native matrix updates, and the other two executed zero
fused updates.

**All four fields matched at initialization and every step 1–200 (201/201
checkpoints), with zero direct element/byte differences at step 200.** All
three arms (actual base, candidate-off, candidate-on) had the following
identical final values:

| State component | Final SHA-256 / count, identical for each arm | Differences |
|---|---|---:|
| int8 evidence counters | `9370565131a80f6b5201788277462a0c4305c6014bdea01177686c7ee7d87f5d` | 0 entries |
| packed bits | `d2c90bd6479596910edccef90b4bcceaf3d308cad3389d79594ef140b066922b` | 0 bytes / 0 logical bits |
| total flips | `291518` | 0 |
| BiVote stochastic-rounding RNG | `c6504beb968503d680e44d782137d693f9867fa976ca65b80d60205f77b5600d` | 0 bytes |

A separate identical 200-step check with the existing margin gate enabled
in both arms also passed all 201 checkpoints and zero final differences;
unit tests additionally exercise nontrivial margin scale `.35` and threshold
boundaries. Both runs exited 0. Their detailed JSON receipts are
`bivote_fuse_parity_cpu.json` and `bivote_fuse_parity_margin_cpu.json`; they
contain the actual source hashes, fixture hash and all four comparisons at
every checkpoint, with both initial and final values. No tolerance was used.

Reproduce from the branch root:

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python training/experiments/check_bivote_fuse_parity.py \
    --candidate 19a11d46e569ed42a16be9ccc32badb00c49c1f7 \
    --device cpu --dim 64 --ctx 32 --batch 4 --seed 0 --hash-every 1 \
    --out /tmp/w7-parity.json
```

Add `--margin-gate` to reproduce the second receipt. An invalid/missing
workspace config fails before training; any differing state/checkpoint
causes a nonzero exit. These are CPU results, **not a full-width GPU parity
claim**. For a separate exact CUDA gate at full race geometry:

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 python training/experiments/check_bivote_fuse_parity.py \
  --candidate 19a11d46e569ed42a16be9ccc32badb00c49c1f7 \
  --device cuda --dim 768 --ctx 512 --batch 12 --hash-every 200 \
  --out /tmp/w7-parity-cuda.json
```

### Exact run output, default margin-off

```text
DETERMINISM CONFIRMED {"cublas_workspace_config": ":4096:8", "cudnn_benchmark": false, "cudnn_deterministic": true, "deterministic_algorithms": true, "deterministic_warn_only": false, "fp32_matmul_precision": "highest"}
baseline {"backend": "eager", "fused_matrix_updates": 0, "initial": {"evidence_sha256": "63880754e1c4ff45fe3e57d40a51050056e4134fe2dcdf6495acad4b9c16bb14", "packed_bits_sha256": "dcb682409dbfbea9839db13a8c3e81eb7e386a82cb26408dce9efcb95d9dd6a9", "flip_total": 0, "rng_sha256": "f5bc3c574db9dc1e49dee6f3d77ea1914debd5135176a482f8df48d4ce3c7a62"}, "final": {"evidence_sha256": "9370565131a80f6b5201788277462a0c4305c6014bdea01177686c7ee7d87f5d", "packed_bits_sha256": "d2c90bd6479596910edccef90b4bcceaf3d308cad3389d79594ef140b066922b", "flip_total": 291518, "rng_sha256": "c6504beb968503d680e44d782137d693f9867fa976ca65b80d60205f77b5600d"}}
candidate_off {"backend": "eager", "fused_matrix_updates": 0, "initial": {"evidence_sha256": "63880754e1c4ff45fe3e57d40a51050056e4134fe2dcdf6495acad4b9c16bb14", "packed_bits_sha256": "dcb682409dbfbea9839db13a8c3e81eb7e386a82cb26408dce9efcb95d9dd6a9", "flip_total": 0, "rng_sha256": "f5bc3c574db9dc1e49dee6f3d77ea1914debd5135176a482f8df48d4ce3c7a62"}, "final": {"evidence_sha256": "9370565131a80f6b5201788277462a0c4305c6014bdea01177686c7ee7d87f5d", "packed_bits_sha256": "d2c90bd6479596910edccef90b4bcceaf3d308cad3389d79594ef140b066922b", "flip_total": 291518, "rng_sha256": "c6504beb968503d680e44d782137d693f9867fa976ca65b80d60205f77b5600d"}}
bivote_fuse {"backend": "native_cpu", "fused_matrix_updates": 9600, "initial": {"evidence_sha256": "63880754e1c4ff45fe3e57d40a51050056e4134fe2dcdf6495acad4b9c16bb14", "packed_bits_sha256": "dcb682409dbfbea9839db13a8c3e81eb7e386a82cb26408dce9efcb95d9dd6a9", "flip_total": 0, "rng_sha256": "f5bc3c574db9dc1e49dee6f3d77ea1914debd5135176a482f8df48d4ce3c7a62"}, "final": {"evidence_sha256": "9370565131a80f6b5201788277462a0c4305c6014bdea01177686c7ee7d87f5d", "packed_bits_sha256": "d2c90bd6479596910edccef90b4bcceaf3d308cad3389d79594ef140b066922b", "flip_total": 291518, "rng_sha256": "c6504beb968503d680e44d782137d693f9867fa976ca65b80d60205f77b5600d"}}
DEFAULT OFF {"status": "PASS", "initial_state_equal": true, "checkpoints_compared": 201, "mismatching_checkpoints": {"evidence_sha256": [], "packed_bits_sha256": [], "flip_total": [], "rng_sha256": []}, "final_differences": {"evidence_entries": 0, "packed_bit_bytes": 0, "logical_bits": 0, "flip_total_delta": 0, "rng_bytes": 0}}
FUSED {"status": "PASS", "initial_state_equal": true, "checkpoints_compared": 201, "mismatching_checkpoints": {"evidence_sha256": [], "packed_bits_sha256": [], "flip_total": [], "rng_sha256": []}, "final_differences": {"evidence_entries": 0, "packed_bit_bytes": 0, "logical_bits": 0, "flip_total_delta": 0, "rng_bytes": 0}}
PARITY PASS
```

### Offline T4 kernel validation — not a GPU run

The optional `check_bivote_fuse_sm75.py` check compiled the actual kernel to
SM75 cubins with Triton 3.5.1 for all four full-width matrix shapes, including
transposed gradients, with margin off/on (8 variants). Inspection confirmed
integer flip reduction instructions and no FP32 FMA/contraction; see
`bivote_fuse_sm75_compile.json` (includes the kernel source SHA-256). The CPU
Triton interpreter, separately exercised on non-block-multiple shapes and
exact stochastic-rounding boundaries, matched eager counters, bits and flip
counts in all four contiguous/transposed × plain/margin cases. These are
static compilation and interpreter checks, **not device execution** or a
GPU timing result.

## Tests and rejection checks

`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_binary_train.py tests/test_bivote_fuse.py`
exited 0:

```text
35 passed, 8 skipped in 50.08s
```

The eight skipped cases require actual CUDA. The CPU cases exercise exact
rounding ties and one ULP below, both vote layouts, margin compensation,
threshold/saturation, unchanged inputs, dispatch only for nonmissing grads,
RNG order, compatibility with prior flags, and runner wiring. The missing
cuBLAS config check exited 1 before any training (no deterministic parity
claim without verified flags).

Ordinary `pytest -q tests` exited 2 during collection on both this branch and
the unmodified `cb3909e` worktree. Identical four missing-file errors:
`test_gate_split.py`, `test_hours.py`, `test_slice_deadline.py` (absent
`.github/workflows/grow.yml`), and `test_talk_saved.py` (absent
`training/reports/retained-skills/work-order-cases.json`). No repository-wide
suite pass or generation/exam is claimed.

## Paired Colab T4 race — unrun

Download `colab/bivote_fuse_t4_race.ipynb`. Open it in a fresh Colab T4 runtime;
it pins the same baseline and implementation commits. It uses the full
12-layer width-768, context-512, batch-12 FP32 chassis with only S-W7 toggled.
Three independent matched rounds, each 100 **timed whole steps per arm**;
order A/B, B/A, A/B. Five warmup steps per fresh process include lazy Triton
compilation. The same seed, byte fixture and initial-state hash must match
within a pair. The timer includes input transfer, forward, backward, all
trainer updates and the final CUDA drain; it excludes setup, hashes, warmup
and reporting. Runtime checks require an actual SM75 T4. The notebook saves
all six worker records plus paired ms/step, speedups and medians in JSON/CSV.
The optional exact CUDA gate is separate and disabled by default. The
notebook file and code cell syntax were validated; all outputs and execution
counts are empty. **No timing race or actual CUDA execution was performed.**
