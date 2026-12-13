# S-W26 · T4 training pre-flight

**Local PASS. T4 race pending.** [Open the Drive folder](https://drive.google.com/drive/folders/1MjsncnNViMWaCQNR6e7dpn010uQXcME7) and launch `S-W26-T4.ipynb` in a fresh Colab T4 runtime. Choose **Run all** and allow Drive access. The notebook saves each trial under `runs/<UTC timestamp>/`.

Branch `codex/speed-w26-t4-train-v3` starts directly at `1b451da` on `codex/speed-w22-t4-train-v2`. The notebook pins [champion a985689](https://github.com/Arnav123-s/HiveMIND0.2/commit/a985689adcc4342e6afb7778a216e353005c42d5) and [candidate 8e8670c](https://github.com/Arnav123-s/HiveMIND0.2/commit/8e8670c3e00bd0d426669c7ce3ae69fa6aca0d8f). Later commits add profiling and launch materials.

## What the profile showed

All 14 [historical receipts](https://drive.google.com/drive/folders/1nHn4INE5sPr76_PKpQJO6IDoisc-ul9g) matched their SHA-256 manifest. W22 averaged **567.980 ms/step**, with **4.897 GB reserved** and **4.722 GB allocated**. At that pace 1.25× would require 454.384 ms/step. Each live control sets its own limit.

The saved T4 kernel trace covers the older S-W3 control. Attention backward took 107.24 ms, attention forward 22.02 ms and FP32/FP16 fills 89.82 ms. This host had no GPU. A full-shape W22 CPU trace with stand-ins for CUDA kernels counted 2,444 allocation fills (7.72 GB), 48 rotary backward scatters, 576 half casts and 48 votes per step. The notebook profiles both arms with CUDA events and captures kernel times where CUPTI is available.

## Candidate

Enable `--tensor-cores --device-stats --margin-gate --t4-v3`. The default path is unchanged.

- Fuse FP32 Q/K rotation and write the stacked gradient directly. Preserve attention layouts. Prepare the scale product, normalized FP32 matrix and checked half operand together. Estimated logical reads and writes fall by 9.97 GB and 1.36 GB per step respectively. Cache behavior and actual T4 gains remain unmeasured.
- Skip sentinel fills only during isolated updates, keep deterministic algorithms enabled, and free stale projection gradients before forward. Group identical AdamW calibration rates and batch the clamps.
- Retain the original W22 vote kernel, FP32 accumulation, FP64 controls, int8 stored evidence, RNG sequence, gradient veto, scale 256 and FP32 evaluation. Disable contraction in new kernels.

## Local checks

| Check | Base 1b451da | Candidate 8e8670c |
|---|---:|---:|
| Tests passed | 1106 | 1143 |
| Failures / collection errors / skips | 84 / 4 / 21 | 83 / 4 / 21 |

**36/36 new tests passed. Zero new failure IDs.** Ordinary pytest exited 2 on both trees because `grow.yml` and `work-order-cases.json` are absent. Continuing through collection errors exited 1 on each. The extra base failure was an unchanged 1.8-second training test in `test_spawn.py`. It passed on the base in isolation. The checks archive preserves both runs and the ID comparison.

**201/201 CPU checkpoints matched** against a985689 on seed 0, one layer, width 16, batch 2 and context 8. Both arms recorded 2,029 flips and zero NaN or overflow events. Triton's interpreter ran the actual kernels with half-input, FP32 CPU GEMMs. All 35 SM75 variants compiled offline under Triton 3.8.0 and 3.9.0. A notebook rehearsal used real Git checkouts and simulated receipts.

## Paired decision

Require the FP32 reference hash and exact 201-checkpoint parity for bits, evidence, flip count, RNG, governor and available losses. Run seeds 0, 1, 2 in AB / BA / AB order with 2,000 updates per arm on verified FineWeb-Edu bytes. Every pair must reach **≥1.25×** speedup, **≤+0.005** held-out bpb delta and **≤1.15×** for both memory peaks, with zero NaN or overflow. Final 2,000-step hashes expose later drift. No T4 verdict has been issued.

## SHA-256

```
fbe29433ee6db9780e2e78f828a048e295816cef8c573e82e364ea757d040196  S-W26-T4.ipynb
984a307e1103486dc70a0b5548ac6b98fe3ced38f8ec17505e0d4752be0a082f  S-W26-checks.zip
```

The adjacent `SHA256SUMS` also covers this report.
