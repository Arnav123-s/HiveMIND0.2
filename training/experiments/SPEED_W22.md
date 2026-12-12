# S-W22 · T4 training with full-precision BiVote

**Local pre-flight PASS · T4 race pending.** Branch `codex/speed-w22-t4-train-v2` starts directly at [S-W3 `4e8c4da`](https://github.com/Arnav123-s/HiveMIND0.2/commit/4e8c4dad75a28b2b113fc7ec44c1207f00132073). The notebook pins [`a985689adcc4342e6afb7778a216e353005c42d5`](https://github.com/Arnav123-s/HiveMIND0.2/commit/a985689adcc4342e6afb7778a216e353005c42d5).

## Performance evidence

The [original T4 race](https://drive.google.com/file/d/1s9K5QdyZERoVz-nmv-Q9aMXksfBAp8Iw/view) averaged **712.183 ms/step**. That implies **527.543 ms/step** for 1.35× at the historical pace. The live paired control sets the line. The [saved T4 probe](https://drive.google.com/file/d/1iDd6OTXJEWHOBnPXlRzsMZjiSGO4wAk8/view) confirms Turing tensor-core kernels but has no phase times.

This host had no NVIDIA GPU. One warmed, full-size S-W3 **CPU** step took 21.296 s with half-rounded inputs and FP32 matmuls. GEMMs took 15.779 s, numerical scans 1.652 s and vote/governor work 0.578 s. The 576 cast checks scanned 1,415,577,600 half values twice, or 5.66 GB of logical reads per step. The notebook measures CUDA stream phases and, where available, CUPTI kernel times before racing.

## What changed

Enable with `--tensor-cores --device-stats --margin-gate --t4-v2`. The default path stays intact.

- Fuse checks into casts and NS-3 passes. Keep FP32 GEMM accumulation, outputs and polynomial order, loss scale 256 and the gradient veto. Detect both NaNs and infinities.
- Fuse the vote, stochastic rounding, resets and int64 flip counts. Preserve the PyTorch draw order, FP64 controls, FP32 evidence arithmetic and int8 stored counters. Disable FMA contraction. Check the vote before integer conversion.
- Install FP32 weights in one pass and use `unbind` to stack QKV gradients. Keep AdamW and FP32 evaluation unchanged.

## Local verification

| Check | S-W3 | S-W22 |
|---|---:|---:|
| Passed tests | 1084 | 1107 |
| Failures / collection errors / skips | 83 / 4 / 21 | 83 / 4 / 21 |
| CPU replay · 200 updates | 2,029 flips | 2,029 flips |
| CPU NaN / overflow events | 0 / 0 | 0 / 0 |

**23/23 new tests passed, 0 new failures.** Missing files stopped ordinary pytest (exit 2). Both runs with `--continue-on-collection-errors` exited 1 with identical failure IDs, including two historical golden hashes and the margin-off flip assertion. The suite started at `a74d31c`. Only profiling changed in the notebook pin, which also passed focused tests and isolated replay.

CPU replay used seed 0, depth 1, width 16, batch 2 and context 8. All 201 checkpoints matched on bits, evidence, flips, RNG, governor and available losses. All 30 SM75 variants compiled offline with Triton 3.8.0 and 3.9.0. Notebook validation covered syntax, real checkouts and simulated trial receipts.

## Subsequent T4 race

Run [**S-W22-T4.ipynb**](https://colab.research.google.com/drive/1iQy7OepiuYPsJH6NcjQ_Y-VichSMliyX) on one Colab T4. Check the separate FP32 packed SHA-256 `6314729cf36b28b2ff17f7fe91a63d0618c3a7c200a125bdbc26df40b168df5e`, then exact 200-step FP16 A/B parity. Run AB / BA / AB on seeds 0, 1, 2, each with 2,000 updates on the [S-W3 bytes](https://drive.google.com/file/d/1qSEgF-6-6n8rXCEBmMQV6hjuFLN9GC3u/view). Require mean A ms/step ÷ mean B ms/step ≥ 1.35, mean B − A held bpb ≤ +0.005, zero NaN/overflow and passing local checks.

Notebook SHA-256 is `f86dccedf35ca45b4bee40655206edf06edd8665796824bf78e4930248e76637`. See [the Drive folder](https://drive.google.com/drive/folders/1QgAP7qLntRAqCDNTHNtsRUR49Jfud7PY) for `SHA256SUMS` and `S-W22-checks.zip` for raw logs and local receipts.
