# Speed order S-W2 — P3 CPU forward engine

## Scope and provenance

The feature branch is based on PR #36 (`7ff72d596a6560c47282a76d0657d748c20f02e7`); the P3 model definition and evaluation protocol are from `cb3909eaee8dd3aee69f972aab0ebeba32c65287` (`training/experiments/train.py`); the actual P3 run used `HiveMIND_P3_5000steps.ipynb` (Drive file `1IYlppJcWm37QEr83DNzBwX403GNWExcm`), cells 9–11, rather than the generic runner. The archived P3 summary records 5,000 training steps, 48 QLinear projections, dim 768, 12 blocks, context 512, 256 byte vocabulary, 12 attention heads, and final held-out 2.1606125036691757 bits/byte.

PR #36 is a **0/1 AND-popcount** tiled binary GEMM, not a ±1 XNOR GEMM. P3's source is also explicitly **not activation-quantized**. Binarizing activations by sign would produce a different model. Correct evaluation must preserve float activations, LayerNorm, RoPE, causal scaled dot-product attention, GELU, residuals, and the tied byte head. The binary projections use `W = alpha * B + beta`, where `B` is 0 or 1; `beta` is a per-output-row offset in the weight, not a conventional output bias. For every activation row, `beta` multiplies the sum of its input elements.

## Export audit and blockers

Drive folder `1TZIgNUur968sHiXhc9A4YtRrc5KgDmyw` contains exactly three files. The two binary/JSON artifacts were downloaded and hashes verified:

| File | Bytes | SHA-256 |
|---|---:|---|
| `p3_packed_weights.bin` | 10,616,832 | `a6c84d2aab6c638c1f73d3a850466e259415996d91229e8fcf2391790e4f282f` |
| `p3_scales.json` | 3,597,607 | `5db6cb1247c27d6c6e6e6eac3ceb276937c295fb6f922b907584d5b47e08bff7` |
| `p3_summary.txt` | 994 | — |

**Offsets resolved:** `p3_scales.json` contains `layer_0_beta` through `layer_47_beta`, along with corresponding `layer_i_alpha` and `layer_i_shape`; the alpha and beta arrays each total 82,944 elements. No independent offsets file is required. Cell 11 of the actual notebook confirms C-order flatten/concatenation of `trainer.bits` and `np.packbits` default big-endian bit order. The 48 packed shapes repeat `(2304,768)`, `(768,768)`, `(3072,768)`, `(768,3072)` twelve times.

**Incomplete checkpoint:** the trained tied `tok.weight` (196,608 FP32 values), 24 block LayerNorm weight/bias pairs and final LayerNorm weight/bias pair (38,400 FP32 values) are not in these files. `BiVote.__init__` places all non-QLinear parameters into an AdamW group, so these 235,008 learned values (940,032 raw FP32 bytes) cannot be recovered from the seed or binary weights. Reinitializing them, assuming unit LayerNorms, or treating the packed weights as the entire model would not be P3. The loader must fail closed in their absence; an original trained state dict or the exact shared-state export is required.

**Evaluation corpus:** actual P3 notebook cell 9 writes complete UTF-8 text rows plus newline until reaching at least 350 MiB. The original `bytes.u8` was 367,014,333 bytes; the final 2 MiB start at offset 364,917,181. It scores the first 256 nonoverlapping 512-byte blocks of that suffix, comparing logits `[:-1]` with targets `[1:]` (130,816 next-byte predictions). This differs from the generic runner's 513-byte/2,000,000-byte split; use the actual P3 protocol. Obtain the original stream or those exact 131,072 held-out bytes with provenance.

The original notebook's cell 11 exported only packed bits/scales/summary; no full checkpoint was saved by that cell. If the original GPU runtime is still alive, the trained `model` and `held_blocks` objects can be exported without rerunning training. Otherwise the exact P3 trained model is not recoverable from the stated archive.

**Colab access:** the remote Cloud browser's attempt to open `https://colab.research.google.com/` failed with `net::ERR_TUNNEL_CONNECTION_FAILED`; a shell request independently confirmed `curl: (56) CONNECT tunnel failed, response 403`. Colab is not in the Cloud environment's network allowlist. No benchmark was run on the account owner's laptop or substituted from the development VM.

## Acceptance gate

Required: argmax agreement 100%, max abs diff ≤1e-3, bpb within 0.01 of 2.161. The gate cannot be measured for original P3 with the current archive. Synthetic checks establish implementation correctness only; they are not P3 parity, GPU bpb reproduction, or Colab performance numbers.

## Implementation

- `hm_cpu.cpp/.h`: native C ABI, PR #36's 4×5 K-block-major packing/layout and AVX-512 XNOR+VPOPCNTDQ with explicit scalar and auto-dispatch. Float activations are decomposed into 31 signed fixed-point bitplanes with a row-relative power-of-two unit; the XNOR counts produce an integer dot with padding correction. The two reference FP32 levels are `w0=beta` and `w1=float32(alpha+beta)`; affine combination uses FP64 intermediates and one final FP32 rounding. This is a high-precision approximation to unquantized FP32 arithmetic, **not** proof of the trained model gate. A forced vector backend errors cleanly on unsupported CPUs; the scalar backend uses portable software population count.
- `p3_engine.py`: strict packed archive loader, complete rotary decoder, CPU PyTorch nonbinary operations, tied output logits, KV-cached greedy generation and full-context resets; `p3_reference.py` is the independent pinned dense model. `recover-shared` checks all dense binary weights against the P3 archive before extracting missing shared tensors.
- `benchmark_p3.py`: isolated Colab CPU workers for 256-position parity, original held-out BPB, single/all-thread AVX-512, forced scalar, peak RSS (KiB), and complete hardware flags. Reports greedy batch-one generation including prompt prefill and separately reports 512-token prefill throughput. Hosted Colab is required for measured runs; an input-only audit works offline without measuring development hardware.

Build and synthetic correctness checks:

```sh
make -C bench/cpu libhm_cpu.so
make -C bench/cpu check-engine
python -m pytest -q -s bench/cpu/test_p3_engine.py
```

The original PR #36 `cpu_bench --check` also passed all six shapes / three patterns. New native checks passed 20 shape/pattern combinations (integer raw dots exact, scalar and dispatched AVX-512 results bit-identical, FP32 affine max difference from FP64 reference <=2.36757e-7 for tested random float inputs). Reduced synthetic model, dim64/layers3/heads4, compared 256 positions and all 256 logits against the independent dense reference: 100% argmax agreement and max absolute difference 2.14576721e-6, with scalar and AVX-512 logits bit-identical. These are correctness tests in the remote development VM, not Colab P3 numbers.

Repository-wide existing suite was attempted (`.venv/bin/python -m pytest -q tests`, exit 2, four collection errors) due to missing `.github/workflows/grow.yml` and `training/reports/retained-skills/work-order-cases.json` in the PR #36 base, as also recorded by PR #36. The unrelated missing artifacts were not changed.

Additional full-shape correctness check in the development VM: used the SHA-verified P3 binary weights and scales (all 48 QLinears) with explicitly artificial FP32 shared tensors (seed 42), NOT the trained P3 state; 256 input positions, four threads, AVX-512 auto backend. All 256 argmax predictions matched the independent dense forward and maximum absolute logit difference was `2.09808349609375e-05`. This verifies full 768×12 architecture and actual packed layout but does not satisfy the original-model parity or BPB criterion. No throughput/timing/RSS data were collected on this VM.
