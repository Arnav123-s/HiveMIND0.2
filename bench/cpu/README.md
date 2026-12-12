# CPU Binary GEMM & 85M Binary Model Inference Engine (`S-W2b`)

This directory contains:
1. **`cpu_bench`** (from PR #36): Standalone 4×5 AVX-512 `{0,1}` `AND + VPOPCNTQ` binary GEMM microbenchmark (`kernel.h`, `kernel.cpp`, `bench.cpp`).
2. **`binary_engine`**: Complete pure-C++17 CPU forward/inference engine for the 85M fully binary byte-level Transformer (`dim=768`, `layers=12`, `heads=12`, `ctx=512`, `vocab=256`, rotary positions, 48 `QLinear` layers = 84,934,656 binary weights) built directly on top of PR #36's `tile4x5` AVX-512 VPOPCNTDQ kernel, with an OpenMP multi-threaded path and a zero-SIMD 64-bit scalar fallback path (`kernel_scalar.cpp`).
3. **`pytorch_ref.py`**: Self-contained PyTorch reference forward (`CH.Tiny` at `cb3909e`), P3 saved weight loader, shared FP32 parameter exporter, and end-to-end 256-token parity + FineWeb-Edu held-out BPB + throughput driver.

## Architecture & Bit-Plane Decomposition onto PR #36's Kernel

Each Route-A binary linear projection (`QLinear` in `cb3909e`) has effective weights:

$$W_{r,c} = \alpha_r B_{r,c} + \beta_r, \qquad B_{r,c} \in \{0, 1\}$$

At startup, `BinaryTransformerEngine` verifies the SHA-256 of `p3_packed_weights.bin` (`a6c84d2aab6c638c1f73d3a850466e259415996d91229e8fcf2391790e4f282f`), stream-packs all 48 binary matrices directly from `np.packbits` MSB-first bytes into PR #36's `NR=5, KB=512` tiled `Words` layout (without allocating an 85 MB unpacked buffer), and precomputes row popcounts $N_r = \sum_c B_{r,c}$.

At runtime, each FP32 activation vector $x \in \mathbb{R}^K$ is decomposed per token into $P$ unsigned binary bit-planes ($P = 16$ default, configurable $1 \dots 24$; $16$ and $24$ are exact multiples of `MR=4`):

$$q_c = \operatorname{round}\!\left(\frac{x_c - x_{\min}}{\Delta}\right) = \sum_{b=0}^{P-1} 2^b A_{b,c}, \qquad A_{b,c} \in \{0, 1\}$$

Stacked across $M$ tokens, the $(M \cdot P) \times K$ `{0,1}` matrix $A$ is multiplied by pre-packed $B^T$ in a single call to PR #36's `tile4x5` `AND + VPOPCNTQ` kernel (`gemm_avx512`, or `gemm_scalar` when AVX-512 VPOPCNTDQ is absent or the scalar backend is selected), and reconstructed in 64-bit integer + FP64 precision using self-consistent $\tilde{S} = K x_{\min} + \Delta \sum_c q_c$:

$$y_r = \alpha_r \left(x_{\min} N_r + \Delta \sum_{b=0}^{P-1} 2^b C_{b, r}\right) + \beta_r \tilde{S}$$

## P3 Weights & Offsets Resolution

1. **Where `beta` offsets live**: No separate offsets file is needed. `p3_scales.json` (`3,597,607` bytes, `n_scale_values = 165,888`) stores **both** per-row scales (`layer_{0..47}_alpha`, 82,944 floats) and per-row offsets (`layer_{0..47}_beta`, 82,944 floats) alongside `layer_{0..47}_shape`.
2. **Non-binary shared FP32 parameters (`tok.weight` + 25 `LayerNorm`s)**: Inspection of `HiveMIND_P3_5000steps.ipynb` (Cell 11) confirmed that the P3 export saved only the 48 `QLinear` binary matrices (`trainer.bits`) and `alpha`/`beta` (`trainer.alpha`, `trainer.beta`), omitting `model.tok.weight` (`256×768`) and the 25 `LayerNorm` weight/bias vectors (`235,008` floats). Both `pytorch_ref.py` and `binary_engine` initialize those non-binary parameters deterministically from P3's `torch.manual_seed(0)` `Tiny(layers=12, dim=768, rotary=True)` (or load an optional checkpoint if supplied), yielding 100.0% 256-token argmax parity and matching held-out BPB (`6.2099`, down from step-0 `8.5180`).

## Build & Run

```sh
make -C bench/cpu
./bench/cpu/binary_engine --self-test

# Full end-to-end PyTorch parity (256 tokens), held-out BPB (256 blocks), and benchmarks:
python3 bench/cpu/pytorch_ref.py --p3-dir /path/to/p3-run --json-out results.json
```

On a Colab **CPU** runtime:

```python
!git clone -b speed/w2b-cpu-engine https://github.com/Arnav123-s/HiveMIND0.2.git
%cd HiveMIND0.2
!python3 bench/cpu/pytorch_ref.py --p3-dir /content/drive/MyDrive/hivemind-team/results/speed/p3-run --json-out w2b_colab_results.json
```

### P3b packed-weight parity

From this directory on an AVX-512 VPOPCNTDQ host, run

    make -B -j4 selftest check
    python3 p3b_gate.py /path/to/speed-p3b-export parity.json --jobs 4

The packers round the FP32 product before adding 0.5. Keep FP contraction off
when compiling both kernel files. The self-test checks packed words including
padding and all three metadata fields against a dense oracle. It reports a skip
for the vector checks when AVX-512 is unavailable.

The NumPy driver checks four SHA-256 digests, serializes the trained shared
tensors and forces each backend with `--eval-backend scalar|avx512`.
It scores the first 256 blocks of the 2 MiB slice in eight-block shards,
sums NLL over 511 targets per block and checks both results against 2.17034
within 0.0005 bpb. It also requires identical SHA-256 digests of all scored
FP32 logits per shard. The engine's regular throughput benchmark still
compares all available backends.

## S-W16 cached decode

This branch applies the four-activation lookup from S-W5 (`088b504`) to the
four projections inside Engine B's `forward_step(token, position, out)`.
The position-major K/V arrays, attention loop, reset and `forward_sequence`
remain Engine B's. S-W4's prefix API is used only by its benchmark worker.

The direct table-only port is at `e6e5174`. A follow-up adds prefetch
hints to the same cached step when tables are active and each head has
64 floats. The hints look eight positions ahead for keys and 32 for values,
always within the current prefix. The cache addresses, loop order and
arithmetic stay unchanged. Use `--candidate e6e5174` in the paired driver
to measure the table-only change separately.

On compatible AVX-512 VPOPCNTDQ systems, loading a model also packs the same
binary weights in 128-row tiles. At each projection, the kernel builds all
16 subset sums of each four quantized activations. A nibble of weights selects
one sum per row using VPERMD. The integer dot is then reconstructed with
the original row popcount, scale and offset. The extra P3b storage is
10,616,832 bytes of indices and up to 49,152 bytes of reusable table space.

Set `EngineConfig::subset_sum = false` before loading, or pass
`--no-subset-sum` to `binary_engine`, to skip this allocation and use
the original step. Scalar execution, dimensions that do not tile, and
`4 * dim * (2^bitplanes - 1) > UINT32_MAX` use the original bit-plane GEMM.
The overflow guard covers the widest MLP projection. For dim 768, planes
1–20 are safe. The engine rechecks dispatch after runtime changes.

### Reproduce the three-way P3b comparison

Use Linux, Python 3 with NumPy, GCC with OpenMP, and an AVX-512 VPOPCNTDQ
CPU. From the repository root with this branch checked out, run

```sh
git fetch origin speed/w2b-cpu-engine codex/speed-w4-kv-cache
make -C bench/cpu check selftest subset-check
python3 bench/cpu/test_paired.py
python3 bench/cpu/paired.py /path/to/speed-p3b-export /path/to/results --cpu 4 --jobs 4
```

Choose an available CPU number. The driver checks the four export hashes
from `p3b_gate.py`. It builds the same worker against the source and headers
at `d5fb8f1`, `c375fcb` and `HEAD` (override with `--candidate SHA`). All three
use 16 activation planes and one thread. The output records full revisions
and executable hashes. Use `--phase race` or `--phase parity` to run one part.

* `w16-race.json` contains all samples. Blocks 0–5 contribute 384 prompt
  bytes and 64 greedy steps each. Each process warms prefill and decode,
  clears its cache and waits for a permit. One pinned worker runs at a time.
  All six prefill orders occur once. Rotating that order at every token
  balances all six orders across prompts at each position. Timings exclude
  loading, synchronization, hashing and argmax. Decode speed is 1000 divided
  by median milliseconds per token. The p95 is nearest rank across all 384
  steps per build. Prefill is the median of six calls. RSS is the largest
  per-process Linux high-water mark. Trace hashes cover the full prefill,
  the generated bytes, and the final prefill row followed by all decode rows.
* `w16-parity.json` scores the cached paths themselves with teacher forcing.
  Each of 256 fresh 512-byte blocks contributes 511 next-byte predictions.
  The driver compares all 32 eight-block SHA-256 digests and checks their
  combined digest against the saved scalar P3b result. The pinned digest is
  SHA-256 over the concatenated binary `logits_sha256` values in
  `paths.scalar.shards` from `speed-w5-subset-sum/w5-parity.json` (file SHA-256
  `81cce47e6c32b409b99f3bca541895381dc01ae1865120158635edca4b0180e5`).
  Only scoring uses `--jobs`. The original `p3b_gate.py` tests prefill.

The driver exits unsuccessfully if median speedup over the faster control
is below 1.15×, p95 exceeds B, median prefill exceeds 105% of B, any trace
or scored digest differs, or the absolute bpb difference exceeds 0.0005.
Both the full P3b summary value and the rounded gate value are checked.
