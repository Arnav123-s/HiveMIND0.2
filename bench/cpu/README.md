# Engine B CPU inference and binary GEMM

- **`cpu_bench`** checks and times prepacked binary GEMM using the automatically selected backend.
- **`binary_engine`** runs the 85M binary byte-level Transformer in C++17 with optional OpenMP. It uses 768 dimensions, 12 layers, 12 heads, a 512-byte context, rotary positions and 48 binary projections.
- **`pytorch_ref.py`** loads the training checkpoint, exports FP32 parameters and compares 256-token outputs with PyTorch.

## Architecture & Bit-Plane Decomposition onto PR #36's Kernel

Each Route-A binary linear projection (`QLinear` in `cb3909e`) has effective weights:

$$W_{r,c} = \alpha_r B_{r,c} + \beta_r, \qquad B_{r,c} \in \{0, 1\}$$

At startup, `BinaryTransformerEngine` verifies the SHA-256 of `p3_packed_weights.bin` (`a6c84d2aab6c638c1f73d3a850466e259415996d91229e8fcf2391790e4f282f`), stream-packs all 48 binary matrices directly from `np.packbits` MSB-first bytes into PR #36's `NR=5, KB=512` tiled `Words` layout (without allocating an 85 MB unpacked buffer), and precomputes row popcounts $N_r = \sum_c B_{r,c}$.

At runtime, each FP32 activation vector $x \in \mathbb{R}^K$ is decomposed per token into $P$ unsigned binary bit-planes ($P = 16$ default, configurable $1 \dots 24$; $16$ and $24$ are exact multiples of `MR=4`):

$$q_c = \operatorname{round}\!\left(\frac{x_c - x_{\min}}{\Delta}\right) = \sum_{b=0}^{P-1} 2^b A_{b,c}, \qquad A_{b,c} \in \{0, 1\}$$

For $M$ tokens the engine multiplies the $(M \cdot P) \times K$ bit-plane matrix $A$ by prepacked $B^T$. Reconstruction uses integer weighted sums and FP64 arithmetic with $\tilde{S} = K x_{\min} + \Delta \sum_c q_c$:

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
!git clone -b codex/speed-w14-avx2-neon https://github.com/Arnav123-s/HiveMIND0.2.git
%cd HiveMIND0.2
!python3 bench/cpu/pytorch_ref.py --p3-dir /content/drive/MyDrive/hivemind-team/results/speed/p3-run --json-out w2b_colab_results.json
```

### CPU dispatch and exact arithmetic

Build with `make -j4` from this directory. The Makefile chooses objects from
the compiler target and applies SIMD flags only to those objects. Avoid global
`-march=native` for distributable builds. Keep `-ffp-contract=off` so the
quantizers round the FP32 product before adding 0.5. Linux builds use OpenMP
by default. Apple Clang defaults to one thread. A compiler with OpenMP can
enable it with `make clean && make OMPFLAGS=-fopenmp`.

`--eval-backend auto` resolves the following choices in order, skipping any
that the build or CPU lacks. An explicit unsupported choice fails before
evaluation. The JSON field `active_primary_backend` reports what ran.

| CLI | Requirement | Implementation |
|---|---|---|
| `avx512` | x86 AVX-512F and VPOPCNTDQ | AND and 64-bit vector popcount |
| `avx2` | x86 AVX2 | AVX2 bit-plane packing and XNOR nibble lookups |
| `neon` | ARM Advanced SIMD | Scalar activation packing, NEON XNOR, CNT and widening sums |
| `scalar` | Baseline | Scalar packing, hardware POPCNT where available on x86, otherwise SWAR |

For unsigned bits, twice the dot product is
`popcount(XNOR(A, B)) + popcount(A) + popcount(B) - padded_K`.
Each pair of padding zeros adds one match and cancels in the subtraction.
The generic AVX2 and NEON kernels split long rows before their lane sums can
overflow. All paths consume the same checkpoint.

For the default 16 planes, AVX2 also packs a byte-interleaved copy of the
weights on first selection (10.125 MiB for P3b). Each shuffle looks up four
weighted XNOR counts over four input bits for 32 output rows. Summing these
counts before the population correction returns the exact integer `q_dot`
directly. This needs complete 32-row panels, K divisible by 64 and K at most
4096. Other shapes and plane counts use the general AVX2 kernel.

### P3b parity and paired timing

Run these commands from this directory. The default parity command exercises
an x86 CPU with both AVX2 and AVX-512 VPOPCNTDQ.

```sh
make -B -j4 selftest check
python3 p3b_gate.py /path/to/speed-p3b-export parity.json --jobs 4
python3 p3b_bench.py /path/to/speed-p3b-export timings --threads 4 --pairs 6 --tokens 256
```

On AVX2-only machines pass `--backends scalar avx2` to the gate. On ARM pass
`--backends scalar neon` to the gate and `--simd neon` to the timing driver.
Both drivers need NumPy, the packed weights, scales, FP32 tensors and eval
slice. They validate the four file digests and load the trained shared tensors.

The gate scores the first 256 blocks of the 2 MiB slice in eight-block shards.
Each block contributes 511 next-byte targets. Each backend must reproduce the
32 scalar SHA-256 digests over all scored FP32 logits and the shard NLLs. The
absolute error limit is 0.0005 bits per byte against the unrounded P3b
`held_bpb_final` of 2.170342976457641.

The timing driver alternates scalar-first and SIMD-first order. Each process
warms up eight decode steps, resets the KV cache and generates greedily from
byte 84. It also warms up and times a full 512-token synthetic prefill.
The engine times forward passes separately from model loading. For more than
one requested thread, it measures both one thread and the requested count.
The output directory contains per-backend JSONs and `paired.json` with all
pair ratios, medians and peak RSS. Run timing after other CPU jobs finish.

### AArch64 verification from Linux x86

Use a separate build directory or clean before changing targets. With an
AArch64 Linux cross compiler and QEMU user mode installed, run

```sh
make clean
make -j4 CXX=aarch64-linux-gnu-g++ CXXFLAGS="-O3 -std=c++17 -Wall -Wextra -Werror"
qemu-aarch64 -L /usr/aarch64-linux-gnu ./binary_engine --self-test
qemu-aarch64 -L /usr/aarch64-linux-gnu ./cpu_bench --check
```

Check for `auto=neon` and the NEON comparisons against the dense oracle.
Emulation verifies correctness only.
