[Standalone P3b build, run and verification](STANDALONE.md)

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

## S-W11 device adaptation

`BinaryTransformerEngine::load` applies the device plan for both C++ callers and
`binary_engine`. The defaults are `EngineConfig.backend = ExecBackend::Auto`,
`num_threads = 0`, and `ram_cap_bytes = 9'500'000'000` (decimal bytes).
Read `engine.plan().decode` and `engine.plan().prefill` for the selected settings.

* The portable resolver checks for usable AVX-512 VPOPCNTDQ, AVX2 and
  NEON implementations before entering ISA-specific objects. It always
  supports scalar. Unsupported forces fail before model loading. A clean
  build with `make AVX512=0` exercises the vector-free implementation.
* On Linux the worker limit counts distinct thread-sibling sets within the
  affinity mask, then applies the OpenMP limit and visible cgroup v2 CPU quotas
  (floor, minimum one). Missing topology falls back to logical CPUs. Engine B
  has one native OpenMP level and no BLAS or PyTorch pool in its forward pass.
* Startup times legal backends on a cached decode step and a chunk of all four
  prefill projection shapes, separately. Probes leave KV state intact.
  On CPUs with asymmetric L2 sharing, try a worker per L2 group as well
  as the full team. Time warmed triplets, then retest up to four leaders
  per mode in alternating order. Use the median for short series and the
  lower quintile for longer series to reduce scheduler noise. On uneven
  L2 groups, rotate smaller decode teams and check both compact and spread
  prefill placements on temporary threads. Use the slower prefill estimate.
  On uneven caches, allow four visits before pruning prefill finalists so
  each placement can be checked twice within the time budget.
  Within 4% prefer more workers for prefill, which also parallelizes
  attention. Within 1% prefer fewer workers for decode. Stop scheduling
  probes after 1.5 s.
  An in-flight probe can still finish. Each model locks its choices. A
  process-local cache reuses the most recent plan across loads with the same
  CPU mask, effective limits, weights and workload in the same binary. Reload
  after changing the host limits. Each new process probes its own environment.
* RAM admission reserves the complete model, staging files, padded tiles,
  KV, workspaces and runtime allowance before loading tensor data. The ceiling
  is the smallest of 9.5 GB, the user budget, and current RSS plus 75% of
  available memory. Linux headroom uses MemAvailable and the remaining space
  in each visible finite cgroup v2 memory limit. The loader rejects overflowing
  dimensions, unbounded arrays and unexpected packed sizes before allocating
  those buffers. The engine rechecks RSS and headroom per step or prefill.
  Evaluation streams one block at a time. KV is required for causal decode,
  so an insufficient budget raises an error before starting the model.
  The budget controls engine allocations. An embedding application remains
  responsible for its own allocations and concurrent processes.

Use `--plan` with the usual model arguments to load and print the plan.
`--threads auto` enables tuning. An explicit positive `--threads N` within the
worker limit skips tuning. `--eval-backend auto|scalar|avx512` restricts the
backend and `--ram-cap-bytes N` lowers the ceiling. `--bench-selected` measures
the chosen path and emits hashes for the decoded and prefilled logits.
`--bench` retains the historical single-thread and all-thread comparison.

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

### Cloud CPU verification with P3b

Use Linux with GNU Make, g++, OpenMP, Python, NumPy, pytest and taskset.
Set `D` to the private `speed-p3b-export` directory. Run from `bench/cpu`.

```sh
make -B -j4 selftest check
make check-device
python3 p3b_gate.py "$D" p3b.json --jobs 4 --baseline ../../results/speed/w11/d5fb8f1-scalar.json
python3 device_plan.py "$D" ram.json --suite ram
python3 device_plan.py "$D" threads.json --suite threads --cores 1 2 4 --repeats 5
```

The default CPU order comes from process affinity. Supply `--cpus` followed by
a space-separated list of permitted CPUs to select distinct cores explicitly.
Add 8 to `--cores` on a host with eight permitted physical cores and sufficient
quota. Run timing separately from other workloads. Every run starts a fresh
process, reverses sweep order on alternate passes and times 256 cached tokens
and 512-token prefill after warmup. Fixed trials cover every count from one to
the limit for each backend. The report compares median throughput and the
fixed throughput of every selected setting with the fastest fixed median.
For each forced backend it also compares the tuned thread count with every
fixed count on that backend, for both decode and prefill at each core count.

Both verification drivers validate the four SHA-256 digests before serializing
the trained shared tensors. The parity gate runs every available forced
backend and automatic dispatch on the same 256 independent blocks. It sums
NLL over 511 targets per block, checks against 2.170342976457641 within
0.0005 bpb, and requires exact hashes of all scored FP32 logits in each
eight-block shard. Omit `--baseline` to compare just the current build's paths.
The pinned scalar file records the original harness's rounded 2.17034 reference.

Both packers must round the FP32 product before adding 0.5. Keep FP contraction
off when compiling the kernel files. The self-test compares every packed word,
padding and all three metadata fields to a dense oracle. Vector checks are
skipped when the host or build lacks AVX-512.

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

The gate detects available backends. On ARM use `--simd neon` for paired timing.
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
The engine times forward passes separately from model loading. Each pair uses the requested thread count.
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
