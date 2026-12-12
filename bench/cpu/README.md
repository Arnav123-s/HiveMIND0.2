[Standalone P3b build, run and verification](STANDALONE.md)

# CPU Binary GEMM & 85M Binary Model Inference Engine (`S-W2b`)

The CPU implementation includes three programs.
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

## S-W11 device adaptation

`BinaryTransformerEngine::load` applies the device plan for both C++ callers and
`binary_engine`. The defaults are `EngineConfig.backend = ExecBackend::Auto`,
`num_threads = 0`, and `ram_cap_bytes = 9'500'000'000` (decimal bytes).
Read `engine.plan().decode` and `engine.plan().prefill` for the selected settings.

* The portable resolver checks CPU features, OSXSAVE and enabled XMM/YMM/ZMM
  state before entering the separately compiled AVX-512F + VPOPCNTDQ object.
  Otherwise it selects the scalar kernel, which uses POPCNT where available
  and software popcount elsewhere. Forced unsupported AVX-512 fails early.
  A clean build with `make AVX512=0` exercises the vector-free implementation.
* On Linux the worker limit counts distinct thread-sibling sets within the
  affinity mask, then applies the OpenMP limit and visible cgroup v2 CPU quotas
  (floor, minimum one). Missing topology falls back to logical CPUs. Engine B
  has one native OpenMP level and no BLAS or PyTorch pool in its forward pass.
* Startup times legal backends on a cached decode step and a chunk of all four
  prefill projection shapes, separately. Probes leave KV state intact. Counts
  include powers of two and the limit, plus three on four-core machines. The
  tuner compares the lower quartile of warmed latencies to reduce scheduler
  noise (median for fewer than eight timings). It rechecks both finalists per
  workload in separate intervals and stops scheduling probes after 1.55 s.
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
!git clone -b speed/w2b-cpu-engine https://github.com/Arnav123-s/HiveMIND0.2.git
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
It also exercises scalar-only tuning on two cores when AVX-512 is present.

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
