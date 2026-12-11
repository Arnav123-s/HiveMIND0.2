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

### S-W4 prefix cache

Engine B already had position-based KV steps. The new `decode_prefix(tokens, len, out)`
takes a complete prefix and returns the final logit row. A cold prompt uses
batched prefill. An extension runs only the missing steps. A changed suffix
reuses the exact common prefix, and a shorter prompt truncates the valid range.
Calling `forward_sequence` replaces the cache. Explicit steps can rewind but
cannot leave gaps. Reset, reload, backend changes and precision changes discard
the valid range. Use a separate engine for each concurrent stream.

Keys and values are contiguous in time per head. Each engine reserves 36 MiB
for FP32 K/V at context 512, 512 KiB of logit rows for rewinds, and a small
score workspace per worker. Reset changes only the valid length. It does not
scrub the buffers.

    make -j4 selftest decode-check
    python3 p3b_gate.py /path/to/speed-p3b-export decode.json --jobs 4 --decode
    python3 race.py /path/to/speed-p3b-export w4.json --stage w4 --cpu 0 --candidate HEAD^ --baseline HEAD^^

The small checkpoint test needs Python 3.9+ and no exported weights. The
P3b commands need NumPy and AVX-512 VPOPCNTDQ. The decode score feeds 511
growing prefixes per block with a reset between blocks. Compare its shard
digests to the batched run. The race builds the candidate and baseline from
Git (default HEAD and HEAD^). The example selects S-W4 and its parent from S-W5.

The uncached baseline runs the prerequisite build's full causal sequence for
every growing prefix. The separate old_step control uses its existing
position-based cache. The candidate handles a full prefix at each call.
All three see the same six 384-byte prompts, in all six execution orders.
Each process warms both paths, resets, times prefill, then times eight greedy
decode calls individually with a monotonic clock. Selection of the next byte
is outside the timer. Report median and nearest-rank p95 across all calls,
median prefill time and Linux peak RSS. Reject differing hashes of the
prompt's final logits and every decoded row. The comparison uses
uncached latency, with old_step recorded separately.

### S-W5 decode projections

On AVX-512 VPOPCNTDQ, single-token projections build sixteen unsigned subset
sums for every four quantized activations. The table uses 48 KiB at K=3072.
A second, tiled 1-bit weight layout (10,616,832 bytes for P3b) supplies
four-bit lookup indices to VPERMD across output rows. Each dot is exact
in uint32 before the existing FP64 scale and offset arithmetic.

The widest projection must fit in uint32 even when every weight bit is
one. The 768-wide model uses tables at 1–20 planes. Higher precisions,
scalar execution, incompatible dimensions and batched prefill keep the
bit-plane path. Use --no-subset-sum or set EngineConfig::subset_sum to
false before loading to disable the extra layout and lookups.

    make -B -j4 selftest check decode-check
    python3 p3b_gate.py /path/to/speed-p3b-export w5-score.json --decode --jobs 4
    python3 race.py /path/to/speed-p3b-export w5.json --stage w5 --cpu 0

The S-W5 race builds S-W4 from the parent. It alternates order on six
384-byte prompts with 64 timed greedy steps each. It requires active table
dispatch on the candidate and exact trace hashes. The separate score run
compares all 130,816 targets with scalar decode. The fixture tests check
table sums against scalar bit planes, including constant rows, zero and
all-one masks, and precision fallback.
