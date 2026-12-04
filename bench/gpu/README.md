# Standalone T4 binary GEMM benchmark

**Base:** `main`. The inspected `codex/kernel-round2` branch uses a CPU-only
C11/GCC harness under `training/experiments/kernel_round2`; it has no CUDA
build scaffolding to reuse. This independent NVCC benchmark avoids importing
those experimental trainer-tree files. No trainer code is changed or linked.

## Round-4 baseline design (see Round 5 below)

- Logical A is M×K, B is K×N; each A row and B column is packed into
  contiguous uint32 words (bit k%32). C is dense row-major int32.
- Each CTA computes 128×128 outputs with 512 threads (16 warps arranged
  4×4); each warp register-blocks 32×32 outputs (4×4 BMMA instructions per
  K=128 slice, two accumulators per lane per instruction).
- A and B use two alternating 16 KiB shared-memory stages (32 KiB total),
  each holding four K=128 slices. A packed vector at `(row, slice)` uses
  slot `slice * 128 + (row XOR (2 * slice))`. This distributes each eight-row
  ldmatrix transaction and each eight-lane vector-store transaction across
  eight distinct bank quartets. The next stage is prefetched into registers
  while the current stage is read; only one CTA barrier per stage is needed.
  Aligned `ldmatrix.sync.aligned.m8n8.x4.shared.b16` loads four 128-bit-row
  matrices directly into packed registers. B columns are stored as rows
  so the same non-transposed load gives the column-major BMMA operand.
- Inline PTX uses Turing's
  `mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc`.
  Partial final stages are zero-filled; M, N and K must be multiples of 128.

**Epilogue recovery (exact):**

```text
numerator = row_popcount(A) + col_popcount(B) - accumulated_popcount(A XOR B)
AND_dot = numerator >> 1  # numerator is nonnegative and even for valid counts
```

The counts are computed on the host before launching and passed as device
arrays. No floating-point arithmetic is involved in the GEMM.

## Build and run

Requires a CUDA toolkit with sm_75 support and a Turing GPU.

```sh
cd bench/gpu
./build.sh
./bmma_bench --check-only
./bmma_bench --m 4096 --n 4096 --k 4096 --warmup 20 --iterations 100
```

`make clean` removes the binary. `NVCC` and `NVCCFLAGS` may be overridden;
the default is `nvcc -O3 -arch=sm_75 -std=c++17`.

Correctness is mandatory even for benchmark runs: sizes 128, 256, 512,
each with random, all-zero, all-one, checkerboard and single-bit inputs,
plus a rectangular K-tail case. The benchmark's exact inputs are also
checked against a separate integer GPU AND/popcount reference. All output
elements are compared; any mismatch exits 1; CUDA/argument failures exit 2.

CUDA events delimit each launch in the default stream, after synchronized
warmup; the final event is synchronized before reading elapsed times.
Timing includes the GEMM, shared staging, epilogue and dense output stores,
plus any inter-launch stream idle time. It excludes allocation, host input
generation/packing, precomputed counts, transfers, reference and comparison.
Mean, median, min and max are reported over at least 20 timed iterations.
Throughput uses the mean: M×N×K / seconds / 1e12 T-bMAC/s;
TOPS = 2 × T-bMAC/s (one binary MAC = two ops).

**Performance gate:** sustained >=300 T-bMAC/s (>=600 TOPS) at
4096×4096×4096 on a T4, based on mean elapsed time. A missed performance
gate is reported, not treated as a correctness failure. The gate is an
experimental target, not a performance claim.

Expected output format (placeholders, not measurements):

```text
GPU: Tesla T4 sm_75
Correctness 128x128x128 random: PASS mismatches=0 max_diff=0
...
Correctness PASS
Benchmark 4096x4096x4096 warmup=20 iterations=100
ms/iteration mean=<ms> median=<ms> min=<ms> max=<ms>
Throughput (mean): <value> T-bMAC/s; <value> TOPS
300 T-bMAC/s gate: <PASS or FAIL>
```

## Colab T4

1. Open a Colab notebook. Select **Runtime > Change runtime type > T4 GPU**.
2. Upload `colab/run_t4_bench.py` from this branch using the Files panel.
3. Run a cell: `!python /content/run_t4_bench.py`.
   The script prints the GPU and CUDA version, clones
   `codex/kernel-bench-gpu`, prints its SHA, builds, runs correctness and
   then the benchmark. Any failing subprocess stops the script non-zero.
4. Read the measured throughput/gate line; no numbers are assumed beforehand.

Round 2 was compiled for sm_75 with CUDA 13.0.88 in the CPU-only Codex
cloud environment. ptxas reports 64 registers/thread, 32 KiB shared memory,
and zero spills (original: 104 registers/thread, 16 KiB, zero spills).
Theoretical residency at a 64 KiB shared carveout is 32 rather than 16 warps
per SM. These are compile-time observations, not measured GPU utilization.
The optional CPU layout/recovery model runs with `python check_layout.py`;
it does not emulate the GPU instruction scheduler or replace `--check-only`.
GPU correctness and round-2 throughput remain to be verified on Colab.

## Round 3 (historical)

See [ROUND3_DIAGNOSIS.md](ROUND3_DIAGNOSIS.md) for the measured round-2
anchor, sm_75 resource usage and SASS counts, bandwidth/issue arithmetic,
and the remaining T4 verification. Round 3 selected an eight-stage
fully unrolled kernel; other K values use the original tail-safe schedule.
The fixed path moves next-buffer ingress earlier and removes loop overhead
without changing the BMMA count, dense output, or benchmark interface.
`--check-only` also exercises the fixed K path with all five input patterns.

## Round 4 (historical)

See [ROUND4_DIAGNOSIS.md](ROUND4_DIAGNOSIS.md) for the direct rebuilt
round-2/round-3 SASS comparison and the minimal rolled-loop change.
The next-tile shared stores are moved into the current stage so both
global loads precede most of its tensor work. No fixed-K full unroll.
The GPU correctness cases and Colab runner are unchanged. The host
model passes; GPU correctness and performance await the T4 rerun.

## Round 5 (draft)

See [ROUND5_DIAGNOSIS.md](ROUND5_DIAGNOSIS.md) for the 64x64 warp
tile, retained 128x128 CTA, rolled K loops, shared layout, compiler
and SASS evidence, and remaining T4 correctness and timing gate.
The Colab runner on this branch clones `codex/kernel-bench-gpu-round5`.

## Round 6 (draft)

See [ROUND6_DIAGNOSIS.md](ROUND6_DIAGNOSIS.md) for the BK=512 prefetch
schedule, direct epilogue, grouped CTA rasterization, compiler/SASS
measurements and pending GPU correctness gate. The Colab runner clones
`codex/kernel-bench-gpu-round6`.

## Round 7 (draft)

See [ROUND7_DIAGNOSIS.md](ROUND7_DIAGNOSIS.md) for the explicit two-CTA
launch bounds, max-shared carveout, exact chunk XOR swizzle, streaming
register stores, column-strip raster, and compile/host correctness results.
Run `python check_round7_layout.py` for the new host-only model.
The Colab runner clones `codex/kernel-bench-gpu-round7`.

## Round 8 (draft)

The packed epilogue is the default benchmark mode. The round-7 mainloop,
tile raster, launch bounds and operand staging are unchanged. Packed output
is row-major `uint32_t[M][N/32]`, with bit `col%32` equal to
`(AND_dot >= thresh)`. The threshold is a signed kernel parameter and
defaults to K/4; the dense round-7 path remains selectable.

```sh
./build.sh NVCCFLAGS='-O3 -arch=sm_75 -std=c++17 -Xptxas=-v'
./bmma_bench --check-only
./bmma_bench --thresh 1024
./bmma_bench --int32
python check_round8_layout.py
```

Two XOR-shuffle butterfly rounds combine each quad's bit fields; the quad
leader writes its two words per row into the first 2 KiB of the existing
shared allocation. After synchronization, each thread writes its full
128-bit packed row with one write-back vector store. This reduces the
CTA's global store instructions from 8,192 to 128 (64x) and output bytes
from 64 KiB to 2 KiB (32x), without increasing shared-memory allocation.

All 23 existing GPU correctness cases and the actual benchmark inputs
check both modes, with dense output compared to independent AND/popcount
and every unpacked bit compared to the dense result at multiple thresholds.
The Colab runner clones `codex/kernel-bench-gpu-round8`.

## Rectangular K=768 packed path (draft)

See [RECT768_DIAGNOSIS.md](RECT768_DIAGNOSIS.md) for the BK=256 schedule,
mandatory compile/SASS gate, correctness status, rectangular shape commands,
and opt-in round-8 clock probe at K=4096 and K=16384.
