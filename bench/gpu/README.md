# Standalone T4 binary GEMM benchmark

**Base:** `main`. The inspected `codex/kernel-round2` branch uses a CPU-only
C11/GCC harness under `training/experiments/kernel_round2`; it has no CUDA
build scaffolding to reuse. This independent NVCC benchmark avoids importing
those experimental trainer-tree files. No trainer code is changed or linked.

## Design

- Logical A is M×K, B is K×N; each A row and B column is packed into
  contiguous uint32 words (bit k%32). C is dense row-major int32.
- Each CTA computes 128×128 outputs with 256 threads (eight warps arranged
  2×4); each warp register-blocks 64×32 outputs (8×4 BMMA instructions per
  K=128 slice, two accumulators per lane per instruction).
- A and B stage four K=128 slices (K=512) in shared memory. Each 16-byte
  vector uses slot `slice XOR (row & 3)` within its row, distributing
  the row accesses across shared-memory banks. Aligned
  `ldmatrix.sync.aligned.m8n8.x4.shared.b16` loads four 128-bit-row matrices
  directly into the warp's packed registers. B columns are stored as rows
  so the same non-transposed load gives the column-major BMMA operand.
- Inline PTX uses Turing's
  `mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc`.
  Partial final stages are zero-filled; M, N and K must be multiples of 128.

**Epilogue recovery (exact):**

```text
numerator = row_popcount(A) + col_popcount(B) - accumulated_popcount(A XOR B)
AND_dot = numerator / 2   # numerator is nonnegative and even; otherwise write -1 (test failure)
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

No T4 or NVCC was available in the development environment; GPU compile,
correctness and throughput remain to be verified on Colab.
