# Round 6: pipelined 64x64 T4 warp tile (draft)

Base: round 5, `0880918d1f333f8f852bc5ddd679a21c3273725a`.
Only the standalone benchmark is changed. The independent integer AND/popcount
reference is unchanged; an additional rectangular case exercises an incomplete
eight-M-tile raster group.

## Implementation

- BK=512, two 16 KiB operand buffers. Prologue fills stage zero; the rolled
  stage loop issues eight predicated 128-bit global loads for the next stage
  before current tensor work; 224 source-order BMMAs precede the immediate
  shared stores, then the remaining 32 finish before the CTA barrier.
  Invalid K-tail vectors are zero-filled. Volatile PTX is used for global
  loads, shared stores, LDSM, BMMA and output stores. PTX volatility does
  not prohibit all ptxas scheduling, so check emitted SASS.
- Shared ingress offsets are immediate multiples of 512 bytes. Relative
  LDSM offsets step by XOR 0x820, 0x1860, 0x820; each half-warp-tile uses a
  fixed 512-byte displacement. No per-slice row/swizzle calculation.
- In-place 32-bit accumulator pairs, snake-order unrolling, direct paired
  global stores from accumulator lanes. No shared epilogue.
- Grouped 2D CTA rasterization, group_M=8, including partial final groups.

## Compile and disassembly (CPU-only environment)

```sh
nvcc -O3 -arch=sm_75 -std=c++17 -Xptxas=-v main.cu bmma1bit.cu -o bmma_bench
cuobjdump --dump-sass bmma_bench > sass.txt
./bmma_bench --check-only
```

nvcc/ptxas 13.0.88 and cuobjdump 13.2.51. Build and disassembly succeeded.

```
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 242 registers, used 1 barriers, 32768 bytes smem, 404 bytes cmem[0]
```

The register budget is above the approximate 216 target. A 216-register cap
spilled 16 bytes; a 232-register cap had zero spills but collapsed the
load-to-store tensor distance to 64–142 BMMAs. The uncapped schedule is
retained given the stated priority and mandatory zero spills. On T4, 242
registers round up to 248 per lane for occupancy accounting; two 128-thread
CTAs fit in 65536 registers and 64 KiB shared memory (8 warps/SM theoretical,
not measured).

Main loop: 0xe10 through 0x22f0 inclusive, 335 instruction slots,
256 BMMA (76.42%), 16 LDSM, zero MOV instructions. Epilogue: 64 STG.E.64
instructions, no shared scratch.

All eight main-loop global loads and matching first dependent shared stores:

| LDG offset | Dest | STS offset | Intervening instructions | Intervening BMMA |
|---|---|---|---:|---:|
| 0x1090 | R136 | 0x1e60 | 220 | 187 |
| 0x10c0 | R132 | 0x1e80 | 219 | 187 |
| 0x10f0 | R120 | 0x1ee0 | 222 | 189 |
| 0x1120 | R128 | 0x1ea0 | 215 | 186 |
| 0x1140 | R116 | 0x1f00 | 219 | 188 |
| 0x1150 | R124 | 0x1ec0 | 214 | 186 |
| 0x1160 | R112 | 0x1f20 | 219 | 189 |
| 0x1170 | R108 | 0x1f40 | 220 | 190 |

These are static instruction counts, not issue cycles or measured latency.
The warmup ingress is excluded. Different toolkits may choose different
schedules.

## Correctness gate

- Existing host model: 22/22 exact.
- New host model: 35/35 full-tile exact, 70 operand reconstructions, direct
  output bijection, offset and CTA permutation checks.
- GPU check-only: exit 2 before any GPU case executed:
  `ERROR: cudaGetDeviceProperties(&prop,0): CUDA driver version is insufficient for CUDA runtime version`.
  GPU correctness remains unverified (0/22 executed). No benchmark run or
  number is reported. The Colab runner checks correctness before timing.
