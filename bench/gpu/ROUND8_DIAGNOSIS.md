# Round 8: packed threshold epilogue (draft)

Base: Round 7, `f20ceda`. The mainloop and device helpers are byte-for-byte
identical to the base. Separate compile-time specializations preserve the
dense streaming-store path and default to packed output in the harness.

## Build and static resources

CUDA nvcc/ptxas 13.0.88, sm_75, -O3, C++17, -Xptxas=-v; build exit 0.
Packed (`gemm<true>`):

```
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 236 registers, used 1 barriers, 32768 bytes smem, 408 bytes cmem[0]
```

Dense (`gemm<false>`):

```
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 244 registers, used 1 barriers, 32768 bytes smem, 408 bytes cmem[0]
```

One 128-bit write-back global store per thread versus 64 64-bit streaming
stores per thread. At 4096 cubed the output is 2,097,152 bytes packed versus
67,108,864 bytes dense. No benchmark throughput was measured.

## Correctness

- `python check_round8_layout.py`: exit 0,
  `Round 8: 245/245 packed host cases PASS`.
- `python check_round7_layout.py`: exit 0,
  `Round 7: offsets, CTA raster, epilogue bijection, 70 operand reconstructions, 35/35 exact host cases PASS`.
- `python check_layout.py`: exit 0, all 22 historical host cases pass.
- `./bmma_bench --check-only`: exit 2 before executing device cases:
  `ERROR: cudaGetDeviceProperties(&prop,0): CUDA driver version is insufficient for CUDA runtime version`.
  The extended GPU correctness suite is pending on T4 (0/23 cases executed).
  Host models do not execute BMMA or prove device correctness.
- Repository-wide pytest: exit 2, same four collection errors documented in
  Round 7: missing `.github/workflows/grow.yml` and
  `training/reports/retained-skills/work-order-cases.json`.
  No trainer or generation code changed; member/delivery/held-out metrics
  are not applicable to this standalone kernel.
