# Round 7: two-CTA launch bounds and streaming stores (draft)

Base: Round 6, `83254b686d845f054f2a9baae9da4cd0cca6a722`.

- The base already uses a 128x128 CTA with 128 threads, a 64x64 warp tile,
  BK=512 double buffering (32 KiB total) and a direct register epilogue
  without shared scratch or barriers. This round explicitly uses
  `__launch_bounds__(128, 2)` and requests the maximum shared-memory
  carveout once before any launches (outside benchmark timing).
- The base's slice-major swizzle was `c*128 + (r XOR (2*c))`, not the
  requested chunk XOR. Round 7 uses row-major slots
  `4*r + (c XOR ((r>>1)&3))`, with 2048-byte immediate row-group
  displacements and relative slice XOR steps 0x10, 0x30, 0x10.
  Both ingress and LDSM eight-lane bank-quartet permutations are checked.
- The direct output pairs now use `st.global.cs.v2.s32` (evict-first).
  The integer AND recovery and the separate reference are unchanged.
- CTA order traverses vertical strips of eight N tiles, with the N axis
  varying fastest within each strip. Final partial strips are supported.
  The existing GPU cases are retained and a wide rectangular K-tail
  case exercises a partial final N strip.

## Static compilation and disassembly

CUDA nvcc/ptxas 13.0.88, cuobjdump/nvdisasm 13.2.51; sm_75, -O3.
The kernel's ptxas output:

```
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 244 registers, used 1 barriers, 32768 bytes smem, 404 bytes cmem[0]
```

244 registers round to 248 for warp allocation; two 128-thread CTAs
require 63,488 registers and 65,536 shared bytes, within T4's limits.
This is theoretical residency, not a measured occupancy claim.

Mainloop 0xdf0–0x2300 inclusive: 338 slots, 256 BMMAs, 16 LDSM,
zero MOVs. The eight next-stage LDGs and matching STS instructions:

| LDG | Register | STS | Intervening BMMAs |
|---|---|---|---:|
| 0x1090 | R136 | 0x1e70 | 187 |
| 0x10c0 | R132 | 0x1e90 | 187 |
| 0x10f0 | R120 | 0x1ef0 | 189 |
| 0x1120 | R128 | 0x1eb0 | 186 |
| 0x1140 | R116 | 0x1f10 | 188 |
| 0x1160 | R124 | 0x1ed0 | 185 |
| 0x1170 | R112 | 0x1f30 | 188 |
| 0x1180 | R108 | 0x1f50 | 189 |

These counts are static instruction distances, not cycles. The epilogue
contains 64 `STG.E.EF.64.SYS` instructions, no shared stores or barriers.

## Correctness

- `python check_round7_layout.py`: 35/35 full-tile exact host cases,
  70 operand reconstructions, bank-quartet, address, raster and direct
  epilogue bijection checks; exit 0.
- `python check_layout.py`: 22/22 historical host cases; exit 0.
- `./bmma_bench --check-only`: exit 2 before executing GPU tests:
  `ERROR: cudaGetDeviceProperties(&prop,0): CUDA driver version is insufficient for CUDA runtime version`.
  GPU correctness is pending (0/23 executed); host models do not execute BMMA.
- Repository-wide pytest: exit 2, four collection errors because the
  base branch lacks `.github/workflows/grow.yml` and
  `training/reports/retained-skills/work-order-cases.json`.

No GPU timing was run or reported. The benchmark retains its all-case
bit-exact GPU correctness gate before timing.
