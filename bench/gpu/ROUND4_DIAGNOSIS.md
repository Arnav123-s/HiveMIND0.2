# Round 4: restore the rolled K pipeline

## Evidence and limits

The supplied real T4 results are round 2 (`306c059`): 0.6530 ms,
105.2432 T-bMAC/s; round 3 (`d960f8b`): 0.7485 ms, 91.8042 T-bMAC/s,
both bit-exact. The regression is +95.5 us (+14.62% latency, -12.77%
throughput). This environment has no T4 or CUDA device. The following is
a **new direct comparison of independently rebuilt binaries**, not a
measurement of hardware stalls or a claim about round-4 performance.
The exact binaries used in the owner's Colab/Kaggle runs are not present.

Extracted `main.cu`, `bmma1bit.cu`, and `bmma1bit.cuh` from each SHA
using git show. Built both with nvcc/ptxas 13.0.88 and disassembled with
cuobjdump 13.1.80. Reproduce in separate directories (no branch changes):

```sh
for sha in 306c059 d960f8b; do
  mkdir -p /tmp/t4-$sha
  for f in main.cu bmma1bit.cu bmma1bit.cuh; do
    git show "$sha:bench/gpu/$f" > "/tmp/t4-$sha/$f"
  done
  (cd "/tmp/t4-$sha"
   nvcc -O3 -arch=sm_75 -std=c++17 --ptxas-options=-v --resource-usage \
     main.cu bmma1bit.cu -o bench > build.log 2>&1
   cuobjdump --dump-sass bench > sass.txt)
done
```

For round 4 run the same nvcc and cuobjdump commands on the current
sources. The wheel-installed CUDA toolkit in this environment additionally
required `-L<toolkit>/lib`. Counts below are for gemm (round 3:
`gemm<true>`), not the integer reference.

## 1. Why falling instruction counts did not guarantee a speedup

| Direct compile or SASS metric | R2 rolled | R3 fixed/unrolled | R4 rolled |
|---|---:|---:|---:|
| Executable instruction span, 0 through EXIT inclusive | 4992 B | 13152 B | 5104 B |
| Static BMMA instructions | 64 | 512 | 64 |
| Span first through last BMMA inclusive | 1408 B | 11232 B | 1520 B |
| Rolled loop including back edge | 1856 B | none | 1984 B |
| Registers/thread | 64 | 64 | 64 |
| Shared bytes/CTA | 32768 | 32768 | 32768 |
| Stack / spill store / spill load bytes | 0/0/0 | 0/0/0 | 0/0/0 |
| Barrier resources | 1 | 1 | 1 |
| Theoretical active warps at 64 KiB shared carveout | 32 | 32 | 32 |
| Initial live global vector loads before first STS | 2 | 6 | 2 |

Every SASS instruction occupies 16 B. R2 loop is 0x540..0xc70
(inclusive), BMMA 0x630..0xba0, EXIT 0x1370. R3 has no loop back edge
before EXIT 0x3350; BMMA span 0x430..0x3000. Thus the hot tensor span
is 7.98x larger and whole executable span is 2.63x larger (+8160 B).
Relative to the reported Turing 16 KiB per-scheduler L0 instruction
cache (Jia et al., [Turing T4 microbenchmarking](https://arxiv.org/abs/1903.07486)),
the through-EXIT spans alone are 30.5% versus 80.3%. This does not
prove an eviction or even capacity overflow: associativity, concurrent
warp PCs, fetch sectors, cold misses, and actual cache residency all
matter. R2 repeatedly fetches the same small region; R3 walks much
more unique code. Instruction-fetch/front-end pressure is a credible
candidate, not a measured i-cache miss rate.

R2 loop issues the two ingress LDGs at 0xc00/0xc10 after all 64
BMMAs (last 0xba0). STS at 0xc40/0xc50, barrier 0xc60, back edge
0xc70. The first tile has LDGs 0x210/0x230, STS 0x340/0x350,
barrier 0x3a0. Full-K dynamic path has 1117 instruction slots
including startup/epilogue (512 BMMA, 605 other). R3 has 822 slots
(512 BMMA, 310 other), 26.4% fewer overall. These are instruction
slots, not cycles. The fixed binary actually has the following ingress
schedule (A/B order as in SASS, offsets in hex):

| Stage index | R3 vector LDG offsets | Matching STS offsets |
|---|---|---|
| 0 | 240, 260 | 3a0, 3b0 |
| 1 | 270, 280 | 3d0, 3e0 |
| 2 | 290, 2d0 | 7c0, 7d0 |
| 3 | 7e0, 7f0 | cc0, cd0 |
| 4 | ce0, cf0 | 1190, 11a0 |
| 5 | 11b0, 11c0 | 1660, 1670 |
| 6 | 1690, 1b20 | 1b50, 1c70 |
| 7 | 18e0, 1b30 | 2090, 20a0 |

First barrier is 0x3c0. R3 does **not** hoist all 16 ingress loads
to the prologue: precisely six precede the first STS. The six loads
write disjoint register quartets R20, R28, R4, R8, R12, R40.
The peak statically live unconsumed ingress payload at startup is
24 registers/lane, 96 B/lane, 3072 B/warp, 48 KiB/CTA, versus 8
registers/lane, 32 B/lane, 1024 B/warp, 16 KiB/CTA in R2.
At two resident CTAs this is an upper-bound startup exposure of 12
vs 4 load instructions per pair of warps, or 96 vs 32 KiB requested
payload per SM if all resident warps reach that point together.
Actual outstanding memory transactions are not equal to these live
values: loads may already have completed before their stores and cache
coalescing changes request counts. Later R3 has up to four live vectors
near 0x1b30. R3 stage-6 and stage-7 B loads also occur right before
barrier 0x1b40; the stage-6 B dependent STS is 0x1c70. R3 therefore
changes burstiness, the scoreboard dependency pattern and the
instruction-fetch working set, not simply the ALU instruction count.
Both versions request the same total logical ingress bytes (128 MiB
per launch at 4096 cubed); no increase in logical bytes is implied.

**CTA/wave and register hypothesis:** both use 512 threads (16 warps)
and 128x128 output tiles. Grid 32x32 = 1024 CTAs. Registers: 512*64 =
32768/CTA, two CTAs fit 65536 registers. Shared: 2*32768 = 65536 B.
Assuming 40 T4 SMs and 64 KiB shared carveout, 80 CTAs/wave,
13 waves, final wave 64/80, ideal wave utilization 1024/1040 =
98.46%. Same numbers in R2 and R3. Fixed-K specialization does not
change grid, block size, K-slice count, or theoretical residency.
The static contribution of additional waves or spills is **zero**.
Actual issue occupancy, eligible warps, CTA completion distribution,
and carveout on the measured devices were not captured.

**Attribution:** the credible differential mechanisms are instruction
fetch and the changed ingress/scoreboard schedule (including the
three-stage startup burst). Neither additional CTA waves nor register
spilling can explain the regression in these compiled artifacts.
There is no evidence enabling a unique attribution of the +95.5 us
to instruction-cache vs memory/scoreboard effects, or even ruling out
different actual clocks/cache behavior between runs. The measured
difference is equivalent to 7.35 us per idealized wave if spread
uniformly over 13 waves, not an estimate of any particular stall.
The 295 fewer instruction slots do not establish a measured benefit
to subtract from this difference. Assigning numerical microsecond
contributions would require controlled T4 measurements and profiling
(e.g. instruction-fetch/no-instruction, long/short scoreboard, barrier,
eligible warps and tensor active, global request/L2/DRAM counters,
and clocks). Do not ascribe the entire 95.5 us to any one of these
based on SASS alone.

## 2. Minimal round-4 change

Return to the round-2 generic K loop, explicitly unroll only the
four K=128 slices, and move the two next-tile shared stores to the
second slice of the current stage, before its tensor work in source.
This creates an earlier consumer for each planned next-stage load.
No inline PTX was needed. The compiler schedules the stores during
the tensor work, moving the loads earlier. No full K specialization,
no changed block tile, no new stage, no extra barrier, no change to
the guarded zero-fill or the AND recovery. `cp.async` requires sm_80+,
not T4. The old buffer is read-only in a stage; the other buffer is
safe to write after the previous barrier, and the stage-end barrier
still protects both reads and writes before swapping roles. Final/tail
guards remain identical at source level.

New SASS, independently compiled from the final source:

```
0530 ...                       # loop entry
0600 LDSM.16.M88.4 ...
0630 LDSM.16.M88.4 ...
06a0 LDG.E.128.CONSTANT.SYS R4, [R4]
06e0 BMMA.88128.XOR.POPC ...   # first BMMA
08a0 LDG.E.128.CONSTANT.SYS R24, [R26]
0980 @!P1 STS.128 [R61], R4
0a70 @!P1 STS.128 [R61+0x4000], R24
0cc0 BMMA.88128.XOR.POPC ...   # last BMMA
0cd0 @!P1 BAR.SYNC 0x0
0ce0 @!P0 BRA 0x530
13e0 EXIT
```

At full K, the A/B LDGs now issue after 0 and 15 BMMAs respectively,
with 26 and 17 independent BMMAs separating them from their corresponding
shared stores, versus zero in R2. Both stores are before the final
BMMA; the stage-end barrier remains after all 64 BMMAs. Actual
latency hidden must be measured. The static 64-BMMA loop footprint
is only 128 B larger than R2; no spills, identical occupancy bound.
The compiler keeps the guarded input selection (for inactive lanes
the address is selected from constant-bank relocations for zero
data). The ELF confirms two 16-byte zero-initialized NOBITS global
objects, with R_CUDA_64 relocations at constant-bank-4 offsets 0 and 8.
As a result, the two vector LDG slots also execute on the final stage,
reading these zero objects rather than out-of-range input addresses;
this is a small scheduling tradeoff (2 extra warp LDG slots at full K).
The STS and barrier are predicated on the next-stage condition.
No numerical claim from inspecting that SASS.

Rejected compile-only variants: moving both ordinary stores before
all slices spilled 8 B; volatile inline PTX loads with original
store placement moved loads only before the final 12 and 8 BMMAs.
Moving ordinary stores into the second slice was a smaller change
and provided substantially earlier independent tensor work without spills.

## 3. Verification in this run

- Full nvcc compile/link (sm_75): exit 0 for each of the three revisions.
- Host `python bench/gpu/check_layout.py`: 22 cases, all mismatches=0,
  including all five K=4096 patterns, rectangular K-tail, and full
  4096-cubed shape. This is a host layout/arithmetic check, not execution
  of the compiled GPU kernel.
- Unchanged GPU `--check-only` case list (21 cases): execution attempted,
  exit 2 before launching kernels:
  `ERROR: cudaGetDeviceProperties(&prop,0): CUDA driver version is insufficient for CUDA runtime version`.
  No NVIDIA device nodes or nvidia-smi here. **GPU bit-exactness remains
  unverified for round 4.** No T4 timing was attempted or inferred.
- Repository `pytest -q tests`: exit 2 at collection, four errors
  (`test_gate_split`, `test_hours`, `test_slice_deadline`, `test_talk_saved`)
  because this branch lacks `.github/workflows/grow.yml` or
  `training/reports/retained-skills/work-order-cases.json`; same known
  collection issue as round 3.

Use the existing Colab runner on T4 for the GPU correctness and timing
rerun. Neither the benchmark shape nor runner interface nor the GPU
correctness cases have been changed.
