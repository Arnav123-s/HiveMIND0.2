# Round 3: expose the real K-stage pipeline (T4, sm_75)

Baseline `306c059`, supplied Kaggle T4 measurement: **105.2432 T-bMAC/s**,
0.6530 ms mean, zero mismatches (round 1: 69.4925). No T4 is attached to this
CPU-only cloud environment. All round-3 figures below are compiler observations
or arithmetic, **not** measured GPU speed or stalls.

## Work and ceilings

At M=N=K=4096, one BMMA (8×8×128) accounts for 8192 binary MACs; one SASS
`BMMA.88128.XOR.POPC` implements it. The launch performs 68,719,476,736 bMACs,
8,388,608 warp BMMAs, 1024 CTAs, 16 warps/CTA, 32 K slices and eight K=512
stages. Per warp: 16 BMMAs/slice, 64/stage, 512/launch of that warp.
Per CTA: 1024 BMMAs/stage, 8192 total. No padded work at this shape.

Assuming 40 SMs and 1.590 GHz boost (actual Kaggle clock unknown):

| Quantity | Anchor 653 us | Gate 229.065 us |
|---|---:|---:|
| BMMAs per SM per second | 321.16 M | 915.53 M |
| BMMAs per SM per clock | 0.202 | 0.576 |
| bMAC/s | 105.24 T | 300 T |
| Required logical C store bandwidth | 102.8 GB/s | 293.0 GB/s |
| Requested A+B load bandwidth (before cache) | 205.5 GB/s | 585.9 GB/s |

**Compute ceiling:** NVIDIA's [Turing architecture whitepaper](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf)
specifies 130 INT8 TOPS and 260 INT4 TOPS for T4. Extrapolating another
factor of two to binary gives 520 TOPS = 260 T-bMAC/s, approximately 0.5
BMMA/SM/clock. This is an estimate, not an official binary ceiling.
[Jia et al., Dissecting the NVIDIA Turing T4 GPU via Microbenchmarking,
Fig. 4.2 and Table 4.3](https://arxiv.org/pdf/1903.07486) report up to
552.230 INT1 TOPS on T4 at a stated 1590 MHz using CUTLASS, i.e. 276.115
T-bMAC/s. That is an external measured reference (not this exact AND recovery
kernel), slightly above the simple extrapolation. Even it is 8% short of
600 TOPS. The gate is **not a credible expected target** for this shape on a
stock T4; the evidence points to roughly 260–276 T-bMAC/s as an optimistic
compute-only neighborhood, not a measured hard upper bound. This exact dense
AND benchmark may top out considerably below it. We cannot establish a new
empirical ceiling without device measurements.

**Memory ceiling:** 64 MiB C at nominal 320 GB/s takes 209.72 us if all
written to DRAM. Unique packed A+B = 4 MiB, row/column counts = 32 KiB.
At least 223 us if C and unique inputs all travel through DRAM (perfect reuse
and no other traffic), near the 229 us target. The actual global input requests
are 128 MiB per launch due to CTA reuse. With no L2 reuse, A+B+C would take
629 us at peak DRAM bandwidth, almost the entire 653 us anchor. At the gate,
only ~6.2 MB of DRAM budget remains after C, so ~95.4% of requested packed
input bytes must hit cache, even ignoring counts/other traffic. The 4 MiB
T4 L2 cannot simultaneously hold all operands and the streamed C. Thus the
output floor alone does NOT prove compute-side stalls dominate; cache misses
and writeback must be measured. The floor is not a measured stall or an
additive term on top of compute: different CTA waves may overlap both.

## Round-2 compiler diagnosis and prioritization

Recompiled with CUDA 13.0.88, `-O3 -arch=sm_75 -std=c++17 --ptxas-options=-v
--resource-usage`, disassembled using cuobjdump 13.1.80. Baseline ptxas:
64 registers/thread, 32768 B static SMEM, one barrier resource, 0 stack,
0 spill stores/loads. A 64 KiB shared carveout and 65536 registers permit two
512-thread blocks, 32 warps/SM (100% theoretical; not measured occupancy).

**1. Stage scheduling and overhead (highest-confidence actionable cause).**
The source intends to prefetch register vectors before the BMMAs, but baseline
SASS does not: loop `0x540..0xc70` has its last BMMA at `0xba0`, followed by
`LDG.E.128` at `0xc00/0xc10`, `STS.128` at `0xc40/0xc50`, barrier at `0xc60`.
There are zero BMMAs between either global load and barrier. For seven of eight
stages every warp must wait for these loads and stores before the next block
barrier; occupancy does not eliminate a CTA-wide dependency. Clock/latency
counters are required to measure the penalty. Using 200–400 cycles as an
illustrative off-chip load latency, seven such waits are 1,400–2,800 cycles
per CTA (0.88–1.76 us at 1.59 GHz, before warp overlap); not a prediction of
kernel time. More importantly, the scheduler cannot cover ingress with the
64 independent BMMAs in that warp's stage.

Round-2 steady-state SASS instructions per warp per K=512 block, counting
predicated instructions as instruction slots and excluding prologue/epilogue:

| Opcode family | Count |
|---|---:|
| BMMA | 64 |
| LDSM.16.M88.4 | 8 |
| LDG.E.128 / STS.128 | 2 / 2 |
| IMAD / LOP3 / LEA / IADD3 | 14 / 8 / 4 / 3 |
| ISETP / SHF / USHF / ULOP3 | 3 / 2 / 1 / 2 |
| BRA / BAR | 2 / 1 |
| Total | 116 |

52 non-BMMA per 64 BMMA = 0.8125. 84 prologue instructions and 112 epilogue
instructions through EXIT. For eight blocks with the last skipping seven
instructions (load/store/barrier path), total 1117 warp instruction slots,
605 non-BMMA = 1.182 per BMMA including startup and epilogue. Across the
16,384 launched warps, ideal four scheduler issue slots/SM/clock gives a
72 us instruction-issue floor; pipelines, dependencies, and memory latency
are not captured by this bound. Pure issue count alone does not explain 653 us.

**2. Shared memory and LDSM.** Per CTA per K=512, 16 KiB input loads,
16 KiB shared writes and 64 KiB logical shared reads (16 warps × 8 LDSM.x4 ×
512 B/instruction). Over the full launch: 128 MiB shared writes and 512 MiB
shared reads; 1,048,576 LDSM instructions. Each LDSM.x4 covers four 8×8
16-bit matrices; each of the four eight-row transactions uses distinct
bank quartets under `slot(row,slice)`. Cooperative STS vectors likewise have
unique bank quartets in each eight-lane group, as checked on CPU. There is no
source-level bank conflict to remove in this design. At ideal 32 banks ×
4 B/clock × 40 SM × 1.59 GHz = 8.14 TB/s, 640 MiB shared traffic costs 82.4 us;
actual LDSM throughput, bank transactions and LSU stalls are not measured.
At gate this requires 2.93 TB/s shared throughput, at anchor 1.03 TB/s.
Wider 64×32 warp tiles could reduce requested reads 64→48 KiB/stage and
LDSM/BMMA 0.125→0.09375, but round 1 actually measured 69.49 T-bMAC/s and
compiled to 104 registers/256-thread CTA, restricting residency to 16 warps.
Do not reinstate that trade without evidence. `cp.async` needs sm_80+.

**3. Launch and tails.** 1024 CTAs / 80 concurrent = 12.8 waves, 13 total,
64 CTAs in the final wave, ideal utilization 1024/1040 = 98.46%. The ~1.54%
last-wave loss is not a 3× gap. For K=4096, no lane or K-tail padding, yet
round 2 executes bounds/control each stage. A persistent CTA or altered
geometry is not justified by wave quantization. The 4×4 warp tile keeps 16
independent accumulator pairs per slice; no serial dependency within a slice.

**4. Epilogue.** 16 STG.64, eight LDG (four row/four column-pair loads),
32 IADD3 and 34 SHF, plus address setup in the baseline post-loop SASS.
256 warp stores/CTA, 262,144/launch. Each store issues eight aligned 32-byte
sectors (four lanes × int2 per row) with no wasted sector bytes. Dense output
is mandatory, so no compression, output omission or narrower result type.

## Selected change and compiler evidence

Specialize only K=4096; all valid M,N retain the 128×128 CTA geometry.
Fully unroll eight K=512 stages. Write next stage into the other shared
buffer before current tensor work in source. The previous barrier makes both
buffers safe: all earlier reads and next-stage writes finish before a buffer
can be reused. No extra barrier; no zero filling necessary for full stages.
The generic K path retains the original sequence and tail zero-fill. The
accumulator, XOR identity, and output remain unchanged.

Measured compile/disassembly comparison (not runtime):

| Metric | Round 2 | Round 3 fixed K=4096 |
|---|---:|---:|
| Registers/thread | 64 | 64 |
| Static shared bytes | 32768 | 32768 |
| Stack/spill stores/spill loads | 0/0/0 | 0/0/0 |
| Theoretical warps/SM at 64 KiB carveout | 32 | 32 |
| Warp BMMA slots | 512 | 512 |
| Warp LDSM slots | 64 | 64 |
| Warp ingress LDG / STS | 16/16 | 16/16 |
| Warp barrier count | 8 | 8 |
| Total warp instruction slots through EXIT | 1117 | 822 |
| Non-BMMA slots per BMMA | 1.182 | 0.605 |

Round 3 removes 295 slots/warp (26.4% total, 48.8% non-BMMA), about 4.83 M
warp instruction slots/launch. The straight-line SASS contains 512 BMMA,
64 LDSM, 24 LDG (16 ingress, 8 counts), 16 STS, 16 STG and eight BAR;
no loop branches before EXIT. Ingress loads for the first three stages
appear before the initial barrier (`0x240..0x2d0`); further loads at
`0x7e0/0x7f0`, `0xce0/0xcf0`, `0x11b0/0x11c0` are before current-stage
BMMAs, with stores in subsequent buffers, exposing real overlap unlike
round 2. The final prefetch is split by the scheduler; not every load has
identical lead time. Fixed kernel code size through EXIT is 13,152 B vs
4992 B baseline, which may put pressure on instruction cache. This is a
tradeoff to time on T4, not a promised throughput increase.

Rejected compile-only variants: a rolling pointer plus volatile inline LDG
still spilled (8 B stack on fixed path) and sank loads partway through BMMA;
two-stage unrolling spilled 8 B and left loop control. A fixed but still
rolled early-store variant had 63 registers/no spills but 117 stage slots,
so retained full unroll. Generic path compiles with original 64 registers,
zero spills and same loop addresses/counts.

## Reproduce and verify

From `bench/gpu`:

```sh
# Reproduce baseline in a separate checkout of 306c059.
nvcc -O3 -arch=sm_75 -std=c++17 --ptxas-options=-v --resource-usage \
  main.cu bmma1bit.cu -o bmma_bench
cuobjdump --dump-sass bmma_bench > sass.txt
python check_layout.py
./bmma_bench --check-only
./bmma_bench --m 4096 --n 4096 --k 4096 --warmup 20 --iterations 100
```

CPU-only Linux cloud: CUDA 13.0.88 toolkit installed in /tmp, cuobjdump
13.1.80. Full nvcc compile and link exit 0 (wheel toolkit needed explicit
`-L/tmp/cuda130/nvidia/cu13/lib`). Reference kernel 54 registers/0 spills;
both GEMM variants 64 registers/32768 bytes shared/0 spills. Host model exit
0: 22 cases including all five patterns at K=4096, rectangular K-tail and the
full 4096³ problem: all mismatches=0. The fixed-path GPU correctness suite
now includes five 128×256×4096 patterns in `--check-only`, in addition to
prior cases and the unchanged full benchmark-input check.

No `/dev/nvidia*`, no `nvidia-smi`. Both GPU commands exit 2 before any
kernel launches: `ERROR: cudaGetDeviceProperties(&prop,0): CUDA driver version is insufficient for CUDA runtime version`.
GPU correctness and performance therefore remain **unverified**, not failed
numerical comparisons. No new GPU throughput number is claimed.

Full unrelated repository `pytest -q tests` exit 2 during collection: four
modules (`test_gate_split`, `test_hours`, `test_slice_deadline`,
`test_talk_saved`) require `.github/workflows/grow.yml` or
`training/reports/retained-skills/work-order-cases.json` absent in this branch.

On the separate T4 rerun, use the unchanged Colab runner; capture mean,
median, min/max, all mismatch counts and GPU clock. If possible profile
both revisions with Nsight Compute: tensor pipe issue/active, eligible warps,
long/short scoreboard and barrier stalls, LDSM/shared bank conflicts, L2
hit rate and actual DRAM read/write bytes, instruction-cache stalls. These
will differentiate ingress/compute latency from cache/DRAM pressure and
establish whether the new schedule improves the actual kernel. Do not infer
stall percentages from theoretical occupancy or from the output floor.
