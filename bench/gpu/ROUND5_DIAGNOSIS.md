# Round 5: 64x64 warp tile (draft)

Base: round 4, `1554919ed6e464d2fd0ad9eaaa83b7eb7bf8f136`.
The owner's T4 result was 106.5 T-bMAC/s, bit-exact. Round 5 is a
compile-verified experiment, not a measured speedup.

## Design

The CTA remains 128x128. Four warps (128 threads, 2x2 arrangement)
each compute 64x64 instead of sixteen 32x32 warps. Each lane holds
64 accumulator pairs, 128 32-bit accumulator registers. Four x4
ldmatrix instructions feed 64 BMMA instructions per K=128 slice.
The original XOR operand swizzle already distributes every eight
16-byte vectors across eight distinct bank quartets; it is retained
and used by both halves of each larger warp tile. Global operand
ingress and shared stores remain 128-bit aligned. Each of four
cooperative turns fills one quarter of the alternate 16 KiB buffer.
Both the four-slice loop and the stage loop are rolled. The dry
first stage uses the same ingress path, avoiding duplicated code;
the tail is zero-filled. The epilogue alone applies host-precomputed
row/column counts. The reference, case list, and existing host
test are unchanged.

The expanded epilogue would otherwise exceed the code-size budget:
a direct unrolled epilogue compiled to 14,080 bytes of .text with
216 registers and zero spills. Round 5 therefore reuses shared
memory for an XOR-swizzled accumulator scratch tile and a rolled
128-bit output epilogue. The kernel explicitly opts into 64 KiB
dynamic shared memory; 32 KiB is used for operands during K, then
all 64 KiB for scratch. There is a CTA barrier before reusing
operands and before reading completed scratch. This is a tradeoff:
64 KiB/CTA limits T4 to one CTA (four warps) per SM, even though the
register allocation alone permits three CTAs (rounded to 160 regs
per lane). The added shared scratch traffic (64 KiB write and read
per CTA) and lower residency may offset the improved warp reuse.
No claim about the actual LSU stalls, tensor utilization, or
throughput is possible without a real T4 run. CTA widening is not
part of this experiment.

## Direct compiler / SASS evidence

Built with nvcc and ptxas 13.0.88, target sm_75; disassembled using
cuobjdump 13.2.51. Reproduce (CUDA toolkit installed and on PATH):

```sh
cd bench/gpu
nvcc -O3 -arch=sm_75 -std=c++17 -Xptxas=-v main.cu bmma1bit.cu -o bmma_bench
cuobjdump --dump-sass bmma_bench > sass.txt
cuobjdump --dump-elf bmma_bench > elf.txt
```

The wheel-installed toolkit in this environment required its lib
directory via `-L` and nvdisasm on PATH. Build/disassembly exit 0.
ptxas output for gemm (not the independent reference):

```
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 160 registers, used 1 barriers, 400 bytes cmem[0]
```

| Metric | Round 5 |
|---|---:|
| Registers/thread | 160 |
| Stack / spill stores / spill loads | 0 / 0 / 0 B |
| Dynamic shared allocation at launch | 65,536 B |
| .text section, including padding | 6,016 B (0x1780) |
| Executable span through final EXIT (0x1740) | 5,968 B |
| Inner K-slice loop, 0x4c0..0xe10 inclusive | 150 instructions |
| Static BMMA share of inner loop | 64/150 = 42.67% |
| Outer K-stage loop, 0x4a0..0xe80 inclusive | 64/159 = 40.25% |
| LDSM.16.M88.4 | 4 static instructions |
| STS.128 | 2 static instructions (operand ingress) |
| Global loads in gemm | 4 static instructions, all LDG.E.128.CONSTANT.SYS |

Representative disassembly offsets:

```
0690 @!P2 LDG.E.128.CONSTANT.SYS
06a0 @!P2 LDG.E.128.CONSTANT.SYS
0720 STS.128
0730 STS.128
0890 LDSM.16.M88.4
08a0 LDSM.16.M88.4
08b0 LDSM.16.M88.4
08c0 LDSM.16.M88.4
0e10 @P1 BRA 0x4c0
0e80 @!P0 BRA 0x4a0
13e0 LDG.E.128.CONSTANT.SYS
14f0 LDG.E.128.CONSTANT.SYS
1740 EXIT
```

The fractions count static 16-byte SASS instruction slots including
predicated/branch slots, not hardware issue cycles. Both loop back
edges remain; neither stage nor K-slice loop is widely unrolled.

## Tests and remaining gate

- Unchanged `python bench/gpu/check_layout.py`: exit 0, 22 cases,
  zero mismatches (host layout/recovery, not GPU execution).
- New `python bench/gpu/check_round5_layout.py`: exit 0, operand
  bank-quartet and scratch write/read bijection checks, epilogue
  bank-quartet checks, 70 staged operand reconstructions and 35
  full-tile AND recovery cases. Includes partial stages, five
  patterns and K=4096. Host model only.
- Unchanged GPU `--check-only` (21 cases): attempted, exit 2
  before any kernel launch:
  `ERROR: cudaGetDeviceProperties(&prop,0): CUDA driver version is insufficient for CUDA runtime version`.
  No GPU device is present. **GPU bit-exactness is not verified.**
- Full `python -m pytest -q tests`: exit 2, four pre-existing
  collection errors for tests/test_gate_split.py, test_hours.py,
  test_slice_deadline.py and test_talk_saved.py: missing
  .github/workflows/grow.yml or
  training/reports/retained-skills/work-order-cases.json on this
  branch, as recorded in the round-4 diagnosis. No full-suite
  result is claimed.
- No T4 performance measurement. The draft PR must remain unmerged
  until all unchanged GPU checks pass bit-exactly and the T4
  throughput is measured. The existing Colab runner points to
  the new round-5 branch for that test.
