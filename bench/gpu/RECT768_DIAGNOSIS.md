# Rectangular BK=256 packed kernel (draft)

Exact base: round 8, `60057b3`; no round-9 changes. Packed K=768
selects a fixed-size kernel; dense and other K values retain the round-8
path. Two prefetch iterations and one drain compute exactly 3 full stages
without predicated tails. Four aligned 128-bit loads per thread for each
stage (including warmup), 32-byte row stride, two 8 KiB buffers, horizontal
swaths of min(8, grid_n) CTA columns with N fastest, then M. The round-8
packed epilogue is unchanged. CTA 128x128, warp 64x64, 128 threads,
launch bounds (128,2).

## Compile and SASS gate

CUDA nvcc/ptxas 13.0.88, sm_75, -O3, C++17; build exit 0.
All four kernels had 0 stack bytes and 0 spill loads/stores.

| Kernel | Registers | Shared bytes |
|---|---:|---:|
| Rect768 packed | 189 | 16384 |
| Round-8 packed (probe off) | 236 | 32768 |
| Round-8 dense | 244 | 32768 |
| Round-8 packed probe | 238 | 32768 |

Disassemble and check (nvdisasm 13.2.51 used locally):

```sh
nvcc -O3 -arch=sm_75 -std=c++17 -Xptxas=-v -cubin bmma1bit.cu -o /tmp/rect.cubin
nvdisasm /tmp/rect.cubin > /tmp/rect.sass
python check_rect768_sass.py /tmp/rect.sass
```

Rolled loop: LDG.E.128 at 0x09e0, 0x09f0, 0x0a00, 0x0a10,
all before first BMMA at 0x0a70. The four STS.128 at 0x0ee0,
0x0f00, 0x0f20, 0x0f40 occur after 61,62,63,64 BMMAs respectively.
The barrier at 0x1350 follows all 128 BMMAs; the branch at 0x1360
returns to the loop or drains. First next-stage consumers are at 0x0a70
(back edge) and 0x1530 (drain). Thus all four ingress vectors have
at least 128 intervening BMMAs for both prefetched stages, counting
until first BMMA of the consuming stage, not the earlier STS.
0 register-to-register MOVs in the accumulator hot region.
Static 256 BMMAs; dynamic 384 per warp. All requested gates pass.

Full unrolling was explored (196 registers, zero spills); ptxas moved
the first publish/barrier after just 28 BMMAs and issued stage-2 ingress
there, rather than keeping each stage's ingress at the top. Rejected
because this violates round-8 schedule isolation, regardless of its
first-consumer distance. The retained `#pragma unroll 1` preserves
the inter-stage order. Normal round-8 packed/dense machine instruction
streams match the base (1400/920 instructions, ignoring label numbers).

## Correctness

- Rect768 host: 3 swath layouts, 10 operand reconstructions, 35/35 packed
  host cases PASS (exit 0).
- Round 8: 245/245 packed host cases PASS (exit 0).
- Round 7: 70 operand reconstructions, 35/35 exact host cases PASS (exit 0).
- Historical layout: 22/22 cases, zero mismatches (exit 0).
- GPU check-only: exit 2 at cudaGetDeviceProperties: CUDA driver version
  is insufficient for CUDA runtime version. 0/25 GPU cases executed;
  GPU correctness remains pending, not presumed pass.
- Full repository pytest: exit 2, 4 collection errors for missing
  .github/workflows/grow.yml and
  training/reports/retained-skills/work-order-cases.json, as at round 8.
  No trainer or generation metrics apply.

## Commands on T4

```sh
./build.sh NVCCFLAGS='-O3 -arch=sm_75 -std=c++17 -Xptxas=-v'
./bmma_bench --check-only
./bmma_bench --m 6144 --n 768 --k 768 --warmup 20 --iterations 100
./bmma_bench --m 6144 --n 3072 --k 768 --warmup 20 --iterations 100
./bmma_bench --m 4096 --n 4096 --k 4096 --clock-probe
./bmma_bench --m 4096 --n 4096 --k 16384 --clock-probe
```

Clock probe is a separate compile-time specialization of round 8.
CTA thread 0 records clock64 at entry and after a CTA barrier at exit,
then writes two uint64 values. A single event-delimited instrumented
launch is validated bit-for-bit against reference. C_span=max(end)-
min(start); implied MHz=C_span/(1000*event_ms).
The critical-path estimate uses C_span divided by
ceil(CTAs/SMs)*4*64*(K/128) dynamic warp BMMAs, assuming balanced CTA
assignment. Also reports longest CTA duration divided by 64*(K/128),
a per-warp normalization. Neither is a hardware instruction-latency
measurement. SM clock64 counters are not guaranteed globally synchronized,
and the extra barrier, stores, event overhead, DVFS and CTA distribution
can bias the estimates. Probe off: no clock instructions or stores.

No GPU throughput was measured here.
