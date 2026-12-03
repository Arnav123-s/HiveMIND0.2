# Standalone CPU binary GEMM

This is a compute-floor experiment only, not trainer integration. It computes
integer C = A B for {0,1} inputs using AND + VPOPCNTQ, not XNOR (±1).
B is supplied transposed for packing convenience.

## Branch choice

Based on main. The existing `codex/kernel-round2` (ec1c52d) contains
`training/experiments/kernel_round2/` scaffolding for int8 activations,
binary weights, VNNI/BW kernels and wgrad, with aligned-only shapes and scalar
fallback. That is not the standalone {0,1} × {0,1} VPOPCNTQ experiment;
branching from it would also carry unrelated training-directory files into
the PR. No trainer files are changed here.

## Reproduce

Linux x86-64, GCC or Clang with AVX-512 intrinsic support, make and Python 3:

```sh
make -C bench/cpu
bench/cpu/cpu_bench --check
bench/cpu/cpu_bench --bench
# Or build and run both, printing CPU model and flags:
python3 bench/cpu/run_colab_cpu.py
```

On a Colab **CPU** runtime, from a fresh notebook:

```python
!git clone -b codex/kernel-bench-cpu https://github.com/Arnav123-s/HiveMIND0.2.git
%cd HiveMIND0.2
!python3 bench/cpu/run_colab_cpu.py
```

The script reports the model and AVX-512 flags, builds from scratch, checks
each shape against a byte-input integer reference (zeros, ones, random),
then prints median and best milliseconds, T-bMAC/s, TOPS and checksum.
A missing AVX-512F or AVX-512 VPOPCNTDQ feature, or inability to pin to one
logical CPU, is an error; no scalar benchmark fallback is provided.

## Kernel and timing

A 4×5 output tile uses 20 independent ZMM accumulators, each holding eight
64-bit lane sums. A 512-bit K block is ANDed then population-counted using
VPOPCNTQ. Packed A and B are tile-major, then K-block-major; each B panel
streams five contiguous 64-byte vectors per K block. Partial tiles and K
tails are zero-padded, and only valid outputs are stored.

The benchmark pins one process to its first allowed logical CPU, performs
5 warmups and 30 timed full GEMMs at M=N=K=1024. Inputs are prepacked outside
timing (A and B together are about 256 KiB), and warm runs reuse the same
buffers; output reduction and all 4 MiB of output stores are included.
Actual cache residency depends on hardware. No allocation, packing or
reference calculation is timed. There are no worker threads.

T-bMAC/s = M×N×K / (seconds × 10^12); TOPS = 2 × T-bMAC/s.
Pass gate: **median ≥ 1.1 T-bMAC/s (2.2 TOPS) on one confirmed Zen 4-class
core**. Best is diagnostic only. Other CPUs provide useful measurements
but cannot establish the Zen 4 gate. Colab CPU hardware is variable;
the script does not assume the assigned CPU is Zen 4.
