# Round 2: binary GEMM and streaming BiVote wgrad

Standalone, single-threaded CPU experiment. No changes to trainer, model,
generation workflows, or defaults.

## Provenance

Round 1's December 1 source, benchmark harness and raw results were not found
in this repository (main, all remote branches, PRs, and accessible history
checked). With the owner's authorization, this is a **clean re-implementation**
from the supplied Round 1 specification (128-weight interleaved blocks,
vpmaddubsw and row-sum correction), the runtime dispatch and dense VNNI dot in
[ternary_dot.cpp](../ternary_dot.cpp), the context in
[docs/KERNELS.md](../../../docs/KERNELS.md), and BiVote.finish in
[PR #22](https://github.com/Arnav123-s/HiveMIND0.2/pull/22)
(branch codex/equal-bytes-runner). The supplied Round 1 figures are historical
context, not reproduced here. No PDEP, sign-split or BITCOS implementation is
revived.

## Reproduce

From the repository root (Linux, GCC, libm):

```sh
training/experiments/kernel_round2/run.sh
```

For the recorded run, we pinned to CPU 0 with
`taskset -c 0 training/experiments/kernel_round2/run.sh`. Choose an allowed
CPU on other machines. The script compiles with gcc -O3 -Wall -Wextra -std=c11,
no global ISA flags, then executes one process with no worker threads. The
AVX-512BW and VNNI paths have runtime checks; without the relevant features
the scalar path runs, so figures on those machines are not SIMD results.
Only the tested 128-aligned dimensions are supported by the binary layout.
The VNNI wgrad tiling requires N divisible by 4 and K divisible by 16;
M is padded to a multiple of 4.

The recorded sandbox was an Intel Xeon Platinum 8573C (KVM, AVX2,
AVX-512BW/VNNI available), GCC 14.2.0, Linux 6.18.64. One warmup per
candidate, then five monotonic-clock measurements; median is reported. Fixed
xorshift seed; all methods see identical operands at each shape. GOPS counts
2*M*N*K logical integer operations, even for consumers that also reduce/clip,
and ratios use the matching INT8 baseline from **this run**. Inputs and
weights are generated outside timing, as are output allocations. Weight
packing is excluded; runtime affine corrections and dgrad input scaling are
included. Wgrad activation packing is separately timed (five raw samples
and median in the comments), not included in GEMM rates. Adding stage medians
is an estimate, not a measured end-to-end median. No cache flush; these are
warm steady-state microbenchmarks, not hardware counters. Results are
indicative only and must be re-verified on the lab AMD EPYC Zen 5 machine.

## Algorithms and exactness contract

* W_eff[n,k] = alpha[n]*B[n,k] + beta[n]. B is 0/1; alpha is sampled from
  {1,2}, beta from {-1,0}; signed X is full INT8 and dY is [-64,63].
  These integer affine parameters let us validate the entire result exactly.
  Arbitrary floating parameters are **not** represented by this integer
  benchmark. Forward computes alpha*dot(X,B)+beta*sum(X).
* Packed layout: four output rows interleaved at each 128-column block,
  two 64-bit masks per row (bit j denotes weight j). Eight bytes per
  64 weights, no PDEP. AVX-512BW expands masks, masks signed activation bytes,
  then uses unsigned ones with vpmaddubsw followed by vpmaddwd and int32
  accumulation. Pair sums and folded pair sums cannot saturate.
  The alternative VNNI path uses the same layout, expands into 0/1
  bytes and reuses the expanded block across up to four tokens.
* dgrad transposes B into a second packed copy. Before multiplying, form
  dY_scaled = alpha*dY and c = sum(beta*dY) per token. Then
  dX = dY_scaled*B + c. Per-output-row alpha scaling is essential; simply
  transposing W without it would be incorrect. Our chosen dY range ensures
  the scaled input still fits INT8; general floating or wider alpha*dY
  requires a different representation or quantization and is unproven.
* INT8 forward/dgrad baselines materialize effective weights shifted by 1
  as unsigned bytes and use VNNI unsigned-by-signed dot, then subtract
  the activation sum. These are the simple row-dot VNNI baseline inspired
  by ternary_dot.cpp, **not** a vendor GEMM or the reported Round 1
  elementwise dgrad fallback. The tiled binary variant also benefits
  from blocking; this does not isolate the effect of bit packing alone.
* Wgrad has no binary multiplicand. The dense proxy transposes both
  INT8 operands along M, offsets X by 128, uses contiguous VNNI row
  dots and subtracts 128*sum(dY). The tuned path instead packs X into
  a 16-column by 4-token panel and broadcasts four dY bytes per row,
  computing 4x16 output tiles with four vector accumulators and correcting
  the unsigned offset with 128*sum(X). Both produce the entire exact int32 g.
* The materializing consumer casts g to FP32, then forms beta=sum(g),
  log-alpha=alpha*sum(g*B), sum(g^2) and gt=clip(-g/max(rowRMS,1e-8),-3,3).
  The fused path immediately reduces each 4x16 tile into int64 row
  statistics, retains only four complete int32 rows in local scratch
  (12,288 bytes for K=768), and emits normalized FP32 votes after all
  column tiles of the row are known. This avoids a global FP32 gradient
  and does not recompute the GEMM. It **does** materialize the full vote
  output (common to both paths); it does not claim elimination of the
  vote field. The actual stochastic counter/flip update, orthogonalized
  gradients (NS-3), quantization calibration and training quality are
  outside scope. No approximate accumulation was tried.
* All integer outputs are compared element-by-element against independent
  scalar int64 dot references, for all six shapes. Row sums, bit dot,
  squared sums and scaled alpha gradient are checked exactly against a
  materializing reference. Fused votes are compared elementwise to reference
  votes (computed with the same double RMS and float output); zero changed
  values implies zero sign/clip-threshold changes in this random test.
  This is not bitwise parity against PyTorch's FP32 reduction order.

## Memory accounting

The materialized FP32 gradient of N*K entries costs 4*N*K bytes to write,
then two 4*N*K logical reads (row-statistics and vote normalization), so
fusion avoids 12*N*K bytes of logical FP32 traffic: 7,077,888 bytes at
N=768 and 28,311,552 bytes at N=3072. This is not a measured DRAM bandwidth
saving; cache reuse and compiler optimizations may change physical traffic.
It also avoids a full int32 intermediate (4*N*K bytes of storage) at the
cost of the 12 KiB reusable scratch. Peak global gradient storage avoided
is 8*N*K minus scratch (4,706,304 / 18,862,080 bytes). Allocations in the
benchmark include validation buffers and both paths, so process RSS is
not a measurement of that storage saving.

## Results

Median ratios vs matching dense INT8 GEMM-only baseline (higher is better).
Raw seconds, GOPS, correctness and pack timings: [results.csv](results.csv).

| N | M | Fwd maddubs | Fwd VNNI | Dgrad maddubs | Dgrad VNNI | Wgrad tuned | Wgrad fused |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 768 | 1 | 0.47x | 1.08x | 0.39x | 1.00x | 11.55x | 0.59x |
| 768 | 512 | 0.51x | 1.84x | 0.31x | 1.44x | 1.77x | 0.59x |
| 768 | 4096 | 0.49x | 1.85x | 0.28x | 1.36x | 3.01x | 2.55x |
| 3072 | 1 | 0.70x | 1.63x | 0.58x | 1.90x | 13.09x | 0.58x |
| 3072 | 512 | 0.68x | 2.75x | 0.61x | 3.79x | 1.95x | 0.66x |
| 3072 | 4096 | 0.77x | 2.84x | 0.60x | 3.51x | 3.07x | 2.69x |

Wgrad consumer comparisons (same outputs; estimated packing-inclusive ratio uses summed stage medians):

| N | M | Fused vs proxy+consumer | Fused vs tuned+consumer | Tuned incl. pack vs proxy incl. pack | Fused incl. pack vs proxy+consumer incl. pack |
|---:|---:|---:|---:|---:|---:|
| 768 | 1 | 1.58x | 1.02x | 11.34x | 1.58x |
| 768 | 512 | 1.22x | 0.95x | 1.44x | 1.17x |
| 768 | 4096 | 2.72x | 0.99x | 2.40x | 2.25x |
| 3072 | 1 | 1.55x | 0.94x | 12.91x | 1.55x |
| 3072 | 512 | 1.31x | 0.97x | 1.83x | 1.32x |
| 3072 | 4096 | 2.78x | 0.97x | 2.14x | 2.03x |

All 48 integer kernel/shape checks returned max absolute error 0. All six
fused checks returned exact row statistics, zero vote error, and zero changed
votes. No approximations.

### Verdict

* **Packed VNNI won** vs the simple dense row-dot baseline at batch sizes
  512 and 4096 (forward 1.84–2.84x, dgrad 1.36–3.79x); at M=1,
  forward 1.08–1.63x and dgrad 1.00–1.90x. Single-token parity at N=768
  is not a meaningful speed win. The maddubs implementation lost at
  every shape (forward 0.47–0.77x, dgrad 0.28–0.61x) and is retained.
  It is not the original Round 1 kernel.
* **Tiled VNNI wgrad is the main compute win:** 1.77–3.07x at the
  two training batch sizes, 11.55–13.09x at M=1. The latter is a
  tiny-reduction special case (the proxy pads to four); not a general
  GEMM speedup. Activation repacking erodes the training-batch gains.
* **Fusion is a memory win, not a clear additional compute win.**
  Against the tuned kernel plus the same materializing consumer, fusion
  is 0.94–1.02x, essentially parity/slight regression. Against the old
  proxy plus consumer it is 1.22–2.78x. Against proxy GEMM alone it
  loses at M=1 and 512 because it does more work; at M=4096 it wins.
  The larger comparison includes the tiled GEMM improvement and cannot
  be attributed to fusion alone.
* Still unproven: Zen 5 throughput, comparison to best-in-class blocked
  dense forward/dgrad or library GEMM, arbitrary floating scales,
  realistic quantized activations/gradients and vote distributions,
  bitwise trainer parity, and end-to-end training speed/quality. There
  is no claim that the measured wgrad time share is reproduced or that
  the trainer can yet be wired to these kernels.

All code and results here are opt-in; no training run was started.

### Repository regression suite

`.venv/bin/python -m pytest -q tests` exited 2 during collection (four
errors). The checkout lacks tracked test inputs
`.github/workflows/grow.yml` and
`training/reports/retained-skills/work-order-cases.json` on the base commit.
See [verbatim output](pytest.log.txt). No existing Python or workflow was
changed. Generation/member/held-out metrics are not applicable to this
standalone C experiment. The C benchmark itself exited 0.
