# Round 3 — fused BiVote packed counter update

**Verdict: correctness PASS; performance FAIL.** No trainer or generation
wiring, algorithm changes, or merge. Base: round 2 commit
`ec1c52d06acd0ac2a4ac9b031a55aef07af40a28`.

## Implementation

Round 2's materializing path is `wg_tuned + consume`: int32 dW,
FP32 gradient, row statistics, FP32 votes. Round 2 did not implement the
counter update. Extend that exact baseline with a separate SIMD update;
compare it to the fused path using the very same SIMD update instructions,
rather than inflating the gain by comparing against a scalar updater.

* Reuse the round-2 VNNI 4×16 register accumulator tile and packed
  activation panels. Accumulate row beta, bit dot and squared sum in int64,
  from the pre-update packed bits. Apply the identical row RMS and clipping.
* **A literal immediate tile epilogue is impossible with exact row RMS**:
  the denominator depends on every column in that row. Instead of
  recomputing GEMM or changing normalization, retain four complete int32
  rows (12 KiB at K=768) of gradient scratch; when the RMS is known,
  consume the 16-lane tiles in the SIMD epilogue. No global dW or vote
  matrix is allocated by the fused path. It does not use a dense bit copy.
* Use the BiVote contract from PR #22 (`micro_lab.py::BiVote.finish`):
  gt = clip(-g / max(rowRMS, 1e-8), -3, 3);
  v = gamma * old_counter + eta_effective * gt;
  e = clamp(floor(v) + (uniform < v-floor(v)), -127, 127).
  The clamp is after stochastic rounding, **not** a plain integer add
  saturated to [-128,127]. Directional flips are (bit=0 && e>=tau)
  or (bit=1 && e<=-tau). XOR the 16-bit flip mask into the corresponding
  packed 64-bit word; reset only flipped elements to +32 or -32.
  SIMD uses exact division (double intermediate, round-2 contract),
  explicit FP32 multiplies/add (no FMA), signed clamping and byte stores.
  The scalar fallback uses the same semantics. Random draws are supplied
  explicitly in logical row-major order for reproducible equivalence.
* Preserve row alpha/beta gradient statistics, not just bits and counters.
  The experiment does not implement the layer governor, RNG, AdamW,
  orthogonalized votes, PWM, or freeze mode; effective eta is an input.
  This is exact for the existing round-2 integer/FP32 proxy, not a claim
  of bit-for-bit parity with PyTorch reduction/RNG ordering or arbitrary
  floating-point gradients.

Logical peak global gradient/vote storage eliminated is 12*N*K bytes
less 12 KiB scratch: 7,065,600 / 28,299,264 bytes respectively.
This is an allocation accounting, not measured DRAM traffic or RSS.
The external random draw buffer is common to both paths.

## Correctness evidence

The C harness compares the fused packed weight words and every signed
counter byte, row statistics and scaled alpha gradient against
the materialized round-2 path with an independent scalar counter reference.
The materialized SIMD update is also compared to the scalar outcome.
Timed paired steps are checked again. All 42 cases across six
(M,N,K) shapes passed, including full-range randomized counters and bits,
varying eta (0, 1.5, 12, 36), tau (1, 64, 127), zero gradient rows,
and randomized draws. Sixteen literal expected edge outcomes additionally
exercise inclusive thresholds, saturation, direction, reset and stochastic
rounding equality. No mismatches; benchmark exit 0.
Raw per-case counts and samples: [round3_results.csv](round3_results.csv).

## Benchmark

AMD EPYC 9V74 (KVM), GCC 14.2.0, AVX-512BW/VNNI; single thread pinned
to CPU 0. Run from repo root:

```sh
taskset -c 0 training/experiments/kernel_round2/run_update.sh
```

Five paired samples per shape, alternating execution order, median;
source and initial state identical within each pair. The correctness
warmup and zero-input edge case are excluded from timing. M denotes tokens.
Weights are displayed as N×K (the requested 768×3072 layer has K=768,
N=3072). Update is the **entire** wgrad stage including activation
repacking, GEMM, row stats, vote and counter/bit update in both paths.
Step is directly timed forward + dgrad + update; shares are ratios of
stage and step medians, not medians of shares. Both paths use the same
round-2 packed VNNI forward/dgrad and affine corrections.
Input generation, allocation, initial packing of weights including
transpose, state restore, random draw generation, transpose refresh after
update, loss/backprop outside this layer, and shared optimizer are excluded.
Thus step is the layer math microbenchmark, not full training wall time.
No cache flush; all timing samples are in the CSV.

| Weight N×K | M | Update old ms | Update fused ms | Speedup | Old share | Fused share | Step old ms | Step fused ms | Step speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 768×768 | 1 | 3.662 | 0.960 | 3.81× | 99.4% | 97.6% | 3.685 | 0.984 | 3.74× |
| 768×768 | 512 | 5.850 | 3.225 | 1.81× | 48.4% | 34.8% | 12.083 | 9.260 | 1.30× |
| 768×768 | 4096 | 24.063 | 20.765 | 1.16× | 33.0% | 28.1% | 72.857 | 73.884 | 0.99× |
| 3072×768 | 1 | 17.924 | 4.385 | 4.09× | 99.6% | 98.3% | 18.000 | 4.461 | 4.03× |
| 3072×768 | 512 | 24.948 | 12.496 | 2.00× | 51.4% | 34.1% | 48.522 | 36.667 | 1.32× |
| 3072×768 | 4096 | 95.957 | 83.226 | 1.15× | 34.9% | 31.4% | 275.081 | 264.729 | 1.04× |

## Preregistered bars

| Bar | Result |
|---|---|
| Updated weights and counters bit-exact | PASS — all 42 cases, both shapes, plus 16 explicit edge outcomes |
| Update >=8× faster | FAIL — 1.15–4.09× overall; 1.81–2.00× at M=512 |
| Update <10% of total step | FAIL — 28.1–98.3% overall; 34.1–34.8% at M=512 |

At training-sized M, actual gradient computation and packing remain
substantial; eliminating memory passes cannot eliminate those costs.
The 4096-token 768×768 end-to-end reading is a slight regression.
Do not declare an 8× gain by timing the removed pass alone or using the
scalar reference as the performance baseline. The reported original
53–62% update share is historical, not reproduced exactly here.

## Regression suite

Full `.venv/bin/python -m pytest -q tests` exited 2 during collection,
same four missing-input errors as round 2: `.github/workflows/grow.yml`
and `training/reports/retained-skills/work-order-cases.json`.
[Verbatim output](round3_pytest.log.txt). No trainer changes;
member wins, deliveries, held-out scores and generation regressions
are not applicable to this isolated experiment. Draft only.
