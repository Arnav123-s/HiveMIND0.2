# Fractal round 4 — exact price of deviations

Base: `3dcd81ec3db5b8e15bfab3e4c1448482d86070a0` (`codex/fractal-round3`); branch `codex/fractal-round4`. Isolated measurement; no changes to the generation/training path.

**(a) PASS — rule-only cost. (b) PASS — exact addressed cost. (c) PASS — exact reconstruction.**

Reproduce from the repository root (two fresh measurement runs are automatic):

```sh
python -m training.fractal.round4 --record-tests
```

Machine-readable per-trial results, crossover probes, both measurement runs and test logs: [fractal_round4.json](fractal_round4.json).

Environment: Python 3.13.5 (main, Aug 10 2026, 12:06:59) [GCC 14.2.0]; Linux-6.18.64-x86_64-with-glibc2.41.

## Setup and accounting

For each L, draw 20 independent seeded trajectories (one base grid and one uniformly shuffled permutation of all N cells per seed). The existing gauge-fixed generator sampler `round2_sieve.parity_grid` fixes r₀=0 and draws the remaining 2L−1 bits uniformly. The existing exact adjacent-square parity sieve `round2_pyramid.parity_generators` recovers those generators for serialization. Each k uses the first k cells of that permutation: distinct, uniformly distributed k-subsets. Sharing a trajectory across k keeps base rules and exception positions paired for the cost curve; the 20 seeds at a given (L,k) are independent draws.

Seed formula: `202612090400 + L*10000 + trial_index` with trial index 0…19. Primary k values are 0, 1, 2, 4, 8, 16, 32, 64, 128, dropping values above N/4. Only the crossover search uses additional integer k (still at or below N/4).

- **Rule:** an actual bitstring containing the standing one-bit parity-mode tag, L−1 row-generator bits and L column-generator bits, using the same 31-generator witness convention as the existing flat learner. This measures the requested generator-only representation, not the round-2 count pyramid's extra aggregate count fields.
- **Addressed:** zero-based row-major index in ceil(log₂ N) bits followed by one replacement value bit. Indices are unique. A stored replacement bit is charged even though these experimental deviations are flips.
- **Streamed:** sort indices into row-major order; previous index initially −1. For a positive gap g, Elias gamma code is floor(log₂ g) zeroes followed by g in binary. Append one replacement value bit after each codeword. A gap+value therefore occupies 2⌊log₂ g⌋+2 bits; the payload length is measured from the encoded bitstring, not estimated by this formula. The decoder parses codewords through the exact payload boundary; no count or sentinel is charged.
- **Raw:** N literal grid bits plus the same one-bit mode tag. As in round 3, compare logical payload bits, with grid size, storage slot length and the experiment arm known externally. No Python heap, byte padding or implicit copy of the original grid is charged or used by the decoder.

## Fixed pass lines

| L | N | Rule only (each trial, both encodings) | Addressed bits/exception (every trial) | Raw bits |
|---:|---:|---:|---:|---:|
| 16 | 256 | 32 | 9 | 257 |
| 32 | 1024 | 64 | 11 | 1025 |
| 64 | 4096 | 128 | 13 | 4097 |

- (a) **PASS** — check for exactly 32 / 64 / 128 bits at k=0 in every trial of both arms, with empty exception bitstrings.
- (b) **PASS** — check the actual addressed payload against exactly k×9 / k×11 / k×13 bits respectively, and the charged total against rule + that payload, checked per trial (including crossover probes).
- (c) **PASS** — compare the reconstruction of all N cells from the stored rule and exception payloads: **1,780/1,780** paired trials, **3,560/3,560** individual decodes. Each is compared bit-for-bit with an independently flipped source grid.

Requested curve: 520 paired trials. Supplementary crossover search: 1260 paired trials. The separate one-shot recursion probe is below.

## Measured price curve

Streamed bits per exception = sum of actual encoded exception lengths divided by (trials × k). No per-exception ratio is defined at k=0. Rule cost is included only in the total columns. The JSON retains integer numerators, individual lengths and reconstruction results; displayed means are rounded.

### L=16 (N=256)

Rule: 32 bits; raw: 257 bits.

| k | Trials | Addressed bits/exc. | Addressed total | Streamed bits/exc. (mean) | Streamed total (mean) | Streamed total (min–max) | Exact pairs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 20 | — | 32 | — | 32 | 32–32 | 20/20 |
| 1 | 20 | 9 | 41 | 14.200 | 46.200 | 42–48 | 20/20 |
| 2 | 20 | 9 | 50 | 13.200 | 58.400 | 54–62 | 20/20 |
| 4 | 20 | 9 | 68 | 11.375 | 77.500 | 68–84 | 20/20 |
| 8 | 20 | 9 | 104 | 9.713 | 109.700 | 96–114 | 20/20 |
| 16 | 20 | 9 | 176 | 7.694 | 155.100 | 144–164 | 20/20 |
| 32 | 20 | 9 | 320 | 6.153 | 228.900 | 210–240 | 20/20 |
| 64 | 20 | 9 | 608 | 4.620 | 327.700 | 316–340 | 20/20 |

### L=32 (N=1,024)

Rule: 64 bits; raw: 1,025 bits.

| k | Trials | Addressed bits/exc. | Addressed total | Streamed bits/exc. (mean) | Streamed total (mean) | Streamed total (min–max) | Exact pairs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 20 | — | 64 | — | 64 | 64–64 | 20/20 |
| 1 | 20 | 11 | 75 | 18.800 | 82.800 | 76–84 | 20/20 |
| 2 | 20 | 11 | 86 | 17.150 | 98.300 | 92–102 | 20/20 |
| 4 | 20 | 11 | 108 | 15.150 | 124.600 | 112–132 | 20/20 |
| 8 | 20 | 11 | 152 | 13.250 | 170 | 156–182 | 20/20 |
| 16 | 20 | 11 | 240 | 11.375 | 246 | 226–260 | 20/20 |
| 32 | 20 | 11 | 416 | 9.572 | 370.300 | 356–394 | 20/20 |
| 64 | 20 | 11 | 768 | 7.859 | 567 | 546–584 | 20/20 |
| 128 | 20 | 11 | 1472 | 6.225 | 860.800 | 830–888 | 20/20 |

### L=64 (N=4,096)

Rule: 128 bits; raw: 4,097 bits.

| k | Trials | Addressed bits/exc. | Addressed total | Streamed bits/exc. (mean) | Streamed total (mean) | Streamed total (min–max) | Exact pairs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 20 | — | 128 | — | 128 | 128–128 | 20/20 |
| 1 | 20 | 13 | 141 | 22.600 | 150.600 | 142–152 | 20/20 |
| 2 | 20 | 13 | 154 | 20.700 | 169.400 | 156–174 | 20/20 |
| 4 | 20 | 13 | 180 | 18.850 | 203.400 | 186–212 | 20/20 |
| 8 | 20 | 13 | 232 | 17.200 | 265.600 | 256–274 | 20/20 |
| 16 | 20 | 13 | 336 | 15.219 | 371.500 | 350–382 | 20/20 |
| 32 | 20 | 13 | 544 | 13.450 | 558.400 | 524–576 | 20/20 |
| 64 | 20 | 13 | 960 | 11.550 | 867.200 | 840–898 | 20/20 |
| 128 | 20 | 13 | 1792 | 9.643 | 1362.300 | 1316–1412 | 20/20 |

## Crossover: smallest k where rule + exceptions ≥ raw

Addressed cost is deterministic and the exact threshold is ceil((N+1−2L)/(ceil(log₂ N)+1)). For streamed lengths, the primary threshold is the **smallest integer k at which the mean total across the 20 seeded trajectories reaches N+1**. Since positions affect the stream cost, also report the earliest and latest individual seeded crossings. Both encodings use the same sampled subsets. No interpolation between primary k points and no extrapolation above N/4: additional integer k are probed with actual encodings and verified reconstructions.

Binary search is exact on these trajectories because adding a new index either appends a positive codeword or splits an existing gap g=a+b. The new gamma+value cost cannot decrease: ⌊log₂(a+b)⌋ ≤ max(⌊log₂ a⌋,⌊log₂ b⌋)+1 ≤ ⌊log₂ a⌋+⌊log₂ b⌋+1. Therefore each trajectory, its mean, maximum and minimum are nondecreasing. The measured k−1 and k values bracket the raw line; a threshold not reached within N/4 is reported as such, not silently substituted with the largest primary k.

| L | Raw | Addressed k* | Addressed total at k*−1 → k* | Streamed mean k* | Streamed mean total at k*−1 → k* | Earliest–latest seeded stream k* |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 257 | 25 | 248 → 257 | 40 | 253.700 → 257.100 | 36–44 |
| 32 | 1025 | 88 | 1021 → 1032 | 176 | 1024.900 → 1027.700 | 170–183 |
| 64 | 4097 | 306 | 4093 → 4106 | 749 | 4096.900 → 4100.400 | 733–767 |

The variable-length stream can delay the raw-storage crossover by charging less for shorter gaps. Its sparse-tail cost need not be lower than addressing: large single gaps can require more bits than an absolute address.

## Recursion probe: one known aligned 16×16 block at L=32

Seed 2026121404; zero-based block origin (16, 0). A separately generated 16×16 parity pattern produced **128 flips**, with zero indicator bits outside the block. The second-level sieve tests the **exception indicator grid** not the contaminated target, once for each of four aligned blocks.

| Block origin | Indicator ones | Exact parity certification |
|---|---:|---|
| (0, 0) | 0 | yes |
| (0, 16) | 0 | yes |
| (16, 0) | 128 | yes |
| (16, 16) | 0 | yes |

Structured block certified: **yes**. Whole 32×32 indicator also parity: **no**. An all-zero block is itself parity; the three empty blocks are fixed background, not stored as separate records.

| Exception representation | Exception bits | Base + exceptions | Saving vs this flat list |
|---|---:|---:|---:|
| Structured block rule (31 generators + tag) | 32 | 96 | — |
| Global addressed flat list (11 bits/exception) | 1408 | 1472 | **1376** |
| Block-local addressed list (9 bits/exception) | 1152 | 1216 | **1120** |
| Global streamed flat list (actual gamma+value) | 486 | 550 | **454** |

The common L=32 base rule costs 64 bits. Decode the block rule into an indicator, embed at the fixed origin and XOR with a decoded base rule. Reconstruction of the indicator and full target: **exact**. Global addressed and streamed target reconstructions: **exact**. The known block origin costs 0 bits here; choosing one of four unknown origins would cost 2 more bits under a fixed-width locator. This one probe is exploratory, not a fourth pass line.

## Reproduction and test verification

Second independent measurement run: **PASS** for deep equality of every measurement field, including individual trial lengths, crossover probes, pass indicators and all recursive results. The measurement function contains no runtime fields.

- First non-runtime SHA-256: `76644917ced10ee2ad22473d929695a5054b7fc2cf4b33e4c025ef980ad05492`
- Second non-runtime SHA-256: `76644917ced10ee2ad22473d929695a5054b7fc2cf4b33e4c025ef980ad05492`
- Measurement runtimes (excluded from equality): 1.319s and 1.286s.

- `.venv/bin/python -m unittest discover -s tests -p test_fractal*.py -v` — exit **0**

  ```text
  Ran 76 tests in 15.604s
  OK
  ```

- `.venv/bin/python -m pytest -q tests/test_fractal_contract.py tests/test_fractal_counting.py tests/test_fractal_discovery.py tests/test_fractal_exhaustive.py tests/test_fractal_parity.py tests/test_fractal_round2_depth.py tests/test_fractal_round2_learner.py tests/test_fractal_round2_pyramid.py tests/test_fractal_round2_sieve.py tests/test_fractal_round3_learner.py tests/test_fractal_round3_oracle.py tests/test_fractal_round3_partition.py tests/test_fractal_round3_replay.py tests/test_fractal_round4.py tests/test_fractal_spotchecks.py tests/test_fractal_stencils.py` — exit **0**

  ```text
  76 passed, 123 subtests passed in 15.32s
  ```

- `.venv/bin/python -m pytest -q tests` — exit **2**

  ```text
  E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/HiveMIND0.2/.github/workflows/grow.yml'
  E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/HiveMIND0.2/.github/workflows/grow.yml'
  E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/HiveMIND0.2/.github/workflows/grow.yml'
  E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/HiveMIND0.2/training/reports/retained-skills/work-order-cases.json'
  ERROR tests/test_gate_split.py - FileNotFoundError: [Errno 2] No such file or...
  ERROR tests/test_hours.py - FileNotFoundError: [Errno 2] No such file or dire...
  ERROR tests/test_slice_deadline.py - FileNotFoundError: [Errno 2] No such fil...
  ERROR tests/test_talk_saved.py - FileNotFoundError: [Errno 2] No such file or...
  !!!!!!!!!!!!!!!!!!! Interrupted: 4 errors during collection !!!!!!!!!!!!!!!!!!!!
  ```

Verbatim subprocess stdout/stderr and exit codes are retained in the JSON. The round-3 report documents pre-existing full-suite collection blockers: missing `.github/workflows/grow.yml` and `training/reports/retained-skills/work-order-cases.json`. This experiment does not restore unrelated files.

## Disclaimer

- **Assumptions:** Know the original rule, dimensions, exception encoding arm and the exact logical record/payload boundaries from the surrounding store; no additional framing bits beyond the standing tag. The canonical r₀=0 gauge is free. Every flat exception pays one literal replacement value bit as requested, even though a flip could be inferred. The block location and its zero background are fixed for the recursion probe. These are logical persistent bits, not serialized byte lengths, Python object allocations, scratch state, circuit area or timing.
- **Rejected alternatives:** Inferring or relearning the clean rule from corrupted data would change the measurement into a denoising problem. Omitting the value bit because flips are known violates the fixed addressed price line. Absolute positions in the streamed arm would not be gap coding. Elias gamma permits exact variable-length gaps without a trained codebook or distribution parameter. Run-length, Golomb/Rice, enumerative codes or jointly optimized rule/exception representations may be better, but would answer a different codec question. Interpolating k* between listed k or disregarding the N/4 cap would not establish the measured smallest crossing.
- **What could be wrong:** The measured streamed threshold is conditional on the code, finite 20-seed sample and nested trajectories; the expectation over all uniform k-subsets need not cross at exactly the same k. A stream that must describe its own lengths, mode/codec and block tree may cost more. Actual hardware may incur access and storage overhead not captured here. Structured masks need not be parity on this fixed tiling; all-zero certificates are not evidence of compression for arbitrary mixed blocks. The recursion experiment is only one known-rule example.
- **What evidence would change it:** Any payload-length or bit-for-bit counterexample, failed fresh-run reproducibility, or independent measurement disagreeing on the same seeds and accounting would invalidate the corresponding claims. More seeds (including out-of-sample structured deviations), enumerated or analytically calculated uniform-subset distributions, and alternative codecs with fully charged self-describing formats would refine the crossover and determine generalizability. A switch-level implementation with measured gate, framing and scratch costs would answer the separate physical-storage question.
