# Fractal discovery — exact switch machines

**Part 1: PASS.** **Part 2: PASS. Part 3: PASS.**

Reproduce from repository root with `python -m training.fractal.experiment`. This standalone experiment uses only the Python standard library and does not change the generation path. Full per-trial records and unrounded measured runtimes are in [fractal_discovery.json](fractal_discovery.json). The command exits nonzero if any fixed acceptance line misses.

Measured with Python 3.12.14 on Linux-6.18.64-x86_64-with-glibc2.41. CPU: AMD EPYC 9V74 80-Core Processor. Total experiment wall time: 9.512673 s.

## Part 1 — exact parity-grid commitment learner

The learner maintains a parity-potential union-find over row and column variables. A read-only root walk ensures contradictory corrections do not mutate the forest. The exhaustive verifier traverses canonical logical states and checks every transition against an independent bitset of all feasible parity grids, including the raw forest on rejection and exact lossless logical encode/decode.

| L | States | Transitions | Errors | Round trips | Wall time (s) |
|---:|---:|---:|---:|---:|---:|
| 2 | 41 | 328 | 0 | 41 | 0.001052 |
| 3 | 1,035 | 18,630 | 0 | 1,035 | 0.062948 |
| 4 | 42,785 | 1,369,120 | 0 | 42,785 | 5.380349 |

The compatible-family recurrence uses exact integers; the minimum fixed-width code length is `(F−1).bit_length()`. The canonical union-find tuple itself is not claimed to be a minimum-bit physical encoding.

| L | F(L,L) | Minimum bits | Required bits | Enumeration agreement |
|---:|---:|---:|---:|:---:|
| 2 | 41 | 6 | 6 | PASS |
| 3 | 1035 | 11 | 11 | PASS |
| 4 | 42785 | 16 | 16 | PASS |
| 5 | 2531523 | 22 | 22 | — |
| 8 | 2582064505985 | 42 | 42 | — |
| 16 | 39990616863015840464200818102785 | 105 | 105 | — |

| Odd block b | Mode | Seed | States tested | Errors |
|---:|---|---:|---:|---:|
| 3 | exhaustive | — | 8 | 0 |
| 9 | exhaustive | — | 512 | 0 |
| 25 | random_without_replacement | 20261209 | 200,000 | 0 |

## Part 2 — discovery experiment

Grid: 16×16; 400 distinct canonical stencils (Rule-90 ID 21); surplus threshold 19. Seeds: structured `20261210`, noise `20261211`. Each suite contains 100 trials; elapsed 3.113072 s.

All three machines receive the same 256 corrections per trial. A is the hard-coded parity learner; B stores each correction without inference; C retains raw commitments and an alive mask until the minimum-dimension surviving stencil reaches surplus 19, then retains only its locked-family GF(2) equations. No target-specific lock rule is used.

| Measured metric | Structured | Noise |
|---|---:|---:|
| Trials | 100 | 100 |
| C rejections per trial (min–max) | 0 | 0 |
| C locks | 100/100 | 0/100 |
| C lock step (min–max; locked only) | 53–63 | — |
| C rank at lock | 34–44 | — |
| C forced unseen predictions at lock (min–max) | 94–191 | — |
| C at-lock prediction accuracy | 16661/16661 (100.0%) | — (0 predictions) |
| C distinct unseen predictions from lock onward (min–max) | 191 | 0 |
| C post-lock prediction accuracy | 19100/19100 (100.0%) | — (0 predictions) |
| C peak post-lock persistent bits (min–max) | 231 | — |

### Fixed pass lines

1. **PASS** — 100/100 structured trials rejected zero corrections.
2. **PASS** — 100/100 met ≥191 distinct unseen predictions, 100% accuracy, and lock by step 65.
3. **PASS** — 100/100 structured trials stayed within 231 bits post-lock.
4. **PASS** — 0 of 100 noise trials false-locked.

Structured lock-step histogram (step: count): {53: 2, 54: 2, 55: 6, 56: 5, 57: 12, 58: 16, 59: 15, 60: 18, 61: 17, 62: 4, 63: 3}.
Locked stencil ID histogram: {21: 100}.

For comparison, if the prediction requirement is interpreted as an instantaneous snapshot at lock rather than distinct predictions made from lock onward, 1/100 trials satisfy that stricter version. In the primary metric a prediction made at any point after lock is counted only once, before its correction. For correct Rule-90 locks at surplus 19 and final rank 46, the count is `(256 - lock_step) - (46 - lock_rank) = 191`: the remaining independent corrections are excluded.

### Baseline contrasts (not pass/fail)

- A structured acceptance: 14361/25600 (56.09765625%); 11,239 rejections, per-trial accepted range 127–163.
- B accepted 25,600/25,600 structured and 25,600/25,600 noise corrections. Fixed-count state charge `ceil(log2 C(256,k)) + k` peaks at 402 bits (steps 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177) and ends at 256 bits when every cell is revealed.

| B committed cells | 0 | 31 | 46 | 65 | 128 | 171 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B state bits | 0 | 164 | 216 | 271 | 380 | 402 | 256 |

All 257 B growth points and all 200 individual trial records are stored in the JSON.

## Part 3 — direct GF(2) rank spot-checks

| Stencil bounding shape | Measured constraint rank | Family dimension | Formula | Required | Result |
|---|---:|---:|---:|---:|---|
| 2×2 | 225 | 31 | 31 | 31 | PASS |
| 2×3 | 210 | 46 | 46 | 46 | PASS |
| 3×3 | 196 | 60 | 60 | 60 | PASS |

The constraint-rank calculation also covered all supports with each exact bounding shape: 7 supports for 2×2 (rank range 225–225), 32 supports for 2×3 (rank range 210–210), 322 supports for 3×3 (rank range 196–196).

| Other check | Measured | Required | Result |
|---|---:|---:|---|
| RM(2,8) rank | 37 | 37 | PASS |
| RM(3,8) rank | 93 | 93 | PASS |
| 4-fold 2×2 tensor rank | 81 | 81 | PASS |
| log₂ C(256,46) | 169.97722310254113 | 170.0 ± 0.5 | PASS |

## Test verification

These are separate regression-test runs; complete verbatim logs are in the JSON.
`python -m unittest discover -s tests -p 'test_fractal*.py' -v` — exit 0

```text
----------------------------------------------------------------------
Ran 28 tests in 11.555s

OK
```

`.venv/bin/python -m pytest -q tests/test_fractal*.py` — exit 0

```text
............................                                     [100%]
28 passed, 8 subtests passed in 11.43s
```

`.venv/bin/python -m pytest -q tests` — exit 2

```text
=========================== short test summary info ============================
ERROR tests/test_gate_split.py - FileNotFoundError: [Errno 2] No such file or...
ERROR tests/test_hours.py - FileNotFoundError: [Errno 2] No such file or dire...
ERROR tests/test_slice_deadline.py - FileNotFoundError: [Errno 2] No such fil...
ERROR tests/test_talk_saved.py - FileNotFoundError: [Errno 2] No such file or...
!!!!!!!!!!!!!!!!!!! Interrupted: 4 errors during collection !!!!!!!!!!!!!!!!!!!!
4 errors in 7.73s
```

Full-repository collection is blocked by two files absent from the original base commit `edc550fae8cac1378d33feea304f834c0c7c24b9`: `.github/workflows/grow.yml` and `training/reports/retained-skills/work-order-cases.json`. Three existing test modules require the former and one requires the latter. Neither path was changed or fabricated. All 28 new tests, including the complete experiment, passed in both runners.


## Disclaimer

- **Assumptions:** Logical learner state identifies a family of compatible grids, not a history of duplicate/redundant corrections. Rule-90 uses the open-boundary stencil, with 46 free cells (the first row and the two boundary cells in each subsequent row). A literal topmost-leftmost anchor can have negative column offsets; the 9-bit ID uses the equivalent translated bounding-box representative. No rotations or reflections are identified. Equal family dimensions are ordered by ascending ID. Trial streams are uniform random permutations, and the target family is sampled using uniform free bits. Predictions count distinct cells first forced before their own value was streamed; the at-lock snapshot is also reported. State charges are the requested ideal enumerative bit counts for fixed commitment count/rank; they exclude Python object overhead, shared library, and C's transient discovery stage.
- **Alternatives rejected:** Two entirely free initial rows, periodic/zero boundaries, and dropping stencil boundary constraints would change the Rule-90 family dimension. Direct integer GF(2) elimination avoids floating-point rank ambiguity, and selecting Rule-90 in advance or choosing seeds after looking at results would invalidate the discovery measurement.
- **What could be wrong:** Finite seeded trials are not a proof of universal discovery or zero false-lock probability. An implementation or measurement bug could remain beyond the audited cases; the state-bit charge is not measured RSS or an implemented optimal compressed serializer. These experiments do not establish learning performance or benefits for the larger HiveMIND organism.
- **Evidence that would change the approach:** Independent audit failures, different boundary conventions, additional predeclared seeds or adversarial targets exposing false locks or wrong forecasts, and comparisons against other exact family libraries would warrant a new experiment. This run's pass lines and seeds are not changed in response to any result.
