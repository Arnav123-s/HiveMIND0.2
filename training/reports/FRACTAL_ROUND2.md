# Fractal round 2 — exact switch machines

**A: PASS.** **B: budget-cliff criterion triggered; B2 mechanism not confirmed.** **C: correctness PASS; 131-bit claim MISS.**

Branch: `codex/fractal-round2` from round-1 commit `2419393626e134cd8ed9f18cfcb9fc6fe872b25f`. No generation-path changes. Pure Python standard library.

Reproduce from repository root:

```sh
python -m training.fractal.round2 --record-tests
```

Remove `--record-tests` for measurements only; add `--strict` for a nonzero exit when an A line or C check/claim misses. All experiments run regardless of earlier misses. Full results and test logs: [fractal_round2.json](fractal_round2.json).

Python: 3.12.14 (main, Aug 25 2026, 14:00:49) [Clang 22.1.3 ]; platform: Linux-6.18.64-x86_64-with-glibc2.41. Measurement wall time: 7.454170971999986 s.

## Part A — sieve-routed factored pyramid

Grid 16×16, 32 patterns, seed 20261212, budget **2560 bits**. The seeded shuffle interleaves 16 uniform parity-family samples (31 uniform free bits) and 16 clumped samples. Each clumped grid is a union of 1–3 rectangles, individually uniform over all nonempty axis-aligned rectangles. Every adjacent 2×2 even-parity constraint is tested; those constraints imply all rectangular XOR checks. The parity witness fixes the gauge r₀=0.

Payload counts are fixed-width packed integers. The requested 2D costs are the root count and three child counts per internal node, plus one reserved bit (the bare count fields would cost one bit less). In a factored pyramid, fields on the row tree containing r₀ require one fewer bit each. Flat stores one count per block at its finest retained resolution; for side s the cost is (16/s)² × bit_length(s²).

| Payload (bits), excluding mode tag | s=1 | s=2 | s=4 | s=8 | s=16 |
|---|---:|---:|---:|---:|---:|
| Factored parity | 57 | 42 | 27 | 16 | 9 |
| 2D pyramid | 427 | 235 | 91 | 31 | 10 |
| Flat counts | 256 | 192 | 80 | 28 | 9 |

Each pattern in each machine is charged a further one-bit mode tag. Records are indexed by arrival and framed by allocated bit length; the level is inferred from that length. The shared routed/pure forgetting rule minimizes the exact loss in whole-scale score divided by bits freed (rational comparison), ties by oldest arrival, including the pending arrival. Room is made before admitting it. The mixed-level flat oracle maximizes the total whole-scale score exactly by dynamic programming, breaking equal scores by minimum bits and then lexicographically by arrival-order levels.

An exact scale has **every** aligned block count uniquely determined. At finer-than-retained scales, even a coarsened state can force counts when the retained sums imply a unique result: subcounts are bounded by remaining capacity, and the factored rectangle expression is bounded at the four row/column count extrema. Such guaranteed counts are included; guesses and merely lucky matches are not. All returned exact counts are compared with direct source-grid sums.

| Machine | Overall exact scales / 160 | Overall (%) | Clumped exact scales / 80 | Clumped (%) | Final bits | Peak bits |
|---|---:|---:|---:|---:|---:|---:|
| Sieve-routed | 129/160 | 80.625 | 49/80 | 61.25 | 2544 | 2544 |
| Optimal Flat | 95/160 | 59.375 | 47/80 | 58.75 | 2540 | 2540 |
| Pure 2D Pyramid | 89/160 | 55.625 | 44/80 | 55.0 | 2524 | 2560 |

### Final bit allocation

Counts below are the number of stored patterns at each finest retained block size (not the number of exact scales). Bits include tags.

| Machine | Stream family | Stored mode(s) | s=1 | s=2 | s=4 | s=8 | s=16 | Bits |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Sieve-routed | parity | factored | 16 | 0 | 0 | 0 | 0 | 928 |
| Sieve-routed | clumped | 2d | 0 | 1 | 15 | 0 | 0 | 1616 |
| Optimal Flat | parity | flat | 0 | 0 | 16 | 0 | 0 | 1296 |
| Optimal Flat | clumped | flat | 0 | 0 | 15 | 1 | 0 | 1244 |
| Pure 2D Pyramid | parity | 2d | 0 | 0 | 13 | 3 | 0 | 1292 |
| Pure 2D Pyramid | clumped | 2d | 0 | 0 | 12 | 4 | 0 | 1232 |

### Certification and query reads

Fresh negative seed: 20261213; 5000 clumped and 5000 uniformly random true negatives. An independent anchor identity selects true non-parity samples; genuine parity candidates excluded before the sieve: {'clumped': 54, 'uniform': 0}. False accepts: **0/10000**. Stream certifications: 16 parity and 0 clumped samples. Bit-exact round trips: **16/16 (100.0%)**.

Each independent cold query is charged the widths of stored count fields actually accessed, plus the mode tag. Directly stored children need not read their parent; an omitted child requires its parent and stored siblings. Derived arithmetic is free. No shared cache across queries. The main average includes all individually exact aligned queries, including exact blocks at otherwise non-exact scales; the complete-scale-only subtotal is also measured.

| Block side | Individually exact queries | Bits read | Queries in complete exact scales | Their bits read |
|---:|---:|---:|---:|---:|
| 1 | 6704 | 63876 | 4096 | 30976 |
| 2 | 1704 | 19055 | 1088 | 11147 |
| 4 | 512 | 6128 | 512 | 6128 |
| 8 | 128 | 1680 | 128 | 1680 |
| 16 | 32 | 320 | 32 | 320 |

- Main mean: **91059/9080 = 10.02852422907489 bits/query**.
- Complete-scale-only mean: 50251/5856 = 8.581113387978142 bits/query.

### Fixed pass lines

1. **PASS** — routed 80.625% ≥ 78.0%.
2. **PASS** — routed minus pure clumped score 6.25 points; required ≥ 3.0.
3. **PASS** — 0/10000 false accepts, 100.0% bit-exact round trips; required 0/10,000 and 100%.
4. **PASS** — 10.02852422907489 bits/query; required ≤ 13.0.

The JSON retains the stream order, allocations by pattern, coarsening decisions, and occupancy after each admission.

## Part B — depth diagnostic

No matching 32×32 depth experiment or generator/budget parameters were found in the pinned round-1 code or report. The requested fallback was used. Each seed streams 32 patterns, each the union of 1–3 rectangles. Heights and widths are independently uniform in 2..16 at 32×32, 2..32 for the scaled 64×64 arm and 2..16 for the fixed-pixel arm; origins are uniform among fitting placements. The tightest reference is **10 bits per pattern** at 32×32 and 40 at 64×64 (area scaling).

B1 seeds: [20261220, 20261221, 20261222, 20261223, 20261224, 20261225, 20261226, 20261227, 20261228, 20261229]; B2 seeds: [20261220, 20261221, 20261222, 20261223, 20261224]. The same seeded stream is reused at each B1 budget fraction.

Unlike Part A, this is empirical exact-count accuracy, not guaranteed recoverability. Each scale receives equal weight, then each pattern and seed receive equal weight. At or above the retained scale both arms sum exact counts; below it both predict the uniform share of the retained ancestor count, rounded half up. An empty record predicts zero. This zero-bit option is necessary because at 32×32 even a single total needs more than 10 bits. The pyramid coarsens the finest retained level first (oldest arrival on ties), including the pending arrival; it drops the root only if necessary. The flat oracle uses the actual per-pattern hit profiles at all levels, including the empty level, and optimizes their integer-weighted sum by exact multiple-choice knapsack. Its selected packed states are independently re-scored.

| Condition | L | Rectangle sides | Seeds | Budget (bits) | Pyramid (%) | Flat oracle (%) | Pyramid − flat (points) | Exact margin |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| B1 ×0.85 | 32 | 2..16 | 10 | 272 | 45.044708251953125 | 60.20502726236979 | -15.160319010416666 | -93145/6144 |
| B1 ×1.00 | 32 | 2..16 | 10 | 320 | 43.15668741861979 | 60.73033650716146 | -17.573649088541668 | -215945/12288 |
| B1 ×1.15 | 32 | 2..16 | 10 | 368 | 41.298370361328125 | 61.665191650390625 | -20.3668212890625 | -166845/8192 |
| B2 scaled | 64 | 2..32 | 5 | 1280 | 58.275255475725444 | 68.85421752929688 | -10.578962053571429 | -37915/3584 |
| B2 fixed-pixel | 64 | 2..16 | 5 | 1280 | 71.98754446847099 | 79.48519025530133 | -7.497645786830357 | -429945/57344 |

Fixed readings (not retuned):

- **B1:** margin below +0.8 points at either side budget: **True**; above +1.2 at all three: **False**. Reading: budget-cliff criterion triggered. The cited earlier +1.6 is not independently verified; the comparison against the stronger mixed-level oracle does not establish why an unavailable earlier result occurred.
- **B2:** scaled ≥ +2.0 and fixed-pixel < +2.0: **False**. The specified perimeter-to-area reading is not confirmed.

There is a structural control on this result: the flat array at a given retained resolution contains the same finest counts and can reconstruct all coarser counts. It costs no more than the pyramid at any level in this cost model. Thus the offline optimal flat allocation can reproduce any pyramid allocation and predictions within budget; a strictly positive pyramid margin would signal an inconsistency in the experiment rather than evidence for the mechanism under this oracle.

| L | Pyramid costs, finest to empty (bits) | Flat costs, finest to empty (bits) |
|---:|---|---|
| 32 | [1707, 939, 363, 123, 39, 12, 0] | [1024, 768, 320, 112, 36, 11, 0] |
| 64 | [6827, 3755, 1451, 491, 155, 47, 14, 0] | [4096, 3072, 1280, 448, 144, 44, 13, 0] |

All per-seed hit counts, integer score numerators/denominators, budgets, levels and occupancy histories are in the JSON.

## Part C — factored commitment learner

Round 1 stores a parity-potential union-find, without a separate witness vector. Both new implementations represent the same logical union-find state with canonical smallest-vertex root labels and a witness whose roots are zero. A vertex's parity potential is recoverable from its witness bit XOR its root's bit. Merging components flips the witness for one component when necessary, and relabels that component; rejecting never mutates the state. The flat version holds the 31 gauge-fixed generator bits; the factored version holds only the two full 1D pyramids, not a retained flat copy. Both are checked against the unchanged round-1 learner.

| Measured check | Result | Fixed criterion | Verdict |
|---|---:|---|---|
| Flat vs factored commitment decisions | 100000/100000 (100.0%) | identical, ≥100,000 | PASS |
| Factored rectangle counts vs direct sums | 10000/10000 (100.0%) | exact, ≥10,000 | PASS |

Commitment seed 2026121203; accepted flat/factored/round-1: 50105/50105/50105. Decision mismatches vs round 1: 0 flat, 0 factored. Canonical-state checks: 228; forced-cell checks: 228; canonical/forced mismatches: 0/0. Rejection-mutation counts: 0 flat, 0 factored.

Rectangle seed 2026121204; 1000 random committed states (982 distinct; 656 partly connected and 344 fully connected), 10 random rectangles per state. An additional 47791 commitments across these states also produced 0 decision disagreements. The direct oracle expands the witness from round-1 canonical parity potentials, then sums the cells in each rectangle. For a partially connected commitment state these are counts of the chosen witness, not necessarily counts forced by every compatible grid.

### True fixed-width persistent state

| Field | Flat (bits) | Factored (bits) |
|---|---:|---:|
| Generator witness | 31 | 57 |
| Commitment structure: canonical packed root labels | 129 | 129 |
| Mutable glue/metadata | 0 | 0 |
| **Total** | **160** | **186** |

For 32 labeled variables, root(v) ≤ v; root 0 is implicit and the per-vertex fields have widths bit_length(v), totaling 129 bits. No union sizes or separate potential array is stored. Each learner has one fixed-width packed integer; L, layout and permanent full resolution are shared constants. Scratch during a commit or query is not persistent. The flat total is the equivalent witness-based implementation, not a Python heap measurement of the old round-1 forest.

**MISS — 131-bit claim:** measured factored total **186 bits**, 55 above 131. The bit charge is for the implemented representation, not a proof that all joint encodings require this many bits.

For context, there are 10153054354133705795859540 possible connectivity partitions with all nonsingleton components spanning both axes. A separate fixed-width code for arbitrary connectivity would alone require 84 bits, giving a separate-code total of 141 with the 57-bit pyramid. All these partitions are reachable by zero-valued spanning-tree commitments with the same canonical all-zero witness, and distinct partitions can differ in future acceptance decisions. Thus the separate structure cannot be encoded in fewer bits even conditional on that witness. This is not a lower bound on all *joint* encodings of witness and commitments.

## Test verification

- `python -m unittest discover -s tests -p test_fractal*.py -v` — exit **0**

  ```text
  Ran 48 tests in 11.612s
  OK
  ```
- `.venv/bin/python -m pytest -q tests/test_fractal_contract.py tests/test_fractal_counting.py tests/test_fractal_discovery.py tests/test_fractal_exhaustive.py tests/test_fractal_parity.py tests/test_fractal_round2_depth.py tests/test_fractal_round2_learner.py tests/test_fractal_round2_pyramid.py tests/test_fractal_round2_sieve.py tests/test_fractal_spotchecks.py tests/test_fractal_stencils.py` — exit **0**

  ```text
  48 passed, 8 subtests passed in 12.09s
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

Verbatim stdout/stderr and exit codes are stored in the JSON. The pinned round-1 branch's full suite already failed collection for `.github/workflows/grow.yml` (three test modules) and `training/reports/retained-skills/work-order-cases.json` (one module); those absent paths were not created or changed for this isolated experiment.

## Disclaimer

- **Assumptions:** Seeds, stream sizes, tie-breaks and generator distributions were fixed before measuring. The bit budgets are logical fixed-width count payloads, including the specified mode tags in A and the reserved 2D bit. Record identity and allocated bit length are supplied by indexed storage slots; the experiments do not charge a separate self-delimiting directory or Python object/allocator overhead. The input and independent evaluator are external; transient encoding/query scratch is not persistent state. Part A uses exact identifiability from the retained counts, without assuming the clumped source prior. Part B has no matching earlier parameters and uses the prescribed fallback with the shared count predictor and zero-state option. Part C counts a canonical witness of the accepted commitments.
- **Alternatives rejected and why:** A uniform-level flat baseline would handicap the comparator; the mixed-level exact oracle replaces it. Counting guessed fine-scale values as exact in A would violate the recoverability contract. Excluding extreme-count forced queries would ignore information actually present. No separate flat witness, redundant union-find potentials or component-size array is retained in C. Retuning seeds, budgets, tie-breaks or pass lines after seeing a miss would invalidate the diagnosis.
- **What could be wrong:** Small seeded ensembles are not universal performance guarantees. The B margins depend on the specified fallback, the decoder and offline allocation privilege; uniform density may yield fewer exact hits than predicting zero, so greater retained budget need not improve the streaming arm's measured accuracy. The historical +1.6 could have used a different budget, representation, score or baseline. Exact payload bit counts are not physical RAM, and a practical storage directory would cost additional bits. Query read measurements abstract bit-addressed storage, not Python integer/CPU memory traffic. C's state layout is an implemented upper bound, not an optimal joint code.
- **Evidence that would change the approach:** Independent decoding or accounting failures, the original depth-run generator/budget/decoder and raw measurements, an online flat comparator with matched information, additional predeclared streams, or a concrete audited commitment encoding meeting 131 bits would warrant a new experiment. None of these would justify moving the fixed pass lines of this run.
