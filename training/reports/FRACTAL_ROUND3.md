# Fractal round 3 — measurement build

Base: `0655e6728d246865e1b67f56b2789e02fad075b4` (`codex/fractal-round2`); branch `codex/fractal-round3`. No generation/training-path changes.

**1: SETTLED — uniform layout is over budget under existing accounting.** **2: FLAT WINS.** **3: serializer rule confirmed.** **4: PASS — 115 bits, 100,000 identical commitment decisions and 10,000 identical rectangle counts.**

Reproduce from repository root (both measurement runs are automatic):

```sh
python -m training.fractal.round3 --record-tests
```

Machine-readable full measurements, including the second run, allocations, coarsening histories, read numerators/denominators, and test logs: [fractal_round3.json](fractal_round3.json).

Timing environment: Python 3.13.5 (main, Aug 10 2026, 12:06:59) [GCC 14.2.0]; Linux-6.18.64-x86_64-with-glibc2.41.

## 1. Price the uniform allocation

The proposed allocation really does recover three complete scales (4, 8, 16) per pattern. We built the 32 actual packed `FlatCountArray.from_grid(grid, level=2)` states and passed them through the original round-2 `measure` and `charge` functions, including verification against source-grid counts.

Payload: 16 counts × 5 bits × 32 patterns = **2560 bits**. Charged: (80 + 1) × 32 = **2592 bits**, 32 over 2,560. It scores **96/160** (48/80 clumped), but is infeasible.

The exact rule in `training/fractal/round2_sieve.py` is:

```python
TAG_BITS = 1

def charge(state) -> int:
    return state.bits + TAG_BITS
```

The oracle's `optimal_flat` uses `new_bits = bits + charge(state)` and skips allocations where `new_bits > budget`. Both streaming arms use the same `charge`. Every record in every machine, including single-mode machines, pays this bit. Index and allocated-length framing are assumed external, as in round 2; there is no other header/address charge. The 2D pyramid's reserved payload bit is distinct from the mode tag and is kept unchanged.

Recomputed at the same 2,560-bit budget, without waiving any tags:

| Machine | Exact scales overall | Clumped scales | Final bits | Peak bits | Mean cold read (bits/query) |
|---|---:|---:|---:|---:|---:|
| Routed pyramid fallback | 129/160 (80.625%) | 49/80 (61.25%) | 2544 | 2544 | 91059/9080 = 10.028524229 |
| Offline optimal mixed flat | 95/160 (59.375%) | 47/80 (58.75%) | 2540 | 2540 | 27232/3836 = 7.099061522 |
| Pure 2D pyramid | 89/160 (55.625%) | 44/80 (55.0%) | 2524 | 2560 | 41255/3400 = 12.133823529 |

**The tagged flat optimum remains 95.** The independently coded cost-indexed DP in `test_fractal_round3_oracle.py` verifies both optimum score 95 and minimum cost 2,540, rather than relying only on the round-2 score-indexed DP.

## 2. Paired fallback replay

Seed 20261212, same shuffled stream of 16 parity and 16 clumped patterns, same parity sieve, 2,560 shared bits, tags, exact-count verifier, and tie-breaks. Both arms start each arrival at full resolution and coarsen using the already-packed payload, including the pending arrival before admission. The flat arm is online, not the offline knapsack oracle.

**Policy correction:** the pinned routed code (`round2_sieve.budgeted_stream`) does not choose the finest level unconditionally. It chooses the minimum rational `Fraction(exact_scales_lost, bits_freed)`, breaking ties by oldest arrival. Finest-first is in the round-2 depth experiment, not the routed experiment. Using the actual routed policy reproduces the archived 129/49 result and the entire pyramid allocation, read and occupancy/coarsening histories. Changing to literal finest-first would no longer be the requested single-variable replay.

| Machine | Exact scales overall | Clumped scales | Final bits | Peak bits | Mean cold read (bits/query) |
|---|---:|---:|---:|---:|---:|
| Pyramid fallback | 129/160 (80.625%) | 49/80 (61.25%) | 2544 | 2544 | 91059/9080 = 10.028524229 |
| Flat fallback | 131/160 (81.875%) | 51/80 (63.75%) | 2512 | 2549 | 70040/9280 = 7.547413793 |

**F = 51**, compared with 49: **flat wins** by 5(F−49)/8 = **+1.25 overall percentage points** (+2.5 points on the clumped-only denominator). Both arms keep all 16 parity patterns at full resolution. The measured flat arm retains one clumped pattern at side 1, one at side 2, and fourteen at side 4; the pyramid arm retains one at side 2 and fifteen at side 4.

An exact scale requires all its aligned counts to be uniquely determined. The mean read uses all individually exact aligned queries, including individually exact blocks at incomplete scales, with no warm cache; charge the accessed count fields and one tag, not arithmetic operations. The complete-scale-only read metric is also in JSON.

## 3. Serializer inspection

The candidate rule is confirmed, with the zero-based code convention made explicit. In `round2_learner.py`, vertex v is numbered 0..31 (rows then columns), and `root(v)` is the least vertex in the component. It is serialized directly (a star, not an arbitrary forest parent):

```python
ROOT_WIDTHS = tuple(v.bit_length() for v in range(VERTICES))
ROOT_OFFSETS = (0,) + tuple(accumulate(ROOT_WIDTHS[:-1]))
COMMITMENT_BITS = sum(ROOT_WIDTHS)
```

Since root(v) ∈ [0,v], v.bit_length() = ceil(log₂(v+1)). For the proposed one-based vertex i=v+1 this stores the least vertex's **zero-based label** (one-based label minus 1), not its literal one-based numeric value. Widths 0,1,2,3,4,5 occur 1, 1, 2, 4, 8, 16 times respectively, so 0×1 + 1×1 + 2×2 + 3×4 + 4×8 + 5×16 = **129 bits**. The witness is above these fields; no sizes, edge potentials, or duplicate witness are retained.

`round2_pyramid.factored_bits(16, 0)` gives [9, 7, 11, 15, 15] (two roots and four successive split levels), summing to **57 bits**. The row-zero gauge saves one bit at each level. In the factored commitment learner the mode, size and level are fixed, so there is no tag: 129 + 57 = 186. In the routed stream, `charge` adds `TAG_BITS = 1` to the same factored payload, giving **58 bits per full-resolution parity pattern**. Both figures are right in their respective uses.

## 4. The 115-bit learner

Implementation: `round3_partition.py` (rank/unrank) and `round3_learner.py` (`RankedParityLearner`). Every feasible unsigned component is a singleton or crosses both row and column sides. Let D(r,c) count partitions of r rows and c columns. The least remaining row is either isolated or in a mixed component with a rows and b columns, giving

```text
D(r,0) = D(0,c) = 1
D(r,c) = D(r-1,c) + sum_{a=1..r,b=1..c}
         binom(r-1,a-1) * binom(c,b) * D(r-a,c-b)
```

This counts exactly **10,153,054,354,133,705,795,859,540** labeled partitions at (16,16). Each size pair is a disjoint contiguous interval, in descending (a,b) order, singleton last; within it choose lexicographic ranks of the other row labels and column labels, then the residual partition rank. Unranking reverses these offsets with quotient/remainder and combination unranking. All-connected has rank 0; all-singletons has rank D−1. Every interval is reachable with zero-valued spanning-tree commitments. The test suite independently enumerates small feasible partitions and checks 1,000 random full-size ranks.

The only per-instance state is `__slots__ = ('_payload',)`: a packed integer. The witness represents all relative signs in each unsigned component; its canonical least vertex has value zero. For endpoints in the same component the existing cell value is forced; accepting or rejecting a cycle leaves the payload unchanged. Between components the higher representative's entire component is flipped if needed and relabeled to the lower representative, so every previously accepted parity is unchanged. The combined partition is re-ranked, with temporary roots discarded. No retained decoded roots, cached state, union sizes, edge list, or mode bit.

| Persistent field | Existing flat | Ranked |
|---|---:|---:|
| Unsigned connectivity | 129 | 84 |
| Gauge-fixed current grid | 31 | 31 |
| Mutable glue / metadata | 0 | 0 |
| **Total** | **160** | **115** |

Exactly **115 bits** (save 45 vs 160, 10 above the 105-bit joint signed-family information floor). The floor is not a claim that a separate grid field is optimal. Widths are logical fixed-width state, independent of the integer's current bit length. Compile-time dimensions and dimension-only combinatorial tables are not mutable machine state; the CPython object and scratch memory are not included. A standalone byte-aligned file would require 15 bytes, with 5 unused padding bits, but the implemented logical register has no padding field.

### Equivalence and restoration

Commitments: seed 2026121303, 1,000 independent trajectories × 100 edges each (uniform random row, column and value). Resetting trajectories exercises merging instead of spending almost the entire run on a connected forest.

- **100,000/100,000** matching accept/reject decisions; accepted 65,419 existing and 65,419 ranked; state-changing updates 30,956/30,956 (existing/ranked).
- Canonical state checks: 100,000, mismatches 0; forced-cell checks: 10,000, mismatches 0. Rejected-payload mutations 0; payload-range violations 0.
- Rectangles: seed 2026121304, **10,000/10,000** matching counts over **1,000 distinct committed states** (671 partly connected, 329 fully connected). 0 duplicate states skipped. 48,185 additional commitments in those trajectories, 0 disagreements.
- Independent direct grid-sum mismatches 0; payload-only restore/continued-update mismatches 0.

Rectangle counts are counts of the current canonical complete witness, including arbitrary nonempty rectangles, not a claim that every such count is forced in a disconnected state.

### Per-commitment update wall time

Both arms use identical pre-generated trajectories, fresh machines each trajectory, warm dimension tables, alternating arm order, and `perf_counter_ns` around the accept loops only (constructors, random sampling and correctness validation outside timer). All accept attempts, including rejects and no-change cycles, are counted. Three repetitions per measurement run; report median of batch wall time divided by number of attempts.

| Measurement run | Existing flat (μs/commitment) | Ranked (μs/commitment) | Ranked / existing |
|---|---:|---:|---:|
| 1 | 2.966 | 22.792 | 7.685× |
| 2 | 2.913 | 23.215 | 7.969× |

All wall-time samples are in JSON. The 45-bit saving trades transient computation and combinatorial lookup work for persistent state; it is not a free compression or a switch-level latency/area measurement.

## Reproduction and test verification

Second full measurement run: **PASS** for deep equality of every non-runtime measurement field, including stream order, histories, all scores, bit totals, reads, and seeded correctness checks. Runtime fields alone are omitted.

- First non-runtime SHA-256: `2dd758fc285052045ae79f721db6e45b6fcc7389bb95e0bb36b5c6c2cd696676`
- Second non-runtime SHA-256: `2dd758fc285052045ae79f721db6e45b6fcc7389bb95e0bb36b5c6c2cd696676`

- `.venv/bin/python -m unittest discover -s tests -p test_fractal*.py -v` — exit **0**

  ```text
  Ran 64 tests in 13.892s
  OK
  ```

- `.venv/bin/python -m pytest -q tests/test_fractal_contract.py tests/test_fractal_counting.py tests/test_fractal_discovery.py tests/test_fractal_exhaustive.py tests/test_fractal_parity.py tests/test_fractal_round2_depth.py tests/test_fractal_round2_learner.py tests/test_fractal_round2_pyramid.py tests/test_fractal_round2_sieve.py tests/test_fractal_round3_learner.py tests/test_fractal_round3_oracle.py tests/test_fractal_round3_partition.py tests/test_fractal_round3_replay.py tests/test_fractal_spotchecks.py tests/test_fractal_stencils.py` — exit **0**

  ```text
  64 passed, 48 subtests passed in 14.11s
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

Full-suite collection is blocked by files already absent at the pinned round-2 base: `.github/workflows/grow.yml` (three test modules) and `training/reports/retained-skills/work-order-cases.json` (one module). These paths were not created or changed by this measurement build. Verbatim subprocess stdout/stderr and exit codes are retained in the JSON.

## Disclaimer

- **Assumptions:** Match the actual round-2 routed code and its logical-bit accounting (including the one-bit tag on every record, external arrival/length framing, reserved 2D payload bit), fixed 16×16 dimensions and the same exact-recoverability objective. Treat dimension-only lookup tables, Python allocation overhead, transient computation and byte padding as implementation costs, not mutable persistent switch bits. Runtime is host wall time for this Python implementation, not gate count.
- **Rejected alternatives:** Dropping tags only for flat (unfair and not round 2); expanding the budget to 2,592 (changes the fixed line); using literal finest-first or an offline flat optimizer in the paired replay (changes the policy along with the fallback); keeping a decoded partition or redundant generators for speed (changes the 115-bit state); using the 105-bit joint rank (different representation than requested).
- **What could be wrong:** The reported fallback winner is for this particular stream and policy, not a universal dominance result. Exactness is conditional on the retained-count model and its framing assumption. Runtime varies with host, cache warmth, interpreter and trajectory mix; the audited random workloads cannot exhaust all 84-bit ranks or all possible commitment histories. The full non-fractal suite did not execute because of pre-existing collection failures; this is not a claim it passes.
- **What would change the result:** A different agreed accounting rule applied to every arm, a counterexample to the partition codec or equivalence/restore checks, failed reproducibility, or independent replay revealing different counts under the same control parameters. A switch-level or serialized-byte storage requirement would need explicit charging of lookup machinery, framing/padding and scratch/read/update costs. More seeds and merge-heavy/saturated timing traces would test generalization and runtime sensitivity.
