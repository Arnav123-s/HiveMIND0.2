# Fractal round 5 — verification and read-aware planning

Base: `02b58186e5c7203874395822b81402c07e8355b7` (`codex/fractal-round4`); branch `codex/fractal-round5`. Isolated exact-switch experiments; no change to the generation/training path.

**Part A: MISS. A1: MISS; A2: PASS. Part B: measured (no performance pass line).**

Reproduce from the repository root:

```sh
python -m training.fractal.round5 --record-tests
```

The driver writes both reports even if a fixed line fails and exits nonzero on a miss. Machine-readable measurements, every fixed line (including those not run), per-pattern allocations, second run, and verbatim test stdout/stderr/exit codes: [fractal_round5.json](fractal_round5.json).

## A1 — read-aware forgetting

Aligned dyadic blocks, row-major quadrants (0, 1 on top; 2, 3 below). The checkerboard is used only to initialize counts. Read bounds use the retained frontier, not a checkerboard or affine rule. Each queried intersection of size k with an n-cell terminal of retained count q contributes the tight interval [max(0, q − (n − k)), min(q, k)]. Disjoint terminal intervals add; a read succeeds exactly when their sum is a singleton.

The enumeration starts from 64 one-bit terminal counts and 21 split flags. It counts legal five-collapse permutations (each collapse replaces four terminal children with their parent), then enumerates budget-feasible schedules, allowing at most one collapse per epoch, including no-op epochs, with budgets [84, 83, 82, 81, 70]. Reads are assessed after each epoch's action.

| Fixed line | Required | Actual | Result |
|---|---:|---:|---|
| Fully expanded bits | 85 | 85 | PASS |
| Legal five-collapse orders | 524,256 | 524,256 | PASS |
| Budget-feasible orders | 96 | 96 | PASS |
| Optimal orders | 24 | 24 | PASS |
| Quadrants completed by optimal orders | 1 | 1 | PASS |
| Attempted reads/epoch | 300 | 228 | MISS |
| Attempted reads, five epochs | 1,500 | 1,140 | MISS |
| Optimal successful reads | 1,384 | 1,076 | MISS |
| Saturated quadrant 2 successful reads | 1,500 | Not run | STOP |
| Affine family recognizer (4×4 arrays) | 32/65,536 | Not run | STOP |
| Greedy-failure case: greedy / optimal reads | 0 / 99 | Not run | STOP |

**Stop rule invoked for A1.** The discrepancy is in the fixture itself under literal read multiplicities: 64 × 1 + 4 × (32 + 2 + 3 + 4) = 228, not 300. All other weights are zero. Five epochs therefore contain 1,140 attempted reads. The untouched required 1,384 successful reads would exceed this total.

A representative optimum has retained bit totals [84, 83, 82, 81, 70], successful reads [224, 220, 216, 212, 204], and failed reads [4, 8, 12, 16, 24] (total 64). The first four collapses each lose the four individual cell counts of a nonsaturated 2×2 block; the fifth loses the four quadrant-1 2×2 counts (weight 2 each), as well as keeping the 16 cells ambiguous. Loss 4+8+12+16+(16+8)=64. The fifth collapse is forced by the 70-bit deadline, so every feasible schedule completes one quadrant; the cheapest quadrant to forget is quadrant 1, in 4! = 24 orders.

We did not pad the stream by adding 72 unweighted reads per epoch (contrary to the zero-other-weights instruction). Even 72 guaranteed-successful reads per epoch would give 1,436, not 1,384; normalizing weights to probabilities and maximizing the expected successes of a fixed schedule over 300 draws/epoch gives 1,500 − 64×300/228 ≈ 1,415.79, not 1,384. A finite sampled stream would need a sampling rule and seed or the actual attempted reads. No downstream A1 checks are counted as reproduced.

## A2 — fixed-total vote tower

Strict majority (> half; ties zero). For an n-cell block and public total T, the feasible count interval is [max(0,T−(64−n)), min(n,T)]. The root majority is fixed by T. A nonroot block sends a full 2j+1-bit count if its parent's majority can vary, one vote bit if only its own majority can vary, and no bits otherwise. Each noncell message is assembled only from four child messages and T. An independent oracle enumerates attainable counts by outside-cell capacity, and checks all feasible ordered quadruples of child counts once per level. Counts are checked where the protocol carries full counts or T alone fixes the count.

| Fixed line | Required | Actual | Result |
|---|---:|---:|---|
| Local configurations checked | 115,122 | 115,122 | PASS |
| Incorrect majorities | 0 | 0 | PASS |
| Incorrect counts | 0 | 0 | PASS |
| Incorrect widths | 0 | 0 | PASS |
| T=8→9 bits written | 53 | 53 | PASS |
| T=8→9 bits retired | 16 | 16 | PASS |
| Naive full-count bits | 132 | 132 | PASS |
| T in 9…56, message bits | 116 | 116 | PASS |
| T in 3…8, message bits | 80 | 80 | PASS |
| T in 1…2, message bits | 64 | 64 | PASS |
| T in {0,64}, message bits | 0 | 0 | PASS |

Ordered child-count configurations by parent level: j=1: 976, j=2: 30,625, j=3: 83,521.

T=8→9 is a one-cell 0→1 change in a row-major prefix grid. Unchanged-width messages write only changed bit positions; a changed width retires the whole old message and writes the whole new message. The public T and fixed geometry/framing are not charged.

| Message level | Written bits | Retired bits |
|---:|---:|---:|
| 0 | 1 | 0 |
| 1 | 48 | 16 |
| 2 | 4 | 0 |

Naive: 64 cell bits + 16×3 count bits + 4×5 count bits = 132; the public root is not stored. Fixed-total compression's upper end is not fully symmetric because ties are zero: T=57…62 uses 80 bits; T=63 uses 64 bits. Every T is recorded in JSON.

## B — routed store with uniform scale reads

Replay the exact round-2 stream (seed 20261212) at 16×16: 32 patterns (16 parity, 16 clumped), 2,560-bit resident budget, one mode tag per pattern. The existing sieve, factored parity storage, flat count-array fallback (mixed retained levels across patterns), packed coarsening, admission loop, read verifier and bit accounting are shared. Only the selection policy changes.

**Uniform-read assumption:** each pattern's five complete aligned scale-count collections (sides 1, 2, 4, 8, 16) has weight one. A scale read is successful only when ALL counts on that scale are identifiable. This objective is not the mean-read-cost metric, which is the original cold recoverable aligned count query metric, counting the actual field bits read plus its tag.

**Planner:** exact dynamic programming over reachable retained levels of the resident patterns and pending arrival, maximizing summed exact scales under the same budget at each overflowing admission. This is an exact current-admission search, not an offline optimum over future arrivals; no coarsening is reversed and the planner sees neither original grids nor future patterns. All 32 admissions were checked against the budget; overflowing admissions were also checked against their optimal planned scores and bit totals. Each partial allocation keeps the best score at each charged bit count up to 2,560; at most 2,561 DP entries and five reachable levels per pattern make exact search small enough. Tie-breaks prefer the largest charged bit total at the maximum score (avoid needless forgetting), then coarsen older patterns first.

| Metric | User-stated greedy | Replayed greedy (unchanged flat) | Planner | Planner − replayed greedy |
|---|---:|---:|---:|---:|
| Exact scales / 160 | 131 | 131 | 127 | -4 |
| Clumped exact scales / 80 | 49 | 51 | 48 | -3 |
| Final bits | 2,512 | 2,512 | 2,557 | +45 |
| Mean read (bits) | 7.55 | 7.55 | 7.65 | +0.10 |

**Baseline discrepancy:** the original flat replay on the pinned commit scores 51/80 clumped scales, not 49/80. The 49/80 number belongs to the *pyramid* fallback (129/160 overall) in round 3; the flat 131/160 total with 80 parity scales implies 51 clumped scales. Both baseline columns are retained; the experiment compares against the actual unmodified policy.

Peak resident bits: greedy 2,549, planner 2,560. Parity exact scales: greedy 80/80, planner 79/80. Cold recoverable query totals (queries / bits read): greedy 9,280 / 70,040, planner 8,288 / 63,384. Mean read is bits divided by query count; these denominators can differ with the allocation.

**Finding:** planner loses to the replayed greedy policy on overall exact scales. No pass line on Part B.

## Verification

Python 3.13.5 (main, Aug 10 2026, 12:06:59) [GCC 14.2.0]; Linux-6.18.64-x86_64-with-glibc2.41. Two fresh interpreter runs: 3.152s and 3.104s.

Non-runtime equality: **PASS**. First SHA-256 `c67a0a7c3a7a932e1b0685c7dc333f05543fa0018917f96efe53681db67ce4a2`; second SHA-256 `c67a0a7c3a7a932e1b0685c7dc333f05543fa0018917f96efe53681db67ce4a2`. Deep equality is also checked; the JSON contains both runs.

### round5

```sh
.venv/bin/python -m pytest -q tests/test_fractal_round5_forgetting.py tests/test_fractal_round5_planner.py tests/test_fractal_round5_report.py tests/test_fractal_round5_tower.py
```
Exit code: 0.

```text
...............               [100%]
15 passed, 43 subtests passed in 7.28s
```

### all_fractal

```sh
.venv/bin/python -m pytest -q tests/test_fractal_contract.py tests/test_fractal_counting.py tests/test_fractal_discovery.py tests/test_fractal_exhaustive.py tests/test_fractal_parity.py tests/test_fractal_round2_depth.py tests/test_fractal_round2_learner.py tests/test_fractal_round2_pyramid.py tests/test_fractal_round2_sieve.py tests/test_fractal_round3_learner.py tests/test_fractal_round3_oracle.py tests/test_fractal_round3_partition.py tests/test_fractal_round3_replay.py tests/test_fractal_round4.py tests/test_fractal_round5_forgetting.py tests/test_fractal_round5_planner.py tests/test_fractal_round5_report.py tests/test_fractal_round5_tower.py tests/test_fractal_spotchecks.py tests/test_fractal_stencils.py
```
Exit code: 0.

```text
...........................................................................................                                [100%]
91 passed, 166 subtests passed in 22.70s
```

### full_suite

```sh
.venv/bin/python -m pytest -q tests
```
Exit code: 2.

```text
E   FileNotFoundError: [Errno 2] No such file or directory: '/workspace/HiveMIND0.2/training/reports/retained-skills/work-order-cases.json'
=========================== short test summary info ============================
ERROR tests/test_gate_split.py - FileNotFoundError: [Errno 2] No such file or...
ERROR tests/test_hours.py - FileNotFoundError: [Errno 2] No such file or dire...
ERROR tests/test_slice_deadline.py - FileNotFoundError: [Errno 2] No such fil...
ERROR tests/test_talk_saved.py - FileNotFoundError: [Errno 2] No such file or...
!!!!!!!!!!!!!!!!!!! Interrupted: 4 errors during collection !!!!!!!!!!!!!!!!!!!!
4 errors in 4.34s
```

The full-suite collection errors are the same missing base files documented in round 4: `.github/workflows/grow.yml` and `training/reports/retained-skills/work-order-cases.json`. They are outside the experimental scope and were not altered. No claim of full-suite success.

## Disclaimer

- **Assumptions and scope.** A1 uses integer read multiplicities on aligned quadtree blocks and scores after the collapse; the explicit read weights conflict with the prescribed attempted counts. We stop A1 rather than silently modify the read stream. A2 assumes a public exact total, known geometry, strict nonrecursive *count* majority at every block, and a one-cell flip for T=8→9; changes to public T, framing, transient working memory and computation are not charged. Message counts are logical payload bits, not Python allocation or hardware write energy.
- **Alternatives rejected.** Padding A1 with hidden reads or using the true checkerboard/rule at read time would violate the provided frontier-only experiment. No undeclared sampling distribution was introduced. B uses an exact multiple-choice DP for the bounded current-admission problem rather than a Lagrangian price trial (which can leave a discrete duality gap), or offline whole-stream reallocation (which would alter the streaming constraint). The baseline replay is not changed to force its clumped total to 49.
- **What could be wrong.** The intended A1 reference may use weights as relative probabilities rather than multiplicities, or a distinct read trace, but its exact schedule cannot be recreated from this description. B's uniform complete-scale objective is only a surrogate for useful reads. Exact at a given admission does not mean exact at the end of an irreversible stream: a locally best allocation can spend extra bits to preserve costly scales or forget cheap parity detail, leaving fewer zero- or low-loss options when later patterns arrive. The greedy marginal loss-per-bit policy can preserve more flexibility despite being locally suboptimal in general. For example, after arrival 18 greedy has 88 exact scales at 2460 bits, whereas the planner has 88 at 2557 bits. After arrival 19 greedy has 93 at 2518, versus planner 92 at 2551. Thus the equal-score retention tie at arrival 18 leaves less headroom for the very next admission. Tie-breaks change trajectories, and neither policy minimizes cold query cost. This is one fixed stream and not evidence about arbitrary future workloads.
- **Evidence that would change the conclusion.** A complete A1 reference read multiset for each epoch (or corrected weights, explicit sampling/rounding and seed) would permit the exact requested reproduction, including the currently unrun checks. For B, predeclared nonuniform read traces, independent additional streams/budgets, alternative deterministic tie-breaks, and a separate offline optimum or online lookahead experiment could establish whether the present gap generalizes or is a consequence of myopic coarsening. The pinned full-suite missing fixtures would need to be restored to establish full-project test success.
