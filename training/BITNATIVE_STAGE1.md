# Bit-native Stage 1 (2026-12-05)

Opt-in experiment only; no changes to the existing micro-lab or generation path.

```sh
# Build acceptance smoke: one seed, one complete shuffled training epoch.
python -m training.bitnative_stage1_harness --smoke --seed 101 \
  --output training/reports/bitnative_stage1_smoke.json
python -m pytest -q tests/test_bitnative_stage1.py

# Future deciding ladder (all five seeds, at most 500 epochs per arm).
python -m training.bitnative_stage1_harness --output stage1-ladder.json
```

The CLI prints JSONL and saves the same records into a JSON array after every
completed arm pair and ablation. The full ladder is intentionally not run for
this build. `--audit-every`, `--audit-examples`, `--k` (2–4), `--epochs`, and
`--degree-locked` are explicit protocol overrides; defaults are 10, 4, 3, 500
(1 for smoke), and off. `--seed` selects one of 101/202/303/404/505. Step counts
are single-example updates in both learned arms. Solve time is measured at
full-table epoch checkpoints, not interpolated; null means not observed.

## Exact implemented conventions

The brief fixes the mechanisms, but not every numerical convention. The
following are the fixed, reproducible choices for this build; they are not
empirical findings.

* Each logical bit has complementary rails `(a, 1-a)`; the bit is stored once
  and either rail is addressed by index. A weight bit includes/excludes one
  rail in a fixed, distinct 4- or 6-rail mask. For each unit, `c = sum(w*r)`,
  `m = c-theta`, `a = int(m>=0)`, with immutable off-median theta and exact
  boundary `m=-1 or 0`. No normalization, fractional votes, or floating-point
  training state is used by `Network.train_example`.
* For a target `y`, `s=m if y else -m`. Wrong means `(m>=0)!=y`.
  Per-readout utility is `-2*(2-s)` when wrong, otherwise `min(2,s)`.
  `U` sums these utilities weighted by the corresponding output priority,
  including active taps. Main outputs with target-side raw margin at least
  2 send zero error to all heads. Otherwise a shared signal `+p` for 1 or
  `-p` for 0 reaches the output and all active taps directly; a tap already
  protected by margin also sends zero. Error trackers increment toward 8
  on a wrong final main prediction and decrement toward 0 otherwise; `p`
  is 1 for tracker 0–1, 2 for 2–3, and 4 for 4–8. Priorities are frozen for
  the example's proposal and verification.
* Backward propagation accumulates evidence only through an exact-boundary
  child whose requested change is achievable by a parent rail swap; when
  both parent rails occur in a mask, their net change is used. Parent
  nomination additionally requires that its own exact boundary and at
  least one active bit toggle make the requested change feasible. The
  baseline hidden error bus is sign-only (ternary −1, 0, +1); int4/int8
  ablations change only this quantization to signed saturating 4/8-bit.
* Per-weight votes are signed saturation int8. Active rails add signed
  evidence; an active rail with zero evidence leaks one integer toward
  zero. Inactive rails and inactive taps do not leak. A direction-aligned
  vote of magnitude at least 2 nominates a toggle. Counters reset to zero
  on commit; signed evidence, leak, saturation adjustment, reset and final
  counter sum reconcile. Flip events record their cardinality and total
  bit flips are counted by layer.
* Direct heads are not budgeted by hidden-layer top K. Rank candidate hidden
  neurons by absolute bus signal, then largest absolute vote, then index;
  verify at most K per layer. Verification starts with the cached forward,
  recomputes only edited neurons and descendants whose activations change,
  and uses measured integer delta U. Legal candidates include singles,
  supported opposite-weight swaps, and pairs of supported toggles; optional
  degree lock permits only degree-preserving swaps. Prefer maximum delta U,
  then larger edit, then stable index tie-break; accept `delta U >= 0`.
  Individually rejected proposals on selected neurons in one layer can also
  be jointly verified and committed non-strictly. No unverified flip is
  committed. Neutral and coordinated edits are enabled in the default arm.
* One sparse readout from every hidden layer is active for each output that
  is not exact on the training table at the prior checkpoint. Refresh that
  mask at every epoch boundary on training examples only, not held-out
  targets. The residual tap-on hard decision sums binary readout votes
  (main breaks ties); the actual rail margin for each neuron is always
  its own raw popcount. Tap-off never evaluates the taps; their weights
  have no inference influence. Both accuracies use the same evaluation set.
* Lambda: for each named inference output, traverse its immutable mask
  ancestor cone. Individually intervene by swapping the two rails of each
  nonterminal ancestor on real sample inputs. Count its immediate
  downstream logical flips inside that cone, divided by interventions.
  Report both integers and their ratio, not a layer average; never feed
  lambda back into updates. The probe examples are fixed seed-derived
  training examples, whose indices are in the records.
* Frozen recall: for each probe example, enumerate every one-weight toggle
  allowed by the mask/tap/degree constraints. Measure its exact delta U
  by partial forward, count positive edits, those nominated after a
  hypothetical vote step, and those whose neuron is chosen for verification.
  Recall is verified / beneficial; null for no beneficial edits. This is
  opportunity recall, not actual commit rate (only best edits commit).
  Degree lock disallows individual toggles, so that mode reports zero
  legal singles, not a fabricated recall. The audit and lambda do not
  alter votes, weights, counters or RNG state.

## Ladder and comparison

The hand-wired capacity arm establishes feasibility of the exact sparse mask,
width, depth, and thresholds. The masks are constructed from hand-wired gates
with extra deterministic rails to meet fan-in, not from the training labels
or random search; bits in the learned arms are independently initialized.
The certificate bits never initialize the trained networks. Because arbitrary
random sparse masks may lack capacity, this is a *capacity-controlled*
comparison and does not claim random-mask generalization or measure a dense
network. Capacity is asserted over every truth table before training each task.
The floating control uses exactly the same trainable weight count (no padded
extra parameters), masks, thresholds, hidden dimensions and auxiliary heads;
standard online Adam (lr .01) and BCE-with-logits, with complementary sigmoid
rails. It receives the identical shuffled stream, split and update budget.

Order and verdicts:

1. Decisive 5-bit ADD: every one of 1,024 pairs (six output bits), exact match
   and separate carry-chain strata. Chain length is the longest actual
   carry-propagation run including its generating column (a new generate
   restarts the run; no generate means 0).
2. Test 0: 4→16→1, 16 inputs, exact and 32 undirected edges. 100% exact and
   32/32 edges on all seeds within 500 epochs passes; edge score <= chance
   at the budget is flagged as kill. The canonical 6-bit scorer separately
   verifies true parity 192/192 and popcount>=3 60/192; the 4-bit shortcut
   popcount>=2 is 12/32. Edge score counts output changes regardless of
   correctness; exact match separately rules out complemented parity.
3. Test 1: ADD4 and SUB4 all 256 pairs each, with 5 output bits (SUB is signed
   two's complement, including borrow/sign); ADD5 uses deterministic
   disjoint 768/256 train/test split. ADD4/SUB4 require 100%, ADD5 split
   >=95% and no more than five percentage points below the paired control.
   Steps-to-solve and ratio are separately reported; >10x steps is a kill
   (width ratio is 1 by construction). If low bit0 >=90% while high carry
   bits (ADD5 bits 4/5, ADD4/SUB4 bits 2+) are in 50–65%, flag carry stall.
4. Test 2: MUL4 full 256 pairs, eight product bits; >=90% each and >=80%
   exact, or no more than ten points below the float control on both
   measures. Print the always-zero baseline per bit (bit 3/4/5 =
   136/256, 156/256, 168/256). Middle bits at or below their baseline
   trigger kill. Six-bit parity uses six threshold layers including output;
   >=95% edge score is pass, <=50% is chance/depth-collapse kill.
5. Any task-level Test 1/2 failure triggers int4 and int8 backward-only
   reruns on all participating seeds. Architecture, forward, counters,
   taps, data, split, schedule and other options remain unchanged. Report
   per-seed accuracy delta, pass/kill, and all-seeds recovery. No widening
   of the forward network or training bus control is performed.

The ladder always executes in this order (including required ablations) and
records failure/kill instead of silently replacing a rule or adjusting the
architecture. Parity metrics always contain both exact scores and edge counts.

## Build-only smoke receipt

Seed 101, one full shuffled epoch of 1,024 updates per learned arm, Torch
2.15.0+cpu, one thread. The shared certificate has max hidden width 15,
10 hidden layers plus the output, 6 outputs, 450 main weights and 240 tap
weights (690 total). The capacity arm has
1,024/1,024 exact tap-off. Neither learned arm reached exact solve.

| Arm | Init tap-off | Final tap-off | Final tap-on | Steps to solve |
|---|---:|---:|---:|---:|
| Bit-native | 10/1024 | 0/1024 (0%) | 32/1024 (3.125%) | not observed |
| Float | 2/1024 | 12/1024 (1.172%) | 26/1024 (2.539%) | not observed |

Carry-chain errors (final, numerator = wrong exact outputs in the stratum):

| Chain | Pairs | Bit off | Bit on | Float off | Float on |
|---:|---:|---:|---:|---:|---:|
| 0 | 243 | 243 | 211 | 235 | 235 |
| 1 | 317 | 317 | 317 | 313 | 311 |
| 2 | 272 | 272 | 272 | 272 | 260 |
| 3 | 128 | 128 | 128 | 128 | 128 |
| 4 | 48 | 48 | 48 | 48 | 48 |
| 5 | 16 | 16 | 16 | 16 | 16 |

Total 26,908 bit flips, reconstructed exactly from event cardinalities;
final counter sum -929 equals the ledger sum. Frozen final audit found
65/376 beneficial opportunities that were nominated and reached verification
(the JSON retains each numerator and denominator by layer). Final lambda by
named output bit 0..5: 0.5631, 0.5916, 0.5775, 0.5995, 0.5732, 0.5675.
The full record including curves, per-bit scores, carry errors, flip counts,
lambda interventions/numerators, and recall is
`training/reports/bitnative_stage1_smoke.json`. This validates harness
execution, not Stage 1 efficacy; the zero tap-off exact score is a negative
measurement, not a solve or a successful research result.

## Regression receipt

Base: `2e5a78565b13a59db72059176d8708e872ce11e9`. Commands used the
checkout's `.venv/bin/python`.

* Base and Stage 1 `python -m pytest -q tests`: exit 2, the same four
  collection errors (`test_gate_split.py`, `test_hours.py`,
  `test_slice_deadline.py`, `test_talk_saved.py`). The required grow workflow
  and retained work-order JSON are absent from the base tree.
* Base `python -m pytest -q --continue-on-collection-errors tests`, exit 1:
  `80 failed, 1177 passed, 21 skipped, 47 warnings, 4 errors in 744.02s (0:12:24)`.
* Stage 1 `python -m pytest -q --continue-on-collection-errors --ignore=tests/test_micro_lab_seeds.py tests`,
  exit 1: `80 failed, 1181 passed, 21 skipped, 45 warnings, 4 errors in 528.07s (0:08:48)`.
  The separate run of the slower seed module `python -m pytest -q tests/test_micro_lab_seeds.py`
  exited 0: `11 passed, 2 warnings in 252.78s (0:04:12)`.
  The complete legacy failure/error ID sets were compared: 84 on each,
  **zero new and zero resolved failures/errors**. The continued suite included
  the initial 15 Stage 1 tests; the final separate Stage 1 test run included
  all 20, exit 0: `20 passed in 3.66s`. Thus the shared legacy suite is not
  green, but this experiment introduces no new observed failures.
* Decisive smoke: exit 0; see receipt above. All seven hand-wired capacity
  certificates and both parity reference scorers pass the unit suite.

## Disclaimer

**Assumptions.** The choices above define the otherwise unspecified utility,
tracker update, threshold offsets, rail masks, counter decay and threshold,
ranking/tie policy, residual aggregation, carry lengths, lambda intervention
and measurement denominator, checkpoint sample/count, float optimizer and
arithmetic architectures. Test 1's dimensionally mixed “within five pts ...
in steps-to-solve” is treated as an accuracy gap in percentage points and a
separately reported step ratio. The hand-wired architecture is shared, not a
random mask capacity claim. The one-epoch smoke checks plumbing, not solving.

**Alternatives rejected.** No straight-through estimator, float master
weights, gradient surrogate, scaled margins, layer-average lambda controller,
strict-only verification, or hidden-layer label oracle; these would change
one or more required rules. No dense fallback or widening to make the capacity
arm pass. No tap contribution to inference. No held-out labels in tap
eligibility or training updates. No triplicated parity edges. No full ladder
training in this acceptance build.

**What could be wrong.** Off-median thresholds can make protect margin 2
unreachable on one target side for some units. The sign bus may lose important
magnitudes or cancel conflicting evidence; sparse feasible-boundary nomination
may miss beneficial edits. Joint verification is bounded to supported pairs,
not an exhaustive combinatorial search. Shared hand-wired masks may favor
structure over learning and the deep ripple circuit may be difficult even for
Adam. Residual decisions are additive hard votes, not scaled logit margins;
other residual aggregations may behave differently. Audit/branching estimates
use a small reproducible probe, not the entire example table by default.
A single seed and epoch cannot support a verdict about generalization,
learning speed, depth collapse or viable capacity at larger scale.

**Evidence that would change the approach.** The full paired five-seed ladder,
particularly tap-off exact/carry errors, edge counts, depth parity, named
output lambda and frozen recall. If the certificate fails, investigate
capacity before learning; if the certificate passes but recall is weak,
inspect proposal/verification recall rather than widening the model; if
int4/int8 rescues the failure, test lost error magnitude as the explanation.
A corrected owner-specified formula for U, taps, counters, lambda, or carry
strata supersedes the explicitly documented conventions above.
