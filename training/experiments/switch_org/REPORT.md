# Does switch organization matter? — protocol and smoke report

**Status:** build and local smoke complete; the five-seed deciding grid has
**not been run**. Do not declare a winner or a kill from the smoke.

## Fixed experiment

- 64 input bits, four answer classes; exact equality on a subset of bits, one
  unweighted vote for one class, summed over eligible switches. Lowest class ID
  wins ties (including zero votes). Accepted switches, including duplicate
  patterns, are immutable. No pruning, editing, replay of old train labels,
  initialization from rule definitions, or extra vote weight.
- One ordered train stream per phase; seeds 11, 23, 37, 53, 71 are paired across
  all configurations. For each mistaken train example, propose 128 randomly
  wired switches matching that example and voting its label. Rank proposals by
  net accuracy gain on the current phase's **seen** train prefix; break gain
  ties by summed correct-minus-wrong firing count, then proposal order. Allow
  zero gain only when signed evidence improves. At most one accepted per
  example. Candidate seeds depend only on paired seed, phase and example index.
- Every candidate is vetoed if any **currently correct** guard answer would
  change after its single vote. The guard includes all revealed phases,
  including the current one; a previously wrong guard answer can become
  correct. Final test examples are never queried for admission, routing,
  scheduling, or freezing. No guard examples are train candidates.
- Default 1,000 train and 300 held-out per phase; the latter is split into
  independent 100 guard and 200 assessment rows. One 3,000 accepted-vote
  budget for the complete stream, not 3,000 in each phase. A phase can add up
  to 1,000 votes; all arms have the same opportunities and cap. Continue to
  the end even after first crossing 90% to measure retention.
- The synthetic generator randomly places class-specific two-bit exact motifs
  across wires 1–40, with independent noise on other wires. A plants exactly
  one of four base motifs. B retains A's distribution for 70% of rows; on
  the other 30%, a class-specific second motif overlaps each base motif and
  flips its label to the next class. C is 50% disjoint (four new motifs in
  wires 41–64, no active base motif), 50% compositional (two neighboring A
  motifs active, label determined by the pair). Inactive motifs are sampled
  uniformly from the three nonmatching values. Each stratum is approximately
  class balanced; exact mixture proportions at canonical sizes. Train,
  guard and assessment use separate draws. No arm receives motif indices,
  patterns, stratum IDs or phase labels at inference.

## The five configurations

| Configuration | Organization / addition | Voting |
|---|---|---|
| 1: Multi-Scale Wide Pyramid | Three wide layers, each offering 2-, 4-, and 6-wire switches; across thirds of **each phase** the proposal histogram goes 3:1:1 → 1:3:1 → 1:1:3. | All layers share one vote pool. |
| 2: Routed Parallel Columns | Fixed seeded two-wire front selector assigns one of four domains. The first mistaken input in a domain claims its bank before switches enter it; subsequent switches use four raw nonselector wires local to that bank. | Exactly one active bank; no cross-bank firing/voting. |
| 3: Frozen Trunk + Override Stack | Five sequential layers with widths 2, 4, 4, 6, 6. A layer freezes permanently after two consecutive 50-example checks without improvement on current-phase guard accuracy. Phase change resets the plateau clock, never unfreezes a layer. | All frozen lower-layer votes skip directly to output as baseline; later layers add unit corrective votes to outvote that baseline. No priority or multiplier. |
| 4: Random Unstructured Baseline | Uniformly random four-wire **proposals** over all 64 wires; no bank, layer scheduling, or freezing. Same common acceptance learner. | One global vote pool. |
| 1R: reversed pyramid | Same three mixture profiles and layer labels, opposite chronological traversal (narrow-to-broad); all other choices identical to Arm 1. | All layers share one vote pool. |

In every case training chooses from a random proposal batch; “uniform random
wiring” means the **proposal** distribution, not accepting random switches
irrespective of correctness. Switch count charges only vote primitives; the
two fixed selector connections are separately disclosed. The stack's override
is not a weighted vote or a new activation primitive: it corrects only if its
new unit votes can overcome the incumbent margin without violating the guard.

## Measurement and decision recipe

Logs every 50 train examples (and the phase end if nonmultiple). Record
phase and cumulative switch counts; first 90% crossing checked after every
accepted switch and at phase start, not just log intervals. NR means that
the phase/stratum never crossed in its allocated stream, not zero and not a
made-up budget cost. C-disjoint and C-compositional thresholds are measured
on their own independent test strata, counting **all C switches** up to
the crossing (they are interleaved, not separate training experiments).
Train accuracy uses the seen prefix; gap is train minus assessment in
percentage points. Measure old A accuracy after B and after C, plus the
fraction of A-end correct items still correct. Report B/C guard rejections
over candidate proposals, including per-active-bank numerator and denominator
for columns. Crosstalk is false-label B/C firings per switch × A test pair;
also log fraction of B/C switches falsely firing on at least one A test
example. Winning-margin decay is A-end mean winner-minus-runner-up margin
minus current margin; signed true-class margin decay is logged separately
(positive = deterioration; wrong answers can have a large winning margin).

The automatic five-seed report applies these predeclared interpretations:
use paired differences with sample SD (seed spread), compare mean costs only
when all paired endpoints reach 90%. If one configuration never reaches and
its comparator always reaches, the former is worse for equal-cost comparisons;
otherwise unobserved ratios/differences are unresolved, not fabricated.

| Kill line | Operational evaluation | Smoke status |
|---|---|---|
| Arm 1: gap >15 pp while Arm 4 <10 pp | Both inequalities at same checkpoint, five-seed mean gaps. | Pending; random gap is also large. |
| Arm 1: reverse performs the same | All five threshold costs and both A retention endpoint paired differences within one paired SD of zero; missing thresholds → unresolved unless an observed metric already differs beyond spread. | Pending; reverse wins A but not C accuracy in smoke. |
| Arm 2: B active bank rejection >50% | Pool B proposals by bank across seeds; any active bank over 50%. | Pending; highest smoke bank 24.0%. |
| Arm 2: B switch cost worse than Arm 1 | Paired mean phase switch cost > Arm 1. | NR both. |
| Arm 2: C-disjoint costs more than Arm 4 | Paired mean phase switch cost > Arm 4. | NR both. |
| Arm 3: fails ≥20% C-compositional saving against Arm 1 | Mean paired difference stack − 0.8 × pyramid > 0 kills. | NR both. |
| Arm 3: needs >2× Arm 1 on C-disjoint | Mean paired difference stack − 2 × pyramid > 0 kills. | NR both. |
| Organization thesis: no primary arm beats Arm 4 on BOTH | Mean paired benefit in summed A/B/C phase switch costs AND both A retention endpoints exceeds one SD of each corresponding paired difference. Reverse is diagnostic, not a primary contender. If no demonstrated winner, operational thesis kill; censoring may prevent inference about true efficiency. | Pending, single seed and all costs NR. |

The paired report is generated only from all 25 canonical jobs; it lists
each criterion separately, with KILL/CLEAR/UNRESOLVED and evidence.
A CLEAR is only clearing that line, not evidence that an arm won. A
noncanonical grid is descriptive only. One paired SD is a practical
spread rule, not a confidence interval or statistical equivalence proof.

## Local smoke (CPU, no external runtime)

Command:
```sh
python -m training.experiments.switch_org.run --smoke --device cpu --output runs/switch_org_smoke_v2
python -m training.experiments.switch_org.report --output runs/switch_org_smoke_v2
```

100 train + 60 held-out (20 guard, 40 independent test) per phase, 300
maximum accepted switches, seed 11, 128 candidates. First exploratory
32-candidate smoke caught that stack and random were identical until freeze;
the final smoke below uses the explicit five-layer scale schedule and the
same 128 candidate draws for every arm.

| Arm | A held-out | B held-out | C held-out | Switches after A/B/C | A retention after B/C | C-disjoint / compositional |
|---|---:|---:|---:|---|---|---|
| 1 pyramid | 65.0% | 40.0% | 35.0% | 58/114/191 | 60.0%/52.5% | 50.0%/20.0% |
| 2 columns | 50.0% | 52.5% | 42.5% | 71/146/223 | 35.0%/25.0% | 55.0%/30.0% |
| 3 stack | 80.0% | 60.0% | 32.5% | 41/72/134 | 72.5%/62.5% | 45.0%/20.0% |
| 4 random | 62.5% | 47.5% | 25.0% | 41/97/174 | 67.5%/60.0% | 45.0%/5.0% |
| 1R reverse | 75.0% | 40.0% | 20.0% | 48/94/181 | 72.5%/60.0% | 35.0%/5.0% |

All phase/stratum thresholds were NR (no 90% crossing); the stack never
froze in these two-check phases, so separate focused tests force plateaus.
Columns' B guard rejection was 11.6% overall, but its old-A retention was
the lowest. Stack looks strongest on A and B in this tiny run but has high
false firing rates, so it is not a decisive win. The baseline also overfits
(gap 33.5/43.5/44.0 pp), meaning the pyramid gap kill isn't triggered here.
Winning margins sometimes grow even when A accuracy drops, illustrating why
signed margin and retention must accompany them. See [SMOKE.md](SMOKE.md)
for exact gaps, rejection, crosstalk and decay metrics, and
[smoke_metrics.csv](smoke_metrics.csv) for all 30 50-example checkpoints.
The smoke verifies the runnable path and paired output, not that 90% will
be reachable at full size. No extrapolation to five seeds.

### Verification

`python -m pytest -q training/experiments/switch_org/test_switch_org.py`:
8 passed (CPU). Tests cover deterministic mixture and split identity, bit 64
and tie behavior, exact guard semantics, column isolation, reversed widths,
budget/checkpoint/resume and exhaustive replay of every admitted switch on
the guard, layer freezing, and synthetic kill-line evaluation.

## Disclaimer

**Assumptions.** I interpret a “switch” as a unit vote, a budget as an upper
bound, and “held-out” as a guard plus a separate untouched assessment split.
The selector is fixed seeded wiring (not an oracle domain tag); all banks see
local copies of nonselector input wires. The order is restarted each phase
for the pyramid. Composition means a conjunction of two planted A motifs,
not a learned intermediate feature wire. Override means additional unit
votes, not priority. The test is deliberately a tiny synthetic model, not
a claim about a real neural network.

**Rejected alternatives and why.** A shared guard/test set would make guard
protection look like retention and leak test answers into the learner.
Weighted or lexicographic overrides would violate the common unit-vote
primitive. Phase-specific oracle routing would hand columns the answer
domain. Allowing each arm to use a separately tuned search or extra passes
would confound organization with optimization. Stopping at the first 90%
would deprive some arms of training examples and obscure forgetting.
Imputing 3,001 switches for every miss would invent a cost and can manufacture
comparative effects. None of these alternatives is used.

**What could be wrong.** Relative performance depends on the particular
motif size, noise distribution, guard sample size, tie break, proposal count
and architecture definitions. Guard conflicts, random search efficiency or
early overfitting may keep all arms below 90%, in which case the proposed
cost kill lines are partly unidentifiable. A random selector might fragment
rather than isolate domains. A fixed-size width schedule changes effective
capacity as part of organization. The stack may freeze too early or never
advance; a large positive winning margin can signal confident wrongness.
Five paired seeds cannot establish general equivalence or statistical
significance. Smoke is one tiny split, not evidence of the thesis.

**Evidence that would change the approach.** The full grid's threshold hit
rates, per-bank guard rejection and retention, margin/crosstalk trajectories,
and paired spread would determine whether any arm survives. If Phase A is
unreachable across arms, inspect the shared proposal learner and guard
sample before testing a newly preregistered easier motif distribution or
larger **common** proposal budget; do not retune one arm after the result.
If routing fails, a separate preregistered selector-learning ablation is
needed. If narrow-first matches coarse-to-fine beyond measurement noise,
drop the order claim; if no primary arm beats the unstructured baseline on
both criteria beyond spread, abandon the organization thesis for this
protocol. Do not infer a general law from a censored comparison.
