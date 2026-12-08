# Does switch organization matter? — protocol and smoke report

**Status:** audit amendments (protocol v3) implemented and local smoke
rerun; the five-seed deciding grid has **not been run**. Do not declare a
winner or a kill from the smoke. This replaces v2 results; do not mix v2
checkpoints or reports with v3.

**Pre-decision (before the grid):** equal retention with faster learning
**counts** as beating the random baseline. The speed win must exceed the
five-seed paired spread. Neither composition subtype nor phases mastered
adds or changes an arm-specific kill line.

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

### Audit amendment: genuine cross-bank source domains

The former selector was unrelated to the planted motifs, so calling a pair
"cross-bank" solely from its motif IDs would be arbitrary. All arms now
receive the same domain-conditioned raw input bits. Keep each seed's original
selector draw except when a wire overlaps any of the 12 planted two-bit motifs;
replace only colliding wires with seeded distractor wires. This preserves
the original motif locations, bit patterns, labels, mixture sizes, ordering,
and all nonselector bits; the two selector bits in A/B and the C compositional
stratum are the only raw input changes. C-disjoint draws remain unchanged.

For base motif `i`, A and B plant that motif only in banks `i` and
`(i+1)%4`, balanced within A/B class and stratum. Each C pair still combines
`i` and `(i+1)%4`, predicting `(i+2)%4`. Split C compositions evenly
(250 same-bank / 250 cross-bank train; 25/25 guard; 50/50 assessment):

- **Same-bank:** active bank `(i+1)%4`, where both ingredients were
  individually observed in A/B.
- **Cross-bank:** active bank `i` or `(i+2)%4`, the exclusive source
  banks of the left and right ingredient respectively. Exactly one ingredient
  had positive A/B examples in the active bank; the other was learned
  elsewhere. This gives the routed arm a real transfer challenge without
  making it impossible to add a new local switch watching both raw motifs.
  Both subtypes retain all four output classes; balance is within one row
  per pair. The subtype is assessment metadata, never a learner signal.

Only domain conditioning, new diagnostics, recoverability instrumentation,
and the thesis retention interpretation are amended. Candidate count,
budgets, guard, primitive, training schedules, and all other kill lines
are unchanged.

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
Report the same-bank and cross-bank C composition subtypes separately:
end accuracy, first 90% crossing, and per-seed cost. The pooled composition
cost remains the original Arm 3 kill-line target.
Train accuracy uses the seen prefix; gap is train minus assessment in
percentage points. Measure old A accuracy after B and after C, plus the
fraction of A-end correct items still correct. Report B/C guard rejections
over candidate proposals, including per-active-bank numerator and denominator
for columns. Crosstalk is false-label B/C firings per switch × A test pair;
also log fraction of B/C switches falsely firing on at least one A test
example. Winning-margin decay is A-end mean winner-minus-runner-up margin
minus current margin; signed true-class margin decay is logged separately
(positive = deterioration; wrong answers can have a large winning margin).

**Phases mastered (0–3, reported only):** at the phase boundary, count the
longest initial consecutive sequence A, B, C with the current phase's
held-out accuracy at least 90% and each earlier phase's *current* held-out
accuracy at least 90% of that earlier phase's own end-of-phase accuracy.
These are simultaneous conditions at the phase end, so transient first
crossings are logged but not sufficient for mastery. For instance, at C,
check both A against its A-end reference and B against its B-end reference.
Once a phase fails the joint test, later success cannot increase the count.
The recorded reference/current/minimum values make the count auditable.
This does not change any kill line.

**Raw-wire recoverability (reported only):** at each stream point and freeze
transition, assert that every raw wire can occur in at least one
structurally legal proposal mask (at any permitted width), regardless of
whether a finite random draw samples it. A common exhausted budget or a
guard rejection prevents acceptance, but does not irreversibly remove a
wire from structural proposal support. The strict architecture test
exhausts all schedule positions and reachable layers, and is explicitly
marked expected-to-fail for the two offending arms. The observed stream audit
records the first failure, wire IDs and layer.

| Arm | Strict structural invariant | Reason |
|---|---|---|
| 1 pyramid | PASS | Every raw wire remains eligible at every scale. |
| 2 columns | **FAIL from start** | Two selector wires are permanently excluded from vote masks. The gate uses their bits, but no vote proposal can explicitly watch them. |
| 3 stack | **FAIL in reachable state** | All 64 wires lose proposal support after layer 4 freezes and layer index reaches 5, even with unused budget. A forced-plateau test reproduces this; smoke did not reach this state. |
| 4 random | PASS | All 64 wires remain eligible. |
| 1R reverse | PASS | Every raw wire remains eligible at every scale. |

These are reported violations, not silently fixed or new kill lines. The
original architecture remains intact pending your decision about changes.

The automatic five-seed report applies these predeclared interpretations:
use paired differences with sample SD (seed spread), compare mean costs only
when all paired endpoints reach 90%. If one configuration never reaches and
its comparator always reaches, the former is worse for equal-cost comparisons;
otherwise unobserved ratios/differences are unresolved, not fabricated.

| Kill line | Operational evaluation | Smoke status |
|---|---|---|
| Arm 1: gap >15 pp while Arm 4 <10 pp | Both inequalities at same checkpoint, five-seed mean gaps. | Pending; random gap is also large. |
| Arm 1: reverse performs the same | All five threshold costs and both A retention endpoint paired differences within one paired SD of zero; missing thresholds → unresolved unless an observed metric already differs beyond spread. | Pending; reverse loses on A in this smoke. |
| Arm 2: B active bank rejection >50% | Pool B proposals by bank across seeds; any active bank over 50%. | Pending; highest smoke bank 16.1%. |
| Arm 2: B switch cost worse than Arm 1 | Paired mean phase switch cost > Arm 1. | NR both. |
| Arm 2: C-disjoint costs more than Arm 4 | Paired mean phase switch cost > Arm 4. | NR both. |
| Arm 3: fails ≥20% C-compositional saving against Arm 1 | Mean paired difference stack − 0.8 × pyramid > 0 kills. | NR both. |
| Arm 3: needs >2× Arm 1 on C-disjoint | Mean paired difference stack − 2 × pyramid > 0 kills. | NR both. |
| Organization thesis: no primary arm beats Arm 4 on BOTH | Mean paired benefit in summed A/B/C phase switch costs exceeds one SD of the paired cost differences AND mean retention benefit at both A retention endpoints is nonnegative. Equal retention qualifies with the speed win, as does a positive mean within spread; a negative mean is not called equality. Reverse is diagnostic, not a contender. If no demonstrated winner, operational thesis kill; censoring may prevent inference about true efficiency. | Pending, single seed; only stack hits A. |

The paired report is generated only from all 25 canonical jobs; it lists
each criterion separately, with KILL/CLEAR/UNRESOLVED and evidence.
A CLEAR is only clearing that line, not evidence that an arm won. A
noncanonical grid is descriptive only. One paired SD is a practical
spread rule, not a confidence interval or statistical equivalence proof.

## Local smoke (CPU, no external runtime)

Command:
```sh
python -m training.experiments.switch_org.run --smoke --device cpu --output runs/switch_org_smoke_v3
python -m training.experiments.switch_org.report --output runs/switch_org_smoke_v3
```

100 train + 60 held-out (20 guard, 40 independent test) per phase, 300
maximum accepted switches, seed 11, 128 candidates. Same reduced parameters
as the last smoke; v3 selector-domain-conditioned inputs require new
checkpoints. The C test includes 20 disjoint, 10 same-bank and 10 cross-bank
rows.

| Arm | A held-out | B held-out | C held-out | Switches after A/B/C | A retention after B/C | C-disjoint / composition | Same / cross bank | Phases mastered |
|---|---:|---:|---:|---|---|---|---|---:|
| 1 pyramid | 77.5% | 50.0% | 22.5% | 44/88/169 | 70.0%/55.0% | 30.0%/15.0% | 0.0%/30.0% | 0 |
| 2 columns | 65.0% | 52.5% | 22.5% | 62/119/194 | 60.0%/57.5% | 25.0%/20.0% | 20.0%/20.0% | 0 |
| 3 stack | 95.0% | 55.0% | 25.0% | 35/66/109 | 82.5%/72.5% | 40.0%/10.0% | 10.0%/10.0% | 1 |
| 4 random | 70.0% | 57.5% | 25.0% | 39/93/173 | 67.5%/57.5% | 40.0%/10.0% | 0.0%/20.0% | 0 |
| 1R reverse | 40.0% | 45.0% | 22.5% | 44/98/176 | 55.0%/45.0% | 25.0%/20.0% | 30.0%/10.0% | 0 |

Stack alone hit 90% on A (27 accepted switches) and mastered one phase.
No other target hit 90%, including either composition subtype. Columns'
same- and cross-bank accuracy both reached 20% at C end; the smoke does
not show a relative cross-bank penalty. Its B guard rejection was 7.8%
overall. All arms have comparably poor C results, and the 10-row subtype
tests are especially noisy. Stack retains more A than baseline but never
froze all layers in the smoke; the forced-plateau test demonstrates its
recoverability failure independently. Columns fail raw-wire recovery before
the first example: wires 34 and 37 are excluded (1-based IDs for seed 11).
The baseline gap is also large, so the pyramid gap kill isn't triggered
here. See [SMOKE.md](SMOKE.md) for exact first crossings, phase mastery,
gaps, rejection, crosstalk and decay metrics, and
[smoke_metrics.csv](smoke_metrics.csv) for all 30 50-example checkpoints.
No extrapolation to five seeds or kill verdicts.

### Verification

`python -m pytest -q -rxX training/experiments/switch_org/test_switch_org.py`:
**19 passed, 2 expected failures (CPU)**. The two failures are deliberately
strict raw-wire assertions (columns selector exclusion, stack terminal
freeze); tests separately establish the exact failed wires and that stack
can freeze below budget. Tests cover all five seeds' actual source domain
membership and composition balance, repeated runs' split identity, guard
replay, resume identity including diagnostics, simultaneous mastery and
first joint failure, and the equality-with-speed decision rule. The notebook
embeds the amended package; its code cells were compiled and checked against
the source. No full grid or remote notebook was run.

## Disclaimer

**Assumptions.** I interpret a “switch” as a unit vote, a budget as an upper
bound, and “held-out” as a guard plus a separate untouched assessment split.
The selector is fixed seeded wiring (not an externally supplied phase or
class ID); A/B motif examples are explicitly conditioned on the selector
domains to give same/cross-bank compositions meaning. All banks see local
copies of nonselector input wires. The raw-wire audit refers to mask
support, not guard acceptance or an exhausted common budget. The order is restarted each phase
for the pyramid. Composition means a conjunction of two planted A motifs,
not a learned intermediate feature wire. A cross-bank composition has only
one previously positive ingredient in the active bank; this tests transfer,
not impossibility. Mastery uses phase-end joint accuracy, and equality in
retention means a nonnegative paired mean at both endpoints. Override means
additional unit votes, not priority. The test is deliberately a tiny synthetic model, not
a claim about a real neural network.

**Rejected alternatives and why.** A shared guard/test set would make guard
protection look like retention and leak test answers into the learner.
Weighted or lexicographic overrides would violate the common unit-vote
primitive. Phase-specific oracle routing would hand columns the answer
domain. Allowing each arm to use a separately tuned search or extra passes
would confound organization with optimization. Stopping at the first 90%
would deprive some arms of training examples and obscure forgetting.
Imputing 3,001 switches for every miss would invent a cost and can manufacture
comparative effects. Merely tagging existing C rows with bank IDs would
not ensure that the other ingredient had actually been learned outside the
active bank. Restricting every motif to a unique bank would eliminate
same-bank pairs or confound class with subtype; overlapping two-bank motif
domains avoid both. Changing column wiring or adding a sixth stack layer
would fix a recoverability violation by changing the tested organization,
so the audit reports those violations instead. Treating a transient 90%
crossing as joint mastery could hide later forgetting; terminal joint
measurements avoid that. None of these alternatives is used.

**What could be wrong.** Relative performance depends on the particular
motif size, noise distribution, guard sample size, tie break, proposal count
and architecture definitions. Guard conflicts, random search efficiency or
early overfitting may keep all arms below 90%, in which case the proposed
cost kill lines are partly unidentifiable. A random selector might fragment
rather than isolate domains, and conditioning selector bits can provide
a useful correlation to the nonrouted arms too. Routed local copies still
allow a bank to learn the cross-bank conjunction directly, so lack of a
cross-bank penalty would not be surprising. A fixed-size width schedule
changes effective capacity as part of organization. The stack may freeze
too early or never advance; terminal freeze irreversibly eliminates all
future proposal support. Exact equality of mean retention is descriptive,
not a statistical noninferiority guarantee; a large positive winning margin can signal confident wrongness.
Five paired seeds cannot establish general equivalence or statistical
significance. Smoke is one tiny split, not evidence of the thesis.

**Evidence that would change the approach.** The full grid's threshold hit
rates, per-bank guard rejection and retention, margin/crosstalk trajectories,
and paired spread would determine whether any arm survives. The cross-bank
minus same-bank accuracy and switch cost, joint phases mastered, and
observed recoverability failures would clarify the failure mechanism but
do not alter the kill lines. If Phase A is
unreachable across arms, inspect the shared proposal learner and guard
sample before testing a newly preregistered easier motif distribution or
larger **common** proposal budget; do not retune one arm after the result.
If routing fails specifically on cross-bank cases, a separate preregistered
shared-wire or selector-learning ablation is needed. If terminal freeze
blocks adaptation, compare a capacity-preserving stack separately. Permit
the selector wires in vote masks or retain a writable layer only in a
separate preregistered arm, rather than hiding the violations. If narrow-first matches coarse-to-fine beyond measurement noise,
drop the order claim; if no primary arm beats the unstructured baseline on
speed beyond spread with equal-or-better retention, abandon the organization
thesis for this protocol. Do not infer a general law from a censored comparison.
