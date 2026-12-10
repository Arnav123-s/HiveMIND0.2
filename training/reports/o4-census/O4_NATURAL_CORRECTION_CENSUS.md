# O4 — prospective natural-correction census instrument

**Commission result: PASS_CENSUS_PILOT_NOT_SCORED.** Gate 0 passed before census capture.
The registered first seed batch alone furnished 3,998
prospectively selected fixing events, 3,891 observed
natural first losses, and 962 with at least one
reverted switch. No eligibility was loosened and no additional seed batch
was used. This is a design/routing pilot, not a scored restoration result.

**Main design finding:** 2,929/3,891
(75.28%) complete admitted
natural losses have r=0. Under deterministic native inference their
immediate switch-value overwrite is an identity. Even perfect recovery
of every nonidentity event would cover only
962/3,891
(24.72%) of this pilot
population. This fires the continuation-state routing trigger. It does
not refute the possibility of a useful retrievable correction object.

## 1. Certified source and entry gate

- Trainer: `3b1df6c7f1ecba47771de0b1d8e84e6b272ccf9d`; configuration
  bin-muonbivote, 64 width, batch 256, 2000-update schedule, gamma
  **0.98** (float hex 0x1.f5c28f5c28f5cp-1), tau64, sync,
  ordinary 8-bit evidence, no kawasaki, CPU Torch 2.15.0+cpu.
- Capture manifest SHA-256 `eec06f8b9c212a425656476ee18c0e05c92249e6062c568e4718587d789f6a42`. The executable
  observer, Gate0 and trainer source are hashed in the frozen manifest.
- Gate 0 calibrated the real audited add seed101 step32 checkpoint.
  Native `install()` plus readback on all 147,456 switches; identity wrote
  147,456 values, realized zero edits. Untouched, install-only and
  identity-write arms matched native outcomes and continuation hash.
  The natural 722-switch update was cold serialized and decoded
  (4,344 literal bytes), then checked on actual state and next update.
  No training change or behavioral benefit is claimed by this fixture.
- Gate 0 complete state hashes:
  step32 `dcbb5bdf72b4ae217284aa5502d281b2c76658cc723bceb6175ed4e3ff4bc5c9`;
  the exact continuation fields, prediction bytes, logits hashes and
  gamma checks are in `gate0.json`.
- **Independent full-window stock control PASS**: unpatched add seed810000,
  1,100 updates, native endpoint digest
  `521a24c15fa9e65d669cc4bda22667e0a5a3c9d45193307c99efddedd26229df` identical to observer-driven
  run; separate global Python RNG digest also equal, 135.273s.
- At each observed committed state, evaluation occurred after native finish
  and installed-weight readback; before/after native state fingerprints
  and Python RNG were identical. The observer was a subclass/hook on
  unmodified native trainer source.

## 2. Registration, population, and funnel

Four trajectories completed in batch 1: add810000, sub810001,
add810002, sub810003. Each uses step zero through 1100 inclusive on the
native 2000-step schedule. Panel is 64 distinct deterministic native
held-set examples per task, seed 884211, natural greedy no-padding
prompt-length groups, exact answer including native termination.
One target per fixing commit (first panel index wrong before and right
after) is recorded *at birth*, before future outcomes. Admissions in
registered trajectory order cap fix steps at four across seeds.
The first subsequent wrong answer is loss; no-loss cases are right
censored at the endpoint. Each candidate has a unique event ID;
recurrent target births are new events, not new independent subjects.

- 4,400 commits; 281,600 panel target-transition opportunities
  (281,856 native case reads including step zero).
- 13,501 actual wrong-to-right fixing events; 3,998 commits with
  a prospective primary target; 9,503 other births retained.
- 3,998 admitted (zero rejected at relative step cap). 13,278 all
  observed first losses, 223 all right-censored fixes. Of admitted,
  3,891 first losses, 107 right-censored; 3,888 available one-commit horizon.
- 1,772,453 realized switch flips recorded on all 12 grids. No empty
  fixing deltas in the observed event population.
- 3,891 distinct complete admitted event IDs, 251 distinct
  trajectory-target pairs, 128 distinct task-target prompts; not 3,891
  independent behavioral cases. Max relative fixing step cluster 4;
  max relative loss step cluster 11 across trajectories, 6 within one.
- First 256 complete admitted histories (frozen order) all on add810000,
  steps 8–278 at acquisition, 42 distinct targets. Max fix cluster 1
  and loss cluster 4. This proves capacity for 256 distinct histories,
  not seed diversity. The sample is a one-seed early pilot, never a
  scored B cohort. It has 237 identity and 19 positive-r losses.

| Trajectory | Admitted fixes | Complete losses | r=0 | r≥1 |
|---|---:|---:|---:|---:|
| add810000 | 1,012 | 987 | 768 | 219 |
| sub810001 | 1,003 | 973 | 690 | 283 |
| add810002 | 1,008 | 982 | 751 | 231 |
| sub810003 | 975 | 949 | 720 | 229 |

| Population | Births | Observed first losses | Censored | r=0 | r≥1 | Median age | Max age |
|---|---:|---:|---:|---:|---:|---:|---:|
| admitted | 3,998 | 3,891 | 107 | 2,929 | 962 | 3 | 367 |
| all_births | 13,501 | 13,278 | 223 | 9,902 | 3,376 | 3.0 | 839 |
| diagnostic_256 | 256 | 256 | 0 | 237 | 19 | 1.0 | 43 |

Reversion distribution, counts of **complete loss events**, not bit counts:

| Reverted count | All losses | Admitted losses | Diagnostic 256 |
|---|---:|---:|---:|
| 0 | 9,902 | 2,929 | 237 |
| 1 | 576 | 163 | 6 |
| 2-6 | 878 | 233 | 5 |
| 7-31 | 1,072 | 329 | 7 |
| 32-63 | 408 | 116 | 0 |
| 64+ | 442 | 121 | 1 |

Maximum r: all 383, admitted 383,
diagnostic 64. Exact unbinned counts in
`receipt.json` and `funnel.json`.

| Loss age (native commits) | All losses | Admitted losses | Diagnostic 256 |
|---|---:|---:|---:|
| 1 | 4,051 | 1,171 | 142 |
| 2-3 | 3,289 | 953 | 72 |
| 4-10 | 3,107 | 911 | 34 |
| 11-32 | 1,857 | 544 | 7 |
| 33-96 | 753 | 252 | 1 |
| 97+ | 221 | 60 | 0 |

## 3. Catalogue and independent replay

All 13,501 births are present, including non-primary and never-lost cases.
Each record addresses its actual fixing event in the raw tape; support and
absolute values are exactly recoverable from packed X0 and all committed
XOR changes. Every case's greedy prediction bytes and correctness,
native data batch digest and state/RNG hashes are retained. Sparse full
checkpoints every 64 steps plus endpoint permit full-state replay; large
checkpoint files used during execution are regenerated from the frozen
seed and code rather than all duplicated in git.

- Independent structural verifier PASS: all bits, raw prediction/label
  correctness, first failures, admissions, m/r/ages, uniqueness, stopping
  rule, and the entire funnel. Released-only verifier PASS too.
- Independently checked all 80 actual saved checkpoint payloads (including
  native endpoints), exact switch and effective-cache identity,
  state and Python RNG digests and 5,120 native panel predictions.
- Materialization PASS: 5 anchors, 277 actual native updates replayed,
  every batch/state/Python RNG digest matched, 268 unique endpoint
  checkpoint references. Replay elapsed 27.929s
  native update/batch time, 1.447s
  hashing; rerun anchor checkpoint I/O 1.197s.
- Source files: `o4_gate0.py`, `o4_census.py`, `o4_replay.py`,
  `o4_diagnostics.py`, `o4_catalogue_verify.py`, `o4_checkpoint_verify.py`,
  `o4_diagnostic_verify.py`, `o4_receipt.py` in training/experiments.
- Released replay instructions: `README.md` in this directory. Raw
  tapes and catalogue and all diagnostic outcome rows are included.

## 4. Birth-time attribution and interference

Exactly 256 complete selected diagnostic histories; actual
birth state reload verified correct, joint support reversal and single
reversal through native install with all authoritative non-switch fields
held fixed. Sorted coordinates, stop on first witnessed A; B/C require
exhaustive individual tests. Four fixed shards, 4096 single-test cap per
case (larger than maximum observed support), 1200 s/shard; no
intervention-dependent substitutions.

| Attribution | Count |
|---|---:|
| A: at least one necessary single switch witnessed | 59 |
| B: joint reversal breaks, no single reversal breaks | 191 |
| C: joint reversal preserves, no single reversal breaks (disjoint C) | 6 |
| Joint-preserved C-defining property, including overlap | 6 |
| A and joint-preserved overlap (nonmonotone) | 0 |
| Empty realized fixing delta | 0 |
| Unresolved or blocked | 0 |

115,951 single reversals actually tested (total possible
across all supports 141,574; A witnesses permit early
stop). Proven empty individual attribution 197/256
(76.95%). The literal
class C property is nonexclusive with A; both properties are reported
rather than assuming monotonicity.

Immediate chance is the recovering fraction of assignments of reverted
switches, not 2^-r except for exact-assignment probability. Exact
enumeration at r≤6. Above that, 32 IID uniform draws with replacement,
pre-drawn by diagnostic event ID and seed831177; both no-write and all-V
endpoints separately measured.

**Logical identity interference:** 2,929/3,891
full admitted losses have exactly one possible assignment, their own
wrong native state. Gate0 established identity semantics. Explicit native
no-op/overwrite confirmation in selected pilot: 237/237
exact singleton zeros; the larger pooled count is a deduction, not
thousands of independently executed interventions.

The first 32 registered heavy forks had r=0 throughout. To obtain actual
nonidentity interference economics without replacing them, the separate
**all 19 positive-r members of the same frozen 256** were registered
as a supplemental stratum before any intervention outcomes. **The whole-delta switch-value overwrite recovered 0/256 immediately** (237 explicitly verified no-op loss parents and 19 measured nonidentity overwrites), despite 250/256 whole-delta birth reversals breaking the acquired answer. In total 248/256 have exact q=0; 2 have a successful assignment witness; 6 remain unresolved for q=0. Results:

| Positive-r chance check | Count |
|---|---:|
| Registered / completed | 19 / 19 |
| Exact enumerated / MC | 11 / 8 |
| Proven zero | 11 |
| Proven positive (including forced endpoint witnesses) | 2 |
| Zero successful MC draws | 6 |
| MC zero with no positive witness (still unresolved) | 6 |
| Possible-zero upper bound | 17 |
| Exact assignments counted / IID draws | 36 / 256 |

The 8 MC cases each had 32 draws. Two showed 2/32 successes (r=11 and r=64) although all-V overwrite did not recover. The other six had 0/32 (exact one-sided 95% binomial upper 0.08937 each); these are not proof of zero.

A sampled zero is never called impossibility. See per-event exact q,
draw masks, endpoint checks, intervals in the shard reports. The
negative-capability routes are not confirmation verdicts.

## 5. Matched controls and pilot collateral

Raw direction-matching capacity feasible for 3891/3891
complete admitted losses (exact per-tensor counts and realized
directions off entire S); optional all-assignment/no-op capacity also
3891/3891.
All selected 256 feasible. This is address availability, not behavioral
equivalence of off-support sham. Actual sham random addresses are paid
by distinct registered RNG, not the trainer RNG.

Two diagnostic strata shown separately. Each panel has 64 cases including
the target. Collateral counts below exclude that target and reference the
correct non-target panel cases in the untouched natural loss state;
panel totals are repeated paired fork-case observations, **not independent
cases**. Horizon is one native commit without reassertion. No-intervention
continuation matched the actual next factual checkpoint in every executed
four-arm event.

| Stratum | Clock | Arm | Events | Targets correct | Panel correct | Non-target collateral breakage |
|---|---|---|---:|---:|---:|---:|
| positive_r_19 | immediate | install_only | 19 | 0 | 245 | 0 |
| positive_r_19 | immediate | no_intervention | 19 | 0 | 245 | 0 |
| positive_r_19 | immediate | overwrite | 19 | 0 | 246 | 7 |
| positive_r_19 | immediate | sham | 19 | 1 | 242 | 9 |
| positive_r_19 | horizon | install_only | 19 | 7 | 268 | 57 |
| positive_r_19 | horizon | no_intervention | 19 | 7 | 268 | 57 |
| positive_r_19 | horizon | overwrite | 19 | 9 | 273 | 54 |
| positive_r_19 | horizon | sham | 19 | 6 | 274 | 53 |
| primary_32 | immediate | install_only | 32 | 0 | 55 | 0 |
| primary_32 | immediate | no_intervention | 32 | 0 | 55 | 0 |
| primary_32 | immediate | overwrite | 32 | 0 | 55 | 0 |
| primary_32 | immediate | sham | 32 | 0 | 55 | 0 |
| primary_32 | horizon | install_only | 32 | 3 | 59 | 46 |
| primary_32 | horizon | no_intervention | 32 | 3 | 59 | 46 |
| primary_32 | horizon | overwrite | 32 | 3 | 59 | 46 |
| primary_32 | horizon | sham | 32 | 3 | 59 | 46 |

Paired count differences, not proportions or independent confidence
intervals (single trajectory):

| Stratum | Clock | Overwrite − no intervention | Overwrite − sham | Events with collateral exceeding both |
|---|---|---:|---:|---:|
| positive_r_19 | immediate | +1 | +4 | 3 |
| positive_r_19 | horizon | +5 | -1 | 3 |
| primary_32 | immediate | +0 | +0 | 0 |
| primary_32 | horizon | +0 | +0 | 0 |

Survival is immediately correct AND correct after the native commit.
First32 overwrite survival = 0/32;
positive-r supplement survival =
0/19.
Raw post-horizon correct counts include spontaneous natural recoveries;
they are not credited to overwrite without the matched control contrast.

## 6. Fork economics (measured)

Per-operation timings from actual native diagnostic forks; aggregate
elapsed worker time and call-weighted mean, not a claim of additive
wall-clock phases. Chance sweep includes its nested write/inference
operations. Panel-group inference exactly preserves the native full
panel's group shape/order, and full panels are used for arm comparisons.

| Phase | Calls | Total seconds | Mean ms/call |
|---|---:|---:|---:|
| chance_enumeration_or_mc | 51 | 1.923 | 37.714 |
| deserialize | 563 | 9.772 | 17.358 |
| fork | 767 | 9.731 | 12.687 |
| inference_full_panel | 408 | 13.107 | 32.125 |
| inference_native_length_group | 117,264 | 641.780 | 5.473 |
| install | 233,163 | 43.276 | 0.186 |
| io_read | 563 | 0.750 | 1.332 |
| native_next_update | 204 | 22.134 | 108.499 |
| next_batch | 204 | 1.222 | 5.991 |
| readback | 233,316 | 130.133 | 0.558 |
| state_validation | 767 | 7.496 | 9.774 |
| write | 233,112 | 10.005 | 0.043 |

Actual diagnostic read I/O: 1,918,558,793 bytes.
Worker wall seconds: 302.76, 211.51, 211.22, 219.94;
peak per-process RSS MiB: 355.00, 351.89, 352.91, 353.17
(includes Python/PyTorch/runtime; not incremental per-fork memory).
All diagnostic worker exit codes: 0, 0, 0, 0.
Four prospective capture elapsed times and separately measured checkpoint
write/evaluation/hash costs are in each trajectory receipt. The 27 ms
capability-audit fork number was not treated as total restoration cost.

## 7. Routing trigger receipt

The numeric 25% threshold for the previously qualitative “substantial
positive-r zero” trigger was registered for **pilot routing only**, after
raw r census and before intervention results. Exact chance cutoff six
and MC32 registered before arms. No thresholds decide a scored B claim.

| Trigger | State | Evidence |
|---|---|---|
| empty individual-switch attribution >50% | **FIRED** | 197/256 proven no necessary individual switch; possible upper 197 |
| r=0 >50% natural-loss population | **FIRED** | 2,929/3,891 = 75.28% |
| substantial proven positive-r q=0 (>=25% pilot supplemental stratum) | **FIRED** | 11/19 exact positive-r zeros; possible upper 17; MC zero draws 6 |
| overwrite collateral exceeds both controls | **NOT_FIRED** | See the four-arm rows and per-event excess count below; totals use the same pre-loss guard panel. |
| nonpositive net panel despite recovery | **FIRED** | See paired net count contrasts and actual target improvement; common spontaneous recoveries do not qualify. |
| large r tail exceeds exact chance enumeration budget | **FIRED** | 566 pool losses with r>6; 8 in pilot; pooled max 383 |
| census shortfall or missing event histories | **NOT_FIRED** | 3,998 screened, 3,891 complete, 0 blocked diagnostic IDs. |

Class C as defined by joint-preservation is separately reported, not an
eligibility filter or a previously agreed numeric kill line. The revealed
major limitations are coverage and absence of individual-switch
necessity; pursue whole-delta and continuation-state ladder on fresh
registered discovery trajectories, never redefine this cohort.

## 8. Tests and limitations

- Gate 0 executed PASS; native stock 1100-step replay PASS; structural,
  checkpoint, diagnostic ledger and released structural verifiers PASS.
- Nine independent catalogue/diagnostic verifier unit fixtures passed. Full
  repository pytest collection BLOCKED by four existing missing artifacts
  (test_gate_split, test_hours, test_slice_deadline,
  test_talk_saved), independently reproduced on certified base;
  verbatim logs filed. No full-suite pass claimed.
- The diagnostic sample was entirely one early trajectory with repeated
  targets. No seed-level statistical inference and no confirmation
  restoration gate has been run. No deployment or storage compression
  conclusion follows.
- Measured support and values are sufficient to price prospective objects;
  no fitted hindsight-only object was silently selected. The census
  establishes event availability and routes further experiments, not
  which object is optimal.

## Disclaimer

Assumptions: native held-panel greedy exact-match behavior is an appropriate
registered operational observable, the fixed one-target birth rule
and step-zero observer faithfully identify first detected natural losses,
and the certified CPU configuration remains the intended trainer.

Alternatives rejected: mining old checkpoints for recoverable examples,
discarding r=0 cases, treating every candidate as independent, selecting
attributed subsets before establishing the population, random-restore
chance inferred from 2^-r, and claiming a sampled zero is a proof.
They would bias or misstate the target claims.

What could be wrong: the one-seed ordered diagnostic sample intentionally
overrepresents early updates and recurrent targets; the finite 64-case
panel and observation endpoint omit other behaviors and later losses;
chance Monte Carlo has limited precision for large r. Identity prevalence
and joint attribution may shift on new seeds/stages. Exact native
replay is certified for this source/configuration, not all processors
or training variants.

Evidence that would change the approach: a fresh multi-seed discovery
census with meaningfully different identity/interference distributions;
native write/readback or replay mismatches; an admissible richer
prospectively charged object that restores behavior and survives without
net damage. Such evidence changes the object and routing, not the exact
store mandate.
