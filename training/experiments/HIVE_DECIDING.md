# Small-model hive deciding grid — preregistered runner

**Opt-in only.** This experiment branches from the frozen specialist cross-test
(`a66d2c3`) and incorporates the grammar generator (`0bff03b`). It uses the
existing `Tiny`, synchronous `BiVote(ortho=True)`, Route A bit states, masked
per-example answer loss, Q20 activity features and the prior calibrated linear
probe/threshold code. It does not modify or launch the organism generation
pipeline. The full grid has **not** been launched.

## Launch and resume

From the repository root:

```sh
# CPU reduced mechanics only (one seed, 20/10/5/8-step schedules)
python -m training.experiments.hive_deciding --device cpu --smoke --output /tmp/hive-smoke
# Owner launch, GPU: profile and lock first, then run the deciding grid.
python -m training.experiments.hive_deciding --device cuda --profile-only --output /kaggle/working/hive-deciding-grid
python -m training.experiments.hive_deciding --device cuda --deciding --output /kaggle/working/hive-deciding-grid
```

Open [`colab/hive_deciding_kaggle.ipynb`](../../colab/hive_deciding_kaggle.ipynb)
in Kaggle, select GPU, run its preflight, then set `RUN_DECIDING=True` in the
explicit launch cell. No code touches another session or claims a GPU by
cancelling one. If interrupted, archive your own output directory (e.g. save
as a private Kaggle dataset) and restore it before running the command again.
Checkpoint writes are atomic; body trainer state, optimizer, RNG, counters,
step, schedule and replay digest are persisted every 100 steps and at stage
boundaries. B1 is saved inside B2, not independently trained. Finished seeds
are skipped. Incomplete seed evaluation can be repeated; frozen base probes
are loaded rather than tuned again. Use a new output directory for a different
GPU/software configuration; the runner checks hardware and protocol mode.
Never load third-party checkpoints. No CUDA hardware was available to test the
notebook in this build environment; its source cells were parsed, not executed.

## Locked profile and budget convention

Three actual batch-256 mixed-stream steps, full backward and synchronous
MuON-BiVote update including NS-3, at 64 and 160, and prompt-only root at 32.
PyTorch profiler's attributed arithmetic FLOPs (2 per multiply-accumulate;
not wall time or unsupported scalar/integer/kernel operations) on Torch
2.15.0+cpu:

| Actual profiled step | Mean attributed FLOPs | 64-step equivalents |
|---|---:|---:|
| dim64 mix5 | 5,681,696,141 | 1.000000 |
| dim160 mix5 | 33,782,895,053 | 5.945917 |
| dim32 root router | 1,122,383,565 | 0.197544 |
| dim32 child router, grammar/replay | 2,802,562,765 | 0.493262 |
| dim64 grammar | 11,248,837,346 | 1.979838 |
| dim160 grammar/replay adaptation | 64,122,431,266 | 11.285790 |

One unit = 10,000 standard dim64-step equivalents. B1 matches the **gross C
base training budget**, including G0 and root, not A's 1.00 unit. Before any
training of the deciding grid, its profile fixes
`floor((6*1900 + 500*root_ratio) / ratio_160_to_64)` = **1,933** on CPU.
A-only matching would instead give **1,681**; not used. The notebook records
the profile of the actual GPU runtime before the owner launches the deciding
run; no checkpoint selection on accuracy. The CPU receipt is committed at
`hive_deciding_receipts/flop_profile_cpu.json`. Dimensions, batch, layers,
gamma .98, tau 64 are fixed. Seeds are paired 101/102/103; holdout base seed
777000. Hardware differences are not treated as comparable probe thresholds.

### Separate ledger 1 — training (per deciding seed, CPU profile reference)

| Line | Steps | 64-step-equivalent units |
|---|---:|---:|
| A dim64 mix | 10,000 | 1.000000 |
| B2 dim160 mix | 10,000 | 5.945917 |
| B1 inside B2 (not additional) | 1,933 | 1.149346 |
| C five specialists, 1,900 steps total each | 9,500 | .950000 |
| C G0 mixed | 1,900 | .190000 |
| C fast/frozen root (dim32, prompt-only) | 500 | .009877 |
| **C base gross** | | **1.149877** |
| Equal-allocation zero-overlap comparison (shared prefixes, additional suffixes) | 5 × 190 | .095000 extra |
| C grammar birth (longer sequence charged by measured FLOP ratio) | 909 | .179967 |
| C child + subsumes parent shared router reserve | 300 child + 300 parent | .020000 reserved (.014798 measured child step-equivalent cost; parent charged from balance) |
| B2 grammar/replay adaptation | 177 | .199758 |
| Optional dim160 threshold sweep | 0 | 0 |

B2 base costs ~5.171× C base. Standard specialist line charges use the specified
per-cell step allocation, not a different per-family token-length budget;
actual training FLOPs are profiled on the standard mixed configuration.
Grammar and child profiles account for longer sequences; the .02 router
reservation plus .18 specialist reservation fits +.20. The subsumes parent
uses a three-way learned head in the frozen 32-coordinate space, not a
new Tiny body. Its fixed conservative training cap is 200 million attributed
matmul FLOPs; actual projection and 300-update head costs are reported inside
the existing .02 reservation, not double-charged. If the GPU profile leaves
insufficient room for both step-300 child certification and this cap, halt
before deciding training.
Separate calibration fit lines give analytic matmul estimates for final probes;
profiling, data generation, anchor audits, pilot fitting, calibration and eval
are not disguised as body training updates. The exact empirical experiment
also pays the extra control branches: these are not charged twice to B1.
No threshold sweep is performed; nonfinite loss stops the runner, never changes
hyperparameters or exceeds the .05-unit cap. Finite loss does not prove stable
convergence at full scale.

### Separate ledger 2 — resident bytes

| Deployed object | Body bits | Packed body bytes | Route A scale/bias bytes | Token/position embedding bytes | Norm bytes | Additional head bytes | Packed total |
|---|---:|---:|---:|---:|---:|---:|---:|
| dim64 tiny body (A, each specialist, G0, grammar) | 147,456 | 18,432 | 13,824 | 77,824 | 3,584 | 0, tied | 113,664 |
| dim160 (B1/B2/adapt are checkpoints of same arm) | 921,600 | 115,200 | 34,560 | 194,560 | 8,960 | 0, tied | 353,280 |
| dim32 root or child router | 36,864 | 4,608 | 6,912 | 38,912 | 1,792 | 0, selected tied logits | 52,224 |
| Each binary activity probe | — | — | — | — | — | — | 3,856 (FP64 coef, bias, mean, std) |
| Five-way G0 scout readout | — | — | — | — | — | — | 6,760 |
| Frozen 256×32 coordinate projector | — | — | — | — | — | — | 65,536 |
| Per-leaf coordinate vector | — | — | — | — | — | — | 256 |

C depth1 = five specialist bodies + G0 + the fast/frozen root model (seven
Tiny models), five probes + scout and projector/index, 827,064 theoretical
packed numerical bytes; 4,356,792 materialized numerical bytes. Depth2 if
admitted = + one grammar body and probe, one child router, one coordinate:
997,064 theoretical packed bytes, 5,234,120 materialized numerical bytes.
A = 113,664/678,144; B1 or B2 = 353,280/3,896,832 packed/materialized.
A successfully regrouped parent adds a 1,304-byte FP64 projected head (including
feature normalization) and a 256-byte parent coordinate, only to the active
Suite 2b resident payload. Its projection and head inference FLOPs are charged
on each actual traversal. Failed candidates are excluded from deployed
residency but their training and gate-audit costs are recorded.
No duplicated LM head. Retained candidates/control checkpoints and replay
buffer are storage, not deployed resident bodies; version table metadata,
Python object overhead, temporary activations, CUDA allocator and optimizer
state are outside numerical payload. The dispatch table and all numeric
entries are enumerated in each result. **The existing forward backend
materializes affine binary weights as floating tensors; packed numbers are
an idealized one-bit representation, not measured GPU RAM or packed kernel
throughput.** No floating master body is trained: bits are updated by the
existing evidence-counter trainer; row scales, norm and embeddings remain
floating parameters as in the existing micro lab.

### Separate ledger 3 — inference

Every evaluated arm gets its own FLOP total. C breaks down actual prompt
router, G0 scout, first specialist, runner-up, G0 witness and child router
forwards, plus probe matrix multiply cost. Prefill activity is extracted
from the first specialist forward, not an additional specialist forward.
C ratios use A's actual free-running solve on the identical panel as the
one dim64 **cell evaluation** denominator; also report literal single
prefill-forward ratio (since full answer generation repeats forwards).
FLOP convention counts dense matrix multiplications including attention and
tied logits; it does not pretend to measure native bit hardware speed or
integer activity accounting. Budget at 58% firing expects 58 extra
specialist solves per 100 prompts, up to 58 third witnesses (incremental
.58–1.16 equivalent solves) and 11–13.4 wasted correct-cell escalations per
100 correct-cell prompts. Report counts, measured wasted rate numerators and
correct-cell traffic, not retrospective threshold tuning.

## Panels, cascade and births

- Canonical marker-stripped prompt SHA-256 buckets 0–1 calibration, 2 anchor
  selector, 3 fresh anchor audit, 4–9 deciding. These are disjoint by surface
  prompt, even when family markers are removed. In the calibrated 2-by-1
  multiplication support only 1,000 distinct pairs exist; 4,096 distinct
  multiplication prompts cannot coexist with disjoint calibration. Use every
  available deciding pair (actual counts logged); 4,096 per other family.
  Standard old-task marker/neutral separator is unchanged. Stress combines
  stripped deciding examples with ambiguous common arithmetic pairs, no
  hidden family or answer enters inference. Ambiguous identical strings can
  have incompatible labels; they are legitimate stress examples, not an
  oracle-routed benchmark. The original task train streams can revisit the
  finite support; held split isolation here is calibration vs deciding, not
  a claim of zero train/test exact-prompt recurrence.
- Shared specialist prefix is 90% of its allocation; pilot probe fit with
  deliberate wrong-task positives, measure probe-accepted exact-match on
  the anchor selection split, select up to two other families within 2pp
  of anchor plus weakest other family. The final 10% updates mix 50% other
  examples (5% of full allocation). Disjoint twin uses the exact same
  prefix and steps. Anchor degradation >2pp revokes that cell and re-scores
  the retained checkpoint on fresh split. 3+ revoked at 5% kills overlap.
  The >=1pp Suite2a overlap test uses paired all-prompt accuracy difference
  (macro difference also reported). The feature verdict is calculated only
  after paired panels, not used to tune those panels or retroactively change
  Suite2b's frozen old hive.
- Frozen root = one dim32 three-block prompt-only fast-router model plus
  dispatch table, not two separately trained routers. Temperature calibrated
  on marked/stripped calibration data; `fast_dispatch_confidence_min=0.85`
  remains fixed. Low-confidence G0 activity readout narrows primary/runner-up.
  Every specialist probe learns deliberate wrong-task positives even when a
  wrong cell happens to answer correctly; threshold fit uses the prior
  strict correct-anchor 10% false-flag cap. If no correct anchor exists (as
  in smoke), task-mismatch labels and the anchor-traffic cap give a defined
  operating point. On rejection run runner-up; any answer disagreement calls
  G0 as witness, check inverse validity under each proposed family only.
  Both rejected: G0 delivers if its answer inverse-validates for a candidate,
  otherwise withhold and log novelty. No answer key is used to route or
  select a model. Resolver checks are task-specific verification only, never
  generation of answers from the oracle. Grammar has no deterministic inverse
  checker for open lexical slots; use agreement of witnesses/accepted probe.
- Root and old body weights never retrain. Replay store is exactly 500
  examples from the first two actual training minibatches per specialist.
  Child and incremental B2 receive the same 50% replay, 50% grammar stream.
  Grammar classifier is evaluated on prompt-only unlabeled calibration and
  test rows; evaluator alone knows family. `router_birth_error_max=0.15`
  at step 300 (smoke step 5), measured on balanced new/old cert rows. Child
  also self-verifies new-family anchors on the separate anchor split. Failed
  admission leaves index root-only, with the usual rejection/G0 fallback;
  >25% certificate error kills child. Never retrain a frozen router. Index
  versions contain immutable dispatch tuples with frozen hashed coordinates,
  depth cap 3, single birth slot. Selecting earlier version must reproduce
  **all** Suite1 route traces; tested in every seed.
- **Concrete Suite 2b subsumes event:** after the Grammar birth attempt and
  before the deciding Suite 2b panels, select two leaves linked by an earned,
  non-revoked overlap edge (prefer mutual arithmetic overlap on shared
  support). If none is live, stage the candidate but fail the eligibility
  gate. Hold the single incubation slot throughout the parent birth and audit.
  Train a three-class projected parent (child A, child B, reject) for 300
  updates at batch 256 (five in smoke), reusing the frozen coordinate
  projector. Fit on calibration prompts, matched arithmetic surfaces with
  distinct task markers and answers, stripped outsider negatives, and stored
  replay rows in canonical buckets 0–1. Freeze the head before certification.
  Candidate index remaps the two root slots under the parent, increasing their
  depth by one. Both the primary **and** runner-up proposals traverse it when
  applicable; the parent's predicted child order changes real routes, and
  rejection substitutes the next outside-ranked root candidate. The frozen
  root/old specialists/grammar child are never updated.
- Gate the candidate in a private staged index using fresh bucket-3 child
  anchors, matched-surface hard negatives, and actual stored specialist
  replay rows restricted to bucket 3 (disjoint from fit and deciding panels).
  Replay *all* active leaves and siblings (including Grammar when admitted)
  through the real root, scout, parent, probes and resolver. The event must
  have <=15% direct certificate error per class, <=15% grouped-child anchor
  routing error, <=2pp anchor EM and routing degradation for each live leaf,
  <=15% false acceptance for each outsider hard-negative family and actual
  root route (and <=2pp added root false acceptance). Require actual evaluated
  leaf-path coverage, parent traversal for both grouped children, and actual
  stored-replay path coverage for every old specialist. Every audit runs even
  if a prior check fails. Publish only if all checks pass; otherwise the prior
  index stays active. In either case re-execute all prior audit routes after
  rollback and assert identical trace, chosen/runner, answers and cost; if
  committed, verify live routes also exactly match the staged certificate.
  Record `suite2b.subsumes` as `completed_cleanly` or `failed_rolled_back`,
  every gate and its counts, version numbers, and before/candidate/rollback
  trace digests. `subsumes_event.json` and `subsumes_traces.json` are independent
  receipts. The event's audit inference is a separate ledger line, not mixed
  into the deciding depth-2 panel denominator. The original decision bars
  remain unchanged.
- Results: all requested bars fixed as in brief, kill precedence. Report
  per-seed differences, mean, sample SD, and two-sided 95% Student-t interval
  (df 2 with 3 seeds; interval undefined for smoke). Aggregate uses arithmetic
  mean of paired-seed estimates. Admission is per seed. Feature-level verdicts
  remain separate from design-level ones. The smoke's individual bar labels
  are diagnostics only, never a hypothesis test.

## Smoke/checks

See `hive_deciding_receipts/smoke_summary.json`, calibration and birth
receipts, plus route traces. CPU only, seed 101, 20 global steps, B1 scaled
checkpoint 3, 10 specialist/G0/root steps, 5 child steps, 8 grammar steps,
one B2 adaptation step; 12 test rows per available family. These very
undercooked models exercise mechanics, not the earlier accuracy claim. No
full deciding seed was trained. The new concrete subsumes line in the clean
smoke was **failed_rolled_back**, ADD/SUB under `parent-add-sub`, prior v1,
candidate v2, active v1. All six live families traversed the frozen root on
309 audit rows, including 166 stored replay rows and 36 matched-surface
rows. Both grouped-child certificates passed (0/24 errors each), all six
anchor and root-path checks passed, but reject was 37/106 false accepts
(34.91%), MUL 32/46 (69.57%), COPYREV 5/24 (20.83%), exceeding the fixed
15% bar. The candidate route digest differed; prior and rollback route,
answer, and cost traces matched exactly. Failed candidate was not deployed.
The earlier Suite 1/2a/2b C deciding-panel smoke metrics remained identical.
 All raw accuracy numerator/denominator,
routing, rescue, harm, overlap, rollback, birth, grammar critical accuracy,
retention and compute outcomes are represented. Uncertainty is null with
one seed, not an invented CI. A smoke may have zero observed rescues; counts
are not manufactured to make the smoke pass.

Verification: new test file 11/11 passed (including successful and failed concrete parent dispatch through the cascade with controlled model outputs); legacy `test_micro_lab*` 158 passed,
1 failed (hard-coded uncalibrated mix digest; original untouched cross-test
branch independently reproduced the same actual `284961dd69db...` rather
than expected `f0df9177154d...`, so not caused by this implementation).
Full collection blocked by four pre-existing missing-file errors in
`test_gate_split`, `test_hours`, `test_slice_deadline`, `test_talk_saved`.
No unrelated repo fixes or generation-path changes made.

## Disclaimer

Assumptions: 1 unit = 10,000 dim64 steps; B1 matches C base cost including
G0/root, not A; root and fast router are one frozen prompt model; 5% is
inside each 1,900-step budget, and the new family is charged on actual
longer-context FLOP-equivalent steps. The dim160 trainer remains the same
and no sweep was necessary for the smoke. Decision compute is normalized to
one complete dim64 solve; literal forward counts are also reported. All
thresholds for deciding pilots, probes and birth are fit in the running
environment on non-deciding panels. Rejected alternatives: copying old
thresholds, oracle routing, overlap trained after inspecting deciding results,
separate B1 training, silently repeating multiplication rows to claim 4096,
and unlimited adaptation, router threshold sweeps or GPU attempts. What could
be wrong: mixed-stream profile is not the exact FLOP total of each family;
CPU/GPU operator coverage and numerical behavior can differ; ideal packed
bytes are not actual binary hardware residency; opposite-label ambiguity
is intrinsically unresolvable from text; smoke results are dominated by
undertraining; the projected parent is a small learned readout, and one gated
two-leaf regroup is not a general learned depth-3 hierarchy. Evidence that would change the approach:
GPU profile mismatch or budget overrun, instability within the capped sweep,
held/calibration leakage, failed resume/rollback digest, actual measured
native-bit residency/latency, and the paired deciding results themselves. No
post-run bar movement is allowed.
