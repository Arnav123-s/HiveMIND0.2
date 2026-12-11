# R7 — recalibrated scheduled placement during B/C

**Frozen build only.** The previous run at `bc7c077` was UNRESOLVED.
See [the recalibration note](recalibration-note.md) for the new fixture,
budget and frozen lines. No recalibrated pilot or main run has started. This is an
isolated test of the organization claim, not a change to production training.
It starts from the [original v3 CPU integer-vote harness](https://github.com/Arnav123-s/HiveMIND0.2/blob/0280e1adb7178a418d8508bb14fea0ec1e47cb54/training/experiments/switch_org/REPORT.md).
The original `switch_org` files are untouched; the runner verifies the pinned
commit, Git blob IDs and SHA-256 hashes (including `machine.py`, `data.py`,
`run.py` and the original report). The portable notebook verifies the same
pinned bytes without requiring a clone or network access.

## Notebook

Open [`r7_org_bc.ipynb`](r7_org_bc.ipynb) on a Linux CPU kernel with Python 3.10+,
NumPy and PyTorch already installed. Its first markdown and executable cells
show/print the exact frozen validity, PASS, KILL and UNRESOLVED lines from
`protocol.py`. The embedded source cell verifies the hashes and writes a new
private source directory. It does not train anything. The sole run cell is
**disabled (`RUN_R7 = False`)** until execution is explicitly authorized.
The run selects the number of seeds automatically; no grid parameters are
exposed as runtime options. Do not rerun or change the protocol after a look.

If authorized to run later from a complete checkout instead of the notebook:

```sh
# This command STARTS the calibration and, if valid, the frozen main grid.
# Do not issue it for build-only verification.
python -m training.experiments.r7_org_bc.run --execute --output runs/r7_org_bc_recal
```

The output directory must be new. No automatic resumes, seed replacements,
second pilots, floor adjustments, or extra performance looks. The experiment
uses no GPU, external APIs or production generation/workflow.

## Frozen design and accounting

- **Pilot:** excluded seed **181**, R/P/H order. It trains the same common A
  prefix and all three B/C arms as a main triple, within **288 s** (0.08 h)
  including setup, inside the hard **3,353 s** cap. Every pilot arm must
  finish within 180 s charged A-to-C wall and below 10,000,000,000 bytes RSS;
  R must pass the full learnability gate. An incomplete, invalid or over-limit
  pilot stops with UNRESOLVED; it contributes no main observations.
- **Grid:** `(191, 193, 197, 199, 211, 223, 227, 229)` if the longest charged
  pilot arm time is ≤120 s and `elapsed + 8*3*max_pilot_wall + 60 ≤ 3353`.
  Otherwise use exactly `(191, 193, 197, 199, 211, 223)` if the pilot is valid
  and `elapsed + 6*3*max_pilot_wall + 60 ≤ 3353`; otherwise stop. Projection
  deliberately charges A three times and uses the slowest measured arm.
  The first six main seeds use all six arm orders once. The additional two
  use R/P/H and P/H/R. Seeds and orders are frozen before execution.
- **Resource budget:** the coordinator pins itself and its serial workers to
  one logical CPU (model/name recorded); worker libraries are single-threaded.
  One real A training per seed, with its training time and subprocess wall
  charged to each arm. B/C restores the original immutable votes, with exact
  per-split, full-data and A switch/vote-state hash comparisons. Wall time
  includes process startup, data setup, state restoration, training and worker
  result output. The training timer includes profile construction, proposals,
  guard/prefix scoring, vote appends and width accounting; held-out assessment
  and diagnostic writes are charged in full wall time, not the training ratio. The
  coordinator samples worker high-water RSS, terminates logged cap breaches
  and obtains exact per-worker Linux `wait4` peak RSS, including terminated
  workers. Charged peak is the maximum of the common A and arm worker peaks.
  A 60 s reserve **inside** the remaining budget is for final analysis and the ledger;
  the overall cutoff prevents launching or continuing training beyond it.
  `timing.json` measures both elapsed wall and actual process/child CPU seconds.
- **Measurements:** A stays random; R/P/H differ only in width profiles.
  The full original proposal/selection primitive is shared. Each candidate
  gets its own seed, independently of arm, mistake history and selected width.
  H shuffles P's 1,000 whole row profiles separately within B and C. The
  pinned third boundaries are 334/333/333 rows. Actual 2/4/6 proposals and
  accepts are logged by third (not merely the scheduled mixture). The pinned
  data grammar is retained on 32 wires. B training has 160 exceptions
  among 1,000 rows (40 per class). Guard and assessment keep 30/100
  and 60/200 exceptions. The 6.3× distractor
  reduction (38 → 6) limits interpretation to the easier synthetic fixture;
  the test includes front-loading motif-matched two-wire proposals. It cannot
  establish late six-wire efficacy, indefinite retention or trainer transfer.
- **Inference:** exact integer score counts, four B-exception checkpoints and
  four whole-C checkpoints, averaged separately then equally weighted. Start
  scores are for validity only. Compare P−R and P−H with paired two-sided 95%
  t intervals over the chosen seed count (df 7 or 5). Validity requires at
  least 7/8 or 5/6 R seeds meeting the full learnability condition; do not drop
  the permitted failing seed from intervals. The six retention non-inferiority
  checks require **only** 95% LB ≥−2 pp; no retention mean-sign veto. The
  decision is evaluated once on all selected triples. Failed pairing,
  learnability, shared/unknown resources, or exhausted budget is UNRESOLVED.
  An isolated logged P-only wall/RSS breach may KILL despite missing final P
  accuracy, but only after all random/identity checks and with both controls
  inside the limits; no intervals from a surviving subset.

## Future run artifacts

`ledger.json` is the authoritative completion/decision record. Incomplete
ledgers cannot be used for a performance verdict. `results.json` contains
all seed/arm records, separate pilot selection, exact accuracy counts, ordinal
checkpoints, all width/profile/guard counts, first-90% crossings explicitly
marked `crossed` or `censored`, retention endpoints, hashes, t intervals and
paired ratios. `report.md` summarizes these, and `timing.json` records total
budget use. Each seed's `seed.json` and per-arm `ready.json`, phase progress,
`stdout.log`/`stderr.log`, and `result.json` retain partial-run evidence and
identify missing pairs. Nothing is silently excluded. Keep the full output
folder, not only the notebook's report cell.

## Static verification (does not run the experiment)

```sh
python -B -m training.experiments.r7_org_bc.check_build
```

The verifier checks the pinned source bytes and Git objects, compiles module
and notebook code without executing it, compares the entire generated notebook
against the source bundle, and audits the six gate fixes/frozen constants in
its ASTs. To regenerate the identical portable notebook from committed sources:

```sh
python -B -m training.experiments.r7_org_bc.build_notebook
```

Neither packaging nor static checking imports the learner or generates data.
The separate NumPy pre-flight below decodes B inputs on three non-record
seeds and checks decision boundaries on fabricated records. It never loads
the learner. Recalibrated learnability and timing remain unmeasured.

```sh
OPENBLAS_NUM_THREADS=1 python -B -m training.experiments.r7_org_bc.check_preflight
```
