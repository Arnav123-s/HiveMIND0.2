# AGENTS.md — HiveMIND0.2 (repo root)

Technical invariants for any agent working in this repository. Process and
governance live elsewhere; this file is only what the code and data require.

## What this is

HiveMIND: a body of small ternary (BitNet-class) models grown by
multiplication. One shared ternary DNA (t80); each cell is the DNA plus a
LoRA edit; the trunk is the average of the newest cell per line. A
generation = practise fresh tasks, keep only code-checked proven answers
as training rows, train children pulled toward the trunk, re-form the
trunk, and pass a paired gate.

## Before proposing an experiment

Check `docs/RESEARCH_SYNTHESIS.md` first — its falsification ledger is
the record of what has already been tried and killed on this body
(kernels, mergers, optimizers, training tricks), with sources. Do not
re-propose a killed line without new evidence. The owner's full
architecture is in `docs/TRUE_ARCHITECTURE.md`.

## Hard invariants

- `.github/workflows/` stays EMPTY. No CI, no hosted runners, ever.
- Model weights are NEVER committed to git. Weights live in the Hugging
  Face store `asrinna118/hivemind-cells` (private). Every run pins ONE
  store revision and SHA-256-verifies every file it loads
  (`scripts/verify_store.py`).
- `training/data/QUARANTINE.jsonl` fails closed: a quarantined row can
  never enter training. Do not weaken the check to pass a run.
- Held-out exam kinds (`training/exam_hard.HELD_OUT`) are never practised
  or trained on. Measurement code must refuse, not warn.
- Practise rows come from fresh seeds, never from exam tasks. Only
  code-checked proven answers become training rows. Web-kind rows must
  pass the strict checker (dump-style answers are rejected).
- Children train with pull 0.1 toward the trunk unless a spec says
  otherwise. Standard child config: `--pairs --layers last14
  --no-checkpoint --int8-base`.

## Tests

- Default test command: `python scripts/lean_tests.py` (the lean suite).
  Do NOT use bare `pytest` as the gate: the legacy suite has known
  pre-existing structural failures unrelated to current work.
- A change is done when the lean suite is green (0 failed) on the final
  head. Report the exact counts.

## Measurement and probes

- Probe scripts (e.g. `scripts/r2_probe.py`) compute speed from the
  trainer's end-of-run summary JSON plus log phase timestamps — never
  from sampled step records. Reports state BOTH whole-run throughput and
  training-window throughput, with the phase split shown.
- Fail closed: if the summary or log cannot be parsed, the verdict is
  "speed not measured" with the blocker named. Never estimate a speed
  the run did not measure.
- On 2-physical-core CPU hosts, pin threads to 2
  (`OMP_NUM_THREADS=2`, `torch.set_num_threads(2)`).

## Layout

- `training/` — the generation loop (`grow.py`), lineage, trunk merge,
  ternary base, exams, the gate (`grow_record.py`).
- `cells/` — the body registry (`body.json`), committed; weights are not
  here (see the HF store above).
- `scripts/` — probes, verification, regeneration, lean test runner.
- `docs/specs/` — frozen per-stage specs. A stage runs from its spec
  file, referenced by path; if the spec and the code disagree, stop and
  flag it rather than improvising.
- `kaggle/`, `colab/` — the runnable notebooks for each probe/run.
