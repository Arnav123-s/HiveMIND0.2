# J4: row regeneration for g82 (frozen spec; build only, run later)

**Objective:** regenerate a fresh, checked batch of about 800 training rows with the repo's own generator (the normal practice stage) to replace the ~786 g81 rows lost with the old repo.
**Non-Goals:** no training, no exam or held-out task, no change to the generator or the checks, no upload; this PR does not run it.
**Fake-Success:** rows from exam seeds or held-out kinds, web-kind rows that passed a loose (pre-eval_v2) check, or a row count with no manifest of where every row came from.

## What runs
`colab/regen_rows.ipynb` runs `scripts/regen_rows.py`. It is stacked on R4, whose pinned, SHA-checked body fetch it reuses.
1. **Before any download (fail closed):**
   - every network kind's check is under the strict web standard (eval_v2 answer shape, or exact file structure);
   - the quarantine file loads (`training/quarantine.keys()`, fail-closed);
   - practice draws without the held-out kinds (`without=exam_hard.HELD_OUT`);
   - every seed lies in the fresh regeneration range;
   - the only command issued is `training/grow.py practice`.
2. **The g81 body:** 25 members, each `.gguf` from the store at the verified revision, SHA-256-checked; then the ternary runtime.
3. **Shards k = 1, 2, …:** `grow.py practice --seed 18810000+k --tasks 8 --minutes 210 --level ladder --out rows_k.jsonl`, with the archived practice job's env: `HIVE_ROTATE=k`, `HIVE_TASK_SECONDS=600`, `HIVE_MEMBERS` set to the body. Shards continue until about 800 rows, the shard cap or the hour budget. A finished shard is never run twice (resumable).
4. **Rows are checked again:**
   - no row may be of a held-out kind (any found stops the run: the generator's guarantee broken);
   - every web-kind `done` row's recorded answer must pass the same answer-shape rule as the quarantine audit (`training/kinds/_common._dumped`); a flagged task-member group is dropped and counted;
   - rows are deduplicated as `grow.once` does.

## Seeds
**Fresh range:** `18_810_000 + k`, k = 1…999. It is outside every existing range:
- generation practice, `10_000_000 + gen·100 + shard`, below `10_100_000`;
- exams and the gate, `20_000_000` and up;
- dreams, `30_000_000` and up;
- the R2 probe's `19_990_001` and `29_990_001`.

Practice tasks are never an exam's: seeds from ten million up, by the generator's own rule.

## Outputs (working dir, default `/content/regen`)
- **`rows.jsonl`:** the checked, deduplicated rows, unstamped. `grow.py gather` stamps them with the generation that takes them in.
- **`manifest.json`:**
  - rows by kind and by type;
  - tasks practised and confirmed by shard, and the seeds used;
  - the checker version (eval_v2 plus the repo commit), the store revision, the held-out kinds excluded;
  - rows dropped and why, and timings.
- **`report.md`, `logs/`.**
