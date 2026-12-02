# Binary battery B — repair verification (2026-12-02)

Draft PR #23, branch `codex/binary-battery-b`. Arrival head
`6a92f618ab34d828ee251bf8c75620178f4c1495` already contained the repair
commit after original PR commit `263ef2e`. No implementation was redone.
The following checks were run on that head using PyTorch 2.15.0+cpu.

## Servo acceptance smoke — **FAIL**

One Torch thread, fixed existing seed, add, 250 steps, dim 64, batch 256,
initial threshold 64, default 10 layers, stagger and servo enabled,
Kawasaki disabled. All 1,728 quantized rows were included.

| Trainer | Median threshold at 250 | Rows at floor 8 | Share at floor |
|---|---:|---:|---:|
| bin-bivote | 8.0 | 1527/1728 | 88.37% |
| bin-pwm | 8.0 | 1318/1728 | 76.27% |
| bin-muonbivote | 8.0 | 1215/1728 | 70.31% |

For bin-bivote at step 100, median was 12.7674 and 6/1728 rows (0.347%)
were at floor. At step 250 the maximum was 11.8545. The prescribed EMA,
bounds and time-varying epsilon do not prevent floor collapse in these
runs. The acceptance criterion (median well above floor, small floor share)
is **not met**. No unapproved changes to gain, schedules or governor were
made to force a pass.

Reproduce from the repository root:

```python
import statistics
import torch
from training.experiments import micro_lab as lab

torch.set_num_threads(1)
for name in ("bin-bivote", "bin-pwm", "bin-muonbivote"):
    result = lab.run_cell("add", name, 250, stagger=True, servo=True)
    rows = [v for layer in result["threshold_snapshots"]["250"] for v in layer]
    floor = sum(v == 8 for v in rows)
    print(name, statistics.median(rows), floor, len(rows), floor / len(rows))
```

## Golden parity and focused tests

Independently ran the test's exact 10-step add protocol against the
unmodified parent `9fc47940a6dac2c71ef8ac25020b00dba88d0895` in a
detached worktree, omitting the new variant kwargs. Flip counts and
combined SHA-256 digests (bits uint8, counters little-endian int16)
matched all three committed golden cases:

| ortho | pwm | Flips | Digest |
|---|---|---:|---|
| false | false | 1664 | `6f30ac93cfafe3b4412b4d8de2604a30078bf6c8b309a3fc9354ed5dcff58024` |
| true | false | 1693 | `b7f918f96fbd3801a9c89c203b15a63df49122be1664ef53f1ebbeb233947d6a` |
| true | true | 1679 | `d26a81417b489621bd826bd11b44c77016d78f03d73b4df0f8e0fb48d7a4333b` |

`python -m pytest -q tests/test_micro_lab_variants.py tests/test_equal_bytes_runner.py`:
16 passed in 11.40s (exit 0).

The full `python -m pytest -q tests` command returned exit 2 with four
collection errors: three tests need the deliberately archived
`.github/workflows/grow.yml`, and one needs the absent archive fixture
`training/reports/retained-skills/work-order-cases.json`. Both paths are
absent from parent and head; all four errors are listed in
`tests/LEAN-DESELECT.tsv`. Neither archived workflows nor private fixtures
were restored.

Full suite continued past collection errors:
`python -m pytest -q tests --continue-on-collection-errors` returned
exit 1: 80 failed, 1066 passed, 21 skipped, 45 warnings, 4 errors in
533.56s (0:08:53). All 80 failing test node IDs and all four collection
errors exactly match the existing reviewed exclusions in
`tests/LEAN-DESELECT.tsv`; there were no unlisted failures.

The repository's supported `python scripts/lean_tests.py` run returned
exit 0: 1066 passed, 21 skipped, 80 deselected, 45 warnings in 512.19s
(0:08:32). No exclusion was added or changed for this repair.
