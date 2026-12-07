# Bit-native discriminator: first loss of oracle completions

Base: `codex/bitnative-ebcn @6be5089`. Run from the repository root:

```sh
python -m training.bitnative_discriminator
```

The standalone diagnostic uses the existing add5 bit CONTROL and leaves the
trainer, harness and nominator unchanged. It replays 500 epochs to recover the
vote counters as well as the weights, trackers and tap eligibility (the prior
frozen report did not save the votes). Both exact scores and all saved state
fields match before intervention. The shuffled training RNG is advanced through
those 500 epochs, then continued without resetting it.

## Protocol

Shuffle all frozen wrong rows with `Random(seed + 1)`; enumerate the existing
positive-utility single-toggle oracle's main-output exact completions. Greedily
choose the bit completing the most currently wrong sampled rows while preserving
all earlier enrolled rows, with seeded order breaking ties. Commit it once using
`_commit` (including its normal vote reset). Enroll at most 64 distinct rows;
verify each is exact and its recorded bit holds before ordinary training starts.
Only compatible completions are enrolled; do not count setup attrition as training
losses. Neither seed admitted a second distinct bit without breaking the cohort.

Continue for exactly 200 full-table epochs (204,800 updates), no audit injection,
EBCN, repair flags, or early stopping. Check pending rows after each atomic
`train_example` that commits a main edit, using tap-off exact correctness. Record
the first loss only and its bit value, even if the row later recovers. Copy the
loss-time weights before the next update. Select up to 32 losses uniformly with
`Random(seed + 2)` after observation, and force only the corrected bit on an
isolated loss-state copy. Collateral counts exact correct-to-wrong and
wrong-to-correct transitions over **all 1,024 rows**, including the focal row.
Zero-denominator rates are null. The continuation never sees restore edits.

## Results

Full row-level records, setup counts, loss times, restore measurements, and
all 200 epoch records: [`reports/bitnative_discriminator.json`](reports/bitnative_discriminator.json).

| Seed | Frozen exact | Oracle-eligible wrong rows | Tracked | Exact after setup | Distinct edits | Exact at epoch 200 |
|---|---:|---:|---:|---:|---:|---:|
| 202 | 24/1,024 | 124/1,000 | 32 | 32/1,024 | 1 (cell 96, slot 2: 0→1) | 26/1,024 |
| 101 | 21/1,024 | 85/1,003 | 29 | 29/1,024 | 1 (cell 88, slot 2: 1→0) | 5/1,024 |

| Seed | All losses / tracked | REVERTED / losses | HOLDS-BROKEN / losses | Restore recovery | Mean correct→wrong | Mean wrong→correct |
|---|---:|---:|---:|---:|---:|---:|
| 202 | 32/32 | 0/32 (0%) | 32/32 (100%) | 0/32 (0%) | 0.0 | 0.0 |
| 101 | 29/29 | 29/29 (100%) | 0/29 (0%) | 0/29 (0%) | 0.0 | 0.0 |
| Pooled (descriptive) | 61/61 | 29/61 (47.54%) | 32/61 (52.46%) | 0/61 (0%) | 0.0 | 0.0 |

Every tracked loss was restored/tested (both cohorts fit the cap); no censored
rows. All 32 seed-202 losses occurred at epoch 1, update 1 (absolute step
512,001); all 29 seed-101 losses occurred at epoch 1, update 3 (step 512,003).
Independent full forwards at those exact steps confirmed the classifications and
restore results. At setup, all 24 and 21 previously correct rows respectively
became wrong, and the 32 and 29 new rows became correct; this is separate from
the tracked training losses.

**Reading:** 202 directly exhibits H2. 101 exhibits H1 by the bit-value
criterion, but restoring that bit recovers nothing, so reversion alone is
insufficient to explain those losses. The local completion depended on other
network state as well. For these cohorts, merely preserving or restoring the
nominated bit is not a sufficient fix. The pooled proportions are example
counts, not independent estimates of how often bits revert: there are only two
distinct corrected bits and two simultaneous loss events.

## Build checks

- Frozen state exact scores 24 and 21, both 512,000 steps; weight digests,
  trackers and tap eligibility match the prior frozen report exactly.
- Two independent 200-epoch continuations per seed from the replayed full
  states yielded byte-identical JSON: SHA-256
  `6d7ad23af97669ec424e0d10885fb305c1ed19f12a1e54ab0402a070adeba4d6`.
- Final targeted Stage 1, EBCN, discriminator suite: `47 passed in 3.54s`
  (exit 0). Tiny construction checks first losses even if subsequently recovered,
  both collateral directions, non-mutating restores and unchanged control updates.
- Raw `python -m pytest -q tests`: exit 2 on both base and branch, same four
  collection errors (`test_gate_split.py`, `test_hours.py`, `test_slice_deadline.py`,
  `test_talk_saved.py`) from missing archived workflows/data.
- Repository lean suite (`python scripts/lean_tests.py`, unchanged exclusions):
  base `11 failed, 1205 passed, 21 skipped, 80 deselected, 47 warnings in 738.87s
  (0:12:18)`; branch `11 failed, 1212 passed, 21 skipped, 80 deselected, 47 warnings
  in 752.23s (0:12:32)` (exit 1 each). All 11 failing IDs match exactly: ten
  micro-lab mix5 golden digest tests and one micro-lab seed golden test. The
  lean branch run collected seven new tests; the eighth is included in the final
  targeted run. Zero new failures; literal all-green full suite remains blocked
  on both branches. No unrelated fixtures or golden values changed.

## Disclaimer

Exact means main-output equality, not margin utility or tap voting. The oracle
uses the existing positive-utility definition; other exact but nonpositive edits
are outside its scope. Greedy compatibility selection favors edits completing
many rows at once and is not an unbiased sample of all possible completions.
Shared bits, common loss steps, two seeds, and the destructive initial setup
limit generalization. Classification uses the bit value **at the first wrong
online-update boundary**; it cannot establish causal order within a multi-edit
update or detect transient errors inside that update. HOLDS-BROKEN restore is
necessarily a no-op; a failed REVERTED restore establishes only that setting that
one bit is insufficient at loss time, not that it never mattered. Zero collateral
in exact correctness does not imply unchanged erroneous output vectors. Distrust
the instrument if independent full forwards disagree with oracle completion or
loss-state restore, the freeze digests/scores or deterministic reruns disagree,
observation changes control updates, or a broader set of independent corrected
bits yields materially different proportions. Do not extrapolate the pooled
split as a population rate from these two cohorts.
