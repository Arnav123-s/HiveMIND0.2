# EBCN: frozen nomination recall

Base: `codex/bitnative-repair1 @0d67ff5`. The default trainer, utility,
masks, thresholds, RNG order, tracker and tap-eligibility refresh are
unchanged. EBCN is opt-in and uses no vote evidence, verification or fallback.

## Coordinates and conventions

`training.bitnative_ebcn.nominate(net, state, target)` returns one
`(cell_id, slot)` or `None`. It reads the main-output errors, propagates
integer credit/blast through adjacent main groups, applies the three hard
gates and slot gate, then selects the maximum specified lexicographic key.
Logical activations are indexed by `src // 2`; that is intentional even for
negative rails. Margins are indexed by cell ID (logical ID minus input
count). Raw input bits have no threshold margin: assign zero for ranking.
Fan-out counts distinct main listeners in `Network.children`; taps never
contribute to credit, blast, nomination or ranking.

## Deciding test

From the repository root:

```sh
python -m training.bitnative_stage1_harness --ebcn-recall --output training/reports/bitnative_ebcn_recall.json
```

No float arm, repair flags or EBCN training. This reproduces the bit CONTROL
for add5, 500 full-table epochs, seeds 202 and 101, independently. The harness
runs identical training and tap-eligibility refreshes, omitting only curve
reporting, non-mutating audits and early stopping to reach the fixed epoch.
It freezes the final weights, priorities (derived from trackers), and tap
eligibility; there are no commits during measurement.

For every wrong main-output example, the oracle enumerates ALL legal single
toggles with the existing exact frozen utility, including active tap edits.
The completion subset is tested with `Network.partial` and main-only
prediction. This intentionally differs from the nominator, which excludes
taps. Counts are example/edit opportunities, not unique weight coordinates
or the number of examples having a beneficial edit. The JSON fields
`beneficial` and `beneficial_comp` are respectively |G| and |G_comp|.
`hits` and `hits_comp` count the single nomination if in those sets;
`misses` and `misses_comp` are the unhit opportunities. `nomination_misses`
counts emitted nominations outside G. No-nomination rate is conditional on
wrong examples. Zero-denominator rates are null.

The JSON includes each seed's exact score, expected score, final weight
snapshot and digest, frozen trackers/unsolved flags, counts, rates and
`recall_by_layer` in the existing group order. Pooled rates use summed
counts, not averaging seed-level ratios. The output is atomically replaced
after each seed finishes; both workers use independent RNGs. Kill lines for
the primary (202) are Recall_all < 0.50 or Recall_comp < 0.30. The program
reports measurements without enforcing or modifying these thresholds.

## Future training (not part of the deciding test)

The separate `--ebcn` flag selects EBCN for the bit arm only. The trainer
calls `_commit` at most once per example for the single emitted edit,
otherwise makes no weight change; existing tracker/step and flip bookkeeping
is retained. Combining it with legacy repair flags or degree lock is
rejected. EBCN-off CLI output retains the existing schema.

## Frozen-state result

Both expected control scores reproduced exactly, after 512,000 control
examples each. Full per-layer counts and replayable frozen weights are in
[`reports/bitnative_ebcn_recall.json`](reports/bitnative_ebcn_recall.json).

| State | Exact | G | G_comp | Hits (both) | Recall_all | Recall_comp | No nomination |
|---|---:|---:|---:|---:|---:|---:|---:|
| 202 | 24/1024 | 74,128 | 176 | 94 | 0.126808% | 53.409091% | 906/1000 |
| 101 | 21/1024 | 78,881 | 262 | 85 | 0.107757% | 32.442748% | 918/1003 |
| Pooled | 45/2048 | 153,009 | 438 | 179 | 0.116987% | 40.867580% | 1824/2003 |

Every emitted nomination completed its example and was strictly positive
under the oracle. On the primary state, 90 hits were in output and 4 in
hidden_10; on the replicate all 85 were in output. The primary fails the
pre-registered Recall_all gate and passes the Recall_comp gate. The gate
is deliberately not adjusted: even perfect single-nomination coverage of
all 1,000 wrong primary examples would give at most 1.349018% Recall_all
because the denominator counts every beneficial example/edit opportunity.
This is a constraint of the specified measure, not a failed oracle check.

An independent direct listener-by-listener transcription agreed on all
1,024 nominations (including nulls) for each seed; every non-null result
completed the example under `partial`. No EBCN training run was made.

## Build checks

Worked example: `tests/test_bitnative_ebcn.py::test_worked_example PASSED
[100%]`; `1 passed in 0.05s`. Final targeted Stage 1 and EBCN suite:
`39 passed in 4.09s`.

Off smoke: base, new branch, and Stage 1 golden match byte-for-byte:
`09e641ca6431d257ad14672c8bf168c309cab4bf016da5dd4df485549bf5a8c2`.
The repair1 and repair1-injection smoke golden digests also match:
`819d38ec7ee0e207624b9434ba4771603098c28346b3e08c45c388153bed3ffb` and
`23a1108ed15d9a1e9b0df08683e7b44cf31a0cdfbbc65628af50251a09df7812`.

Raw full pytest in this recovered checkout cannot collect four tests/files
requiring archived workflows or data: `4 errors in 6.22s` on this branch,
`4 errors in 6.41s` on the base. The repository's documented lean command
(`python scripts/lean_tests.py`) leaves the reviewed exclusion list as-is.

- Base: `11 failed, 1196 passed, 21 skipped, 80 deselected, 47 warnings in 668.14s (0:11:08)`.
- Branch: `11 failed, 1201 passed, 21 skipped, 80 deselected, 47 warnings in 656.82s (0:10:56)`.

The failure IDs are exactly identical (10 micro-lab mix5 digest tests and
one micro-lab seed golden check), with zero new failures. The lean run
collected the first five EBCN tests; the four subsequent added tests are
covered by the final 39-test targeted run. The literal all-green full-suite
gate is not met on either branch; no unrelated fixtures, tests or golden
values were changed.
