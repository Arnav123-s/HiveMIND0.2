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
