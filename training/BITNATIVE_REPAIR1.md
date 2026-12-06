# Bit-native repair 1

Base: `codex/bitnative-stage1 @bf8bde8`. This is the nomination-only repair
round; the architecture, utility, shared head error, tracker, vote leak,
saturation, threshold, tap eligibility, shuffle, audit probe, float control,
capacity certificate and verdicts remain stage 1 defaults.

## Flags

* R1: `--nom-band 2` (also `--nom-band`), default omitted. Raw margin
  band includes -2 through +2 in both directions. It replaces the directional
  exact-boundary requirements on child propagation and hidden nomination,
  and gates direct head evidence by that head's own margin. Rail contribution
  direction, active feasible hidden toggles, and protected output/tap margins
  still constrain evidence. A head outside the band has no local vote or
  backwards pass. The shared target error to taps remains stage 1's error
  signal, not a new edge from the main head.
* R2: `--nom-accumulate`, default off. The same signed int8 vote counters
  update on active rails over examples, with existing leak and saturation.
  Every active, direction-aligned legal single with vote at least tau commits,
  independently of top-K, exact utility, or other cells' commits. No
  unsupported swap companion or jointly verified pair is committed in R2;
  those would bypass individual threshold eligibility. Degree lock makes
  singles illegal; same-signal threshold-ready bits cannot make an
  opposite-weight pair, so degree lock plus R2 yields no commits. The
  post-commit forward is used exclusively to refresh the existing error
  tracker. Frozen audit still evaluates exact deltas and reports opportunity
  counts; the legacy `verified` column means selection for commit in R2,
  not a partial-forward verification in training. Default audit output is
  unchanged.
* R3: `--audit-inject`, default off, bit arm only. At the end of every
  positive multiple of 25 epochs, before the normal tap eligibility refresh,
  freeze weights, priorities and active taps. Use `Random(seed+1).sample`
  to select 256 distinct training indices once, independently of regular
  audit sample size and order RNG. Enumerate all legal single toggles on
  every probe example via the same exact partial-forward utility delta
  iterator as frozen recall. Sum deltas across the probe for each toggle,
  sort positive totals descending then by ascending (cell, weight), and
  commit at most 64 via the normal flip/reset ledger. Log count, mean
  frozen aggregate delta U (null if empty), legal/beneficial counts, chosen
  coordinates/deltas, and probe indices. Counts are cumulative in the
  curve (`training_flips + injected_flips = sum(flips_by_layer)`), and
  injected flips enter event cardinalities and counter reset accounting.
  This is an oracle diagnostic; frozen single-toggle gains need not add up
  to a positive joint gain. No injection at epoch 0 or 1, no training
  mechanism in Network. Tables below 256 training rows cannot supply the
  requested distinct slice; the CLI therefore rejects R3 on the complete
  ladder rather than silently changing the diagnostic. Use the existing
  decisive-add5-only `--smoke` task selection with an explicit epoch count
  for a future diagnostic run.

## Build acceptance only

Run the following with the checkout Python, using separate output filenames:

```sh
python -m pytest -q tests/test_bitnative_stage1.py
python -m training.bitnative_stage1_harness --smoke --seed 101 --epochs 1 --output /tmp/default.json
python -m training.bitnative_stage1_harness --smoke --seed 101 --epochs 1 --nom-band 2 --nom-accumulate --output /tmp/repair.json
python -m training.bitnative_stage1_harness --smoke --seed 101 --epochs 1 --nom-band 2 --nom-accumulate --audit-inject --output /tmp/inject.json
```

The JSONL curves print per-layer nominated beneficial opportunities,
selection recall, and flip/event counts. R3's one-epoch smoke must have zero
injections and match R1+R2 training behavior. Separate unit tests exercise
the injection event, ranking, positivity, limit, schedule and accounting
without training the full ladder. The default output must match the
stage-1 smoke artifact byte-for-byte.
