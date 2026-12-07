# Frozen checkpoint diagnostic

**Partial progress — not a full result.**

Base: `1cf7834734cd60b312cf216fd8cc2d02f5ba8dad`.

Telemetry inert: True; 12675 observed flips in 20 updates.

Standard setup: bin-muonbivote; 2,000 steps; batch 256; dim 64; gamma 0.98; tau 64; held seed 777000; 4,096 fresh examples; sync; PWM, Kawasaki and other variants off; seeds 101 and 202 (the API's legacy None seed is not a paired-seed protocol).

| Task | Seed | Recorded flips | Measured flips | Frozen direction matches |
|---|---:|---:|---:|---:|
| add | 101 | 22347 | 154 | 90.8131% |
| add | 202 | 22583 | 145 | 90.5814% |
| sub | 101 | 19486 | 160 | 92.6049% |
| sub | 202 | 17916 | 170 | 92.3867% |

Loss changes are after minus before; negative is beneficial. Values are token-weighted cross-entropy in nats; totals are sums of negative per-flip mean loss changes, not cumulative trajectory improvements. Largest = top 10% by absolute nominated delta (ceil, stable ties), of measured events only. When partial, neither subset is the full population.

| Task | Seed | Subset | n | Nominated mean | Q1 | Median | Q3 | Fresh mean | Q1 | Median | Q3 | Fresh harm | Nominated benefit | Fresh benefit |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| add | 101 | all | 154 | 6.4135662e-06 | -0.00020038493 | -2.1491153e-05 | 0.000154152 | 3.0050343e-05 | -0.00013845739 | 1.1285358e-05 | 0.00012582168 | 0.51948052 | -0.00098768919 | -0.0046277528 |
| add | 101 | largest_magnitude | 16 | 0.00045684916 | -0.0011926082 | 0.00097196028 | 0.0014386823 | 0.00022700084 | -0.00045943333 | 0.00011012495 | 0.000869629 | 0.5625 | -0.0073095865 | -0.0036320134 |
| add | 202 | all | 145 | -6.9528966e-05 | -0.00031210157 | -3.6708683e-05 | 0.00017343788 | 2.3682524e-05 | -0.00011087688 | 2.6683602e-05 | 0.00017943112 | 0.55172414 | 0.0100817 | -0.0034339659 |
| add | 202 | largest_magnitude | 15 | -0.00030016489 | -0.001605401 | -0.00089767497 | 0.0012984219 | -0.00010078664 | -0.00038180118 | -1.0878056e-05 | 0.00035370162 | 0.46666667 | 0.0045024733 | 0.0015117996 |
| sub | 101 | all | 160 | 3.7398168e-05 | -0.00016276119 | 1.1997494e-05 | 0.00020312053 | 3.8143691e-05 | -0.00013624937 | 2.3915488e-06 | 0.00019388561 | 0.5 | -0.005983707 | -0.0061029905 |
| sub | 101 | largest_magnitude | 16 | 0.00045066666 | -0.0017198045 | 0.0011275095 | 0.0014419915 | 0.00010594162 | -0.0004404838 | 9.9636733e-05 | 0.00064548697 | 0.5625 | -0.0072106666 | -0.0016950658 |
| sub | 202 | all | 170 | -0.00011358334 | -0.000574537 | -0.00012917023 | 0.00030233464 | -7.0461237e-05 | -0.00053322117 | -3.4893744e-05 | 0.00039079492 | 0.47647059 | 0.019309167 | 0.01197841 |
| sub | 202 | largest_magnitude | 17 | 7.833017e-05 | -0.0027297536 | 0.0019812349 | 0.0028390981 | 6.447203e-05 | -0.0023952743 | 0.0013401307 | 0.003868517 | 0.52941176 | -0.0013316129 | -0.0010960245 |

## Verification and reproduction

- Exact base: `1cf7834`. `micro_lab.py` is byte-identical to that revision.
- Full suite command: `.venv/bin/python -m pytest -q tests`. Both the base and the diagnostic branch exit 2 on the same four pre-existing collection errors: `test_gate_split.py`, `test_hours.py`, `test_slice_deadline.py` (missing grow workflow), and `test_talk_saved.py` (missing retained-skill cases). No new collection errors; the full suite cannot execute past collection in this checkout.
- Targeted diagnostic and telemetry tests: 15 passed, exit 0. Two independently materialized weight paths agree exactly on every completed event. Unit replay also checks deterministic event identity, batch content and loss values, and journal restart.
- All four standard 2,000-step training runs completed. The full held-loss recomputation is running on four CPU cores; no subsampling replaces the requested evaluation. Pending losses are explicitly null in the progress JSON. At roughly 100 events/minute per core, expect several hours for the full measurement.
- For a fresh run: `python -m training.experiments.frozen_checkpoint --scratch /path/to/scratch`. It writes the complete JSON and summary under `training/reports/` only when all four cells finish. To parallelize, run each task/seed with its own `--task`, `--seed`, and `--output` (sharing the scratch directory), then run the unfiltered command to consolidate the journals. Use `--progress` with explicit output/summary paths to see a partial snapshot.

## Disclaimer

The checkpoint is after step 1000; the inclusive window includes step 1000. Each event toggles its coordinate at the checkpoint, even if this reverses the observed commit direction. The JSON records the frozen bit, actual committed direction, and their agreement. Repeated coordinates are distinct events; their held delta is identical and reused. The held set is independently seeded, not guaranteed disjoint from the training stream. The threshold crossing is not an exact proof that a flip lowers loss; nor does an isolated frozen delta capture interactions across flips or later parameter drift. Distrust the instrument if the telemetry state digests differ, the two exact loss paths disagree, the event totals disagree with telemetry, or the window is dominated by direction mismatches. Two seeds and one window cannot establish universal generalization. Losses use actual FP32 cross-entropy per answer token, accumulated in FP64 to avoid float32 sum rounding; held evaluation caches only unaffected prefix activations and recomputes every affected suffix. Baseline equality is checked for all layers; on the first fresh candidate in each layer the cached forward also matches a full forward.
