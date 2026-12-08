# Switch organization experiment

An isolated synthetic append-only voting-machine comparison. It does not import
HiveMIND training code, modify production training, start jobs, or manage Kaggle
or Colab runtimes. Python 3.10+, NumPy and PyTorch are the only runtime
dependencies; pytest is used for focused tests.

From repository root:

```sh
# Small local smoke: 5 configurations × 1 seed, 100 train + 60 held-out per phase
python -m training.experiments.switch_org.run --smoke --device cpu
python -m training.experiments.switch_org.report --output runs/switch_org_smoke

# Full canonical grid — run this yourself when ready
python -m training.experiments.switch_org.run --device auto
python -m training.experiments.switch_org.report
```

The canonical grid is five configurations × five paired seeds
(11, 23, 37, 53, 71), 1,000 sequential train rows and 300 held-out rows per
phase. Default maximum: 3,000 **accepted vote switches** over the three phases.
Unused capacity is not filled artificially. The two selector wires for columns
are fixed wiring, not votes.

### Split / resume

```sh
python -m training.experiments.switch_org.run --arms pyramid stack --seeds 11 23 --device cpu
python -m training.experiments.switch_org.run --arms columns --seeds 37 --device cuda
# Rerun the identical command to resume (or run remaining arms/seeds).
```

Use a common `--output` for jobs in the same grid. Different arm/seed pairs
may run independently; never run the **same** pair concurrently in that folder.
Every pair has an atomic `<output>/<arm>/seed_<seed>/checkpoint.json` after
each 50 examples and phase boundary, including all switches, counters, frozen
layers, threshold crossings and data fingerprint. Completed pairs are skipped
(no further training); a partial pair is reconstructed and resumes after its
last committed example. Changing data size, budget or candidate count requires
a separate output directory; mixed versions/configs or mismatched data hashes
are rejected by the report. CPU and CUDA use integer votes and identical
NumPy proposal seeds; `auto` selects CUDA if available.

`result.json` stores the complete per-job logs, final metrics, switch list,
and exact first crossing for A, B, C, C-disjoint and C-compositional.
`report.py` writes a cross-arm `report.md` and all checkpoint rows to
`metrics.csv`; partial/noncanonical results do not produce kill verdicts.

Use `switch_org_kaggle.ipynb` as a Kaggle notebook; it embeds the experiment
sources, needs no repository clone, and can run offline on a CPU or enabled
GPU. Save/download its output directory to retain checkpoints and copy it into
a later session before rerunning. The notebook does not provision, free,
disconnect, or stop any runtime.

### Focused tests
```sh
python -m pytest -q training/experiments/switch_org/test_switch_org.py
```

See [REPORT.md](REPORT.md) for protocol, smoke results, kill criteria and
limitations.
