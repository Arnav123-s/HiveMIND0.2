# Smoke verification — 2026-12-07

## Reproduce

Executed on CPU (PyTorch 2.15.0+cpu, Python 3.13). Hugging Face HTTPS
was denied by the cloud network proxy (HTTP 403 CONNECT), so the
original AG News distribution was retrieved from
[CharCnn_Keras/data/ag_news_csv](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv)
via raw.githubusercontent.com. Parsed counts: 120,000 training and
7,600 test articles. This is real AG News, not synthetic data.
The CSV and Hugging Face byte strings were not independently compared.

```sh
python -m training.experiments.bit_picture.run \
  --out /tmp/bit-picture-smoke --csv-dir /path/to/ag_news \
  --steps 220 --batch 4 --eval-batch 8 --width 32 \
  --train-size 256 --test-size 40 --directions 16 --frequencies 16 \
  --threads 1 --log-every 50 --checkpoint-every 50

python -m training.experiments.bit_picture.run \
  --out /tmp/bit-picture-wide --csv-dir /path/to/ag_news --runs bit_02 \
  --steps 220 --batch 2 --eval-batch 4 --train-size 256 --test-size 40 \
  --threads 1 --log-every 20 --checkpoint-every 50
```

Both commands exited 0. The second uses the full width 256, four
layers, 256 directions and 32 frequencies. All pictures and all
prediction/spread/total values in every trained history were finite.
All 10 reduced-grid picture matrices and metrics computed, with
40 held-out articles and 20 low-overlap queries/candidates.

## Reduced grid

| Run | 5-NN purity | Recall@5 | Effective rank / width |
|---|---:|---:|---:|
| bit lambda .05 | .150 | .200 | .077240 |
| bit lambda .20 | .250 | .200 | .082438 |
| bit lambda .50 | .400 | .300 | .080599 |
| frozen encoder .20 | .225 | .250 | .215998 |
| bit next-byte | .175 | .250 | .049653 |
| float lambda .05 | .300 | .450 | .680178 |
| float lambda .20 | .275 | .400 | .679992 |
| float lambda .50 | .250 | .400 | .665969 |
| untrained bit | .225 | .250 | .215998 |
| normalized bigram | .350 | .550 | .000514 |

Bit-picture loss endpoints and reversion event counts (220 steps,
denominator includes only flips up to and including step 120):

| Lambda | Prediction first → last | Spread first → last | Spread min–max | Reversions / eligible | Rate |
|---|---:|---:|---:|---:|---:|
| .05 | 3.79625 → 1.33845 | .63595 → .75318 | .27767–1.45392 | 629/3742 | 16.81% |
| .20 | 3.79625 → 1.21766 | .63595 → .76085 | .27767–1.39035 | 677/3741 | 18.10% |
| .50 | 3.79625 → 1.96760 | .63595 → .87598 | .27767–1.44928 | 548/3665 | 14.95% |

Frozen and untrained picture matrices were exactly identical. Every
bit checkpoint contained exclusively integer model tensors, and all
bit values were 0/1.

## Width 256, lambda .20

220 steps; 2,293,760 bit weights including predictor; 35.5 seconds of
training at CPU batch 2. Prediction 3.74316 → 34.64179 (peak 4835.478);
spread .48862 → 1.25250 (range .34945–1.46547). 215,917 flips, of which
125,049 have full 100-step follow-up and 33,748 reverted (26.99%).
5-NN purity .225, Recall@5 .300, normalized effective rank .008847.
The result is finite but shows pronounced instability and low rank,
not successful representation learning.

## Tests

- Experiment suite: `5 passed in 2.59s`, exit 0. Tests include raw
  integer outputs, both-view gradients, integer state, voting direction,
  flip censoring, finite Epps–Pulley gradients/cap, future-leak avoidance,
  frozen invariance, and exact toy metrics.
- 110-step interrupted/resumed run (stopped at step 55) and uninterrupted
  run: identical model buffers, RNG, reversion tracker, losses, metrics
  and every saved array; rerunning completed output skipped training.
- Notebook code cells compile.
- Existing repository suite attempted in addition to experiment tests:
  exit 2, collection interrupted by 4 errors in 13.44s. Base checkout
  lacks `.github/workflows/grow.yml` (test_gate_split, test_hours,
  test_slice_deadline) and
  `training/reports/retained-skills/work-order-cases.json`
  (test_talk_saved). Both files are absent from the base git tree.
  No existing test or production path was changed.

Machine-readable actual metrics: [smoke_metrics.json](smoke_metrics.json).

## Disclaimer

These tests establish executable paths and numeric finiteness, not the
hypothesis or GPU runtime. Batch 2/4 produces extremely noisy empirical
characteristic functions and the evaluation's chance Recall@5 is 25%
(5/20), not the full run's 0.5% (5/1000). Full width rank is capped at
40/256 by the smoke sample count; the baseline divides by 65,536.
Float pictures had RMS about .008–.009 despite relatively high effective
rank: the rank measure is insensitive to scale, so near-zero amplitude
can coexist with substantial rank. Bit-picture spread did not improve
in these runs and full-width prediction oscillated strongly.

Architecture details and ambiguous choices are documented in README:
Bernoulli fan-in expectation, fixed variance scale, MSE, normalized
Gaussian directions, conservative coordinate lattice cap, masked
short spans, cosine bigram overlap, encoder-only evaluation, causal
next-byte control, fixed threshold 32. We did not add a float master,
teacher, stop-gradient target, per-channel picture normalization or
learned probe. The bit path is an exact-value bit simulator, not a
packed native GPU kernel; FP16 arithmetic/FP32 retry is untested on
CUDA. The float arm uses the same block topology with continuous
nonlinearities, not literally identical activation functions.
Threshold, fixed scale, and predictor dynamics are hypotheses, not
optimized hyperparameters. If the full grid shows persistent poor
spread, near-zero magnitude or oscillation, inspect vote synchronization
and compare predictor-free or different-threshold runs as separately
labeled follow-ups; don't silently retune the agreed grid. Actual T4
profiling, multiple seeds and byte-level source equivalence would
strengthen the conclusions.
