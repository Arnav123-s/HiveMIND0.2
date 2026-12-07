# AG News: bit-picture objective

Independent experiment; not invoked by the HiveMIND production training path.

## Run

From the root of the repository, with PyTorch, NumPy and Hugging Face
`datasets` installed:

```sh
python -m training.experiments.bit_picture.run --out /kaggle/working/bit-picture-results --device cuda
```

Defaults: 4 encoder blocks, width 256, 4 heads, FF width 512, batch 128,
4,000 steps, seed 2026, 256 Gaussian directions and 32 midpoint frequencies.
The grid contains `bit_005 bit_02 bit_05 frozen_02 bit_next float_005
float_02 float_05 untrained bigram`. Select a subset with `--runs NAME ...`.
Run the same command again to resume a checkpoint (every 100 steps and at
completion) and skip completed arms. Output configuration and selected
data hashes must match. `--stop-after N` exits after a durable checkpoint,
without changing the configured final step. All writes are atomic file
replacements; do not run concurrent writers into the same directory.

Kaggle: import [kaggle.ipynb](kaggle.ipynb), turn on Internet and a T4 GPU,
and run all cells. Set `RUNS` to partition sessions. Keep output files
between sessions (see notebook). No GPU timing has been verified locally.

## Model and objective

- All bit weights (token/position embeddings, QKV, attention output, both
  FF matrices, optional predictor and next-byte head) are uint8 tensors
  with values 0/1; each has signed int16 votes. Physical storage is one
  byte per bit, not packed. No floating weight parameters, optimizer
  moments, or master shadow weights survive a step/checkpoint.
- Temporary differentiable casts of the bits support ordinary backprop;
  CUDA autocast uses FP16 GEMMs for the bit arm. Binary input dot counts
  up to 512 are exactly representable; the final raw FF2 count has no
  activation, residual, learned bias or normalization after it.
  Hidden activations are hard binary gates with a clipped STE; embedding
  token and local position bits combine via XOR. Internal projections
  use the bipolar correlation algebra of 0/1 inputs and weights; standard
  scaled dot-product attention uses real arithmetic before gating.
- Each step adds `-sign(gradient)` to signed votes. A bit flips toward 1
  at +32 or 0 at -32; reset its votes to zero on flip and saturate other
  accumulators at +/-32. Both views participate in one backward pass;
  no target network or stop-gradient. Frozen arm bypasses encoder voting.
- A/B are bytes [0,64) and [64,256) of UTF-8 text; pad short spans with
  zeros but mask padding from attention, means and next-byte targets.
  Positions are relative to each span. The picture is
  `(mean(raw FF2 counts) - fan_in/4) * 4/sqrt(fan_in)`, fan_in=512.
  This is a single fixed scale motivated by Bernoulli count variance,
  not estimated from data. No picture normalization or extra projection.
- Prediction is per-coordinate mean squared distance (MSE), with a
  one-layer binary predictor by default (`--no-predictor` ablates it for
  picture arms except frozen control); its signed projection uses only
  0/1 stored weights and a fixed analytical gain. Predictor outputs are
  never used for evaluation. Float32 uses trainable floating matrices,
  GELU and standard parameter-free internal residual layer normalization
  in the same block topology; its final raw FF2 output is pooled directly.
- Spread is averaged over 256 independent unit-normalized Gaussian
  directions, redrawn each update, on concatenated A/B encoder pictures.
  The Epps–Pulley distance integrates the squared complex empirical CF
  error against exp(-t²/2) with Gaussian density weighting; midpoint
  quadrature on positive frequencies doubles the symmetric integral.
  Frequency cap is min(5, pi/(2*delta)), where delta is the largest
  single-coordinate step (scale / shortest actual valid span in the
  batch). Arbitrary projections of a multidimensional lattice are not
  generally regularly spaced; this is a conservative coordinate-grain
  proxy. Float cap is 5. The loss is MSE + lambda * spread.
- Next-byte control uses the same bit encoder with causal attention and
  a binary 256-logit head, cross entropy over nonpadding shifted targets.
  Its pictures are evaluated causally. Float uses AdamW, lr 0.0003,
  no automatic mixed precision and TF32 disabled. Bit gradients use
  fixed CUDA backward scale 128; overflow retries the same batch/directions
  in FP32 before any voting. Persistent nonfinite gradients fail loudly.

## Evaluation / data

Default dataset: `fancyzhx/ag_news` (120,000 train, 7,600 test).
Seeded train and independent test permutations select 2,000 articles
from the held-out test split. The evaluation-only raw bigram baseline
is an L2-normalized 65,536-dimensional count vector of consecutive bytes
within the same truncation. Low-overlap slice sorts the 2,000 test articles
by A/B raw bigram cosine overlap; the bottom half (1,000) is both query
and candidate set for paired retrieval. No category labels participate
in training or selection. Ties break stably by input order.

- Purity: encode whole first 256 bytes (valid positions only), exclude
  self, take five highest cosine similarities. Majority/plurality label
  with closest-neighbor tie break; accuracy against true category.
- Retrieval: evaluate A vs B on the low-overlap slice, Recall@5 of own B.
- Normalized effective rank: exp(entropy of singular values normalized
  by their sum) / actual picture width (65,536 for raw bigram). No
  centering or learned probe. Exact SVD or equivalent Gram eigenspectrum.
- Flip reversion: count each flip that is followed by the next opposite
  flip of the same bit within 100 steps. Denominator only includes flips
  with full follow-up (steps <= steps-100); no right-censor bias.
  Both predictor and encoder flips included in runs 1–3.

An alternate original AG News CSV distribution is supported for offline
verification: set `--csv-dir DIR` with train.csv and test.csv (label,
title, description), concatenate title and description with one space,
map labels 1..4 to 0..3. Do not mix data sources across resume.
The source and selection hash are written into each completed metric config.

## Files
- `pictures.npz`: full/view A/view B matrices; article indices, labels,
  retrieval indices and overlap values. Baseline bigram matrix stores all
  nonzero columns compactly with original feature indices/width.
- `metrics.json`: per model metrics/config; aggregate at output root.
- `losses.json`: per-step loss components/frequency cap.
- `checkpoint.pt`: model, optimizer (float only), integer vote buffers
  (bit only), sampling/direction RNG, reversion tracker and loss history.

See [SMOKE.md](SMOKE.md) for the completed CPU run report and [smoke_metrics.json](smoke_metrics.json) for actual results.
