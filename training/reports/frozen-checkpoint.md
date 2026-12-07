# Frozen checkpoint diagnostic

**Complete stride sample (not a census).**

Base: `1cf7834734cd60b312cf216fd8cc2d02f5ba8dad`.

Telemetry: all 20/20 post-update digests identical; 12675 observed flips in the enabled short run.

Standard setup: bin-muonbivote; 2,000 steps; batch 256; dim 64; gamma 0.98; tau 64; held seed 777000; 4,096 fresh examples; sync; PWM, Kawasaki and other variants off; seeds 101 and 202 (the API's legacy None seed is not a paired-seed protocol).

Within each task/seed, capture order is chronological step, then layer, row and column. Select zero-based capture indices divisible by stride = max(1, round-half-up(recorded/2000)). Selection does not consult either loss. Already measured sample members are reused.

| Task | Seed | Recorded | Stride | Target sample | Measured | Reused | Outside-sample prior | Direction matches (sample) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| add | 101 | 22347 | 11 | 2032 | 2032 | 36 | 357 | 90.6004% |
| add | 202 | 22583 | 11 | 2053 | 2053 | 31 | 358 | 90.1607% |
| sub | 101 | 19486 | 10 | 1949 | 1949 | 53 | 384 | 93.1247% |
| sub | 202 | 17916 | 9 | 1991 | 1991 | 46 | 392 | 91.6123% |

Loss changes are after minus before; negative is beneficial. Values are token-weighted cross-entropy in nats; benefit totals are sums of negative per-flip mean deltas, not cumulative trajectory improvements. Quartiles use linear interpolation. The top decile by absolute nominated delta (ceil, stable ties) is selected **within the sample**; this replaces the original all-flips largest-magnitude aggregate.

| Task | Seed | Subset | n | Nominated mean | Q1 | Median | Q3 | Fresh mean | Q1 | Median | Q3 | Fresh harm | Nominated benefit | Fresh benefit |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| add | 101 | sample | 2032 | -3.1495327e-05 | -0.00023370706 | -2.9737389e-05 | 0.00019183422 | 4.430716e-05 | -0.00012038059 | 8.0912541e-06 | 0.00014159547 | 0.51722441 | 0.063998505 | -0.090032149 |
| add | 101 | sample top decile | 204 | -0.00015485467 | -0.0011958997 | -0.00083413119 | 0.0010511433 | 0.00022384395 | -0.00040329498 | 2.9961015e-05 | 0.00057769512 | 0.51470588 | 0.031590352 | -0.045664167 |
| add | 202 | sample | 2053 | 8.4632281e-06 | -0.00022327993 | -1.9932798e-05 | 0.00020475022 | 4.31179e-05 | -0.00014108041 | 1.0370433e-06 | 0.00016370906 | 0.50414028 | -0.017375007 | -0.088521048 |
| add | 202 | sample top decile | 206 | 0.00026630275 | -0.0012292199 | 0.00091323485 | 0.0013744967 | 0.00032224688 | -0.00047186891 | 0.0002349612 | 0.00077740341 | 0.58737864 | -0.054858367 | -0.066382857 |
| sub | 101 | sample | 1949 | -2.5779213e-05 | -0.00022655754 | -1.2680133e-05 | 0.00019407764 | -4.2194876e-06 | -0.00017430995 | -1.085722e-05 | 0.00017152797 | 0.48332478 | 0.050243685 | 0.0082237813 |
| sub | 101 | sample top decile | 195 | -0.00014931309 | -0.0015279036 | -0.00091479245 | 0.0013806142 | -1.7074457e-05 | -0.00066023993 | -3.715661e-05 | 0.00071374146 | 0.47692308 | 0.029116053 | 0.0033295191 |
| sub | 202 | sample | 1991 | 5.2790082e-05 | -0.00049203898 | -3.3057825e-05 | 0.00042590511 | 0.00015943465 | -0.00043020758 | 8.9252892e-07 | 0.00050445379 | 0.50025113 | -0.10510505 | -0.31743439 |
| sub | 202 | sample top decile | 200 | 0.00084942733 | -0.0030562205 | 0.0022291789 | 0.0036958521 | 0.0011117131 | -0.0028609606 | 0.00072510686 | 0.0036335556 | 0.53 | -0.16988547 | -0.22234263 |

## Supplementary partial (outside the stride sample)

Previously completed exact evaluations outside the selection; excluded from every sample aggregate.

| Task | Seed | Subset | n | Nominated mean | Q1 | Median | Q3 | Fresh mean | Q1 | Median | Q3 | Fresh harm | Nominated benefit | Fresh benefit |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| add | 101 | supplementary | 357 | 1.2231409e-05 | -0.00023962705 | -1.5207371e-05 | 0.00020389269 | 3.9588257e-05 | -0.00011478229 | 1.0799583e-05 | 0.00013383455 | 0.52380952 | -0.0043666131 | -0.014133008 |
| add | 202 | supplementary | 358 | -4.4906897e-05 | -0.00027369367 | -3.3947707e-05 | 0.00013781769 | 1.9998927e-05 | -0.00013029159 | 1.1980134e-05 | 0.00016468728 | 0.52234637 | 0.016076669 | -0.0071596157 |
| sub | 101 | supplementary | 384 | -1.8021356e-05 | -0.00019838132 | -2.360043e-05 | 0.00015753258 | 1.1932792e-05 | -0.00016192587 | 2.1418087e-06 | 0.00016955658 | 0.50520833 | 0.0069202009 | -0.0045821922 |
| sub | 202 | supplementary | 392 | -1.2909694e-05 | -0.00056879984 | -6.3426794e-05 | 0.00035276193 | 1.242623e-05 | -0.00054823055 | 3.6717338e-06 | 0.00050774351 | 0.50510204 | 0.0050606001 | -0.004871082 |

## Interpretation

Across all four sample cells, fresh mean loss change is less favorable than
nominated mean loss change. Three of four cells have negative total fresh
benefit; only subtraction seed 101 has a small positive total. The fresh-harm
fraction nevertheless spans 48.33%–51.72%, with the top-decile sample spanning
47.69%–58.74%. The large nominated changes do not consistently help even the
nominating batch at the frozen checkpoint. This is a warning signal, not a
verdict: the distributions substantially overlap and the fresh side straddles
zero in every cell.

- add / 101: Ambiguous: the central 50% ranges overlap and the fresh quartiles straddle zero. Do not infer purely private patches or shared learning from this sample alone.
- add / 202: Ambiguous: the central 50% ranges overlap and the fresh quartiles straddle zero. Do not infer purely private patches or shared learning from this sample alone.
- sub / 101: Ambiguous: the central 50% ranges overlap and the fresh quartiles straddle zero. Do not infer purely private patches or shared learning from this sample alone.
- sub / 202: Ambiguous: the central 50% ranges overlap and the fresh quartiles straddle zero. Do not infer purely private patches or shared learning from this sample alone.

## Verification and reproduction

- Four complete 2,000-step training runs captured 82,332 committed transitions. The complete stride sample is 8,025 events; 166 were reused from prior exact evaluations. 1,491 additional prior evaluations are supplementary only. No full census was run.
- Exact delta agreement: every measured nomination and every measured unique held coordinate passed the independent installed-scalar and logical-state/reinstall loss paths. Cached unaffected prefixes also matched full-forward loss at baseline and in fresh candidate checks. The diagnostic's deterministic replay tests cover batches, event identities and values.
- `micro_lab.py` remains byte-identical to the designated base; no trainer, nominator, or optimizer behavior was edited.
- Standard full suite (`python -m pytest -q tests`): base and initial branch each exit 2 with the same four missing-file collection errors. With `--continue-on-collection-errors`, the base reported 82 failed, 1,153 passed, 21 skipped, 47 warnings, 4 collection errors; branch reported 82 failed, 1,157 passed, 21 skipped, 47 warnings, 4 collection errors; both exit 1. Failure and collection error node ID sets were identical (86 IDs, no new failures). The final stride/reuse addition also passed in the targeted run: 16 passed, exit 0.
- Full capture and original input/target tensors: `frozen-checkpoint-capture.json`. Complete sample and supplementary per-flip loss values: `frozen-checkpoint-sample.json`. Both files share task/seed/capture-index keys.
- Reproduce with `python -m training.experiments.frozen_checkpoint --scratch /path/to/scratch`. For four parallel workers, use distinct `--task`, `--seed` and `--output` paths sharing a scratch directory; consolidate with the unfiltered invocation. The sample is default, the full census is opt-in via `--census`. Earlier non-sample results exist only when a matching prior census journal is available.

## Disclaimer

The checkpoint is after step 1000; the inclusive window includes step 1000. Each event toggles its coordinate at the checkpoint, even if this reverses the observed commit direction. The JSON records the frozen bit, actual committed direction, and their agreement. Repeated coordinates are distinct events; their held delta is identical and reused. The held set is independently seeded, not guaranteed disjoint from the training stream. The threshold crossing is not an exact proof that a flip lowers loss; nor does an isolated frozen delta capture interactions across flips or later parameter drift. Distrust the instrument if the telemetry state digests differ, the two exact loss paths disagree, the event totals disagree with telemetry, or the window is dominated by direction mismatches. The fixed stride could alias periodic layer/coordinate order; compare a different stride phase before making a strong claim. Two seeds and one window cannot establish universal generalization. Losses use actual FP32 cross-entropy per answer token, accumulated in FP64 to avoid float32 sum rounding; held evaluation caches only unaffected prefix activations and recomputes every affected suffix. Baseline equality is checked for all layers; on the first fresh candidate in each layer the cached forward also matches a full forward.
