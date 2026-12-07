# Frozen checkpoint diagnostic

**Partial progress — not a complete sample.**

Base: `1cf7834734cd60b312cf216fd8cc2d02f5ba8dad`.

Telemetry: all 20/20 post-update digests identical; 12675 observed flips in the enabled short run.

Standard setup: bin-muonbivote; 2,000 steps; batch 256; dim 64; gamma 0.98; tau 64; held seed 777000; 4,096 fresh examples; sync; PWM, Kawasaki and other variants off; seeds 101 and 202 (the API's legacy None seed is not a paired-seed protocol).

Within each task/seed, capture order is chronological step, then layer, row and column. Select zero-based capture indices divisible by stride = max(1, round-half-up(recorded/2000)). Selection does not consult either loss. Already measured sample members are reused.

| Task | Seed | Recorded | Stride | Target sample | Measured | Reused | Outside-sample prior | Direction matches (sample) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| add | 101 | 22347 | 11 | 2032 | 172 | 36 | 357 | 84.8837% |
| add | 202 | 22583 | 11 | 2053 | 152 | 31 | 358 | 82.8947% |
| sub | 101 | 19486 | 10 | 1949 | 195 | 53 | 384 | 85.6410% |
| sub | 202 | 17916 | 9 | 1991 | 192 | 46 | 392 | 86.4583% |

Loss changes are after minus before; negative is beneficial. Values are token-weighted cross-entropy in nats; benefit totals are sums of negative per-flip mean deltas, not cumulative trajectory improvements. Quartiles use linear interpolation. The top decile by absolute nominated delta (ceil, stable ties) is selected **within the sample**; this replaces the original all-flips largest-magnitude aggregate.

| Task | Seed | Subset | n | Nominated mean | Q1 | Median | Q3 | Fresh mean | Q1 | Median | Q3 | Fresh harm | Nominated benefit | Fresh benefit |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| add | 101 | sample | 172 | -0.00020573106 | -0.00035016063 | -0.00014381654 | 5.2102778e-05 | -8.336742e-05 | -0.0002060591 | -4.2756023e-05 | 8.128725e-05 | 0.4127907 | 0.035385742 | 0.014339196 |
| add | 101 | sample top decile | 18 | -0.0010688079 | -0.0015701876 | -0.0012055521 | -0.00090575219 | -0.00058228913 | -0.0009411314 | -0.00043840299 | -0.00020688159 | 0.22222222 | 0.019238542 | 0.010481204 |
| add | 202 | sample | 152 | -0.00018862574 | -0.00041998033 | -0.00014724738 | 4.9887937e-05 | -3.1442855e-05 | -0.0002112102 | -4.2630155e-05 | 0.00010464231 | 0.42763158 | 0.028671112 | 0.0047793139 |
| add | 202 | sample top decile | 16 | -0.00062017412 | -0.0013819712 | -0.0010886788 | 0.00099184509 | 0.00010981436 | -0.0003657694 | -0.00011147316 | 0.0001549225 | 0.3125 | 0.0099227859 | -0.0017570298 |
| sub | 101 | sample | 195 | -0.00013688058 | -0.0003366893 | -9.2000829e-05 | 9.3864467e-05 | -0.00010250238 | -0.00025212303 | -6.0405243e-05 | 0.00011506952 | 0.40512821 | 0.026691712 | 0.019987964 |
| sub | 101 | sample top decile | 20 | -0.00057584551 | -0.001807495 | -0.0011294001 | 0.0010842383 | -0.0005425337 | -0.0007111749 | -0.00044628214 | -6.2878138e-05 | 0.2 | 0.01151691 | 0.010850674 |
| sub | 202 | sample | 192 | -0.0002650171 | -0.0007394105 | -0.00025619598 | 0.00020150502 | -0.00015494762 | -0.00057381618 | -0.00018144985 | 0.00035567731 | 0.39583333 | 0.050883284 | 0.029749943 |
| sub | 202 | sample top decile | 20 | -0.00060716355 | -0.0048586074 | -0.0024339233 | 0.0026965843 | -0.0007824892 | -0.004404493 | -0.001937835 | 0.0019463449 | 0.4 | 0.012143271 | 0.015649784 |

## Supplementary partial (outside the stride sample)

Previously completed exact evaluations outside the selection; excluded from every sample aggregate.

| Task | Seed | Subset | n | Nominated mean | Q1 | Median | Q3 | Fresh mean | Q1 | Median | Q3 | Fresh harm | Nominated benefit | Fresh benefit |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| add | 101 | supplementary | 357 | 1.2231409e-05 | -0.00023962705 | -1.5207371e-05 | 0.00020389269 | 3.9588257e-05 | -0.00011478229 | 1.0799583e-05 | 0.00013383455 | 0.52380952 | -0.0043666131 | -0.014133008 |
| add | 202 | supplementary | 358 | -4.4906897e-05 | -0.00027369367 | -3.3947707e-05 | 0.00013781769 | 1.9998927e-05 | -0.00013029159 | 1.1980134e-05 | 0.00016468728 | 0.52234637 | 0.016076669 | -0.0071596157 |
| sub | 101 | supplementary | 384 | -1.8021356e-05 | -0.00019838132 | -2.360043e-05 | 0.00015753258 | 1.1932792e-05 | -0.00016192587 | 2.1418087e-06 | 0.00016955658 | 0.50520833 | 0.0069202009 | -0.0045821922 |
| sub | 202 | supplementary | 392 | -1.2909694e-05 | -0.00056879984 | -6.3426794e-05 | 0.00035276193 | 1.242623e-05 | -0.00054823055 | 3.6717338e-06 | 0.00050774351 | 0.50510204 | 0.0050606001 | -0.004871082 |

## Interpretation

- add / 101: Ambiguous: the central 50% ranges overlap and the fresh quartiles straddle zero. Do not infer purely private patches or shared learning from this sample alone.
- add / 202: Ambiguous: the central 50% ranges overlap and the fresh quartiles straddle zero. Do not infer purely private patches or shared learning from this sample alone.
- sub / 101: Ambiguous: the central 50% ranges overlap and the fresh quartiles straddle zero. Do not infer purely private patches or shared learning from this sample alone.
- sub / 202: Ambiguous: the central 50% ranges overlap and the fresh quartiles straddle zero. Do not infer purely private patches or shared learning from this sample alone.

## Disclaimer

The checkpoint is after step 1000; the inclusive window includes step 1000. Each event toggles its coordinate at the checkpoint, even if this reverses the observed commit direction. The JSON records the frozen bit, actual committed direction, and their agreement. Repeated coordinates are distinct events; their held delta is identical and reused. The held set is independently seeded, not guaranteed disjoint from the training stream. The threshold crossing is not an exact proof that a flip lowers loss; nor does an isolated frozen delta capture interactions across flips or later parameter drift. Distrust the instrument if the telemetry state digests differ, the two exact loss paths disagree, the event totals disagree with telemetry, or the window is dominated by direction mismatches. The fixed stride could alias periodic layer/coordinate order; compare a different stride phase before making a strong claim. Two seeds and one window cannot establish universal generalization. Losses use actual FP32 cross-entropy per answer token, accumulated in FP64 to avoid float32 sum rounding; held evaluation caches only unaffected prefix activations and recomputes every affected suffix. Baseline equality is checked for all layers; on the first fresh candidate in each layer the cached forward also matches a full forward.
