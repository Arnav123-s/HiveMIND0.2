# Targeted discrepancy audit — a2f4393

This file is reconstructed from targeted local replays of the default seeds 31000–31009. The user’s Colab results.json and report were not available at audit time. These are **not** the original Colab artifacts, and the full grid was not rerun.

## Fanout, monotonicity, composition and contamination by seed

Candidate refusal rate is refused / attempted ranked candidates. A distinct proposal may encounter more than one refusal; each seed has 960 legitimate affirmative proposals (learning + correction). The two CMEM arms agree exactly. FLAT has no fanout cap and no candidate attempts.

| Seed | CMEM / PAIRS refused candidates | Candidate attempts | Candidate refusal rate | Distinct proposals with refusal | FLAT falls before delay | FLAT total falls | CMEM clean recall | CMEM contaminated recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 31000 | 348 | 1286 | 0.27060653 | 227 | 24 | 27 | 1.000000 | 0.250000 |
| 31001 | 315 | 1251 | 0.25179856 | 215 | 24 | 26 | 1.000000 | 0.333333 |
| 31002 | 305 | 1243 | 0.24537409 | 199 | 24 | 29 | 1.000000 | 0.291667 |
| 31003 | 337 | 1273 | 0.26472899 | 217 | 24 | 28 | 1.000000 | 0.166667 |
| 31004 | 314 | 1249 | 0.25140112 | 198 | 24 | 28 | 1.000000 | 0.125000 |
| 31005 | 283 | 1220 | 0.23196721 | 186 | 24 | 30 | 1.000000 | 0.250000 |
| 31006 | 322 | 1258 | 0.25596184 | 216 | 24 | 26 | 1.000000 | 0.375000 |
| 31007 | 327 | 1263 | 0.25890736 | 208 | 24 | 28 | 1.000000 | 0.125000 |
| 31008 | 311 | 1249 | 0.24899920 | 206 | 24 | 30 | 1.000000 | 0.250000 |
| 31009 | 332 | 1268 | 0.26182965 | 217 | 24 | 30 | 1.000000 | 0.416667 |

Candidate refusal rate difference CMEM − FLAT (same for PAIRS): +0.25416 [+0.24748, +0.26044]. Pooled = 3194/12560 = 25.4299%. Unique-proposal incidence = 2089/9600 = 21.7604%. No proposals are dropped; refused candidates are skipped and fallback is a fresh word.

All seeds, both 4 and 24 composition probes: FLAT=1, CMEM=0, CMEM-PAIRS=1. CMEM word bank thresholds are 11/11/11 except seed 31004 (12/11/11) and 31006 (11/12/12). The threshold differences do not reverse the margin. All FLAT seeds already have 24 affirmative falls at the end of correction; the full delay only adds to that count. CMEM and PAIRS have zero affirmative falls by construction (sealed-only score visibility and max/top-two nonnegative excesses).

Contamination: CMEM clean and contaminated only, as specified. FLAT and CMEM-PAIRS were not contaminated; their subtype recall is not stored in a2f4393 results. Paired difference contaminated − clean: -0.74167 [-0.80000, -0.68333].

## Score distributions (256 cue-bearing probes × 10 seeds per arm)

### correlated

| Arm | Exact histogram (score: frequency) | Mean score | P10 | Median | P90 | Max score |
| --- | --- | --- | --- | --- | --- | --- |
| FLAT | 0: 2550, 1: 6, 2: 4 | 0.00546875 | 0.0 | 0.0 | 0.0 | 2 |
| CMEM | 0: 2338, 1: 169, 2: 43, 3: 6, 4: 4 | 0.11289062 | 0.0 | 0.0 | 0.0 | 4 |
| CMEM-PAIRS | 0: 2338, 1: 161, 2: 49, 3: 7, 4: 5 | 0.11718750 | 0.0 | 0.0 | 0.0 | 4 |

| Seed | Arm | Exact histogram (score: frequency) |
| --- | --- | --- |
| 31000 | FLAT | 0: 255, 1: 1 |
| 31000 | CMEM | 0: 242, 1: 11, 2: 2, 3: 1 |
| 31000 | CMEM-PAIRS | 0: 242, 1: 10, 2: 3, 3: 1 |
| 31001 | FLAT | 0: 256 |
| 31001 | CMEM | 0: 241, 1: 14, 2: 1 |
| 31001 | CMEM-PAIRS | 0: 241, 1: 14, 2: 1 |
| 31002 | FLAT | 0: 256 |
| 31002 | CMEM | 0: 235, 1: 17, 2: 4 |
| 31002 | CMEM-PAIRS | 0: 235, 1: 17, 2: 4 |
| 31003 | FLAT | 0: 256 |
| 31003 | CMEM | 0: 236, 1: 16, 2: 4 |
| 31003 | CMEM-PAIRS | 0: 236, 1: 16, 2: 4 |
| 31004 | FLAT | 0: 253, 1: 1, 2: 2 |
| 31004 | CMEM | 0: 225, 1: 20, 2: 8, 3: 1, 4: 2 |
| 31004 | CMEM-PAIRS | 0: 225, 1: 17, 2: 11, 3: 1, 4: 2 |
| 31005 | FLAT | 0: 254, 1: 2 |
| 31005 | CMEM | 0: 235, 1: 13, 2: 6, 3: 2 |
| 31005 | CMEM-PAIRS | 0: 235, 1: 13, 2: 6, 3: 2 |
| 31006 | FLAT | 0: 254, 2: 2 |
| 31006 | CMEM | 0: 232, 1: 13, 2: 9, 4: 2 |
| 31006 | CMEM-PAIRS | 0: 232, 1: 11, 2: 9, 3: 1, 4: 3 |
| 31007 | FLAT | 0: 254, 1: 2 |
| 31007 | CMEM | 0: 235, 1: 16, 2: 3, 3: 2 |
| 31007 | CMEM-PAIRS | 0: 235, 1: 16, 2: 3, 3: 2 |
| 31008 | FLAT | 0: 256 |
| 31008 | CMEM | 0: 231, 1: 23, 2: 2 |
| 31008 | CMEM-PAIRS | 0: 231, 1: 23, 2: 2 |
| 31009 | FLAT | 0: 256 |
| 31009 | CMEM | 0: 226, 1: 26, 2: 4 |
| 31009 | CMEM-PAIRS | 0: 226, 1: 24, 2: 6 |

### latent

| Arm | Exact histogram (score: frequency) | Mean score | P10 | Median | P90 | Max score |
| --- | --- | --- | --- | --- | --- | --- |
| FLAT | 0: 2430, 5100: 130 | 258.98437500 | 0.0 | 0.0 | 0.0 | 5100 |
| CMEM | 0: 2430, 53: 130 | 2.69140625 | 0.0 | 0.0 | 0.0 | 53 |
| CMEM-PAIRS | 0: 2430, 106: 130 | 5.38281250 | 0.0 | 0.0 | 0.0 | 106 |

| Seed | Arm | Exact histogram (score: frequency) |
| --- | --- | --- |
| 31000 | FLAT | 0: 245, 5100: 11 |
| 31000 | CMEM | 0: 245, 53: 11 |
| 31000 | CMEM-PAIRS | 0: 245, 106: 11 |
| 31001 | FLAT | 0: 246, 5100: 10 |
| 31001 | CMEM | 0: 246, 53: 10 |
| 31001 | CMEM-PAIRS | 0: 246, 106: 10 |
| 31002 | FLAT | 0: 243, 5100: 13 |
| 31002 | CMEM | 0: 243, 53: 13 |
| 31002 | CMEM-PAIRS | 0: 243, 106: 13 |
| 31003 | FLAT | 0: 245, 5100: 11 |
| 31003 | CMEM | 0: 245, 53: 11 |
| 31003 | CMEM-PAIRS | 0: 245, 106: 11 |
| 31004 | FLAT | 0: 244, 5100: 12 |
| 31004 | CMEM | 0: 244, 53: 12 |
| 31004 | CMEM-PAIRS | 0: 244, 106: 12 |
| 31005 | FLAT | 0: 241, 5100: 15 |
| 31005 | CMEM | 0: 241, 53: 15 |
| 31005 | CMEM-PAIRS | 0: 241, 106: 15 |
| 31006 | FLAT | 0: 241, 5100: 15 |
| 31006 | CMEM | 0: 241, 53: 15 |
| 31006 | CMEM-PAIRS | 0: 241, 106: 15 |
| 31007 | FLAT | 0: 241, 5100: 15 |
| 31007 | CMEM | 0: 241, 53: 15 |
| 31007 | CMEM-PAIRS | 0: 241, 106: 15 |
| 31008 | FLAT | 0: 243, 5100: 13 |
| 31008 | CMEM | 0: 243, 53: 13 |
| 31008 | CMEM-PAIRS | 0: 243, 106: 13 |
| 31009 | FLAT | 0: 241, 5100: 15 |
| 31009 | CMEM | 0: 241, 53: 15 |
| 31009 | CMEM-PAIRS | 0: 241, 106: 15 |

## Reproduction

The original renderer uses identical arm-only column headings in several sections, but its computation uses the section-specific accessor. It does not compute median/P10/P90 for the cue metrics at all. The reported 1.0/0 values are inconsistent with the tested a2f4393 fixture outputs. A downstream heading-based table selection is a plausible explanation, not a verified diagnosis without the Colab artifacts. The revised renderer gives each metric its own headers, validates refusal counts against stored rates, and labels scores vs accuracy. No scoring or fixture behavior was changed.

Re-render saved results without running any simulation:

```sh
python -m training.experiments.readout_trial.report /path/to/results.json --output /tmp/readout-fixed.md
```

Compare saved records against only the relevant replay (no survival or primary full-grid scoring):

```sh
python -m training.experiments.readout_trial.audit --results /path/to/results.json --include-delay --jobs 3 --output /tmp/readout-audit.json
```

Remove --include-delay to compare only fanout, prefix fall lower bounds, composition and correlated probes. The audit exits nonzero on differences.
