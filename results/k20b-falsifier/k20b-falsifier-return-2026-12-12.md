# K20b falsifier · 12 December 2026

**Yes on both questions for seed 977.** Training the head switches improved held-out compression by **+0.05328110277340414 bpb** over keeping them at initialization. Reversing just the distant value assignments in the trained arm cost **+0.06315946849789533 bpb**. Each exceeds the fixed +0.030 bpb threshold.

| Decision quantity | Result in bpb | ≥ +0.030 |
|---|---:|:---:|
| Training advantage, frozen loss − trained loss | +0.05328110277340414 | Yes |
| Trained distant-shuffle loss − trained intact loss | +0.06315946849789533 | Yes |

Lower loss is better. The **literal trained-minus-frozen loss is −0.05328110277340414 bpb**. These are single-seed point estimates. No screen ran and no thresholds changed.

## Held-out results

All values are bits per byte. Both arms trained on Emma and then Persuasion. Alice was held out throughout.

| After Persuasion, equal-weight B+C | Trained | Frozen |
|---|---:|---:|
| Intact loss | 2.903513716548281 | 2.956794819321685 |
| Distant-shuffle loss | 2.9666731850461763 | 3.0001523674006454 |
| **Distant-shuffle cost** | **+0.06315946849789533** | **+0.043357548078960306** |
| Near-only loss, null retained | 2.9469959646687354 | 2.9918467902499852 |
| Near-only cost | +0.043482248120454425 | +0.03505197092830015 |

The frozen head also used distant information. Its switches stayed fixed while its embeddings, row parameters and backbone learned. The trained arm's shuffle cost exceeded the frozen arm's by +0.019801920418935026 bpb. This contrast is descriptive. The second test uses the trained cost alone. The paired result supports a benefit from learning the switch arrangement on this run, while leaving room for an initial copy mechanism and coadaptation.

| Intact panel | Trained | Frozen | Frozen − trained |
|---|---:|---:|---:|
| Persuasion after B | 2.618544993486651 | 2.6232846983356306 | +0.0047397048489794535 |
| Alice after B | 3.188482439609911 | 3.29030494030774 | +0.10182250069782883 |
| Emma after A | 3.0808546871977085 | 3.186838100812451 | +0.10598341361474262 |
| Emma after B | 2.857014626994815 | 2.8871366949794215 | +0.03012206798460637 |

**Most of the gain came from Alice.** Using frozen as the comparator, the trained arm's final Emma penalty was −0.03012206798460637 bpb. Its advantage on Emma narrowed during Persuasion training, giving excess forgetting of +0.07586134563013625 bpb. That point estimate exceeds +0.020. A single seed supplies no confidence bound for the original guard or screen decision.

## What changed and what stayed matched

- Verified `Arnav123-s/HiveMIND0.2` branch `core/k20b-learned-long-range` at `00f3255c786219a5515799bbc2d29d6c6984ea43`. The measured implementation on `core/k20b-falsifier` is `710aa2086fb82604b89e6b1668004a29a92e965e`.
- Both lanes used the same four-layer, width-128 model, four ordinary heads and one lagged read head. Both started with 802,816 switches, including the same 16,384 head bits. Only the frozen lane set the final matrix's binary vote multiplier to zero. The initial evidence lies within ±32. Leakage and stochastic rounding alone keep it there, below the unchanged ±64 thresholds. The multiplicative governor preserves zero. Gradient, vote computation, rounding draws, row Adam updates and weight installation still ran.
- Both initial state digests, the training and panel digests, first loss and final common and head RNG digests matched between lanes. After each of 256 updates, both workers compared the head bits with their initialization outside the timer. Frozen had zero differences every time. Trained finished with 3,659 address and 3,865 value-gate bits changed. All 128 α and all 128 β entries changed in each arm. The frozen backbone recorded 880,660 flips. Both Adam and training clocks reached 256.
- Intervention 1 now keeps slot 0 at every position and allows non-null slots only when 0 ≤ t−s < 128. Ordinary heads keep full causal context. The distant shuffle reverses values assigned to slots 1 through t−128 while keeping keys, mass, nearby slots and null fixed. It uses each lane's own intact state. The frozen lane reproduced all intact, near and shuffled rows exactly when its initial switches were reinstalled after training.
- The NLTK Gutenberg ZIP contained 4,251,829 bytes with SHA-256 `2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611`. The raw-byte disjointness check passed. Each arm used the first 128 sequential updates per book, A then B without a reset, two rows of 512 targets per update and the first 256 ticks of the 768-step schedule. Exposure was 262,144 fresh targets per arm.
- Pilot panels used raw ranges [457253, 465461) for each Austen book and [82016, 90224) for Alice. Each book supplied 16 disjoint 513-byte rows with reset context. The score averages unweighted FP64 cross-entropy in bits on target indices 257 through 512. B and C contributed 4,096 targets each. Differences use the full-precision row means.

## Step overhead and memory

The denominator is the simultaneous frozen lane. Both lanes include the head. These timings measure the incremental cost of allowing switch learning. There was no untreated timing run in this pair.

| Measurement | Trained | Frozen | Trained / frozen | Overhead |
|---|---:|---:|---:|---:|
| Mean full step, ms | 138.745060 | 139.498758 | 0.9945971011140853 | −0.5403% |
| Mean of 256 matched step ratios | — | — | 0.9962901961025387 | −0.3710% |
| Median full step, ms | 136.263617 | 136.382244 | 0.9991301910207981 | −0.08698% |
| Mean 1 × 512 forward, ms | 17.189664 | 16.793794 | 1.0235724059887958 | +2.3572% |

Both mean step ratios are below 1.08. Small timing differences from one pair do not establish a speedup. The two single-thread CPU workers started on CPUs 2 and 0 with separate L2s. They exchanged placements every 32 updates, timed every complete update including the first, then warmed ten forwards per placement and timed 48 per placement. Each lane recorded 387 barriers.

| Resource | Measurement |
|---|---:|
| Trained peak RSS | 357,330,944 B |
| Frozen peak RSS | 357,699,584 B |
| Coordinator peak RSS | 198,787,072 B |
| **Conservative sum of peak RSS** | **913,817,600 B** |
| Observed swap over 869 polls | 0 B |
| Pair wall / CPU | 43.837024 s / 86.769151 s |

The combined peak stayed below 10,000,000,000 B. The host was an AMD EPYC 9V45 running Linux, Python 3.13.5, CPU torch 2.15.0, NumPy 2.5.5, orjson 3.13.0 and g++ 14.2.0.

## Verification and limits

**The historical Xeon trajectory did not replay bit-for-bit here.** The archived trained loss was 2.940085459312669 bpb. The archived and current runs matched on the shared initialization, training batches, panels and common RNG digest. The first training loss matched, and the second was 4.541108131408691 in the archive versus 4.541107654571533 here. A training-only check using unmodified `00f3255` on this host reproduced both current losses exactly, including the divergence at step two. This check does not isolate a particular numerical cause. All reported comparisons use the two newly measured arms on the same host.

| Check | Result |
|---|---|
| Original audit and source-bound receipt verification at the fork point | Passed, including archived scale and native evidence. No new full-scale run. |
| K20b preflight with pinned text | 49 passed, including independent freeze equivalence, null weighting, age 127/128, shuffle identity, restoration and clock checks. |
| Native CPU build, self-test, engine and device checks | Passed. The device target included 15 passing tests. |
| Standalone, persistence, update and device tests | 52 passed, one skipped because the authenticated P3B export was absent. |
| Falsifier verification | Recomputed summary matched byte-for-byte. Independent standard-library audit passed using the raw rows, times, bit history and memory totals. |
| Additional binary trainer tests | 16 passed, three failed. Both expected-state hash mismatches and the flip-count mismatch (1,746 vs 1,733) reproduced on unmodified `00f3255` on this host. |
| Unfiltered repository pytest | Four collection errors, matching the archived failure list. The branch lacks `.github/workflows/grow.yml` and `training/reports/retained-skills/work-order-cases.json`. |

## Receipts and reproduction

The Drive archive `k20b-falsifier-receipts-2026-12-12.zip` includes the raw pair, plan, summary, validation scripts, logs and checksums. Its SHA-256 is `82e4bb42e9e64bfe28574763bcceb6a72cc241d507d12a2966d580f952651279`. The raw JSON uses `control` for frozen and `treatment` for trained. Within each arm, `ablation.trained` is its own intact score. Use `ablation.trained_far_shuffle` for that arm's distant intervention.

From the repository root, use the filed receipts for offline verification. The final two lines reproduce a single pair in a fresh directory with `K13_ARCHIVE` pointing to the pinned ZIP.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
M=training.experiments.k20b.falsifier
R=results/k20b-falsifier/receipts
python -m "$M" verify "$R/pilot"
python "$R/audit.py"
python -m pytest -q -rs training/experiments/k20b
D=$(mktemp -d)
python -m "$M" run "$D/pilot"
```
